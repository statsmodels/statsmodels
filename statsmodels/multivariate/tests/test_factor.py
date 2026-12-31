from itertools import pairwise
import json
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_array_almost_equal,
    assert_array_equal,
    assert_array_less,
    assert_equal,
)
import pandas as pd
import pytest

from statsmodels.multivariate.factor import Factor
from statsmodels.tools.sm_exceptions import SpecificationWarning

try:
    import matplotlib.pyplot as plt

    missing_matplotlib = False
    plt.switch_backend("Agg")

except ImportError:
    missing_matplotlib = True

# Example data
# https://support.sas.com/documentation/cdl/en/statug/63033/HTML/default/
#     viewer.htm#statug_introreg_sect012.htm
X = pd.DataFrame(
    [
        ["Minas Graes", 2.068, 2.070, 1.580, 1, 0],
        ["Minas Graes", 2.068, 2.074, 1.602, 2, 1],
        ["Minas Graes", 2.090, 2.090, 1.613, 3, 0],
        ["Minas Graes", 2.097, 2.093, 1.613, 4, 1],
        ["Minas Graes", 2.117, 2.125, 1.663, 5, 0],
        ["Minas Graes", 2.140, 2.146, 1.681, 6, 1],
        ["Matto Grosso", 2.045, 2.054, 1.580, 7, 0],
        ["Matto Grosso", 2.076, 2.088, 1.602, 8, 1],
        ["Matto Grosso", 2.090, 2.093, 1.643, 9, 0],
        ["Matto Grosso", 2.111, 2.114, 1.643, 10, 1],
        ["Santa Cruz", 2.093, 2.098, 1.653, 11, 0],
        ["Santa Cruz", 2.100, 2.106, 1.623, 12, 1],
        ["Santa Cruz", 2.104, 2.101, 1.653, 13, 0],
    ],
    columns=["Loc", "Basal", "Occ", "Max", "id", "alt"],
)


def test_auto_col_name():
    # Test auto generated variable names when endog_names is None
    mod = Factor(None, 2, corr=np.eye(11), endog_names=None, smc=False)
    assert_array_equal(
        mod.endog_names,
        [
            "var00",
            "var01",
            "var02",
            "var03",
            "var04",
            "var05",
            "var06",
            "var07",
            "var08",
            "var09",
            "var10",
        ],
    )


def test_corr_dataframe_names():
    # The column names of a DataFrame correlation matrix name the variables
    endog = X.iloc[:, 1:-1]
    names = ["Basal", "Occ", "Max", "id"]
    mod = Factor(corr=endog.corr(), n_factor=2, smc=False)
    assert_equal(list(mod.endog_names), names)
    res = mod.fit()
    assert_equal(list(res.get_loadings_frame(style="raw").index), names)
    assert_equal(list(res.summary().tables[1].columns), names)
    # Given names take precedence
    mod = Factor(corr=endog.corr(), n_factor=2, endog_names=list("abcd"))
    assert_equal(list(mod.endog_names), list("abcd"))
    # A correlation matrix without names gets default names
    mod = Factor(corr=endog.corr().to_numpy(), n_factor=2)
    assert_equal(list(mod.endog_names), ["var0", "var1", "var2", "var3"])


def test_direct_corr_matrix():
    # Test specifying the correlation matrix directly
    mod = Factor(None, 2, corr=np.corrcoef(X.iloc[:, 1:-1], rowvar=0), smc=False)
    results = mod.fit(tol=1e-10)
    a = np.array(
        [
            [0.965392158864, -0.225880658666255],
            [0.967587154301, -0.212758741910989],
            [0.929891035996, 0.000603217967568],
            [0.486822656362, 0.869649573289374],
        ]
    )
    assert_array_almost_equal(results.loadings, a, decimal=8)
    # Test set and get endog_names
    mod.endog_names = X.iloc[:, 1:-1].columns
    assert_array_equal(mod.endog_names, ["Basal", "Occ", "Max", "id"])

    # Test set endog_names with the wrong number of elements
    with pytest.raises(ValueError):
        mod.endog_names = X.iloc[:, :1].columns


def test_endog_names_given():
    # endog_names replaces the column names of endog
    names = ["a", "b", "c", "d"]
    mod = Factor(X.iloc[:, 1:-1], 2, endog_names=names)
    assert_equal(list(mod.endog_names), names)
    res = mod.fit()
    assert_equal(list(res.get_loadings_frame(style="raw").index), names)
    assert_equal(list(res.summary().tables[1].columns), names)


def test_no_endog_no_corr_raises():
    # Providing neither endog nor corr must raise, and must not first emit
    # a warning claiming that both were provided
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="Either endog or corr"):
            Factor(None, 2, corr=None)


def test_both_endog_and_corr_warns():
    # Providing both must warn and fall back to endog, not raise
    endog = X.iloc[:, 1:-1]
    corr = np.eye(endog.shape[1])
    with pytest.warns(SpecificationWarning, match="endog will be used"):
        mod = Factor(endog, 2, corr=corr, smc=False)
    assert_allclose(mod.corr, np.corrcoef(endog, rowvar=0))


@pytest.mark.parametrize(
    "n_factor, corr, match",
    [
        (0, np.eye(3), "n_factor must be larger than 0"),
        (4, np.eye(3), "n_factor cannot be greater than the number"),
        (1, 2 * np.eye(3), "corr must be a correlation matrix"),
        (1, np.eye(3, 4), "must be a square"),
    ],
    ids=["n_factor_zero", "n_factor_too_large", "not_correlation", "not_square"],
)
def test_invalid_arguments_raise(n_factor, corr, match):
    with pytest.raises(ValueError, match=match):
        Factor(None, n_factor, corr=corr)


def test_nobs_ignored_with_endog():
    endog = X.iloc[:, 1:-1]
    with pytest.warns(UserWarning, match="nobs is ignored"):
        mod = Factor(endog, 2, nobs=100)
    assert_equal(mod.nobs, endog.shape[0])


def test_unknown_fa_method_error():
    # Test raise error if an unkonwn FA method is specified in fa.method
    mod = Factor(X.iloc[:, 1:-1], 2, method="ab")
    with pytest.raises(ValueError, match="method must be one of"):
        mod.fit()


def _exact_corr(load):
    # Correlation matrix with an exact factor structure
    corr = load @ load.T
    np.fill_diagonal(corr, 1.0)
    return corr


# Loadings of an exact two-factor structure (communalities 0.25 to 0.73)
LOAD2 = np.array(
    [[0.8, 0.3], [0.7, 0.4], [0.75, -0.2], [0.6, -0.4], [0.5, 0.5], [0.65, 0.0]]
)


def test_pa_rank_raises():
    # Rows of unit length: the correlation matrix has rank 2
    load = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8], [0.8, 0.6]])
    mod = Factor(corr=_exact_corr(load), n_factor=3)
    with pytest.raises(ValueError, match="smaller or equal to the rank"):
        mod.fit()


@pytest.mark.parametrize(
    "fit_kwargs, match",
    [
        ({"maxiter": 0}, "n_max_iter must be larger than 0"),
        ({"tol": 0.0}, "tolerance must be larger than 0"),
        ({"tol": 0.1}, "tolerance must be larger than 0"),
    ],
    ids=["maxiter", "tol_zero", "tol_large"],
)
def test_pa_invalid_fit_arguments(fit_kwargs, match):
    mod = Factor(corr=_exact_corr(LOAD2), n_factor=2)
    with pytest.raises(ValueError, match=match):
        mod.fit(**fit_kwargs)


@pytest.mark.parametrize("smc", [True, False])
def test_pa_exact_structure(smc):
    # For an exact two-factor structure the true communalities are the fixed
    # point of the principal axis iterations.  There the reduced correlation
    # matrix is LOAD2 @ LOAD2.T, and the loadings are its eigenvectors scaled
    # by the square roots of the eigenvalues.
    res = Factor(corr=_exact_corr(LOAD2), n_factor=2, smc=smc).fit(
        maxiter=5000, tol=1e-12
    )
    comm = (LOAD2**2).sum(1)
    assert_allclose(res.communality, comm, rtol=1e-9)
    assert_allclose(res.uniqueness, 1 - comm, rtol=1e-9)
    assert_allclose(res.loadings @ res.loadings.T, LOAD2 @ LOAD2.T, rtol=1e-9)
    eigenvals = np.linalg.eigvalsh(LOAD2.T @ LOAD2)[::-1]
    assert_allclose(res.eigenvals[:2], eigenvals, rtol=1e-9)
    # The remaining eigenvalues of the rank 2 matrix are zero
    assert_allclose(res.eigenvals[2:], 0, atol=1e-9)
    # Orthogonal columns: the off-diagonal elements are zero
    lpl = res.loadings.T @ res.loadings
    assert_allclose(lpl, np.diag(eigenvals), rtol=1e-9, atol=1e-12)
    # The loadings are LOAD2 V, with the eigenvectors V of LOAD2' LOAD2, and
    # each column is signed to have a nonnegative sum
    vecs = np.linalg.eigh(LOAD2.T @ LOAD2)[1][:, ::-1]
    expected = LOAD2 @ vecs
    expected *= np.where(expected.sum(0) < 0, -1, 1)
    assert_allclose(res.loadings, expected, rtol=1e-9)


def test_pa_stopping_rule():
    # fit stops at the first iteration m with
    # norm(communality_m - communality_(m-1)) < tol.  A tolerance that is
    # never met gives the communalities after exactly maxiter iterations.
    mod = Factor(X.iloc[:, 1:-1], 2, smc=False)
    tol = 1e-4
    comm = [mod.fit(maxiter=m, tol=1e-300).communality for m in range(1, 51)]
    steps = [np.linalg.norm(c1 - c0) for c0, c1 in pairwise(comm)]
    stop = 1 + next(i for i, step in enumerate(steps) if step < tol)
    res = mod.fit(maxiter=50, tol=tol)
    assert_allclose(res.communality, comm[stop], rtol=1e-14)
    # The rule stops before maxiter, at a different point
    assert stop < 40
    assert np.max(np.abs(comm[stop] - comm[-1])) > 1e-6


# Loadings of an exact three-factor structure, for which equamax
# (kappa = 3 / 18) differs from varimax (kappa = 1 / 9)
LOAD3 = np.array(
    [
        [0.8, 0.2, 0.1],
        [0.7, 0.3, -0.1],
        [0.6, 0.1, 0.3],
        [0.2, 0.7, 0.2],
        [0.3, 0.6, -0.2],
        [0.1, 0.8, 0.1],
        [0.2, 0.1, 0.7],
        [-0.1, 0.3, 0.6],
        [0.4, 0.2, 0.5],
    ]
)


def _rotation_results_r():
    # R 4.6.2 with psych 2.6.9 and GPArotation 2026.8-2.  The unrotated
    # loadings A are
    #   fa(Y, nfactors=k, fm="pa", rotate="none", SMC=TRUE, min.err=1e-14,
    #      max.iter=100000)$loadings
    # with Y from test_example_compare_to_R_output (k = 2), or the
    # correlation matrix of LOAD3 (k = 3).  The rotations are run to
    # convergence:
    #   equamax: cfT(A, kappa=k/(2*p), eps=1e-14, maxit=100000), T = Th
    #   promax: Promax(A, m=4, eps=1e-14, maxit=100000),
    #           T = t(solve(rotmat))
    #   biquartimin: oblimin(A, gam=0.5, eps=1e-14, maxit=100000), T = Th
    # and the columns of the loadings and of T are multiplied by
    # sign(colSums(loadings)), as fa does after a rotation.
    return {
        2: {
            "equamax": (
                [
                    [0.9882909590, 0.1258771133],
                    [0.9742379764, 0.1535509673],
                    [0.8441767147, 0.5027208126],
                    [0.2060146242, 0.5555844454],
                ],
                [[0.9454930936, 0.3256421500], [-0.3256421500, 0.9454930936]],
            ),
            "promax": (
                [
                    [1.0085784662, -0.0223110937],
                    [0.9788399585, 0.0131701992],
                    [0.6549842829, 0.4525998756],
                    [-0.0663790317, 0.6271047920],
                ],
                [[0.9826709482, 0.7031294760], [-0.1853585917, 0.7110618397]],
            ),
            "biquartimin": (
                [
                    [1.0861933638, -0.1143770098],
                    [1.0370474506, -0.0638836576],
                    [0.4757717143, 0.5577574428],
                    [-0.3790443953, 0.8540994091],
                ],
                [[0.9906248052, 0.8795204516], [-0.1366107436, 0.4758610882]],
            ),
        },
        3: {
            "equamax": (
                [
                    [0.7990576645, 0.1506568922, 0.1697331719],
                    [0.7116290023, -0.0468341457, 0.2852905991],
                    [0.5869494835, 0.3339630620, 0.0629204027],
                    [0.2080781974, 0.2548567771, 0.6795229848],
                    [0.3249562459, -0.1456794743, 0.6026449444],
                    [0.1157413041, 0.1570369541, 0.7886338476],
                    [0.1679341016, 0.7137347641, 0.0487936890],
                    [-0.1214935305, 0.6130380436, 0.2634837360],
                    [0.3800422826, 0.5304285943, 0.1556064581],
                ],
                [
                    [0.6656850537, 0.4401821437, 0.6025803594],
                    [-0.4029430460, 0.8916867291, -0.2062320997],
                    [-0.6280925974, -0.1055199391, 0.7709508619],
                ],
            ),
            "promax": (
                [
                    [0.8318252117, 0.0409308987, -0.0328586193],
                    [0.7347415611, -0.1663249827, 0.1358643422],
                    [0.5948294445, 0.2702161185, -0.1139454790],
                    [0.0423149501, 0.1755169412, 0.6679629763],
                    [0.2445252567, -0.2518757247, 0.5930610580],
                    [-0.0722898098, 0.0740358177, 0.8210490973],
                    [0.0793057833, 0.7226876011, -0.0596447052],
                    [-0.2787846518, 0.6328432248, 0.2601027302],
                    [0.3163015506, 0.4934023814, 0.0214421544],
                ],
                [
                    [0.8432211746, 0.6016802108, 0.7768083550],
                    [-0.3138891789, 0.7923887983, -0.1834325646],
                    [-0.4364076467, -0.1005033149, 0.6024294763],
                ],
            ),
            "biquartimin": (
                [
                    [0.9611255461, -0.0355027995, -0.1759871596],
                    [0.8260682595, -0.2925520907, 0.0880139998],
                    [0.6939108300, 0.2642771138, -0.2856269266],
                    [-0.0895179786, 0.0597629023, 0.7786791274],
                    [0.1771391756, -0.4284252341, 0.7420197721],
                    [-0.2465085765, -0.0730801510, 1.0047899861],
                    [0.0698149147, 0.8180762282, -0.2313729393],
                    [-0.4001902599, 0.6908399002, 0.2344122750],
                    [0.3370296308, 0.5182963150, -0.1217331724],
                ],
                [
                    [0.9202062053, 0.7319125364, 0.8974157779],
                    [-0.2199218130, 0.6809638613, -0.0733473384],
                    [-0.3238131188, -0.0243363671, 0.4350460774],
                ],
            ),
        },
    }


def _assert_rotation_r(res, method):
    loadings, rotation = _rotation_results_r()[res.n_comp][method]
    res.rotate(method)
    # rotate stops the gradient projection algorithm when the norm of the
    # projected gradient is below 1e-5, which leaves the loadings and the
    # rotation matrix up to about 2e-5 from the converged rotation
    assert_allclose(res.loadings, loadings, atol=5e-5)
    assert_allclose(res.rotation_matrix, rotation, atol=5e-5)


@pytest.mark.parametrize("method", ["equamax", "promax", "biquartimin"])
def test_rotate_three_factors(method):
    res = Factor(corr=_exact_corr(LOAD3), n_factor=3).fit(maxiter=5000, tol=1e-12)
    assert_allclose(res.communality, (LOAD3**2).sum(1), rtol=1e-9)
    _assert_rotation_r(res, method)


# An exact two-factor structure.  The second column of its unrotated
# loadings has a positive sum and a negative largest loading, and every
# rotation of the unrotated loadings gives a column with a negative sum.
LOAD_SIGNS = np.array(
    [
        [0.4, -0.2],
        [0.4, 0.1],
        [0.4, 0.3],
        [0.6, 0.7],
        [-0.3, 0.3],
        [0.5, 0.1],
        [0.6, -0.3],
        [-0.1, 0.4],
    ]
)


@pytest.mark.parametrize(
    "method, oblique",
    [
        ("varimax", False),
        ("quartimax", False),
        ("biquartimax", False),
        ("equamax", False),
        ("parsimax", False),
        ("parsimony", False),
        ("oblimin", True),
        ("biquartimin", True),
        ("promax", True),
    ],
)
def test_rotate_signs(method, oblique):
    # The rotated loadings are signed like the unrotated ones, so that each
    # column has a nonnegative sum, and the columns of the rotation matrix
    # change sign with them: the loadings are A T for an orthogonal rotation
    # and A inv(T)' for an oblique one
    res = Factor(corr=_exact_corr(LOAD_SIGNS), n_factor=2).fit(
        maxiter=5000, tol=1e-12
    )
    # The unrotated loadings are LOAD_SIGNS V, with the eigenvectors V of
    # LOAD_SIGNS' LOAD_SIGNS, and each column is signed by its sum
    vecs = np.linalg.eigh(LOAD_SIGNS.T @ LOAD_SIGNS)[1][:, ::-1]
    unrotated = LOAD_SIGNS @ vecs
    unrotated *= np.where(unrotated.sum(0) < 0, -1, 1)
    assert_allclose(res.loadings_no_rot, unrotated, rtol=1e-8)
    unrotated = res.loadings_no_rot.copy()
    res.rotate(method)
    assert_array_less(0, res.loadings.sum(0))
    rot = res.rotation_matrix
    expected = unrotated @ (np.linalg.inv(rot).T if oblique else rot)
    assert_allclose(res.loadings, expected, rtol=1e-10)
    # The factors have unit variance
    assert_allclose(np.diag(res._corr_factors()), np.ones(2), rtol=1e-10)
    assert_equal(res.loadings_no_rot, unrotated)


def test_example_compare_to_R_output():
    # Testing basic functions and compare to R output

    # R code for producing the results:
    # library(psych)
    # library(GPArotation)
    # Basal = c(2.068,	2.068,	2.09,	2.097,	2.117,	2.14,	2.045,	2.076,	2.09,	2.111,	2.093,	2.1,	2.104)
    # Occ = c(2.07,	2.074,	2.09,	2.093,	2.125,	2.146,	2.054,	2.088,	2.093,	2.114,	2.098,	2.106,	2.101)
    # Max = c(1.58,	1.602,	1.613,	1.613,	1.663,	1.681,	1.58,	1.602,	1.643,	1.643,	1.653,	1.623,	1.653)
    # id = c(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)
    # Y <- cbind(Basal, Occ, Max, id)
    # a <- fa(Y, nfactors=2, fm="pa", rotate="none", SMC=FALSE, min.err=1e-10)
    # b <- cbind(a$loadings[,1], a$loadings[,2])
    # b
    # a <- fa(Y, nfactors=2, fm="pa", rotate="Promax", SMC=TRUE, min.err=1e-10)
    # b <- cbind(a$loadings[,1], a$loadings[,2])
    # b
    # a <- fa(Y, nfactors=2, fm="pa", rotate="Varimax", SMC=TRUE, min.err=1e-10)
    # b <- cbind(a$loadings[,1], a$loadings[,2])
    # b
    # a <- fa(Y, nfactors=2, fm="pa", rotate="quartimax", SMC=TRUE, min.err=1e-10)
    # b <- cbind(a$loadings[,1], a$loadings[,2])
    # b
    # a <- fa(Y, nfactors=2, fm="pa", rotate="oblimin", SMC=TRUE, min.err=1e-10)
    # b <- cbind(a$loadings[,1], a$loadings[,2])
    # b
    # equamax, promax and biquartimin: see _rotation_results_r
    # fa signs the columns of the loadings so that their sums are positive,
    # before and after a rotation, as statsmodels does

    # No rotation without squared multiple correlations prior
    # produce same results as in R `fa`
    mod = Factor(X.iloc[:, 1:-1], 2, smc=False)
    results = mod.fit(tol=1e-10)
    a = np.array(
        [
            [0.965392158864, -0.225880658666255],
            [0.967587154301, -0.212758741910989],
            [0.929891035996, 0.000603217967568],
            [0.486822656362, 0.869649573289374],
        ]
    )
    assert_array_almost_equal(results.loadings, a, decimal=8)

    # No rotation WITH squared multiple correlations prior
    # produce same results as in R `fa`
    mod = Factor(X.iloc[:, 1:-1], 2, smc=True)
    results = mod.fit()
    a = np.array(
        [
            [0.97541115, -0.20280987],
            [0.97113975, -0.17207499],
            [0.9618705, 0.2004196],
            [0.37570708, 0.45821379],
        ]
    )
    assert_array_almost_equal(results.loadings, a, decimal=8)

    # Same as R GRArotation
    results.rotate("varimax")
    a = np.array(
        [
            [0.98828898, 0.12587155],
            [0.97424206, 0.15354033],
            [0.84418097, 0.502714],
            [0.20601929, 0.55558235],
        ]
    )
    assert_array_almost_equal(results.loadings, a, decimal=8)

    results.rotate("quartimax")  # Same as R fa
    a = np.array(
        [
            [0.98935598, 0.98242714, 0.94078972, 0.33442284],
            [-0.117190049, -0.086943252, 0.283332952, 0.489159543],
        ]
    )
    assert_array_almost_equal(results.loadings, a.T, decimal=8)

    # With two factors equamax is varimax
    _assert_rotation_r(results, "equamax")
    _assert_rotation_r(results, "promax")
    _assert_rotation_r(results, "biquartimin")

    results.rotate("oblimin")  # Same as R fa
    a = np.array(
        [
            [1.02834170170, 1.00178840104, 0.71824931384, -0.00013510048],
            [-0.06563421, -0.03096076, 0.39658839, 0.59261944],
        ]
    )
    assert_array_almost_equal(results.loadings, a.T, decimal=8)

    # Testing result summary string
    results.rotate("varimax")
    desired = """   Factor analysis results
=============================
      Eigenvalues
-----------------------------
 Basal   Occ    Max      id
-----------------------------
 2.9609 0.3209 0.0000 -0.0000
-----------------------------

-----------------------------
      Communality
-----------------------------
  Basal   Occ    Max     id
-----------------------------
  0.9926 0.9727 0.9654 0.3511
-----------------------------

-----------------------------
   Pre-rotated loadings
-----------------------------------
            factor 0       factor 1
-----------------------------------
Basal         0.9754        -0.2028
Occ           0.9711        -0.1721
Max           0.9619         0.2004
id            0.3757         0.4582
-----------------------------

-----------------------------
   varimax rotated loadings
-----------------------------------
            factor 0       factor 1
-----------------------------------
Basal         0.9883         0.1259
Occ           0.9742         0.1535
Max           0.8442         0.5027
id            0.2060         0.5556
=============================
"""
    actual = results.summary().as_text()
    actual = "\n".join(line.rstrip() for line in actual.splitlines()) + "\n"
    assert_equal(actual, desired)


@pytest.mark.parametrize("first", [None, "varimax"])
def test_rotate_unknown_method_keeps_state(first):
    # A failed rotation leaves the rotation method, the loadings and the
    # summary as they were, so the summary does not label the loadings as
    # rotated by the unknown method
    res = Factor(X.iloc[:, 1:-1], 2).fit()
    if first is not None:
        res.rotate(first)
    loadings = res.loadings.copy()
    text = res.summary().as_text()
    with pytest.raises(ValueError, match="method must be one of"):
        res.rotate("foo")
    assert res.rotation_method == first
    assert_equal(res.loadings, loadings)
    assert res.summary().as_text() == text
    assert "foo" not in text


@pytest.mark.skipif(missing_matplotlib, reason="matplotlib not available")
def test_plots(close_figures):
    mod = Factor(X.iloc[:, 1:], 3)
    results = mod.fit()
    results.rotate("oblimin")
    results.plot_scree()

    fig_loadings = results.plot_loadings()
    assert_equal(3, len(fig_loadings))


@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "rotation, prerotated",
    [(None, False), ("varimax", True), ("varimax", False)],
    ids=["no_rotation", "prerotated", "rotated"],
)
def test_plot_loadings_points(close_figures, rotation, prerotated):
    res = Factor(X.iloc[:, 1:-1], 2, smc=True).fit()
    if rotation is not None:
        res.rotate(rotation)
    figs = res.plot_loadings(plot_prerotated=prerotated)
    assert_equal(len(figs), 1)
    ax = figs[0].axes[0]
    if rotation is None or prerotated:
        expected, title = res.loadings_no_rot, "Prerotated Factor Pattern"
    else:
        expected, title = res.loadings, "varimax Rotated Factor Pattern"
    assert_equal(ax.get_title(), title)
    assert_allclose(ax.lines[0].get_xydata(), expected, rtol=1e-13)
    assert_equal([t.get_text() for t in ax.texts], list(res.endog_names))
    assert_allclose([t.get_position() for t in ax.texts], expected, rtol=1e-13)


@pytest.mark.matplotlib
def test_plot_loadings_pairs(close_figures):
    res = Factor(X.iloc[:, 1:], 3).fit()
    res.rotate("varimax")
    figs = res.plot_loadings(loading_pairs=[(0, 2), (2, 1)])
    assert_equal(len(figs), 2)
    for fig, (i, j) in zip(figs, [(0, 2), (2, 1)], strict=True):
        ax = fig.axes[0]
        assert_allclose(ax.lines[0].get_xydata(), res.loadings[:, [i, j]], rtol=1e-13)
        assert ax.get_xlabel().startswith(f"factor {i} (")
        assert ax.get_ylabel().startswith(f"factor {j} (")


@pytest.mark.matplotlib
@pytest.mark.parametrize("ncomp", [None, 2])
def test_plot_scree_eigenvalues(close_figures, ncomp):
    res = Factor(X.iloc[:, 1:-1], 2, smc=True).fit()
    fig = res.plot_scree(ncomp=ncomp)
    n = len(res.eigenvals) if ncomp is None else ncomp
    ax = fig.axes[0]
    assert_equal(ax.get_title(), "Scree Plot")
    assert_allclose(ax.lines[0].get_xdata(), np.arange(n))
    assert_allclose(ax.lines[0].get_ydata(), res.eigenvals[:n], rtol=1e-13)


@pytest.mark.matplotlib
def test_plots_module_functions(close_figures):
    from statsmodels.multivariate.plots import plot_loadings, plot_scree

    load = np.array(
        [[0.9, 0.1, -0.2], [0.2, 0.8, 0.1], [-0.3, 0.2, 0.7], [0.5, 0.5, 0]]
    )
    # Default names, no variance explained
    figs = plot_loadings(load, loading_pairs=[(0, 2), (1, 2)])
    assert_equal(len(figs), 2)
    for fig, (i, j) in zip(figs, [(0, 2), (1, 2)], strict=True):
        ax = fig.axes[0]
        assert_allclose(ax.lines[0].get_xydata(), load[:, [i, j]], rtol=1e-13)
        assert_equal(ax.get_xlabel(), f"factor {i}")
        assert_equal(ax.get_ylabel(), f"factor {j}")
        assert_equal(ax.get_title(), "Factor patterns")
        assert_equal(
            [t.get_text() for t in ax.texts], ["var 0", "var 1", "var 2", "var 3"]
        )

    # All pairs, given names and variance explained
    figs = plot_loadings(
        load,
        col_names=["a", "b", "c"],
        row_names=["w", "x", "y", "z"],
        percent_variance=[50.0, 25.0, 12.5],
        title="Loadings",
    )
    labels = [(fig.axes[0].get_xlabel(), fig.axes[0].get_ylabel()) for fig in figs]
    assert_equal(
        labels,
        [
            ("a (50.0%)", "b (25.0%)"),
            ("a (50.0%)", "c (12.5%)"),
            ("b (25.0%)", "c (12.5%)"),
        ],
    )
    assert_equal([t.get_text() for t in figs[0].axes[0].texts], ["w", "x", "y", "z"])

    eigenvals = np.array([2.0, 1.0, 0.5, 0.5])
    fig = plot_scree(eigenvals, 4.0, ncomp=3, x_label="component")
    ax0, ax1 = fig.axes[:2]
    assert_allclose(ax0.lines[0].get_ydata(), [2.0, 1.0, 0.5], rtol=1e-13)
    assert_equal(ax0.get_xlabel(), "component")
    assert_equal(ax1.get_title(), "Variance Explained")
    assert_allclose(ax1.lines[0].get_ydata(), [0.5, 0.25, 0.125], rtol=1e-13)
    assert_allclose(ax1.lines[1].get_ydata(), [0.5, 0.75, 0.875], rtol=1e-13)
    assert_allclose(ax1.lines[0].get_xdata(), np.arange(3))


@pytest.mark.smoke
def test_getframe_smoke():
    #  mostly smoke tests for now
    mod = Factor(X.iloc[:, 1:-1], 2, smc=True)
    res = mod.fit()

    df = res.get_loadings_frame(style="raw")
    assert_(isinstance(df, pd.DataFrame))

    lds = res.get_loadings_frame(style="strings", decimals=3, threshold=0.3)

    # The Styler option require jinja2, skip if not available
    try:
        from jinja2 import Template  # noqa:F401
    except ImportError:
        return
        # TODO: separate this and do pytest.skip?

    # Smoke test using new style to_latex
    lds.style.to_latex()
    try:
        from pandas.io import formats as pd_formats
    except ImportError:
        from pandas import formats as pd_formats

    ldf = res.get_loadings_frame(style="display")
    assert_(isinstance(ldf, pd_formats.style.Styler))
    assert_(isinstance(ldf.data, pd.DataFrame))

    res.get_loadings_frame(style="display", decimals=3, threshold=0.2)

    res.get_loadings_frame(style="display", decimals=3, color_max="GAINSBORO")

    res.get_loadings_frame(
        style="display", decimals=3, threshold=0.45, highlight_max=False, sort_=False
    )


def _simple_structure_results():
    # Varimax rotation of an exact structure in which the variables load
    # mainly on one factor each, in mixed order
    load = np.array(
        [[0.8, 0.1], [0.2, 0.7], [0.7, 0.2], [0.1, 0.8], [0.6, 0.0], [0.3, 0.6]]
    )
    res = Factor(corr=_exact_corr(load), n_factor=2).fit(maxiter=5000, tol=1e-12)
    res.rotate("varimax")
    return res


def _sorted_rows(loadings):
    # Sorted by the factor with the largest absolute loading, then by
    # decreasing largest absolute loading
    absl = np.abs(loadings)
    return sorted(range(len(absl)), key=lambda i: (absl[i].argmax(), -absl[i].max()))


def test_loadings_frame_dataframes():
    res = _simple_structure_results()
    names = list(res.endog_names)
    order = _sorted_rows(res.loadings)
    assert order != list(range(len(order)))

    raw = res.get_loadings_frame(style="raw")
    assert_allclose(raw.to_numpy(), res.loadings, rtol=1e-13)
    assert_equal(list(raw.index), names)
    assert_equal(list(raw.columns), ["factor 0", "factor 1"])

    # Without styling, "display" returns the (sorted) DataFrame
    df = res.get_loadings_frame(style="display", highlight_max=False, threshold=0)
    assert isinstance(df, pd.DataFrame)
    assert_allclose(df.to_numpy(), res.loadings[order], rtol=1e-13)
    assert_equal(list(df.index), [names[i] for i in order])

    df = res.get_loadings_frame(
        style="display", sort_=False, highlight_max=False, threshold=0
    )
    assert_allclose(df.to_numpy(), res.loadings, rtol=1e-13)
    assert_equal(list(df.index), names)


@pytest.mark.parametrize("sort_", [True, False])
@pytest.mark.parametrize("decimals", [None, 2])
@pytest.mark.parametrize("threshold", [0, 0.3])
def test_loadings_frame_strings(sort_, decimals, threshold):
    res = _simple_structure_results()
    lds = res.get_loadings_frame(
        style="strings", sort_=sort_, decimals=decimals, threshold=threshold
    )
    order = _sorted_rows(res.loadings) if sort_ else list(range(6))
    load = res.loadings[order]
    shown = load if decimals is None else np.round(load, decimals)
    expected = [
        [
            "" if abs(v) < threshold else str(float(s))
            for v, s in zip(lrow, srow, strict=True)
        ]
        for lrow, srow in zip(load, shown, strict=True)
    ]
    assert_equal(lds.to_numpy().tolist(), expected)
    assert_equal(list(lds.index), [res.endog_names[i] for i in order])
    if threshold > 0:
        assert any("" in row for row in expected)


def _styler_cells(sty):
    # CSS properties and displayed text of each data cell of a Styler
    import re

    html = sty.to_html()
    style_block, table = html.split("</style>")
    css = {}
    for selectors, body in re.findall(r"([^{}]+)\{([^}]*)\}", style_block):
        props = dict(
            tuple(part.strip() for part in prop.split(":"))
            for prop in body.split(";")
            if prop.strip()
        )
        for row, col in re.findall(r"_row(\d+)_col(\d+)", selectors):
            css.setdefault((int(row), int(col)), {}).update(props)
    cells = re.findall(r'<td id="T_\w+?_row(\d+)_col(\d+)"[^>]*>([^<]*)</td>', table)
    text = {(int(row), int(col)): val.strip() for row, col, val in cells}
    return css, text


@pytest.mark.parametrize(
    "threshold, highlight_max, decimals",
    [(0.3, True, None), (0.3, False, 3), (0, True, 3), (0, False, 2), (0.5, True, 1)],
)
def test_loadings_frame_styler(threshold, highlight_max, decimals):
    pytest.importorskip("jinja2")
    res = _simple_structure_results()
    sty = res.get_loadings_frame(
        style="display",
        threshold=threshold,
        highlight_max=highlight_max,
        decimals=decimals,
        color_max="gainsboro",
    )
    css, text = _styler_cells(sty)
    load = res.loadings[_sorted_rows(res.loadings)]
    assert_allclose(sty.data.to_numpy(), load, rtol=1e-13)
    assert_equal(len(text), load.size)
    for (row, col), val in np.ndenumerate(load):
        props = css.get((row, col), {})
        if threshold > 0:
            color = "white" if abs(val) < threshold else "black"
            assert_equal(props.get("color"), color)
        else:
            assert "color" not in props
        is_max = abs(val) == np.abs(load[row]).max()
        if highlight_max and is_max:
            assert_equal(props.get("background-color"), "gainsboro")
        else:
            assert "background-color" not in props
        if decimals is None:
            # pandas' default display precision is 6 decimals
            assert_allclose(float(text[row, col]), val, rtol=0, atol=5e-7)
        else:
            assert_equal(text[row, col], f"{val:.{decimals}f}")


def test_factor_missing():
    xm = X.iloc[:, 1:-1].copy()
    nobs, k_endog = xm.shape
    xm.iloc[2, 2] = np.nan
    mod = Factor(xm, 2)
    assert_equal(mod.nobs, nobs - 1)
    assert_equal(mod.k_endog, k_endog)
    assert_equal(mod.endog.shape, (nobs - 1, k_endog))


def _label_percent(label):
    # The number in "factor 0 (12.3%)"
    return float(label.split("(")[1].rstrip("%)"))


@pytest.mark.matplotlib
@pytest.mark.parametrize("method", ["pa", "ml"])
def test_plot_variance_explained(close_figures, method):
    rng = np.random.default_rng(0)
    load = np.array([[0.8, 0.1], [0.7, 0.3], [0.6, 0.0], [0.2, 0.7], [0.1, 0.8]])
    y = rng.standard_normal((500, 2)) @ load.T + 0.6 * rng.standard_normal((500, 5))
    k_endog = 5
    res = Factor(y, 2, method=method).fit(rng=0)
    res.rotate("varimax")
    # Percent of the total variance of the standardized variables explained
    # by each unrotated factor
    pct = 100 * (res.loadings_no_rot**2).sum(0) / k_endog
    # All factors together explain the mean communality (up to the
    # optimizer's tolerance for ML)
    assert_allclose(pct.sum(), 100 * res.communality.mean(), rtol=1e-5)
    figs = res.plot_loadings()
    assert_equal(len(figs), 1)
    ax = figs[0].axes[0]
    # The labels are rounded to one decimal
    assert_allclose(_label_percent(ax.get_xlabel()), pct[0], atol=0.051)
    assert_allclose(_label_percent(ax.get_ylabel()), pct[1], atol=0.051)

    if method == "pa":
        # The squared loadings add to the largest reduced eigenvalues
        assert_allclose(pct, 100 * res.eigenvals[:2] / k_endog, rtol=1e-10)
        ax = res.plot_scree().axes[1]
        prop = res.eigenvals / k_endog
        assert_allclose(ax.lines[0].get_ydata(), prop, rtol=1e-13)
        assert_allclose(ax.lines[1].get_ydata(), np.cumsum(prop), rtol=1e-13)


def _scree_data():
    rng = np.random.default_rng(1)
    load = np.array([[0.8, 0.1], [0.7, 0.3], [0.6, 0.0], [0.2, 0.7], [0.1, 0.8]])
    return rng.standard_normal((300, 2)) @ load.T + 0.6 * rng.standard_normal((300, 5))


@pytest.mark.matplotlib
@pytest.mark.parametrize("method, ncomp, n", [("ml", None, 5), ("ML", 2, 2)])
def test_plot_scree_ml(close_figures, method, ncomp, n):
    # ML estimation has no eigenvalues: the plot shows those of the
    # correlation matrix
    data = _scree_data()
    res = Factor(data, 2, method=method).fit(rng=0)
    eigenvals = np.linalg.eigvalsh(np.corrcoef(data, rowvar=False))[::-1]
    fig = res.plot_scree(ncomp=ncomp)
    xy = fig.axes[0].lines[0].get_xydata()
    assert_allclose(xy[:, 0], np.arange(n))
    assert_allclose(xy[:, 1], eigenvals[:n], rtol=1e-12)
    prop = eigenvals[:n] / 5
    assert_allclose(fig.axes[1].lines[0].get_ydata(), prop, rtol=1e-12)
    assert_allclose(fig.axes[1].lines[1].get_ydata(), np.cumsum(prop), rtol=1e-12)


@pytest.mark.parametrize(
    "ncomp, error, match",
    [
        (0, ValueError, "ncomp must be between 1 and 5, got 0"),
        (-1, ValueError, "ncomp must be between 1 and 5, got -1"),
        (6, ValueError, "ncomp must be between 1 and 5, got 6"),
        (2.5, TypeError, "ncomp"),
    ],
)
def test_plot_scree_invalid_ncomp(ncomp, error, match):
    res = Factor(_scree_data(), 2).fit()
    with pytest.raises(error, match=match):
        res.plot_scree(ncomp=ncomp)


@pytest.mark.matplotlib
@pytest.mark.parametrize("ncomp, n", [(None, 5), (1, 1), (3.0, 3), (5, 5)])
def test_plot_scree_ncomp(close_figures, ncomp, n):
    # method is not case sensitive; an integral float ncomp is accepted
    res = Factor(_scree_data(), 2, method="PA").fit(maxiter=500)
    # eigenvalues of the correlation matrix with the communalities on the
    # diagonal; atol from the stopping rule of the principal axis iterations
    # (change in the communalities below 1e-8), for the eigenvalues near 0
    reduced = res.model.corr.copy()
    np.fill_diagonal(reduced, res.communality)
    eigenvals = np.sort(np.linalg.eigvalsh(reduced))[::-1]
    assert_allclose(res.eigenvals, eigenvals, rtol=1e-6, atol=1e-8)
    fig = res.plot_scree(ncomp=ncomp)
    xy = fig.axes[0].lines[0].get_xydata()
    assert_allclose(xy[:, 0], np.arange(n))
    assert_allclose(xy[:, 1], res.eigenvals[:n], rtol=1e-13)
    prop = res.eigenvals[:n] / 5
    assert_allclose(fig.axes[1].lines[0].get_ydata(), prop, rtol=1e-13)


def _zscore(x):
    # helper function
    return (x - x.mean(0)) / x.std(0)


@pytest.mark.smoke
def test_factor_scoring():
    path = Path(__file__).resolve()
    dir_path = Path(path).parent
    csv_path = Path(dir_path).joinpath("results", "factor_data.csv")
    y = pd.read_csv(csv_path)
    csv_path = Path(dir_path).joinpath("results", "factors_stata.csv")
    f_s = pd.read_csv(csv_path)
    #  mostly smoke tests for now
    mod = Factor(y, 2)
    res = mod.fit(maxiter=1)
    res.rotate("varimax")
    # The factors are signed so that the sums of the loadings are positive,
    # which gives Stata's signs here
    f_reg = res.factor_scoring(method="reg")
    assert_allclose(f_reg, f_s[["f1", "f2"]].values, atol=1e-4, rtol=1e-3)
    f_bart = res.factor_scoring()
    assert_allclose(f_bart, f_s[["f1b", "f2b"]].values, atol=1e-4, rtol=1e-3)

    # check we have high correlation to ols and gls
    f_ols = res.factor_scoring(method="ols")
    f_gls = res.factor_scoring(method="gls")
    f_reg_z = _zscore(f_reg)
    f_ols_z = _zscore(f_ols)
    f_gls_z = _zscore(f_gls)
    assert_array_less(0.98, (f_ols_z * f_reg_z).mean(0))
    assert_array_less(0.999, (f_gls_z * f_reg_z).mean(0))

    # with oblique rotation
    res.rotate("oblimin")
    assert_allclose(res._corr_factors()[0, 1], 0.25651037, rtol=1e-3)
    f_reg = res.factor_scoring(method="reg")
    assert_allclose(f_reg, f_s[["f1o", "f2o"]].values, atol=1e-4, rtol=1e-3)
    f_bart = res.factor_scoring()
    assert_allclose(f_bart, f_s[["f1ob", "f2ob"]].values, atol=1e-4, rtol=1e-3)

    # check we have high correlation to ols and gls
    f_ols = res.factor_scoring(method="ols")
    f_gls = res.factor_scoring(method="gls")
    f_reg_z = _zscore(f_reg)
    f_ols_z = _zscore(f_ols)
    f_gls_z = _zscore(f_gls)
    # neither ols nor bartlett shrinks the scores, so ols is closer to bartlett
    assert_array_less(0.998, (f_ols_z * _zscore(f_bart)).mean(0))
    assert_array_less(0.999, (f_gls_z * f_reg_z).mean(0))

    # check provided endog
    f_ols2 = res.factor_scoring(method="ols", endog=res.model.endog)
    assert_allclose(f_ols2, f_ols, rtol=1e-13)


@pytest.mark.parametrize(
    "rotation", ["varimax", "oblimin", "biquartimin", "promax"]
)
def test_factor_scoring_ols(rotation):
    # The ols scores are the coefficients of the regression of each
    # standardized observation on the loadings. After an oblique rotation,
    # they were multiplied by the correlation matrix of the factors.
    y = pd.read_csv(Path(__file__).resolve().parent / "results" / "factor_data.csv")
    z = (y - y.mean()) / y.std(ddof=1)
    res = Factor(y, 2).fit()
    res.rotate(rotation)
    expected = np.linalg.lstsq(res.loadings, z.to_numpy().T, rcond=None)[0].T
    # The scores are O(1); atol for the scores near 0
    assert_allclose(
        res.factor_scoring(method="ols"), expected, rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("method", ["bartlett", "reg"])
def test_factor_scoring_transform(method):
    csv_path = Path(__file__).resolve().parent / "results" / "factor_data.csv"
    y = pd.read_csv(csv_path)
    z = (y - y.mean()) / y.std(ddof=1)
    res = Factor(y, 2).fit()
    f = res.factor_scoring(method=method)
    # The scores are O(1); atol for the rounding of the two standardizations
    tols = {"rtol": 1e-10, "atol": 1e-12}
    assert_allclose(res.factor_scoring(z, method=method, transform=False), f, **tols)
    assert_allclose(res.factor_scoring(y, method=method), f, **tols)

    # A model built from the correlation matrix has the same loadings, and
    # needs standardized data
    res_corr = Factor(corr=np.corrcoef(y, rowvar=False), n_factor=2).fit()
    f_corr = res_corr.factor_scoring(z, method=method, transform=False)
    assert_allclose(f_corr, f, **tols)
    for endog in (None, z):
        with pytest.raises(ValueError, match="needs to be available"):
            res_corr.factor_scoring(endog, method=method)


def test_rotate_unknown_method_raises():
    res = Factor(X.iloc[:, 1:-1], 2).fit()
    with pytest.raises(ValueError, match="method must be one of"):
        res.rotate("unknown")


@pytest.mark.parametrize("method", [None, 1, b"varimax"])
def test_rotate_method_not_a_string_raises(method):
    res = Factor(X.iloc[:, 1:-1], 2).fit()
    loadings = res.loadings.copy()
    with pytest.raises(TypeError, match="method must be a string"):
        res.rotate(method)
    assert_equal(res.loadings, loadings)


@pytest.mark.parametrize("method", [None, 1, b"pa"])
def test_fa_method_not_a_string_raises(method):
    mod = Factor(X.iloc[:, 1:-1], 2, method=method)
    with pytest.raises(TypeError, match="method must be a string"):
        mod.fit()


def test_str_is_summary():
    res = Factor(X.iloc[:, 1:-1], 2).fit()
    res.rotate("varimax")
    assert_equal(str(res), res.summary().as_text())


def test_ml_loadings_are_real():
    # NumPy 2.5 and later return complex arrays from eig for real eigenvalues
    rng = np.random.default_rng(0)
    factors = rng.standard_normal((500, 2))
    load = rng.standard_normal((6, 2))
    x = factors @ load.T + rng.standard_normal((500, 6))
    res = Factor(x, 2, method="ml").fit()
    assert not np.iscomplexobj(res.loadings)


def _results_r():
    # tests/results/generate_results_factor.R
    path = Path(__file__).resolve().parent / "results" / "results_factor_r.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def mvreg_factor():
    path = Path(__file__).resolve().parent / "results" / "mvreg.csv"
    return Factor(pd.read_csv(path).iloc[:, :6], 2)


def test_pa_against_psych(mvreg_factor):
    # R psych::fa(y, 2, fm="pa", rotate="none", SMC=TRUE), run to convergence
    ref = _results_r()["pa"]
    res = mvreg_factor.fit(maxiter=10000, tol=1e-13)
    assert_allclose(res.loadings, ref["loadings"], rtol=1e-9)
    assert_allclose(res.communality, ref["communality"], rtol=1e-9)
    # atol for the eigenvalues near 0
    assert_allclose(res.eigenvals, ref["eigenvals"], rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("rotation", ["none", "oblimin"])
@pytest.mark.parametrize("method", ["ols", "gls"])
def test_factor_scoring_ols_gls_r(mvreg_factor, method, rotation):
    # ols: R lm.fit of each standardized observation on the loadings
    # gls: R lavaan lavPredict(method="regression"), the regression scores with
    # the covariance matrix implied by the model instead of the sample one
    ref = _results_r()["scores"]
    res = mvreg_factor.fit(maxiter=10000, tol=1e-13)
    key = method
    if rotation == "oblimin":
        key += "_oblimin"
        res.rotate("oblimin")
        # rotate stops up to about 2e-5 from the converged rotation, see
        # _assert_rotation_r: compare the scores at the converged one
        assert_allclose(res.loadings, ref["loadings_oblimin"], atol=5e-5)
        assert_allclose(res.rotation_matrix, ref["rotation_oblimin"], atol=5e-5)
        res.loadings = np.array(ref["loadings_oblimin"])
        res.rotation_matrix = np.array(ref["rotation_oblimin"])
    # The scores are O(1); atol for the scores near 0
    scores = res.factor_scoring(method=method)[:10]
    assert_allclose(scores, ref[key], rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("method", ["parsimax", "parsimony", "biquartimax"])
def test_rotate_orthogonal_against_r(method):
    # R GPArotation parsimax and cfT, without row normalization
    ref = _results_r()["factor_rotate"][method]
    res = Factor(corr=_exact_corr(LOAD3), n_factor=3).fit(maxiter=5000, tol=1e-12)
    res.rotate(method)
    # tolerance of the rotation algorithm in rotate, see _assert_rotation_r
    assert_allclose(res.loadings, ref["L"], atol=5e-5)
    assert_allclose(res.rotation_matrix, ref["T"], atol=5e-5)
