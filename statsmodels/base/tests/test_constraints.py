"""
Tests corresponding to statsmodels.base._constraints

Ported from the historical `if __name__ == "__main__":` self-test block
in examples/try_fit_constrained.py.
"""
import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

import statsmodels.api as sm
from statsmodels.base._constraints import LinearConstraints, TransformRestriction
from statsmodels.discrete.discrete_model import Logit, Poisson
from statsmodels.genmod import families
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.regression.linear_model import OLS


@pytest.mark.parametrize("method", ["newton", "bfgs"])
@pytest.mark.parametrize("model", ["logit", "probit"])
def test_fit_constrained_wrap_dummy_fit(capsys, model, method):
    # fit_constrained_wrap creates the results with a fit with maxiter=0. It
    # printed the convergence message of that fit, also with disp=0, and its
    # mle_retvals reported that fit, not converged after 0 iterations.
    from statsmodels.discrete.discrete_model import Logit, Probit

    rng = np.random.default_rng(97531)
    exog = np.column_stack([np.ones(200), rng.standard_normal((200, 2))])
    endog = (exog[:, 1] + exog[:, 2] + rng.logistic(size=200) > 0).astype(float)
    model_class = Logit if model == "logit" else Probit
    mod = model_class(endog, exog)
    # bfgs reaches gtol=1e-6 on every platform. A smaller gtol is not: on
    # Pyodide (wasm32) bfgs stops at gtol=1e-9 with a loss of precision,
    # not converged.
    extra = {"gtol": 1e-6} if method == "bfgs" else {}
    res = mod.fit_constrained(
        "x1 = x2", method=method, disp=0, maxiter=200, **extra
    )
    assert capsys.readouterr().out == ""
    retvals_constr = res.results_constrained.mle_retvals
    assert retvals_constr["converged"]
    assert res.mle_retvals["converged"]
    assert res.mle_retvals["warnflag"] == 0
    if method == "bfgs":
        assert res.mle_retvals["fcalls"] == retvals_constr["fcalls"] > 1
        assert res.mle_retvals["gcalls"] == retvals_constr["gcalls"] > 1
        # bfgs does not report the number of iterations
        assert "iterations" not in res.mle_retvals
    else:
        assert res.mle_retvals["iterations"] == retvals_constr["iterations"] > 0
    # the estimates are those of the model on x1 + x2; at gtol=1e-6 bfgs is
    # within a relative 1e-5 of the newton estimates
    exog_sum = np.column_stack([exog[:, 0], exog[:, 1] + exog[:, 2]])
    res_sum = model_class(endog, exog_sum).fit(method="newton", disp=0)
    rtol = 1e-4 if method == "bfgs" else 1e-7
    assert_allclose(res.params, res_sum.params[[0, 1, 1]], rtol=rtol)


class TestTransformRestriction:
    def setup_method(self):
        self.R = np.array([[1, 1, 0, 0, 0], [0, 0, 1, -1, 0]])
        self.q = [2, 0]
        self.tr = TransformRestriction(self.R, self.q)

    def test_expand_reduce_roundtrip(self):
        p_reduced = [1, 1, 1]
        assert_allclose(
            self.tr.reduce(self.tr.expand(p_reduced)), p_reduced, rtol=1e-14
        )

    def test_expand_satisfies_constraint(self):
        p_reduced = [1, 1, 1]
        p = self.tr.expand(p_reduced)
        assert_allclose(self.R.dot(p), self.q, rtol=1e-14)

    def test_homogeneous_restriction_with_forced_zero_solution(self):
        # inconsistent restrictions that nonetheless have a solution where
        # the relevant parameter is forced to zero (b1+b2=0 and b1+2*b2=0
        # implies b2=0)
        Ri = np.array([[1, 1, 0, 0, 0], [0, 0, 1, -1, 0], [0, 0, 1, -2, 0]])
        tri = TransformRestriction(Ri, [0, 1, 1])
        p = tri.expand([1, 1])
        assert_allclose(p[[2, 3]], [1.0, 0.0], atol=1e-10)

    def test_infeasible_restriction_raises(self):
        # L does not have full row rank here, so solving for the constant
        # fails with a singular matrix
        Ri2 = np.array([[0, 0, 0, 1, 0], [0, 0, 1, -1, 0], [0, 0, 1, -2, 0]])
        q = [1, 1]
        with pytest.raises(ValueError, match="possibly inconsistent constraints"):
            TransformRestriction(Ri2, q)


    @pytest.mark.parametrize(
        "R, q",
        [
            # implied by the other two
            ([[1, 1, 0, 0, 0], [0, 0, 1, -1, 0], [1, 1, 1, -1, 0]], [2, 0, 2]),
            # repeated, the second time multiplied by -3
            ([[1, 1, 0, 0, 0], [-3, -3, 0, 0, 0], [0, 0, 1, -1, 0]], [2, -6, 0]),
        ],
    )
    @pytest.mark.parametrize("column", [False, True])
    def test_redundant_restriction(self, R, q, column):
        # same restricted parameter space as without the redundant row
        q = np.array(q, dtype=float)
        tr = TransformRestriction(R, q[:, None] if column else q)
        assert tr.k_constr == 2
        assert tr.k_unconstr == 3
        projection = self.tr.transf_mat @ self.tr.transf_mat.T
        # zeros of the projection matrix are exact only up to rounding
        assert_allclose(tr.transf_mat @ tr.transf_mat.T, projection, atol=1e-14)
        assert_allclose(np.squeeze(tr.constant), self.tr.constant, atol=1e-14)

    def test_inconsistent_restriction_raises(self):
        # b1 + b2 = 2 and b1 + b2 = 3
        R = [[1, 1, 0], [1, 1, 0]]
        with pytest.raises(ValueError, match="inconsistent constraints"):
            TransformRestriction(R, [2, 3])


@pytest.fixture(scope="module")
def binary_data():
    rng = np.random.default_rng(81273)
    nobs = 300
    x = rng.standard_normal((nobs, 3))
    exog = pd.DataFrame(np.column_stack([np.ones(nobs), x]),
                        columns=["const", "x1", "x2", "x3"])
    linpred = 0.2 + 0.6 * x[:, 0] + 0.6 * x[:, 1] + 0.4 * x[:, 2]
    endog = pd.Series((linpred + rng.logistic(size=nobs) > 0).astype(float),
                      name="y")
    count = pd.Series(rng.poisson(np.exp(0.5 * linpred)).astype(float), name="y")
    return endog, count, exog


def _expand_cov(cov_reduced, transf):
    # covariance of the full parameters from the reduced parameterization
    return transf @ cov_reduced @ transf.T


@pytest.mark.parametrize(
    "constraints", ["x1 = x2", ([[0, 1, -1, 0]], [0]), ["x1 - x2 = 0"]]
)
@pytest.mark.parametrize("cov_type", ["nonrobust", "HC0"])
def test_fit_constrained_wrap_equality(binary_data, constraints, cov_type):
    # Logit.fit_constrained uses fit_constrained_wrap. b1 = b2 is the same as
    # an unconstrained Logit on the sum x1 + x2.
    endog, _, exog = binary_data
    exog_red = np.column_stack(
        [exog["const"], exog["x1"] + exog["x2"], exog["x3"]]
    )
    res_red = Logit(endog, exog_red).fit(method="newton", disp=0, tol=1e-12,
                                         cov_type=cov_type)
    transf = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=float)

    mod = Logit(endog, exog)
    res = mod.fit_constrained(constraints, method="newton", disp=0, tol=1e-12,
                              cov_type=cov_type)

    # both are Newton fits to the same likelihood, converged to about 1e-14
    assert_allclose(res.params, transf @ np.asarray(res_red.params), rtol=1e-10)
    assert_allclose(res.llf, res_red.llf, rtol=1e-12)
    cov_expected = _expand_cov(res_red.cov_params(), transf)
    assert_allclose(res.cov_params(), cov_expected, rtol=1e-8)
    assert_allclose(res.bse, np.sqrt(np.diag(cov_expected)), rtol=1e-8)
    if cov_type == "nonrobust":
        # scale is 1 in Logit
        assert_allclose(res.normalized_cov_params, cov_expected, rtol=1e-8)
    assert res.cov_type == cov_type
    # one parameter less is estimated
    assert res.df_model == res_red.df_model
    assert res.df_resid == res_red.df_resid
    assert res.k_constr == 1
    # the model on the transformed design has the same likelihood
    assert_allclose(res.results_constrained.llf, res_red.llf, rtol=1e-12)
    assert isinstance(res.constraints, LinearConstraints)


@pytest.mark.parametrize("model", ["glm", "poisson", "logit"])
@pytest.mark.parametrize(
    "constraints, redundant",
    [
        ("x1 = x2, x2 = x3", "x1 = x2, x2 = x3, x1 = x3"),
        ("x1 = 0.5", "x1 = 0.5, 2 * x1 = 1"),
    ],
)
def test_fit_constrained_redundant(binary_data, model, constraints, redundant):
    # an implied constraint does not change the fit
    endog, count, exog = binary_data
    if model == "glm":
        mod, kwds = GLM(count, exog, family=families.Poisson()), {}
    elif model == "poisson":
        mod, kwds = Poisson(count, exog), {"disp": 0}
    else:
        mod, kwds = Logit(endog, exog), {"disp": 0}
    expected = mod.fit_constrained(constraints, **kwds)
    res = mod.fit_constrained(redundant, **kwds)
    # the basis of the reduced parameters can differ, so the optimizer stops
    # at slightly different values
    assert_allclose(res.params, expected.params, rtol=1e-6)
    # the variance of a fixed parameter is zero up to rounding
    assert_allclose(res.bse, expected.bse, rtol=1e-6, atol=1e-10)
    assert_allclose(res.llf, expected.llf, rtol=1e-10)
    assert res.df_resid == expected.df_resid
    assert res.df_model == expected.df_model
    assert res.k_constr == expected.k_constr
    with pytest.raises(ValueError, match="inconsistent constraints"):
        mod.fit_constrained("x1 = 0.5, x1 = 0.6", **kwds)


def test_fit_constrained_wrap_constant(binary_data):
    # b3 = 0.5 is an unconstrained Logit without x3 and an offset 0.5 * x3
    endog, _, exog = binary_data
    res_red = Logit(endog, exog[["const", "x1", "x2"]],
                    offset=0.5 * exog["x3"]).fit(method="newton", disp=0,
                                                 tol=1e-12)
    res = Logit(endog, exog).fit_constrained(
        "x3 = 0.5", method="newton", disp=0, tol=1e-12
    )
    assert_allclose(res.params, np.r_[np.asarray(res_red.params), 0.5], rtol=1e-10)
    assert_allclose(res.llf, res_red.llf, rtol=1e-12)
    # the constrained parameter has no sampling variance
    assert_allclose(res.bse[:3], res_red.bse, rtol=1e-8)
    assert_allclose(np.asarray(res.bse)[3], 0, atol=1e-12)  # zero up to rounding


def test_linear_constraints_of_results(binary_data):
    endog, _, exog = binary_data
    res = Logit(endog, exog).fit_constrained(
        "x1 = x2, 2 * x3 = 1", method="newton", disp=0
    )
    lc = res.constraints
    r_matrix = np.array([[0, 1, -1, 0], [0, 0, 0, 2]], dtype=float)
    q = np.array([[0.0], [1.0]])
    assert_allclose(lc.constraint_matrix, r_matrix, rtol=1e-15)
    assert_allclose(lc.constraint_values, q, rtol=1e-15)
    assert lc.variable_names == ["const", "x1", "x2", "x3"]
    # iteration and indexing give the matrix and the values
    r_iter, q_iter = lc
    assert_allclose(r_iter, r_matrix, rtol=1e-15)
    assert_allclose(q_iter, q, rtol=1e-15)
    assert_allclose(lc[0], r_matrix, rtol=1e-15)
    assert_allclose(lc[1], q, rtol=1e-15)
    # patsy-compatible aliases
    assert lc.coefs is lc.constraint_matrix
    assert lc.constants is lc.constraint_values
    assert str(lc) == "x1 - x2 = 0.0\n2.0 * x3 = 1.0"
    # the estimates satisfy the constraints
    assert_allclose(r_matrix @ res.params, q[:, 0], rtol=1e-10, atol=1e-12)


def test_linear_constraints_str():
    lc = LinearConstraints(
        np.array([[1.0, 0.5, 0.0, -1.0], [0.0, 1.0, 1.0, -3.0]]),
        np.array([2.0, -1.5]),
        ["a", "b", "c", "d"],
        extra="kept",
    )
    assert str(lc) == "a + 0.5 * b - d = 2.0\nb + c - 3.0 * d = -1.5"
    assert lc.extra == "kept"


def test_fit_constrained_offset_start_params(binary_data):
    # Poisson.fit_constrained calls fit_constrained, the model offset is
    # added to the offset of the constraint and start_params are reduced
    _, count, exog = binary_data
    offset = 0.1 * exog["x3"].to_numpy()
    exog_red = np.column_stack(
        [exog["const"], exog["x1"] + exog["x2"], exog["x3"]]
    )
    res_red = Poisson(count, exog_red, offset=offset).fit(
        method="newton", disp=0, tol=1e-12
    )
    mod = Poisson(count, exog, offset=offset)
    start_params = np.array([0.1, 0.2, 0.2, 0.1])
    res = mod.fit_constrained(
        "x1 = x2", start_params=start_params, method="newton", disp=0,
        tol=1e-12
    )
    expected = np.asarray(res_red.params)[[0, 1, 1, 2]]
    assert_allclose(res.params, expected, rtol=1e-10)
    assert_allclose(res.llf, res_red.llf, rtol=1e-12)
    # The constrained fit starts at start_params: Newton steps do not depend
    # on a linear reparameterization, so one step from start_params is one
    # step of the unconstrained fit on x1 + x2 from the same point.
    res_start = Poisson(count, exog_red, offset=offset).fit(
        start_params=start_params[[0, 1, 3]], method="newton", maxiter=1,
        disp=0, warn_convergence=False
    )
    res_c1 = mod.fit_constrained(
        "x1 = x2", start_params=start_params, method="newton", maxiter=1,
        disp=0, warn_convergence=False
    )
    expected_c1 = np.asarray(res_start.params)[[0, 1, 1, 2]]
    assert_allclose(res_c1.params, expected_c1, rtol=1e-10)
    res_default = mod.fit_constrained(
        "x1 = x2", method="newton", maxiter=1, disp=0, warn_convergence=False
    )
    assert np.max(np.abs(res_default.params - res_c1.params)) > 1e-3


@pytest.mark.parametrize("method", ["newton", "bfgs"])
def test_poisson_fit_constrained_fcalls(binary_data, method):
    # Poisson.fit_constrained reports the number of function calls of the
    # constrained fit, NaN for newton, which does not count them. It copied
    # "fcall", a key that no optimizer sets, and kept "fcalls" of the fit with
    # maxiter=0 that creates the results.
    _, count, exog = binary_data
    res = Poisson(count, exog).fit_constrained("x1 = x2", method=method, disp=0)
    retvals_constr = res.results_constrained.mle_retvals
    if method == "bfgs":
        assert res.mle_retvals["fcalls"] == retvals_constr["fcalls"] > 1
    else:
        assert "fcalls" not in retvals_constr
        assert np.isnan(res.mle_retvals["fcalls"])
    assert "fcall" not in res.mle_retvals


def test_transform_restriction_matches_direct_constrained_ols():
    # Fit OLS on a reduced/transformed exog implied by a linear equality
    # constraint on two of the parameters, then expand the estimated
    # reduced-space parameters back to the original space. The result
    # should match the parameters from an unconstrained OLS on the same
    # data (the constraint holds exactly for the data-generating process
    # by construction: exog sums to endog plus noise).
    rng = np.random.RandomState(123)
    nobs = 20
    x = 1 + rng.randn(nobs, 4)
    exog = np.column_stack((np.ones(nobs), x))
    endog = exog.sum(1) + rng.randn(nobs)

    res_direct = OLS(endog, exog).fit()

    transf = TransformRestriction([[0, 0, 0, 1, 1]], res_direct.params[-2:].sum())
    exog_reduced = transf.reduce(exog)
    offset = exog.dot(transf.constant.squeeze())
    res_reduced = OLS(endog - offset, exog_reduced).fit()
    params = transf.expand(res_reduced.params).squeeze()

    assert_allclose(params, res_direct.params, rtol=1e-13)


@pytest.mark.parametrize(
    "constraints, expected",
    [
        ("x2 - x1 = 0.5", "-x1 + x2 = 0.5"),
        ("-x2 = 0.3", "-x2 = 0.3"),
        ("x1 - x2 = 0", "x1 - x2 = 0.0"),
        ("-2 * x1 + x3 = 0, x2 = 1", "-2.0 * x1 + x3 = 0.0\nx2 = 1.0"),
    ],
)
def test_linear_constraints_str_leading_negative(constraints, expected):
    # the sign of a negative first coefficient was dropped, so that
    # "x2 - x1 = 0.5" was printed as "x1 + x2 = 0.5"
    import pandas as pd

    from statsmodels.discrete.discrete_model import Logit

    rng = np.random.default_rng(4321)
    exog = pd.DataFrame(
        np.column_stack([np.ones(100), rng.standard_normal((100, 3))]),
        columns=["const", "x1", "x2", "x3"],
    )
    endog = (exog["x1"] + rng.logistic(size=100) > 0).astype(float)
    mod = Logit(endog, exog)
    res = mod.fit_constrained(constraints, method="newton", disp=0)
    assert str(res.constraints) == expected


@pytest.mark.parametrize("use_offset", [False, True])
@pytest.mark.parametrize("values", [[0.3], [0.3, 0.1]])
@pytest.mark.parametrize(
    "name, method",
    [
        ("GLM", "IRLS"),
        ("GLM", "newton"),
        ("GLM", "bfgs"),
        ("Poisson", "newton"),
        ("Poisson", "bfgs"),
        ("Logit", "newton"),
        ("Logit", "bfgs"),
        ("Probit", "newton"),
    ],
)
def test_fit_constrained_all_fixed(name, method, values, use_offset):
    # GH 8792, without free parameters the discrete models raised an
    # IndexError, and llf of GLM was wrong if there was only one parameter
    rng = np.random.default_rng(87123)
    nobs = 50
    k_vars = len(values)
    exog = np.column_stack([np.ones(nobs), rng.normal(size=nobs)])[:, :k_vars]
    endog = rng.poisson(1.5, size=nobs)
    kwds = {"offset": rng.uniform(size=nobs)} if use_offset else {}
    if name == "GLM":
        mod = sm.GLM(endog, exog, family=sm.families.Poisson(), **kwds)
        fit_kwds = {}
    else:
        if name != "Poisson":
            endog = (endog > 1).astype(int)
        mod = getattr(sm, name)(endog, exog, **kwds)
        fit_kwds = {"disp": 0}

    res = mod.fit_constrained((np.eye(k_vars), values), method=method, **fit_kwds)
    assert res.params.shape == (k_vars,)
    assert_allclose(res.params, values, rtol=1e-12)
    assert_allclose(res.llf, mod.loglike(np.array(values)), rtol=1e-12)
    assert_allclose(res.bse, np.zeros(k_vars), atol=1e-12)
    assert_allclose(res.predict(), mod.predict(np.array(values)), rtol=1e-12)
    assert res.df_resid == nobs
    assert "Log-Likelihood" in str(res.summary())
