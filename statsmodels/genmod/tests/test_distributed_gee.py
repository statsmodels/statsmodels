import gc
import types
import warnings
import weakref

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.genmod import cov_struct as cs, distributed_gee, families
from statsmodels.genmod.api import DistributedGEE
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.tests.results.results_distributed_gee import geepack
from statsmodels.tools.sm_exceptions import ConvergenceWarning, SingularMatrixWarning
from statsmodels.tools.tools import add_constant

pytestmark = pytest.mark.slow

N_GROUPS, GROUP_SIZE, N_PARTS = 300, 4, 5
FAMILIES = {
    "gaussian": families.Gaussian,
    "poisson": families.Poisson,
    "binomial": families.Binomial,
}
# GEE stops on the norm of the score, so converge the reference tightly
FULL_FIT = dict(ctol=1e-12, maxiter=200)


def make_data(family, seed=0):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(N_GROUPS), GROUP_SIZE)
    exog = add_constant(rng.normal(size=(len(groups), 2)))
    effect = np.repeat(rng.normal(scale=0.5, size=N_GROUPS), GROUP_SIZE)
    lin_pred = exog @ [0.3, 0.4, -0.3] + effect
    if family == "gaussian":
        endog = lin_pred + rng.normal(size=len(groups))
    elif family == "poisson":
        endog = rng.poisson(np.exp(lin_pred)).astype(float)
    else:
        endog = rng.binomial(1, 1 / (1 + np.exp(-lin_pred))).astype(float)
    return endog, exog, groups


def split(endog, exog, groups, n_parts=N_PARTS, **extra):
    parts = []
    for labels in np.array_split(np.unique(groups), n_parts):
        idx = np.isin(groups, labels)
        part = dict(endog=endog[idx], exog=exog[idx], groups=groups[idx])
        part.update({key: val[idx] for key, val in extra.items()})
        parts.append(part)
    return parts


def as_tuples(parts):
    return [(p["endog"], p["exog"], p["groups"]) for p in parts]


@pytest.mark.parametrize("family", list(FAMILIES))
def test_matches_gee_independence(family):
    endog, exog, groups = make_data(family)
    fam = FAMILIES[family]()
    full = GEE(endog, exog, groups, family=fam).fit(**FULL_FIT)
    res = DistributedGEE(as_tuples(split(endog, exog, groups)), family=fam).fit()
    assert res.converged
    assert_allclose(res.params, full.params, rtol=1e-10)
    # the covariance is from the last pass, before its step of up to
    # ctol=1e-8 standard errors
    assert_allclose(res.cov_params(), full.cov_robust, rtol=1e-7)
    assert_allclose(res.bse, full.bse, rtol=1e-7)
    assert_allclose(res.pvalues, full.pvalues, rtol=1e-7)
    assert_allclose(res.conf_int(), full.conf_int(), rtol=1e-10)
    assert_equal((res.nobs, res.num_group, res.n_partitions), (1200, 300, 5))


def make_reference_data():
    # The data of the R code in results/results_distributed_gee.py. It is
    # deterministic, so that R and this function build the same values.
    i = np.arange(240)
    groups = i // 4
    x1, x2 = np.sin(0.7 * i), np.cos(0.3 * i)
    wiggle = ((13 * i + 5 * groups) % 7) / 7
    eta = 0.35 + 0.4 * x1 - 0.3 * x2
    exog = add_constant(np.column_stack([x1, x2]))
    endog = dict(
        gaussian=eta + 2 * wiggle - 1 + 0.5 * np.sin(0.9 * groups),
        poisson=np.floor(np.exp(eta) * (1 + 2 * wiggle)),
        binomial=(wiggle + 0.3 * np.sin(0.9 * groups) > 0.45).astype(float),
    )
    return endog, exog, groups


@pytest.mark.parametrize("family", list(FAMILIES))
def test_matches_geepack(family):
    # With an independence working correlation the estimate and the robust
    # covariance converge to those of the full-data GEE, which geepack
    # computes. The R code that produced the values is in
    # results/results_distributed_gee.py.
    endog, exog, groups = make_reference_data()
    parts = as_tuples(split(endog[family], exog, groups))
    res = DistributedGEE(parts, family=FAMILIES[family]()).fit()
    assert res.converged
    # converged to ctol=1e-8 standard errors
    assert_allclose(res.params, geepack[family]["params"], rtol=1e-6)
    assert_allclose(res.bse, geepack[family]["bse"], rtol=1e-6)


def test_newton_passes_converge():
    # the error of each pass is roughly the square of the previous one
    endog, exog, groups = make_data("poisson")
    fam = families.Poisson()
    full = GEE(endog, exog, groups, family=fam).fit(**FULL_FIT)
    parts = as_tuples(split(endog, exog, groups))
    errs = []
    for maxiter in range(4):
        with pytest.warns(ConvergenceWarning) if maxiter else _no_warning():
            res = DistributedGEE(parts, family=fam).fit(maxiter=maxiter, ctol=0)
        errs.append(np.max(np.abs(res.params - full.params) / full.bse))
    assert 1e-3 < errs[0] < 1
    assert errs[1] < 1e-2
    assert errs[2] < 1e-6
    assert errs[3] < 1e-12


class _no_warning:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_one_pass_gaussian_is_exact():
    # for linear estimating equations the aggregation is exact
    endog, exog, groups = make_data("gaussian")
    full = GEE(endog, exog, groups).fit(**FULL_FIT)
    res = DistributedGEE(as_tuples(split(endog, exog, groups))).fit(maxiter=0)
    assert_allclose(res.params, full.params, rtol=1e-10)
    assert not res.converged
    assert res.n_iter == 0


@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_one_pass_matches_aggregation(family):
    # Reference built only from GEE fits of the partitions: GEE's naive
    # covariance is scale * A^{-1} and its robust covariance A^{-1} C A^{-1},
    # so A_k and C_k follow from them, and its scale is the Pearson sum
    # divided by nobs minus the number of parameters.
    endog, exog, groups = make_data(family)
    fam = FAMILIES[family]()
    parts = split(endog, exog, groups)
    k = exog.shape[1]
    amat = cmat = amat_b = pearson = 0
    for part in parts:
        # default tolerances, as in the first pass of DistributedGEE
        fit_k = GEE(part["endog"], part["exog"], part["groups"], family=fam).fit()
        amat_k = np.linalg.inv(fit_k.cov_naive / fit_k.scale)
        amat = amat + amat_k
        amat_b = amat_b + amat_k @ fit_k.params
        cmat = cmat + amat_k @ fit_k.cov_robust @ amat_k
        pearson = pearson + fit_k.scale * (len(part["endog"]) - k)
    amati = np.linalg.inv(amat)
    expected_scale = 1.0 if family == "poisson" else pearson / (len(endog) - k)

    res = DistributedGEE(as_tuples(parts), family=fam).fit(maxiter=0)
    assert_allclose(res.params, amati @ amat_b, rtol=1e-8)
    assert_allclose(res.cov_params(), amati @ cmat @ amati, rtol=1e-8)
    assert_allclose(res.scale, expected_scale, rtol=1e-8)
    # and the one-pass estimate is already close to the full-data fit
    full = GEE(endog, exog, groups, family=fam).fit(**FULL_FIT)
    assert_allclose(res.bse, full.bse, rtol=0.1)


def test_fixed_dependence_matches_gee():
    endog, exog, groups = make_data("poisson")
    fam = families.Poisson()
    cov = cs.Exchangeable()
    cov.dep_params = 0.3
    full = GEE(endog, exog, groups, family=fam, cov_struct=cov, update_dep=False)
    full = full.fit(**FULL_FIT)
    mod = DistributedGEE(
        as_tuples(split(endog, exog, groups)),
        family=fam,
        cov_struct=cov,
        update_dep=False,
    )
    res = mod.fit()
    assert_allclose(res.params, full.params, rtol=1e-10)
    assert_allclose(res.bse, full.bse, rtol=1e-7)
    assert_allclose(res.dep_params, [0.3] * N_PARTS)


def test_single_partition_exchangeable_matches_gee():
    endog, exog, groups = make_data("poisson")
    fam = families.Poisson()
    full = GEE(endog, exog, groups, family=fam, cov_struct=cs.Exchangeable())
    full = full.fit(**FULL_FIT)
    mod = DistributedGEE(
        [(endog, exog, groups)], family=fam, cov_struct=cs.Exchangeable()
    )
    res = mod.fit(ctol=1e-12, maxiter=50)
    assert_allclose(res.params, full.params, rtol=1e-8)
    assert_allclose(res.bse, full.bse, rtol=1e-6)
    assert_allclose(res.dep_params[0], full.cov_struct.dep_params, rtol=1e-6)


def test_partition_dependence_solves_equations():
    # with partition-specific dependence parameters the estimate solves the
    # combined estimating equations at those parameters
    # Nested does not pool them
    endog, exog, groups = make_data("binomial")
    # two nested pairs per cluster
    dep_data = np.tile([0, 0, 1, 1], N_GROUPS)
    mod = DistributedGEE(
        split(endog, exog, groups, dep_data=dep_data),
        family=families.Binomial(),
        cov_struct=cs.Nested(),
    )
    res = mod.fit(ctol=1e-10, maxiter=50)
    assert res.converged
    amat, score, _, _, dep_params, dep_stats = mod._refine_pass(res.params)
    assert dep_stats is None
    assert np.all(np.abs(np.linalg.solve(amat, score)) < 1e-8 * res.bse)
    assert len({tuple(dep) for dep in dep_params}) == N_PARTS
    full = GEE(
        endog,
        exog,
        groups,
        dep_data=dep_data,
        family=families.Binomial(),
        cov_struct=cs.Nested(),
    ).fit(**FULL_FIT)
    # an approximation of the full-data GEE
    assert np.all(np.abs(res.params - full.params) < full.bse)


POOLED = {
    "exchangeable": cs.Exchangeable,
    "unstructured": cs.Unstructured,
    "stationary": lambda: cs.Stationary(max_lag=2, grid=True),
    "stationary-nogrid": lambda: cs.Stationary(max_lag=2, grid=False),
    "autoregressive": lambda: cs.Autoregressive(grid=True),
}


@pytest.mark.parametrize("family", ["poisson", "binomial"])
@pytest.mark.parametrize("structure", list(POOLED))
def test_pooled_dependence_matches_gee(structure, family):
    endog, exog, groups = make_data(family)
    time = np.tile(np.arange(GROUP_SIZE), N_GROUPS)
    fam = FAMILIES[family]
    full = GEE(
        endog, exog, groups, time=time, family=fam(), cov_struct=POOLED[structure]()
    ).fit(**FULL_FIT)
    res = DistributedGEE(
        split(endog, exog, groups, time=time),
        family=fam(),
        cov_struct=POOLED[structure](),
    ).fit(ctol=1e-10)
    assert res.converged
    assert_allclose(res.params, full.params, rtol=1e-9)
    assert_allclose(res.bse, full.bse, rtol=1e-8)
    for dep in res.dep_params:
        assert_allclose(dep, full.cov_struct.dep_params, rtol=1e-8)


def test_autoregressive_nogrid_not_pooled():
    endog, exog, groups = make_data("poisson")
    time = np.tile(np.arange(GROUP_SIZE), N_GROUPS)
    mod = DistributedGEE(
        split(endog, exog, groups, time=time),
        family=families.Poisson(),
        cov_struct=cs.Autoregressive(grid=False),
    )
    *_, dep_params, dep_stats = mod._first_pass()
    assert dep_stats is None
    assert len(set(dep_params)) == N_PARTS


def test_exchangeable_bias_correction_not_pooled():
    endog, exog, groups = make_data("poisson")
    parts = split(endog, exog, groups)
    mod = DistributedGEE(
        parts,
        family=families.Poisson(),
        cov_struct=cs.Exchangeable(bias_correction=True),
    )
    *_, dep_params, dep_stats = mod._first_pass()
    assert dep_stats is None
    assert len(set(dep_params)) == N_PARTS
    res = mod.fit(ctol=1e-10)

    # an overridden update is not pooled either
    class Unpooled(cs.Exchangeable):
        def update(self, params):
            super().update(params)

    plain = DistributedGEE(parts, family=families.Poisson(), cov_struct=Unpooled())
    assert np.all(np.array(res.dep_params) > plain.fit(ctol=1e-10).dep_params)


def test_overridden_update_not_pooled():
    # a subclass's own update is not pooled
    class HalfExchangeable(cs.Exchangeable):
        def update(self, params):
            super().update(params)
            self.dep_params /= 2

    endog, exog, groups = make_data("poisson")
    mod = DistributedGEE(
        as_tuples(split(endog, exog, groups)),
        family=families.Poisson(),
        cov_struct=HalfExchangeable(),
    )
    *_, dep_stats = mod._first_pass()
    assert dep_stats is None
    full = GEE(
        endog, exog, groups, family=families.Poisson(), cov_struct=cs.Exchangeable()
    ).fit(**FULL_FIT)
    res = mod.fit(ctol=1e-10)
    assert len(set(res.dep_params)) == N_PARTS
    assert np.all(np.array(res.dep_params) < 0.75 * full.cov_struct.dep_params)


def test_pooled_unstructured_missing_time():
    # the first partition lacks the last time, so its sums are padded
    endog, exog, groups = make_data("gaussian")
    time = np.tile(np.arange(GROUP_SIZE), N_GROUPS)
    first = np.isin(groups, np.unique(groups)[: N_GROUPS // N_PARTS])
    keep = ~(first & (time == GROUP_SIZE - 1))
    endog, exog, groups, time = endog[keep], exog[keep], groups[keep], time[keep]
    full = GEE(endog, exog, groups, time=time, cov_struct=cs.Unstructured())
    full = full.fit(**FULL_FIT)
    parts = split(endog, exog, groups, time=time)
    assert parts[0]["time"].max() == GROUP_SIZE - 2
    res = DistributedGEE(parts, cov_struct=cs.Unstructured()).fit(ctol=1e-10)
    assert_allclose(res.params, full.params, rtol=1e-9)
    for dep in res.dep_params:
        assert_allclose(dep, full.cov_struct.dep_params, rtol=1e-8)


def test_exposure_in_dict_partitions():
    endog, exog, groups = make_data("poisson")
    exposure = np.random.default_rng(1).uniform(0.5, 2, size=len(endog))
    fam = families.Poisson()
    full = GEE(endog, exog, groups, family=fam, exposure=exposure).fit(**FULL_FIT)
    parts = split(endog, exog, groups, exposure=exposure)
    res = DistributedGEE(parts, family=fam).fit()
    assert_allclose(res.params, full.params, rtol=1e-10)
    assert_allclose(res.bse, full.bse, rtol=1e-7)
    pred = res.predict(exog, offset=np.log(exposure))
    assert_allclose(pred, full.predict(exog, exposure=exposure), rtol=1e-10)


def test_callable_partitions_and_names():
    endog, exog, groups = make_data("poisson")
    exog = pd.DataFrame(exog, columns=["const", "age", "dose"])
    endog = pd.Series(endog, name="count")
    parts = []
    for labels in np.array_split(np.unique(groups), N_PARTS):
        idx = np.isin(groups, labels)
        parts.append((endog[idx], exog[idx], groups[idx]))
    calls = []

    def reader():
        calls.append(1)
        return iter(parts)

    fam = families.Poisson()
    res = DistributedGEE(reader, family=fam).fit()
    res_list = DistributedGEE(parts, family=fam).fit()
    assert_allclose(res.params, res_list.params, rtol=1e-14)
    assert len(calls) == 1 + res.n_iter
    assert res.model.exog_names == ["const", "age", "dose"]
    text = res.summary().as_text()
    assert "dose" in text
    assert "count" in text
    assert "No. partitions:" in text
    assert_allclose(res.t_test("dose = 0").pvalue, res.pvalues[2], rtol=1e-12)


def test_summary_names_without_warning():
    # summary passed xname to Summary.add_table_2cols, where it is deprecated
    # and unused, so that every call warned
    endog, exog, groups = make_data("gaussian")
    res = DistributedGEE(as_tuples(split(endog, exog, groups))).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        default = res.summary()
        custom = res.summary(xname=["a", "b", "c"], yname="resp", title="T")
    assert [row[0] for row in default.tables[1].data[1:]] == ["const", "x1", "x2"]
    assert default.tables[0].data[0][1] == "y"
    assert [row[0] for row in custom.tables[1].data[1:]] == ["a", "b", "c"]
    assert custom.tables[0].data[0][1] == "resp"
    assert custom.tables[0].title == "T"


def test_use_t():
    endog, exog, groups = make_data("binomial")
    fam = families.Binomial()
    full = GEE(endog, exog, groups, family=fam).fit(use_t=True, **FULL_FIT)
    res = DistributedGEE(as_tuples(split(endog, exog, groups)), family=fam).fit(
        use_t=True
    )
    assert res.df_resid_inference == N_GROUPS - 3
    assert_allclose(res.pvalues, full.pvalues, rtol=1e-7)
    assert_allclose(res.conf_int(), full.conf_int(), rtol=1e-7)
    tt = res.t_test(np.eye(3))
    assert_allclose(tt.pvalue, full.pvalues, rtol=1e-7)
    assert_allclose(res.t_test("x1 = 0").pvalue, full.pvalues[1], rtol=1e-7)


def test_use_t_too_few_groups():
    endog, exog, groups = make_data("gaussian")
    idx = groups < 3
    with pytest.raises(ValueError, match="use_t requires more groups"):
        DistributedGEE([(endog[idx], exog[idx], groups[idx])]).fit(use_t=True)


def test_convergence_warning():
    endog, exog, groups = make_data("poisson")
    mod = DistributedGEE(
        as_tuples(split(endog, exog, groups)), family=families.Poisson()
    )
    with pytest.warns(ConvergenceWarning, match="did not converge in 1 passes"):
        res = mod.fit(maxiter=1)
    assert not res.converged


def test_iterator_raises():
    endog, exog, groups = make_data("gaussian")
    parts = iter(as_tuples(split(endog, exog, groups)))
    with pytest.raises(TypeError, match="consumed only once"):
        DistributedGEE(parts)


def test_overlapping_groups_raise():
    endog, exog, groups = make_data("gaussian")
    idx = np.arange(len(endog))
    # the cluster of the middle row is split across the two partitions
    first, second = idx < 601, idx >= 601
    parts = [
        (endog[first], exog[first], groups[first]),
        (endog[second], exog[second], groups[second]),
    ]
    with pytest.raises(ValueError, match="more than one partition"):
        DistributedGEE(parts).fit()


@pytest.mark.parametrize("key", ["weights", "constraint"])
def test_unsupported_raise(key):
    endog, exog, groups = make_data("gaussian")
    part = dict(endog=endog, exog=exog, groups=groups)
    part[key] = np.ones(len(endog)) if key == "weights" else (np.eye(3), 0)
    with pytest.raises(ValueError, match=f"does not support {key}"):
        DistributedGEE([part]).fit()


def test_mismatched_columns_raise():
    endog, exog, groups = make_data("gaussian")
    parts = as_tuples(split(endog, exog, groups, n_parts=2))
    cols = ["const", "a", "b"]
    parts = [
        (parts[0][0], pd.DataFrame(parts[0][1], columns=cols), parts[0][2]),
        (parts[1][0], pd.DataFrame(parts[1][1], columns=cols[::-1]), parts[1][2]),
    ]
    with pytest.raises(ValueError, match="same exog columns"):
        DistributedGEE(parts).fit()


def test_changed_partition_count_raises():
    endog, exog, groups = make_data("poisson")
    parts = as_tuples(split(endog, exog, groups))
    calls = []

    def reader():
        calls.append(1)
        return parts if len(calls) == 1 else parts[:-1]

    with pytest.raises(ValueError, match="4 partitions, but 5"):
        DistributedGEE(reader, family=families.Poisson()).fit()


def test_empty_raises():
    with pytest.raises(ValueError, match="partitions is empty"):
        DistributedGEE([]).fit()


# Whether the GEE fit of a partition with a singular information matrix
# reaches its iteration limit depends on the rounding in the linear solves
@pytest.mark.filterwarnings(
    "ignore:Iteration limit:statsmodels.tools.sm_exceptions.IterationLimitWarning"
)
def test_collinear_raises():
    endog, exog, groups = make_data("gaussian")
    exog = np.column_stack([exog, exog[:, 1]])
    # the GLM start values of each partition warn first
    with (
        pytest.warns(SingularMatrixWarning),
        pytest.raises(ValueError, match="information matrix is singular"),
    ):
        DistributedGEE(as_tuples(split(endog, exog, groups))).fit()


def test_negative_maxiter_raises():
    endog, exog, groups = make_data("gaussian")
    with pytest.raises(ValueError, match="maxiter must be non-negative"):
        DistributedGEE([(endog, exog, groups)]).fit(maxiter=-1)


def test_remove_data():
    endog, exog, groups = make_data("gaussian")
    res = DistributedGEE(as_tuples(split(endog, exog, groups))).fit()
    params = res.params.copy()
    res.remove_data()
    assert_allclose(res.params, params, rtol=1e-15)


def test_not_converged_inference_at_params():
    endog, exog, groups = make_data("poisson")
    mod = DistributedGEE(
        as_tuples(split(endog, exog, groups)), family=families.Poisson()
    )
    with pytest.warns(ConvergenceWarning):
        res = mod.fit(maxiter=1)
    amat, _, cmat, _, _, _ = mod._refine_pass(res.params)
    assert_allclose(res.cov_params(), mod._sandwich(amat, cmat), rtol=1e-12)


def test_pooled_dependence_with_partition_shift():
    # here a covariate left out of the model shifts across partitions
    rng = np.random.default_rng(0)
    n_groups, size, n_parts = 200, 5, 4
    groups = np.repeat(np.arange(n_groups), size)
    shift = np.repeat(np.linspace(-2, 2, n_parts), n_groups * size // n_parts)
    x = rng.normal(size=len(groups))
    effect = np.repeat(rng.normal(size=n_groups), size)
    endog = 1 + 0.5 * x + shift + rng.normal(size=len(groups)) + effect
    endog = endog + rng.normal(size=len(groups))
    parts = as_tuples(split(endog, add_constant(x), groups, n_parts=n_parts))
    res = DistributedGEE(parts, cov_struct=cs.Exchangeable()).fit()
    assert res.converged
    first = DistributedGEE(parts, cov_struct=cs.Exchangeable()).fit(maxiter=0)
    assert np.ptp(first.dep_params) > 0.1
    full = GEE(
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        groups,
        cov_struct=cs.Exchangeable(),
    ).fit(**FULL_FIT)
    assert_allclose(res.params, full.params, rtol=1e-9)
    assert_allclose(res.dep_params, [full.cov_struct.dep_params] * n_parts, rtol=1e-8)


def test_update_dep_false_follows_gee_initialization():
    # Unstructured resets the dependence parameters at initialization, in
    # GEE as in each partition
    endog, exog, groups = make_data("gaussian")
    time = np.tile(np.arange(GROUP_SIZE), N_GROUPS)
    cov = cs.Unstructured()
    cov.dep_params = 0.3 + 0.7 * np.eye(GROUP_SIZE)
    full = GEE(endog, exog, groups, time=time, cov_struct=cov, update_dep=False)
    full = full.fit(**FULL_FIT)
    parts = split(endog, exog, groups, time=time)
    res = DistributedGEE(parts, cov_struct=cov, update_dep=False).fit()
    for dep in res.dep_params:
        assert_allclose(dep, full.cov_struct.dep_params, rtol=1e-15)
    assert_allclose(res.params, full.params, rtol=1e-10)


def test_fitted_cov_struct_not_copied_with_model():
    endog, exog, groups = make_data("poisson")
    fam = families.Poisson()
    fitted = GEE(endog, exog, groups, family=fam, cov_struct=cs.Exchangeable())
    cov = fitted.fit(**FULL_FIT).model.cov_struct
    mod = DistributedGEE(
        as_tuples(split(endog, exog, groups)),
        family=fam,
        cov_struct=cov,
        update_dep=False,
    )
    assert mod._cov_template.model is None
    assert cov.model is fitted
    res = mod.fit()
    fresh = cs.Exchangeable()
    fresh.dep_params = cov.dep_params
    ref = DistributedGEE(
        as_tuples(split(endog, exog, groups)),
        family=fam,
        cov_struct=fresh,
        update_dep=False,
    ).fit()
    assert_allclose(res.params, ref.params, rtol=1e-14)


@pytest.mark.parametrize("key", ["family", "cov_struct", "missing", "update_dep"])
def test_reserved_keys_raise(key):
    endog, exog, groups = make_data("gaussian")
    part = dict(endog=endog, exog=exog, groups=groups)
    part[key] = None
    with pytest.raises(ValueError, match=f"Set {key} in DistributedGEE"):
        DistributedGEE([part]).fit()


def test_ctol_is_in_standard_errors():
    endog, exog, groups = make_data("poisson")
    # Rescaled columns make every standard error about 30. The third pass
    # moves the parameters by about 5e-9 standard errors but 2e-7 in absolute
    # terms, so a step compared with ctol rather than ctol * bse would not
    # stop there.
    exog = exog * 1e-3
    parts = as_tuples(split(endog, exog, groups))
    ctol = 1e-8
    res = DistributedGEE(parts, family=families.Poisson()).fit(ctol=ctol)
    assert res.converged
    assert res.n_iter >= 3

    def at_pass(maxiter):
        # the iterate after maxiter passes, with the standard errors at it
        with pytest.warns(ConvergenceWarning):
            return DistributedGEE(parts, family=families.Poisson()).fit(
                maxiter=maxiter, ctol=0
            )

    prev, before = at_pass(res.n_iter - 1), at_pass(res.n_iter - 2)
    # the last step is within ctol standard errors, the one before is not
    assert np.all(np.abs(res.params - prev.params) <= ctol * prev.bse)
    assert np.any(np.abs(prev.params - before.params) > ctol * before.bse)


@pytest.mark.parametrize("family", ["gaussian", "gamma", "poisson"])
def test_scale_matches_gee(family):
    if family == "gamma":
        rng = np.random.default_rng(1)
        groups = np.repeat(np.arange(N_GROUPS), GROUP_SIZE)
        exog = add_constant(rng.normal(size=(len(groups), 2)))
        mean = np.exp(exog @ [0.3, 0.4, -0.3])
        endog = rng.gamma(2.0, mean / 2.0)
        fam = families.Gamma(link=families.links.Log())
    else:
        endog, exog, groups = make_data(family)
        fam = FAMILIES[family]()
    full = GEE(endog, exog, groups, family=fam).fit(**FULL_FIT)
    res = DistributedGEE(as_tuples(split(endog, exog, groups)), family=fam).fit()
    assert res.converged
    # the scale is from the last pass, before its step of up to 1e-8 se
    assert_allclose(res.scale, full.scale, rtol=1e-7)
    if family == "poisson":
        assert_equal(res.scale, 1.0)
    # the robust covariance does not depend on the scale
    assert_allclose(res.bse, full.bse, rtol=1e-7)


def test_missing_drop_matches_gee():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(60), 4)
    exog = add_constant(rng.normal(size=(len(groups), 2)))
    endog = exog @ [0.3, 0.4, -0.3] + rng.normal(size=len(groups))
    endog[5] = np.nan
    exog[101, 2] = np.nan
    full = GEE(endog, exog, groups, missing="drop").fit(**FULL_FIT)
    res = DistributedGEE(
        as_tuples(split(endog, exog, groups, n_parts=3)), missing="drop"
    ).fit()
    assert_equal((res.nobs, res.num_group), (238, 60))
    assert_equal((res.nobs, res.num_group), (full.model.nobs, full.model.num_group))
    assert_allclose(res.params, full.params, rtol=1e-10)
    assert_allclose(res.bse, full.bse, rtol=1e-7)
    assert_allclose(res.scale, full.scale, rtol=1e-7)


def test_one_partition_in_memory(monkeypatch):
    endog, exog, groups = make_data("gaussian")
    models = []

    def spy_gee(*args, **kwargs):
        # the previous partition's GEE must be freed before the next is built
        assert all(ref() is None for ref in models)
        model = GEE(*args, **kwargs)
        models.append(weakref.ref(model))
        return model

    monkeypatch.setattr(distributed_gee, "GEE", spy_gee)
    enabled = gc.isenabled()
    gc.disable()
    try:
        DistributedGEE(as_tuples(split(endog, exog, groups))).fit(maxiter=2)
    finally:
        if enabled:
            gc.enable()
    # the first pass and at least one refinement pass
    assert len(models) >= 2 * N_PARTS


FREED = {
    "independence": (cs.Independence, {}),
    "exchangeable": (cs.Exchangeable, {}),
    "unstructured": (cs.Unstructured, {"time": True}),
    "stationary": (lambda: cs.Stationary(max_lag=2, grid=True), {"time": True}),
    "autoregressive": (lambda: cs.Autoregressive(grid=True), {"time": True}),
    "nested": (cs.Nested, {"dep_data": True}),
}


def _spy_and_count(monkeypatch):
    # weak references to the partition models, and the number of full
    # garbage collections of distributed_gee
    models, collections = [], []

    def spy_gee(*args, **kwargs):
        # the previous partition's GEE must be freed before the next is built
        assert all(ref() is None for ref in models)
        model = GEE(*args, **kwargs)
        models.append(weakref.ref(model))
        return model

    def collect():
        collections.append(1)
        return gc.collect()

    monkeypatch.setattr(distributed_gee, "GEE", spy_gee)
    monkeypatch.setattr(distributed_gee, "gc", types.SimpleNamespace(collect=collect))
    return models, collections


@pytest.mark.parametrize("structure", list(FREED))
def test_partitions_freed_without_full_collection(monkeypatch, structure):
    # Breaking the cycle of GEE and its cov_struct frees each partition by
    # reference counting. A full collection, which takes longer the more
    # objects the process holds, made each fit slow in a long test run.
    make, extra = FREED[structure]
    endog, exog, groups = make_data("poisson")
    data = {}
    if "time" in extra:
        data["time"] = np.tile(np.arange(GROUP_SIZE), N_GROUPS)
    if "dep_data" in extra:
        data["dep_data"] = np.tile([0, 0, 1, 1], N_GROUPS)
    parts = split(endog, exog, groups, **data)
    models, collections = _spy_and_count(monkeypatch)
    enabled = gc.isenabled()
    gc.disable()
    try:
        DistributedGEE(parts, family=families.Poisson(), cov_struct=make()).fit()
    finally:
        if enabled:
            gc.enable()
    assert len(models) >= 2 * N_PARTS
    assert collections == []


def test_partition_in_another_cycle_is_collected(monkeypatch):
    # A cov_struct that keeps its model in another attribute forms a cycle
    # that unlinking does not break: the partition is then collected
    class Keeping(cs.Exchangeable):
        def initialize(self, model):
            super().initialize(model)
            self.kept = model

    endog, exog, groups = make_data("poisson")
    models, collections = _spy_and_count(monkeypatch)
    enabled = gc.isenabled()
    gc.disable()
    try:
        res = DistributedGEE(
            as_tuples(split(endog, exog, groups)),
            family=families.Poisson(),
            cov_struct=Keeping(),
        ).fit()
    finally:
        if enabled:
            gc.enable()
    assert len(models) >= 2 * N_PARTS
    assert len(collections) == len(models)
    full = DistributedGEE(
        as_tuples(split(endog, exog, groups)),
        family=families.Poisson(),
        cov_struct=cs.Exchangeable(),
    ).fit()
    assert_allclose(res.params, full.params, rtol=1e-12)


@pytest.mark.parametrize("ctol", [-1.0, np.nan, np.inf])
def test_invalid_ctol(ctol):
    endog, exog, groups = make_data("gaussian")
    mod = DistributedGEE(as_tuples(split(endog, exog, groups)))
    with pytest.raises(ValueError, match="ctol must be finite"):
        mod.fit(ctol=ctol)


def test_predict_validates_input():
    endog, exog, groups = make_data("gaussian")
    res = DistributedGEE(as_tuples(split(endog, exog, groups))).fit()
    assert_allclose(res.predict(pd.DataFrame(exog)), exog @ res.params)
    with pytest.raises(ValueError, match="exog is required to have ndim 2"):
        res.predict(exog[None])
