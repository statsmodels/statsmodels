from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import optimize, stats

from statsmodels.datasets import star98
from statsmodels.emplike.descriptive import DescStat
from statsmodels.emplike.elanova import ANOVA, ANOVAResult
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from .results.el_results import ANOVAResults

DATA = np.asarray(star98.load().exog)[:30, 1:3]


def test_anova():
    res1 = ANOVA([DATA[:, 0], DATA[:, 1]])
    res2 = ANOVAResults()
    res = res1.compute_ANOVA(result_object=True)
    assert_almost_equal(res[:2], res2.compute_ANOVA[:2], 4)
    assert_almost_equal(res[2], res2.compute_ANOVA[2], 4)
    assert_almost_equal(
        res1.compute_ANOVA(return_weights=True)[3], res2.compute_ANOVA[3], 4
    )


@pytest.mark.thread_unsafe(reason="Patches scipy.optimize.fmin_powell")
def test_anova_warns_without_convergence(monkeypatch):
    # The iteration limit of the optimization over the common mean cannot be
    # set, so the optimizer is patched to stop after one iteration
    anova = ANOVA([DATA[:, 0], DATA[:, 1]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        converged = anova.compute_ANOVA(result_object=True)
    # Matlab, see ANOVAResults in results/el_results.py
    assert_allclose(converged.statistic, ANOVAResults().compute_ANOVA[0], rtol=1e-5)

    real_powell = optimize.fmin_powell
    outputs = []

    def one_iteration(*args, **kwargs):
        out = real_powell(*args, **{**kwargs, "maxiter": 1})
        outputs.append(out)
        return out

    monkeypatch.setattr(optimize, "fmin_powell", one_iteration)
    with pytest.warns(ConvergenceWarning, match="The Powell optimization") as rec:
        stopped = anova.compute_ANOVA(result_object=True)
    assert rec[0].filename == __file__
    # the optimizer reported that it reached the iteration limit
    assert len(outputs) == 1
    assert outputs[0][-1] == 2
    # the statistic and the mean are those where the optimizer stopped, which
    # searches over the change from its start
    llr = outputs[0][1]
    assert_allclose(stopped.statistic, llr, rtol=1e-15)
    assert_allclose(stopped.pvalue, stats.chi2.sf(llr, 1), rtol=1e-15)
    at_mu = anova.compute_ANOVA(mu=stopped.mu, result_object=True)
    assert_allclose(at_mu.statistic, llr, rtol=1e-12)


GROUP_FORMS = {
    "ndarray": lambda x: x,
    "list": lambda x: x.tolist(),
    "series": pd.Series,
    "column": lambda x: x[:, None],
}


@pytest.mark.parametrize("form", list(GROUP_FORMS))
def test_anova_group_forms(form):
    groups = [GROUP_FORMS[form](DATA[:, i]) for i in range(2)]
    res = ANOVA(groups).compute_ANOVA(result_object=True)
    # Matlab, see ANOVAResults in results/el_results.py
    ref = ANOVAResults().compute_ANOVA
    assert_allclose(res.statistic, ref[0], rtol=1e-5)
    assert_allclose(res.pvalue, ref[1], rtol=1e-4)
    assert_allclose(res.mu, ref[2][0], rtol=1e-6)


@pytest.mark.parametrize("form", ["ndarray", "list"])
def test_anova_fixed_mu(form):
    # With the common mean fixed, the estimating equations of the groups
    # involve disjoint observations, so the statistic is the sum of the
    # empirical likelihood statistics of the group means and the weights
    # are the group weights scaled by the group shares.
    mu = 10.5
    groups = [GROUP_FORMS[form](DATA[:, i]) for i in range(2)]
    res = ANOVA(groups).compute_ANOVA(mu=mu, result_object=True)
    per_group = [
        DescStat(DATA[:, i]).test_mean(mu, result_object=True) for i in range(2)
    ]
    assert_allclose(res.statistic, sum(r.llr for r in per_group), rtol=1e-10)
    weights = np.concatenate([r.weights / 2 for r in per_group])
    assert_allclose(res.weights, weights, rtol=1e-10)
    assert_allclose(res.mu, mu, rtol=1e-15)


@pytest.mark.parametrize("num_groups", [2, 3])
def test_anova_fixed_mu_pvalue(num_groups):
    # The group statistics are independent and each is chi2(1) under the
    # null that every group mean equals mu, so the statistic, their sum, is
    # chi2 with one degree of freedom per group.
    mu = 10.5
    other = np.asarray(star98.load().exog)[30:60, 1]
    groups = [DATA[:15, 0], DATA[:, 1], other][:num_groups]
    res = ANOVA(groups).compute_ANOVA(mu=mu, result_object=True)
    llr = sum(DescStat(g).test_mean(mu, result_object=True).llr for g in groups)
    assert_allclose(res.statistic, llr, rtol=1e-10)
    assert_allclose(res.pvalue, stats.chi2.sf(llr, num_groups), rtol=1e-10)


def common_mean_brute_force(groups):
    # the statistic of a common mean is the sum of the statistics of the
    # group means, minimized over the possible common means
    low = max(group.min() for group in groups)
    high = min(group.max() for group in groups)

    def llr(mu):
        return sum(
            DescStat(group).test_mean(mu, result_object=True).llr for group in groups
        )

    res = optimize.minimize_scalar(
        llr, bounds=(low, high), method="bounded", options={"xatol": 1e-12}
    )
    return res.fun, res.x


@pytest.mark.parametrize(
    "scale, shift", [(1e-6, 0.0), (1e-3, 5.0), (1e3, 0.0), (1.0, 1e6), (1.0, -1e6)]
)
def test_anova_units(scale, shift):
    # The search over the common mean starts at the mean of all observations
    # and runs in units of its standard error, so that the statistic and the
    # weights do not change and the common mean is scaled and shifted with
    # the data.  It started at 0 with steps and tolerances in the units of
    # the data: for data shifted by -1e6 it stopped at 0, with a statistic of
    # 4158.9 and a ConvergenceWarning.
    groups = [DATA[:, 0], DATA[:, 1]]
    ref = ANOVA(groups).compute_ANOVA(return_weights=True)
    moved = ANOVA([scale * group + shift for group in groups])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = moved.compute_ANOVA(return_weights=True)
    assert_allclose(res.statistic, ref.statistic, rtol=1e-9)
    assert_allclose((res.mu - shift) / scale, ref.mu, rtol=1e-9)
    assert_allclose(res.weights, ref.weights, rtol=1e-8)
    # the search stops within 1e-4 standard errors of the minimum
    llr, mu = common_mean_brute_force(groups)
    assert_allclose(ref.statistic, llr, rtol=1e-9)
    assert_allclose(ref.mu, mu, rtol=1e-5)


def test_anova_start_between_group_ranges():
    # The mean of all observations, 1.67, is not a possible common mean,
    # which is between the smallest observation of the second group and the
    # largest of the first, 5, so that the search starts at the midpoint.
    # From 0 it stopped at 1.57 with a statistic of 170.86 and a
    # ConvergenceWarning.
    rng = np.random.default_rng(4)
    groups = [np.r_[rng.uniform(0, 1, 20), 5.0], rng.uniform(4, 6, 5)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ANOVA(groups).compute_ANOVA(result_object=True)
    llr, mu = common_mean_brute_force(groups)
    assert_allclose(res.statistic, llr, rtol=1e-9)
    assert_allclose(res.mu, mu, rtol=1e-5)


# Forms of the number 10.5 that worked before mu and mu_start were validated
ONE_NUMBER = {
    "array": np.array([10.5]),
    "list": [10.5],
    "tuple": (10.5,),
    "nested-list": [[10.5]],
    "nested-tuple": ((10.5,),),
    "list-of-array": [np.array([10.5])],
}


def group_llr(mu):
    # the statistic of a common mean is the sum of the group statistics
    return sum(
        DescStat(DATA[:, i]).test_mean(mu, result_object=True).llr for i in range(2)
    )


@pytest.mark.parametrize("form", list(ONE_NUMBER))
def test_anova_mu_one_element_deprecated(form):
    # A container of one number worked before mu was validated.  It warns and
    # gives the test of the number.
    anova = ANOVA([DATA[:, 0], DATA[:, 1]])
    with pytest.warns(FutureWarning, match="Passing mu "):
        res = anova.compute_ANOVA(mu=ONE_NUMBER[form], result_object=True)
    assert_allclose(res.statistic, group_llr(10.5), rtol=1e-10)
    assert_allclose(res.mu, 10.5, rtol=1e-15)


@pytest.mark.parametrize("value", [True, np.True_, [True], np.array([True])])
def test_anova_mu_bool_deprecated(value):
    # a bool was used as the number 1
    anova = ANOVA([DATA[:, 0], DATA[:, 1]])
    with pytest.warns(FutureWarning, match="Passing mu in this form"):
        res = anova.compute_ANOVA(mu=value, result_object=True)
    assert_allclose(res.statistic, group_llr(1.0), rtol=1e-10)
    assert_allclose(res.mu, 1.0, rtol=1e-15)


@pytest.mark.parametrize("form", list(ONE_NUMBER))
def test_anova_mu_start_one_element_deprecated(form):
    anova = ANOVA([DATA[:, 0], DATA[:, 1]])
    with pytest.warns(FutureWarning, match="Passing mu_start "):
        res = anova.compute_ANOVA(mu_start=ONE_NUMBER[form], result_object=True)
    # Matlab, see ANOVAResults in results/el_results.py
    ref = ANOVAResults().compute_ANOVA
    assert_allclose(res.statistic, ref[0], rtol=1e-5)
    assert_allclose(res.mu, ref[2][0], rtol=1e-6)


@pytest.mark.parametrize("value", [True, [True]])
def test_anova_mu_start_bool_deprecated(value):
    # a bool was used as the start value 1
    anova = ANOVA([DATA[:, 0], DATA[:, 1]])
    expected = anova.compute_ANOVA(mu_start=1.0, result_object=True)
    with pytest.warns(FutureWarning, match="Passing mu_start in this form"):
        res = anova.compute_ANOVA(mu_start=value, result_object=True)
    assert_allclose(res.statistic, expected.statistic, rtol=1e-12)
    assert_allclose(res.mu, expected.mu, rtol=1e-12)
    # Matlab, see ANOVAResults in results/el_results.py
    assert_allclose(res.statistic, ANOVAResults().compute_ANOVA[0], rtol=1e-5)


@pytest.mark.parametrize("name", ["mu", "mu_start"])
@pytest.mark.parametrize("value", [[10.5], (10.5,), [[10.5]], True])
def test_anova_legacy_form_warns_at_caller(name, value):
    anova = ANOVA([DATA[:, 0], DATA[:, 1]])
    with pytest.warns(FutureWarning, match=f"Passing {name} in this form") as rec:
        anova.compute_ANOVA(**{name: value}, result_object=True)
    assert rec[0].filename == __file__


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mu": "10.5"},
        {"mu": [10.5, 11.0]},
        {"mu": ["10.5"]},
        {"mu": [10.5 + 0j]},
        {"mu": pd.Series([True])},
        {"return_weights": np.array([1, 0])},
    ],
)
def test_anova_invalid_args(kwargs):
    anova = ANOVA([DATA[:, 0], DATA[:, 1]])
    with pytest.raises(TypeError, match=next(iter(kwargs))):
        anova.compute_ANOVA(**kwargs, result_object=True)


@pytest.mark.parametrize("value", ["yes", 2, 1.0, [1], None])
def test_anova_return_weights_deprecated(value):
    # values that are only truthy or falsy worked; they warn and are used as
    # their truth value
    anova = ANOVA([DATA[:, 0], DATA[:, 1]])
    expected = anova.compute_ANOVA(return_weights=bool(value), result_object=False)
    with pytest.warns(FutureWarning, match="Passing return_weights"):
        res = anova.compute_ANOVA(return_weights=value, result_object=False)
    assert_equal(len(res), len(expected))
    for actual, desired in zip(res, expected, strict=True):
        assert_allclose(actual, desired, rtol=1e-15)


def test_anova_namedtuple():
    res1 = ANOVA([DATA[:, 0], DATA[:, 1]])

    # return_weights=True already yields four values, so the NamedTuple is
    # adopted silently
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        full = res1.compute_ANOVA(return_weights=True)
    assert isinstance(full, ANOVAResult)
    assert_equal(len(full), 4)

    # the three-value path still warns and still returns a plain tuple
    with pytest.warns(FutureWarning, match="compute_ANOVA"):
        legacy = res1.compute_ANOVA()
    assert not isinstance(legacy, ANOVAResult)
    assert_equal(len(legacy), 3)
    assert_almost_equal(legacy, full[:3], 10)

    # opting in or out is silent either way
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        opted_in = res1.compute_ANOVA(result_object=True)
        opted_out = res1.compute_ANOVA(result_object=False)
    assert isinstance(opted_in, ANOVAResult)
    assert opted_in.weights is not None
    assert_equal(len(opted_out), 3)


LOW = np.arange(4.0).repeat(5)


@pytest.mark.parametrize(
    "groups, mu",
    [
        # ranges without a common point
        ([LOW, LOW + 10], None),
        # ranges with a common end but no common interior point
        ([LOW, LOW + 3], None),
        ([LOW, LOW + 3], 3.0),
        # outside the range of a group
        ([LOW, LOW + 2.5], 0.5),
        ([LOW, LOW + 2.5], 10.0),
        # constant groups have a single possible mean
        ([np.full(10, 3.0), np.full(8, 4.0)], None),
        ([np.full(10, 3.0), LOW], 2.0),
        ([np.full(10, 5.0), LOW], None),
    ],
)
def test_anova_no_common_mean(groups, mu):
    # Positive weights give a group a mean strictly inside its range, or the
    # value of a constant group, so that the empirical likelihood ratio is 0
    # if mu is not such a mean of every group, or if no common mean is. The
    # statistic was 500 to 1200, set by the iteration limit.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ANOVA(groups).compute_ANOVA(mu=mu, return_weights=True)
    assert res.statistic == np.inf
    assert res.pvalue == 0
    assert np.isnan(res.mu) if mu is None else res.mu == mu
    assert res.weights.shape == (sum(len(g) for g in groups),)
    assert np.all(np.isnan(res.weights))


def test_anova_common_mean_near_bound():
    # The ranges overlap in (2.5, 3), and the second group is the first
    # shifted by 2.5, and the data of a group are symmetric about 1.5, so
    # that the common mean is 2.75 and the statistic twice that of a group
    groups = [LOW, LOW + 2.5]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ANOVA(groups).compute_ANOVA(return_weights=True)
        fixed = ANOVA(groups).compute_ANOVA(mu=2.99, return_weights=True)
    # the search stops within its tolerance of the common mean, where the
    # statistic is flat
    assert_allclose(res.mu, 2.75, rtol=1e-6)
    llr = DescStat(LOW).test_mean(2.75, result_object=True).llr
    assert_allclose(res.statistic, 2 * llr, rtol=1e-8)
    assert_allclose(res.weights.sum(), 1, rtol=1e-10)
    # with a fixed common mean, the sum of the group statistics
    llr = sum(DescStat(g).test_mean(2.99, result_object=True).llr for g in groups)
    assert_allclose(fixed.statistic, llr, rtol=1e-10)


@pytest.mark.parametrize("scale", [1e-6, 1e-3, 1e3])
def test_anova_scale(scale):
    # Changing the units of the data and of mu leaves the statistic and the
    # weights unchanged. The Newton iteration for the Lagrange multiplier had
    # an absolute tolerance, so that the statistic was wrong for data in
    # small units.
    rng = np.random.default_rng(0)
    groups = [rng.standard_normal(15), rng.standard_normal(20) + 0.5]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ref = ANOVA(groups).compute_ANOVA(mu=0.3, return_weights=True)
        res = ANOVA([scale * g for g in groups]).compute_ANOVA(
            mu=0.3 * scale, return_weights=True
        )
    assert_allclose(res.statistic, ref.statistic, rtol=1e-8)
    assert_allclose(res.weights, ref.weights, rtol=1e-8)
    assert_allclose(res.weights.sum(), 1, rtol=1e-10)


def test_anova_constant_group():
    # a constant group fixes the common mean, which is then a possible mean
    # of the other group
    rng = np.random.default_rng(0)
    other = rng.uniform(2, 4, 15)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ANOVA([np.full(10, 3.0), other]).compute_ANOVA(result_object=True)
    assert_allclose(res.mu, 3.0, rtol=1e-8)
    llr = DescStat(other).test_mean(3.0, result_object=True).llr
    assert_allclose(res.statistic, llr, rtol=1e-8)


def test_anova_three_groups_r():
    # R, see results/generate_results_emplike.R: the sum of emplik::el.test of
    # the groups, minimized over the common mean, and gmm::gel(type="EL")
    res = pd.read_csv(Path(__file__).parent / "results" / "emplike_r.csv")
    res = {name: g["value"].to_numpy() for name, g in res.groupby("name")}
    exog = np.asarray(star98.load().exog)
    anova = ANOVA([exog[:30, 1], exog[:25, 2], exog[30:60, 1]])
    est = anova.compute_ANOVA(result_object=True)
    assert_allclose(est[:2], res["anova"][:2], rtol=1e-8)
    # the statistic is flat around its minimum
    assert_allclose(est.mu, res["anova"][2], rtol=1e-6)
    assert_allclose([est.statistic, est.mu], res["anova_gel"], rtol=1e-6)
    # every group mean is restricted: 3 degrees of freedom
    fixed = anova.compute_ANOVA(mu=10, result_object=True)
    assert_allclose(fixed[:2], res["anova_mu"], rtol=1e-9)
