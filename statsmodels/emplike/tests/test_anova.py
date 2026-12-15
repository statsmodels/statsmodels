import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.datasets import star98
from statsmodels.emplike.descriptive import DescStat
from statsmodels.emplike.elanova import ANOVA, ANOVAResult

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
