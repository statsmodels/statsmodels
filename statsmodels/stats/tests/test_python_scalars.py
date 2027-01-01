"""Scalar results of the functions in stats are Python scalars"""

from dataclasses import fields, is_dataclass

import numpy as np
from numpy.testing import assert_equal
import pandas as pd
import pytest

from statsmodels.regression.linear_model import OLS
from statsmodels.stats import (
    contrast,
    effect_size,
    gof,
    moment_helpers,
    multivariate,
    nonparametric,
    oneway,
    power,
    proportion,
    rates,
    robust_compare,
    runs,
    stattools,
    weightstats,
)
from statsmodels.stats._adnorm import normal_ad
from statsmodels.stats._lilliefors import kstest_fit
import statsmodels.stats.api as sms
from statsmodels.stats.base import AllPairsResults
from statsmodels.stats.dist_dependence_measures import (
    distance_correlation,
    distance_covariance_test,
    distance_statistics,
)
from statsmodels.stats.inter_rater import cohens_kappa, fleiss_kappa
from statsmodels.stats.meta_analysis import combine_effects, effectsize_smd
from statsmodels.stats.multitest import NullDistribution, multipletests
from statsmodels.stats.oaxaca import OaxacaBlinder
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools._testing import is_python_float

RNG = np.random.default_rng(0)
X, Y = RNG.normal(size=(2, 40))
X2 = RNG.normal(size=(40, 3))
GROUPS = np.repeat([0, 1], 20)
EXOG = np.column_stack([np.ones(40), X2[:, :2]])
RES = OLS(Y, EXOG).fit()
RES2 = OLS(Y, np.column_stack([np.ones(40), X2[:, 2]])).fit()
TABLE = np.array([[10, 5], [3, 12]])
TABLES = np.dstack([TABLE, TABLE + 2])


def _numpy_scalars(value, name="result"):
    # the names of the NumPy scalars and 0-d arrays in a result
    if isinstance(value, np.generic) or (
        isinstance(value, np.ndarray) and value.ndim == 0
    ):
        return [name]
    if is_dataclass(value):
        items = [(field.name, getattr(value, field.name)) for field in fields(value)]
    elif isinstance(value, (tuple, list)):
        items = list(enumerate(value))
    elif type(value).__module__.startswith("statsmodels.stats"):
        items = [item for item in vars(value).items() if item[0][0] != "_"]
    else:
        return []
    return [res for key, val in items for res in _numpy_scalars(val, f"{name}.{key}")]


FUNCTIONS = {
    # weightstats
    "ttest_ind": lambda: weightstats.ttest_ind(X, Y),
    "ttost_ind": lambda: weightstats.ttost_ind(X, Y, -1, 1),
    "ttost_paired": lambda: weightstats.ttost_paired(X, Y, -1, 1),
    "ztest": lambda: weightstats.ztest(X, Y),
    "ztost": lambda: weightstats.ztost(X, -1, 1),
    "zconfint": lambda: weightstats.zconfint(X, Y),
    "DescrStatsW.ttest_mean": lambda: sms.DescrStatsW(X).ttest_mean(),
    "DescrStatsW.tconfint_mean": lambda: sms.DescrStatsW(X).tconfint_mean(),
    "DescrStatsW.var_ddof": lambda: sms.DescrStatsW(X).var_ddof(1),
    "tconfint_diff": lambda: sms.CompareMeans.from_data(X, Y).tconfint_diff(),
    "dof_satt": lambda: sms.CompareMeans.from_data(X, Y).dof_satt(),
    # proportion
    "proportions_ztest": lambda: proportion.proportions_ztest([5, 9], [20, 25]),
    "proportions_ztost": lambda: proportion.proportions_ztost(9, 20, 0.2, 0.8),
    "proportions_chisquare": lambda: proportion.proportions_chisquare(
        [5, 9], [20, 25]
    )[:2],
    "proportions_chisquare_allpairs": lambda: proportion.proportions_chisquare_allpairs(
        [5, 9, 7], [20, 25, 22]
    ),
    "proportion_confint": lambda: proportion.proportion_confint(np.array(5), 20),
    "proportion_effectsize": lambda: proportion.proportion_effectsize(0.3, 0.5),
    "binom_test": lambda: proportion.binom_test(5, 20),
    "power_ztost_prop": lambda: proportion.power_ztost_prop(
        0.1, 0.9, 40, 0.5, continuity=1, nested_limits=True
    ),
    "test_proportions_2indep": lambda: proportion.test_proportions_2indep(5, 20, 9, 25),
    "tost_proportions_2indep": lambda: proportion.tost_proportions_2indep(
        5, 20, 9, 25, -0.5, 0.5
    ),
    "confint_proportions_2indep": lambda: proportion.confint_proportions_2indep(
        5, 20, 9, 25
    ),
    "power_proportions_2indep": lambda: proportion.power_proportions_2indep(
        0.2, 0.3, 100
    ),
    # rates
    "test_poisson": lambda: rates.test_poisson(5, 10, value=0.4, method="score"),
    "confint_poisson": lambda: rates.confint_poisson(5, 10, method="score"),
    "test_poisson_2indep": lambda: rates.test_poisson_2indep(5, 10, 9, 12),
    "etest_poisson_2indep": lambda: rates.etest_poisson_2indep(5, 10, 9, 12),
    "tost_poisson_2indep": lambda: rates.tost_poisson_2indep(5, 10, 9, 12, 0.5, 2),
    "power_poisson_ratio_2indep": lambda: rates.power_poisson_ratio_2indep(1, 1.5, 100),
    "power_poisson_diff_2indep": lambda: rates.power_poisson_diff_2indep(1, 0.5, 100),
    # power
    "ttest_power": lambda: power.ttest_power(0.3, 50, 0.05),
    "normal_power": lambda: power.normal_power(0.3, 50, 0.05),
    "ftest_power": lambda: power.ftest_power(0.3, 50, 3, 0.05),
    "TTestIndPower.power": lambda: power.TTestIndPower().power(0.3, 50, 0.05),
    "TTestIndPower.solve_power": lambda: power.TTestIndPower().solve_power(
        0.3, 50, 0.05
    ),
    # oneway and nonparametric
    "anova_oneway": lambda: oneway.anova_oneway(Y, GROUPS),
    "equivalence_oneway": lambda: oneway.equivalence_oneway(Y, 0.5, groups=GROUPS),
    "effectsize_oneway": lambda: oneway.effectsize_oneway([0, 1], [1, 1], [20, 20]),
    "rank_compare_2indep": lambda: nonparametric.rank_compare_2indep(X, Y),
    "RankCompareResult.conf_int": lambda: nonparametric.rank_compare_2indep(
        X, Y
    ).conf_int(),
    "RankCompareResult.tost": lambda: nonparametric.rank_compare_2indep(
        X, Y
    ).tost_prob_superior(0.3, 0.7),
    "cohensd2problarger": lambda: nonparametric.cohensd2problarger(0.5),
    # tables and raters
    "Table2x2.oddsratio_confint": lambda: sms.Table2x2(TABLE).oddsratio_confint(),
    "Table2x2.riskratio_pvalue": lambda: sms.Table2x2(TABLE).riskratio_pvalue(),
    "Table.test_nominal": lambda: sms.Table(TABLE).test_nominal_association(),
    "Table.test_ordinal": lambda: sms.Table(TABLE).test_ordinal_association(),
    "SquareTable.symmetry": lambda: sms.SquareTable(TABLE).symmetry(),
    "SquareTable.homogeneity": lambda: sms.SquareTable(TABLE).homogeneity(),
    "StratifiedTable.test_null_odds": lambda: sms.StratifiedTable(
        TABLES
    ).test_null_odds(),
    "StratifiedTable.riskratio_pooled_confint": lambda: sms.StratifiedTable(
        TABLES
    ).riskratio_pooled_confint(),
    "mcnemar": lambda: sms.mcnemar(TABLE, exact=False),
    "cochrans_q": lambda: sms.cochrans_q(np.column_stack([X > 0, Y > 0, X > Y])),
    "cohens_kappa": lambda: cohens_kappa(TABLE, return_results=False),
    "fleiss_kappa": lambda: fleiss_kappa(np.array([[3, 1], [2, 2], [4, 0]])),
    # regression diagnostics
    "acorr_escanciano_lobato": lambda: sms.acorr_escanciano_lobato(Y),
    "acorr_lm": lambda: sms.acorr_lm(Y, nlags=2, result_object=True),
    "acorr_breusch_godfrey": lambda: sms.acorr_breusch_godfrey(RES, nlags=2, result_object=True),
    "het_breuschpagan": lambda: sms.het_breuschpagan(RES.resid, EXOG),
    "het_white": lambda: sms.het_white(RES.resid, EXOG),
    "het_goldfeldquandt": lambda: sms.het_goldfeldquandt(Y, EXOG, result_object=True),
    "linear_rainbow": lambda: sms.linear_rainbow(RES),
    "spec_white": lambda: sms.spec_white(RES.resid, EXOG),
    "breaks_cusumolsresid": lambda: sms.breaks_cusumolsresid(RES.resid)[:2],
    "compare_cox": lambda: sms.compare_cox(RES, RES2, result_object=True),
    "compare_j": lambda: sms.compare_j(RES, RES2, result_object=True),
    "variance_inflation_factor": lambda: variance_inflation_factor(EXOG, 1),
    # residuals and distributions
    "durbin_watson": lambda: stattools.durbin_watson(Y),
    "jarque_bera": lambda: stattools.jarque_bera(Y),
    "robust_skewness": lambda: stattools.robust_skewness(Y),
    "robust_kurtosis": lambda: stattools.robust_kurtosis(Y),
    "medcouple": lambda: stattools.medcouple(Y),
    "normal_ad": lambda: normal_ad(Y),
    "kstest_fit": lambda: kstest_fit(Y),
    "gof.chisquare": lambda: gof.chisquare([10, 12, 8]),
    "gof.powerdiscrepancy": lambda: gof.powerdiscrepancy([10, 12, 8], [10, 10, 10]),
    "mc2mvsk": lambda: moment_helpers.mc2mvsk((0.1, 1.2, 0.3, 4.0)),
    # other
    "AllPairsResults": lambda: AllPairsResults(np.array([0.1]), [(0, 1)]),
    "combine_effects": lambda: vars(
        combine_effects(np.array([0.1, 0.2, 0.4]), np.array([0.1, 0.2, 0.1]))
    )["q"],
    "effectsize_smd": lambda: effectsize_smd(1.0, 1.0, 20, 0.5, 1.0, 20),
    "distance_statistics": lambda: distance_statistics(X, Y),
    "distance_correlation": lambda: distance_correlation(X, Y),
    "distance_covariance_test": lambda: distance_covariance_test(X, Y, method="asym"),
    "multipletests": lambda: multipletests([0.01, 0.2, 0.03])[2:],
    "noncentrality_t": lambda: effect_size._noncentrality_t(2.0, 20),
    "wald_test_noncent": lambda: contrast.wald_test_noncent(
        [0.1, 0.2, 0.3], np.eye(3), 0, RES
    ),
    "test_mvmean": lambda: multivariate.test_mvmean(X2),
    "test_cov_spherical": lambda: multivariate.test_cov_spherical(np.cov(X2.T), 40),
    "trim_mean": lambda: robust_compare.trim_mean(Y, 0.1),
    "TrimmedMean": lambda: robust_compare.TrimmedMean(Y, 0.1).ttest_mean(),
    "TrimmedMean.std": lambda: robust_compare.TrimmedMean(Y, 0.1).std_mean_trimmed,
    "runstest_1samp": lambda: runs.runstest_1samp(Y),
    "NullDistribution.pdf": lambda: NullDistribution(
        np.random.default_rng(1).normal(size=500)
    ).pdf(0.5),
    "OaxacaBlinder.two_fold": lambda: OaxacaBlinder(
        Y, np.column_stack([EXOG, GROUPS]), 3, hasconst=True
    )
    .two_fold()
    .params,
}


@pytest.mark.parametrize("name", FUNCTIONS)
def test_scalar_results_are_python_scalars(name):
    assert _numpy_scalars(FUNCTIONS[name]()) == []


@pytest.mark.parametrize(
    "func",
    [
        lambda x: power.normal_power(x, 50, 0.05),
        lambda x: proportion.proportion_effectsize(x, 0.5),
        # the two-sided test needs a SciPy whose binomtest accepts arrays
        lambda x: proportion.binom_test(
            np.multiply(x, 20).astype(int), 20, alternative="larger"
        ),
    ],
    ids=["normal_power", "proportion_effectsize", "binom_test"],
)
def test_arrays_and_series_keep_their_type(func):
    # only scalars are converted, also a result with one element is an array
    for values in ([0.25, 0.5], [0.25]):
        res = func(np.array(values))
        assert type(res) is np.ndarray
        assert res.shape == (len(values),)
        assert_equal(np.asarray(func(pd.Series(values))), res)
        assert_equal([func(val) for val in values], res)


def test_trimmed_anova_one_observation_left():
    # the winsorized variance is divided by nobs_reduced - 1 = 0
    with np.errstate(all="ignore"):
        res = oneway.anova_oneway([[1.0, 2, 4], [2.0, 3, 7]], trim_frac=0.34)
    assert is_python_float(res.statistic)


def test_distance_covariance_constant():
    x = np.ones(20)
    with np.errstate(all="ignore"):
        statistic, pvalue, _ = distance_covariance_test(x, Y[:20], method="asym")
    assert is_python_float(statistic)
    assert is_python_float(pvalue)
