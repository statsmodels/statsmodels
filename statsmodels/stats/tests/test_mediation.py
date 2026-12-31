import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import sparse, stats

import statsmodels.api as sm
from statsmodels.formula._manager import FormulaManager
from statsmodels.regression.mixed_linear_model import VCSpec
from statsmodels.regression.process_regression import ProcessMLE
from statsmodels.stats.mediation import Mediation, _resample_exog_vc
from statsmodels.tools.sm_exceptions import ConvergenceWarning

# Estimates with 5000 replications of R mediation, for the framing data of its
# vignette, see results/generate_results_mediation.R
framing_effects = [
    "ACME (control)",
    "ACME (treated)",
    "ADE (control)",
    "ADE (treated)",
    "Total effect",
]
framing_para = [
    0.0826956813784892,
    0.0831323427008358,
    0.01236288857905,
    0.0127995499013966,
    0.0954952312798858,
]
framing_boot = [
    0.0846725979939701,
    0.084957945567234,
    0.0110445378435655,
    0.0113298854168294,
    0.0960024834107995,
]
framing_moderated = [
    0.0725626142850559,
    0.0882502945528866,
    0.229070396970621,
    0.244758077238452,
    0.317320691523508,
]


def _assert_framing_estimates(result, expected):
    # The replications of statsmodels and R differ, so that the estimates agree
    # up to 4 standard errors of the mean of the replications of statsmodels.
    # Those of R are smaller, because it has more replications.
    # Intervals and p-values are compared in test_replications_r.
    draws = np.array(
        [
            result.ACME_ctrl,
            result.ACME_tx,
            result.ADE_ctrl,
            result.ADE_tx,
            result.total_effect,
        ]
    )
    actual = result.summary().loc[framing_effects, "Estimate"]
    atol = 4 * draws.std(1) / np.sqrt(draws.shape[1])
    assert np.all(np.abs(actual - expected) < atol)


@pytest.mark.slow
def test_framing_example():

    cur_dir = Path(__file__).resolve().parent
    data = pd.read_csv(Path(cur_dir).joinpath("results", "framing.csv"))

    mgr = FormulaManager()
    outcome = np.asarray(data["cong_mesg"])
    outcome_exog = mgr.get_matrices("emo + treat + age + educ + gender + income", data)
    outcome_model = sm.GLM(
        outcome,
        outcome_exog,
        family=sm.families.Binomial(link=sm.families.links.Probit()),
    )

    mediator = np.asarray(data["emo"])
    mediator_exog = mgr.get_matrices("treat + age + educ + gender + income", data)
    mediator_model = sm.OLS(mediator, mediator_exog)

    tx_pos = [
        outcome_exog.columns.tolist().index("treat"),
        mediator_exog.columns.tolist().index("treat"),
    ]
    med_pos = outcome_exog.columns.tolist().index("emo")

    med = Mediation(
        outcome_model,
        mediator_model,
        tx_pos,
        med_pos,
        outcome_fit_kwargs={"atol": 1e-11},
    )

    rs = np.random.RandomState(4231)
    para_rslt = med.fit(method="parametric", n_rep=100, rng=rs)
    _assert_framing_estimates(para_rslt, framing_para)

    rs = np.random.RandomState(4231)
    boot_rslt = med.fit(method="boot", n_rep=100, rng=rs)
    _assert_framing_estimates(boot_rslt, framing_boot)


def test_framing_example_moderator():
    # moderation without formulas, generally not useful but test anyway

    cur_dir = Path(__file__).resolve().parent
    data = pd.read_csv(Path(cur_dir).joinpath("results", "framing.csv"))

    mgr = FormulaManager()
    outcome = np.asarray(data["cong_mesg"])
    outcome_exog = mgr.get_matrices("emo + treat + age + educ + gender + income", data)
    outcome_model = sm.GLM(
        outcome,
        outcome_exog,
        family=sm.families.Binomial(link=sm.families.links.Probit()),
    )

    mediator = np.asarray(data["emo"])
    mediator_exog = mgr.get_matrices("treat + age + educ + gender + income", data)
    mediator_model = sm.OLS(mediator, mediator_exog)

    tx_pos = [
        outcome_exog.columns.tolist().index("treat"),
        mediator_exog.columns.tolist().index("treat"),
    ]
    med_pos = outcome_exog.columns.tolist().index("emo")

    ix = (
        outcome_exog.columns.tolist().index("age"),
        mediator_exog.columns.tolist().index("age"),
    )
    moderators = {ix: 20}
    med = Mediation(
        outcome_model, mediator_model, tx_pos, med_pos, moderators=moderators
    )

    # Just a smoke test
    rs = np.random.RandomState(4231)
    med.fit(method="parametric", n_rep=100, rng=rs)


def _make_mediation_example(rs):
    n = 100
    exp = rs.binomial(1, 0.5, size=n)
    med = 0.5 * exp + rs.normal(size=n)
    out = 0.3 * med + 0.2 * exp + rs.normal(size=n)
    df = pd.DataFrame({"exp": exp, "med": med, "out": out})
    outcome_model = sm.OLS.from_formula("out ~ exp + med", df)
    mediator_model = sm.OLS.from_formula("med ~ exp", df)
    return Mediation(outcome_model, mediator_model, "exp", "med")


@pytest.mark.parametrize("method", ["parametric", "boot"])
@pytest.mark.parametrize(
    "rng",
    ["none", "int", "randomstate", "generator"],
)
def test_mediation_fit_rng_types(method, rng):
    # GH: Mediation.fit(method="boot") used to raise AttributeError for
    # int and None rng because the rng was only normalized on the
    # "parametric" code path, not before the bootstrap resampling call.
    med_obj = _make_mediation_example(np.random.RandomState(2394))
    rng = {
        "none": None,
        "int": 0,
        "randomstate": np.random.RandomState(0),
        "generator": np.random.default_rng(0),
    }[rng]

    result = med_obj.fit(method=method, n_rep=5, rng=rng)
    summ = result.summary()
    assert np.all(np.isfinite(np.asarray(summ)))


@pytest.mark.parametrize(
    "method, full",
    [("para", "parametric"), ("param", "parametric"), ("boot", "bootstrap")],
)
def test_mediation_fit_method_abbreviation(method, full):
    # "para" passed the check for the parametric method and fitted the initial
    # models, but the replications compared the name with "parametric" and
    # ran the bootstrap.
    med_obj = _make_mediation_example(np.random.RandomState(7120))
    res = med_obj.fit(method=method, n_rep=10, rng=11)
    res_full = med_obj.fit(method=full, n_rep=10, rng=11)
    # The same computation twice; the parametric and bootstrap methods differ
    # at O(1). Two runs can differ in the last bits (the BLAS of macOS), an
    # absolute error of the order of eps times the size of the effects, so
    # atol is scaled by that size.
    for t in 0, 1:
        for name in "indirect_effects", "direct_effects":
            actual = getattr(res, name)[t]
            desired = getattr(res_full, name)[t]
            atol = 1e-12 * np.abs(desired).max()
            assert_allclose(actual, desired, rtol=1e-10, atol=atol)


def test_bootstrap_wls_weights():
    # Without an interaction, the direct effect is the exposure coefficient
    # of the weighted regression on the resampled rows.
    treatment = np.repeat([0.0, 1.0], 5)
    mediator = np.array([0, 1, 0.5, 2, -1, 1, 1.5, 3, 0, 2])
    x = np.column_stack((np.ones_like(treatment), treatment, mediator))
    y = np.array([1, 3, 1.5, 4, -1, 4, 5, 7, 3, 10])
    weights = np.array([1, 2, 1, 2, 1, 1, 2, 1, 2, 0.1])
    model = Mediation(
        sm.WLS(y, x, weights=weights),
        sm.OLS(mediator, x[:, :2]),
        exposure=(1, 1),
        mediator=2,
    )
    result = model.fit(method="bootstrap", n_rep=1, rng=42)

    # The bootstrap draws the outcome rows first. Solve the weighted
    # least squares problem independently on those rows.
    rows = np.random.default_rng(42).integers(0, len(y), len(y))
    scale = np.sqrt(weights[rows])
    coef = np.linalg.lstsq(x[rows] * scale[:, None], y[rows] * scale, rcond=None)[0]
    assert_allclose(result.ADE_avg[0], coef[1], rtol=1e-12)


@pytest.mark.parametrize("which", ["outcome_model", "mediator_model"])
def test_bootstrap_wls_weights_each_model(which):
    # The outcome model and the mediator model are fit by the same method.
    # Each resamples its weights together with its rows.
    treatment = np.repeat([0.0, 1.0], 5)
    mediator = np.array([0, 1, 0.5, 2, -1, 1, 1.5, 3, 0, 2])
    x = np.column_stack((np.ones_like(treatment), treatment, mediator))
    y = np.array([1, 3, 1.5, 4, -1, 4, 5, 7, 3, 10])
    weights = {
        "outcome_model": np.array([1, 2, 1, 2, 1, 1, 2, 1, 2, 0.1]),
        "mediator_model": np.array([2, 1, 0.5, 1, 3, 1, 0.2, 1, 2, 1]),
    }
    model = Mediation(
        sm.WLS(y, x, weights=weights["outcome_model"]),
        sm.WLS(mediator, x[:, :2], weights=weights["mediator_model"]),
        exposure=(1, 1),
        mediator=2,
    )
    fitted = getattr(model, which)
    result = model._fit_model(fitted, {}, np.random.default_rng(42), boot=True)

    # Solve the weighted least squares problem independently on the rows
    # that the first draw of the generator selects.
    rows = np.random.default_rng(42).integers(0, len(y), len(y))
    scale = np.sqrt(weights[which][rows])
    expected = np.linalg.lstsq(
        fitted.exog[rows] * scale[:, None], fitted.endog[rows] * scale, rcond=None
    )[0]
    assert_allclose(result.params, expected, rtol=1e-10)


@pytest.mark.parametrize("name", ["offset", "freq_weights", "var_weights"])
def test_bootstrap_glm_row_data(name):
    # The offset and the weights are resampled together with the rows.
    treatment = np.repeat([0.0, 1.0], 5)
    mediator = np.array([0, 1, 0.5, 2, -1, 1, 1.5, 3, 0, 2])
    x = np.column_stack((np.ones_like(treatment), treatment, mediator))
    y = np.array([1, 3, 1.5, 4, -1, 4, 5, 7, 3, 10])
    values = np.array([1, 2, 1, 2, 1, 1, 2, 1, 2, 4])
    model = Mediation(
        sm.GLM(y, x, **{name: values}),
        sm.OLS(mediator, x[:, :2]),
        exposure=(1, 1),
        mediator=2,
    )
    result = model.fit(method="bootstrap", n_rep=1, rng=42)

    # The bootstrap draws the outcome rows first. Without an interaction, the
    # direct effect is the exposure coefficient of the least squares problem
    # on those rows.
    rows = np.random.default_rng(42).integers(0, len(y), len(y))
    x, y, values = x[rows], y[rows], values[rows]
    if name == "offset":
        coef = np.linalg.lstsq(x, y - values, rcond=None)[0]
    else:
        scale = np.sqrt(values)
        coef = np.linalg.lstsq(x * scale[:, None], y * scale, rcond=None)[0]
    assert_allclose(result.ADE_avg[0], coef[1], rtol=1e-8)


def test_bootstrap_glm_n_trials():
    # The number of trials of binomial counts is resampled with the rows.
    rs = np.random.default_rng(8723)
    n = 80
    x = np.column_stack((np.ones(n), rs.normal(size=(n, 2))))
    n_trials = rs.integers(1, 30, n)
    successes = rs.binomial(n_trials, 1 / (1 + np.exp(-x @ [0.2, 0.5, 0.3])))
    counts = np.column_stack((successes, n_trials - successes))
    family = sm.families.Binomial()
    model = Mediation(
        sm.GLM(counts, x, family=family),
        sm.OLS(x[:, 2], x[:, :2]),
        exposure=(1, 1),
        mediator=2,
        outcome_predict_kwargs={"which": "linear"},
    )
    result = model.fit(method="bootstrap", n_rep=1, rng=42)

    # The direct effect on the linear predictor is the exposure coefficient.
    rows = np.random.default_rng(42).integers(0, n, n)
    expected = sm.GLM(counts[rows], x[rows], family=family).fit()
    assert_allclose(result.ADE_avg[0], expected.params[1], rtol=1e-8)


@pytest.mark.parametrize("name", ["offset", "weights", "dep_data"])
def test_bootstrap_gee(name):
    # The bootstrap raised a TypeError for a GEE model without weights. The
    # groups, and the optional inputs, are resampled together with the rows.
    rs = np.random.default_rng(8723)
    n_groups = 40
    n = 6 * n_groups
    groups = np.repeat(np.arange(n_groups), 6)
    nested = np.tile(np.repeat([0, 1], 3), n_groups)
    x = np.column_stack((np.ones(n), rs.normal(size=(n, 2))))
    y = x @ [0.0, 0.5, 1.0] + rs.normal(size=n_groups)[groups]
    y += rs.normal(size=(n_groups, 2))[groups, nested] + rs.normal(size=n)
    values = {
        "offset": rs.normal(size=n),
        "weights": rs.integers(1, 5, n),
        "dep_data": nested[:, None],
    }[name]

    def outcome_model(rows):
        cov_struct = sm.cov_struct.Exchangeable()
        if name == "dep_data":
            cov_struct = sm.cov_struct.Nested()
        kwds = {name: values[rows]}
        return sm.GEE(y[rows], x[rows], groups[rows], cov_struct=cov_struct, **kwds)

    model = Mediation(
        outcome_model(np.arange(n)),
        sm.OLS(x[:, 2], x[:, :2]),
        exposure=(1, 1),
        mediator=2,
    )
    result = model.fit(method="bootstrap", n_rep=1, rng=42)

    rows = np.random.default_rng(42).integers(0, n, n)
    expected = outcome_model(rows).fit()
    assert_allclose(result.ADE_avg[0], expected.params[1], rtol=1e-8)


@pytest.mark.parametrize("name", ["exog_scale", "exog_smooth", "exog_noise"])
def test_bootstrap_process_mle(name):
    # The design matrices of the covariance are resampled with the rows. With
    # repeated time points in a group the full fit often raises a LinAlgError, so
    # this compares a single step from the same parameters.
    rs = np.random.default_rng(8723)
    n_groups = 30
    n = 4 * n_groups
    groups = np.repeat(np.arange(n_groups), 4)
    time = rs.uniform(0, 3, n)
    x = np.column_stack((np.ones(n), rs.normal(size=(n, 2))))
    y = x @ [0.0, 0.5, 1.0] + rs.normal(size=n)
    designs = {
        key: np.ones((n, 1)) for key in ("exog_scale", "exog_smooth", "exog_noise")
    }
    designs[name] = np.column_stack((np.ones(n), rs.normal(size=n)))

    def outcome_model(rows):
        kwds = {key: value[rows] for key, value in designs.items()}
        return ProcessMLE(y[rows], x[rows], time=time[rows], groups=groups[rows], **kwds)

    start_params = np.array([0.0, 0.4, 0.8, 0.1, 0.1, 0.1, 0.1])
    fit_kwargs = {"start_params": start_params, "method": "bfgs", "maxiter": 1}
    model = Mediation(
        outcome_model(np.arange(n)),
        sm.OLS(x[:, 2], x[:, :2]),
        exposure=(1, 1),
        mediator=2,
        outcome_fit_kwargs=fit_kwargs,
    )
    with pytest.warns(ConvergenceWarning):
        result = model.fit(method="bootstrap", n_rep=1, rng=42)

    rows = np.random.default_rng(42).integers(0, n, n)
    with pytest.warns(ConvergenceWarning):
        expected = outcome_model(rows).fit(**fit_kwargs)
    assert_allclose(result.ADE_avg[0], expected.params[1], rtol=1e-8)


def _mixedlm_data(n_groups, n_rows):
    # half of the rows of each group belong to each of its two clusters
    rs = np.random.default_rng(8723)
    groups = np.repeat(np.arange(n_groups), n_rows)
    cl = np.tile(np.repeat([0, 1], n_rows // 2), n_groups)
    treat = rs.standard_normal(len(groups))
    med = 0.7 * treat + rs.standard_normal(len(groups))
    slope = 0.5 + rs.standard_normal(n_groups)[groups]
    y = med + slope * treat + 2 * rs.standard_normal(n_groups)[groups]
    y += rs.standard_normal((n_groups, 2))[groups, cl]
    y += 0.5 * rs.standard_normal(len(groups))
    df = pd.DataFrame({"y": y, "treat": treat, "med": med, "g": groups, "cl": cl})
    # shuffled, the rows of a group are not next to each other
    return df.sample(frac=1, random_state=0).reset_index(drop=True)


@pytest.mark.parametrize("n_groups, n_rows", [(25, 8), (30, 2)])
@pytest.mark.parametrize(
    "kwds",
    [
        {},
        {"re_formula": "~treat"},
        {"vc_formula": {"cl": "0 + C(cl)"}},
        {"vc_formula": {"cl": "0 + C(cl)"}, "use_sparse": True},
    ],
    ids=["intercept", "slope", "vc", "sparse_vc"],
)
@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.ConvergenceWarning")
def test_bootstrap_mixedlm_groups(kwds, n_groups, n_rows):
    # The groups, the random effects design and the variance components are
    # resampled with the rows.
    df = _mixedlm_data(n_groups, n_rows)

    def outcome_model(data):
        return sm.MixedLM.from_formula("y ~ treat + med", data, groups="g", **kwds)

    mediator_model = sm.OLS.from_formula("med ~ treat", df)
    model = Mediation(outcome_model(df), mediator_model, "treat", "med")
    result = model.fit(method="bootstrap", n_rep=1, rng=42)

    rows = np.random.default_rng(42).integers(0, len(df), len(df))
    # with 2 rows in each group, some groups are not drawn at all
    assert (df["g"].iloc[rows].nunique() < n_groups) == (n_rows == 2)
    expected = outcome_model(df.iloc[rows].reset_index(drop=True)).fit()
    # Rounding changes where the optimizer stops, which moves the estimate by up
    # to 2e-5 with 2 rows in each group. Inputs that are not resampled change it
    # by 0.2 or more.
    assert_allclose(result.ADE_avg[0], expected.params["treat"], rtol=1e-3)


@pytest.mark.parametrize("sparse_type", [None, sparse.csr_array, sparse.bsr_array])
def test_resample_exog_vc(sparse_type):
    # The matrices and their column names belong to the groups that were drawn.
    # BSR arrays are valid design matrices, but cannot be indexed by row.
    df = _mixedlm_data(30, 2)
    # different cluster names in each group
    df["cl"] += 2 * df["g"]
    vc_formula = {"cl": "0 + C(cl)"}
    model = sm.MixedLM.from_formula("y ~ treat", df, groups="g", vc_formula=vc_formula)
    if sparse_type is not None:
        vc = model.exog_vc
        mats = [[sparse_type(mat) for mat in vc.mats[0]]]
        vc = VCSpec(vc.names, vc.colnames, mats)
        model = sm.MixedLM(df["y"], model.exog, groups=df["g"], exog_vc=vc)
    rows = np.random.default_rng(42).integers(0, len(df), len(df))
    vc = _resample_exog_vc(model, rows)
    drawn = df.iloc[rows]
    labels = np.unique(drawn["g"])
    assert len(labels) < 30
    assert vc.names == ["cl"]
    assert len(vc.mats[0]) == len(vc.colnames[0]) == len(labels)
    for label, mat, names in zip(labels, vc.mats[0], vc.colnames[0], strict=True):
        clusters = [2 * label, 2 * label + 1]
        assert names == [f"C(cl)[{cl}]" for cl in clusters]
        cl = drawn["cl"][drawn["g"] == label].to_numpy()
        mat = mat if sparse_type is None else mat.toarray()
        assert_equal(mat, cl[:, None] == clusters)


@pytest.mark.parametrize("n_groups, n_rows", [(25, 8), (30, 2)])
@pytest.mark.parametrize(
    "kwds",
    [
        {},
        {"re_formula": "~treat"},
        {"vc_formula": {"cl": "0 + C(cl)"}},
        {"vc_formula": {"cl": "0 + C(cl)"}, "use_sparse": True},
    ],
    ids=["intercept", "slope", "vc", "sparse_vc"],
)
def test_bootstrap_mixedlm_fixed_variances(kwds, n_groups, n_rows):
    # Without the optimization, the fixed effects are the GLS estimates at the
    # starting values of the variances. They depend on all resampled inputs, but not
    # on where an optimizer stops: with 2 rows in each group, many groups only have
    # copies of one row, and the likelihood with a random slope has no maximum.
    df = _mixedlm_data(n_groups, n_rows)
    fit_kwargs = {"do_cg": False}

    def outcome_model(data):
        return sm.MixedLM.from_formula("y ~ treat + med", data, groups="g", **kwds)

    model = Mediation(
        outcome_model(df),
        sm.OLS.from_formula("med ~ treat", df),
        "treat",
        "med",
        outcome_fit_kwargs=fit_kwargs,
    )
    result = model.fit(method="bootstrap", n_rep=1, rng=42)

    rows = np.random.default_rng(42).integers(0, len(df), len(df))
    expected = outcome_model(df.iloc[rows].reset_index(drop=True)).fit(**fit_kwargs)
    assert_allclose(result.ADE_avg[0], expected.params["treat"], rtol=1e-8)


def test_bootstrap_phreg():
    # The bootstrap raised a TypeError for a PHReg model without weights. The
    # status has to be resampled together with the rows.
    rs = np.random.default_rng(8723)
    n = 60
    x = rs.normal(size=(n, 2))
    time = rs.exponential(size=n)
    status = rs.integers(0, 2, n)
    model = Mediation(
        sm.PHReg(time, x, status=status),
        sm.OLS(x[:, 1], x[:, :1]),
        exposure=(0, 0),
        mediator=1,
        outcome_predict_kwargs={"pred_only": True},
    )
    result = model.fit(method="bootstrap", n_rep=1, rng=42)

    # The predictions are log hazard ratios, so the direct effect is the
    # coefficient of the exposure.
    rows = np.random.default_rng(42).integers(0, n, n)
    expected = sm.PHReg(time[rows], x[rows], status=status[rows]).fit()
    assert_allclose(result.ADE_avg[0], expected.params[0], rtol=1e-8)


def test_mediation_boot_rng_reproducible_and_varies():
    # An int/array seed should behave like check_random_state everywhere
    # else in statsmodels: reproducible across calls, and each of the
    # n_rep replications should use a distinct draw (not be a chain of
    # freshly re-seeded, identical replications).
    med_obj = _make_mediation_example(np.random.RandomState(8213))

    res1 = med_obj.fit(method="boot", n_rep=10, rng=0)
    res2 = med_obj.fit(method="boot", n_rep=10, rng=0)
    assert_allclose(np.asarray(res1.summary()), np.asarray(res2.summary()))

    indirect = np.asarray(res1.indirect_effects)
    # Successive bootstrap replications must not all be identical.
    assert not np.allclose(indirect[0][:, 0], indirect[0][:, 1])

    indirect = np.asarray(res1.indirect_effects)
    # Successive bootstrap replications must not all be identical.
    assert not np.allclose(indirect[0][:, 0], indirect[0][:, 1])


def test_mediator_name_from_formula():
    # mediator=None takes the name from the left side of the formula of the
    # mediator model; the analysis is the one with the name given.
    rs = np.random.RandomState(5823)
    n = 80
    exp = rs.binomial(1, 0.5, size=n)
    med = 0.5 * exp + rs.normal(size=n)
    out = 0.3 * med + 0.2 * exp + rs.normal(size=n)
    df = pd.DataFrame({"exp": exp, "med": med, "out": out})
    outcome_model = sm.OLS.from_formula("out ~ exp + med", df)
    mediator_model = sm.OLS.from_formula("med ~ exp", df)

    med_guessed = Mediation(outcome_model, mediator_model, "exp")
    med_named = Mediation(outcome_model, mediator_model, "exp", "med")
    assert med_guessed.mediator == "med"
    assert med_guessed._med_pos_outcome == med_named._med_pos_outcome == 2
    smry_guessed = med_guessed.fit(n_rep=20, rng=31).summary()
    smry_named = med_named.fit(n_rep=20, rng=31).summary()
    assert_allclose(smry_guessed.to_numpy(), smry_named.to_numpy(), rtol=1e-13)

    # without a formula the name cannot be inferred
    outcome_model = sm.OLS(out, sm.add_constant(np.column_stack([exp, med])))
    mediator_model = sm.OLS(med, sm.add_constant(exp))
    with pytest.raises(ValueError, match="cannot infer mediator name"):
        Mediation(outcome_model, mediator_model, (1, 1))


def test_mediation_fit_unknown_method_raises():
    med_obj = _make_mediation_example(np.random.RandomState(2394))
    with pytest.raises(ValueError, match="method must be either"):
        med_obj.fit(method="delta", n_rep=5, rng=0)


@pytest.mark.slow
def test_framing_example_formula():

    cur_dir = Path(__file__).resolve().parent
    data = pd.read_csv(Path(cur_dir).joinpath("results", "framing.csv"))

    outcome_model = sm.GLM.from_formula(
        "cong_mesg ~ emo + treat + age + educ + gender + income",
        data,
        family=sm.families.Binomial(link=sm.families.links.Probit()),
    )

    mediator_model = sm.OLS.from_formula(
        "emo ~ treat + age + educ + gender + income", data
    )
    med = Mediation(
        outcome_model,
        mediator_model,
        "treat",
        "emo",
        outcome_fit_kwargs={"atol": 1e-11},
    )

    rs = np.random.RandomState(4231)
    med_rslt = med.fit(method="boot", n_rep=100, rng=rs)
    _assert_framing_estimates(med_rslt, framing_boot)

    rs = np.random.RandomState(4231)
    med_rslt = med.fit(method="parametric", n_rep=100, rng=rs)
    _assert_framing_estimates(med_rslt, framing_para)


@pytest.mark.slow
def test_framing_example_moderator_formula():

    cur_dir = Path(__file__).resolve().parent
    data = pd.read_csv(Path(cur_dir).joinpath("results", "framing.csv"))

    outcome_model = sm.GLM.from_formula(
        "cong_mesg ~ emo + treat*age + emo*age + educ + gender + income",
        data,
        family=sm.families.Binomial(link=sm.families.links.Probit()),
    )

    mediator_model = sm.OLS.from_formula(
        "emo ~ treat*age + educ + gender + income", data
    )
    moderators = {"age": 20}
    med = Mediation(
        outcome_model, mediator_model, "treat", "emo", moderators=moderators
    )

    rs = np.random.RandomState(4231)
    med_rslt = med.fit(method="parametric", n_rep=100, rng=rs)
    _assert_framing_estimates(med_rslt, framing_moderated)


@pytest.mark.parametrize("method", ["parametric", "bootstrap"])
@pytest.mark.parametrize("family", ["binomial", "poisson"])
def test_discrete_mediator_model(method, family):
    # Logit and Poisson mediator models raised TypeError: their
    # get_distribution has no scale parameter. They are the GLM Binomial and
    # Poisson models with the same estimates, so with the same draws the
    # analysis is the one with the GLM mediator model.
    rs = np.random.RandomState(3108)
    n = 200
    exp = rs.binomial(1, 0.5, size=n)
    if family == "binomial":
        med = rs.binomial(1, 1 / (1 + np.exp(0.3 - 0.9 * exp)))
        discrete, glm_family = sm.Logit, sm.families.Binomial()
    else:
        med = rs.poisson(np.exp(0.2 + 0.5 * exp))
        discrete, glm_family = sm.Poisson, sm.families.Poisson()
    out = 0.5 * med + 0.3 * exp + rs.normal(size=n)
    df = pd.DataFrame({"exp": exp, "med": med, "out": out})
    outcome_model = sm.OLS.from_formula("out ~ exp + med", df)

    mediator_model = discrete.from_formula("med ~ exp", df)
    med_discrete = Mediation(
        outcome_model, mediator_model, "exp", "med", mediator_fit_kwargs={"disp": 0}
    )
    res = med_discrete.fit(method=method, n_rep=30, rng=4)
    mediator_model = sm.GLM.from_formula("med ~ exp", df, family=glm_family)
    res_glm = Mediation(outcome_model, mediator_model, "exp", "med").fit(
        method=method, n_rep=30, rng=4
    )
    # atol: some p-values are zero
    assert_allclose(
        res.summary().to_numpy(), res_glm.summary().to_numpy(), rtol=1e-8, atol=1e-12
    )


def test_mixedlm():
    # in linear models without interaction the mediation effect is the product
    # of the coefficients and the direct effect is the coefficient of x
    rs = np.random.default_rng(3424)
    n_groups = 50
    groups = np.repeat(np.arange(n_groups), 3)
    x = rs.standard_normal(n_groups)[groups]
    med = 0.7 * (x + rs.standard_normal(n_groups)[groups])
    med += 0.2 * rs.standard_normal(len(x))
    y = med + 0.5 * x + 0.5 * rs.standard_normal(n_groups)[groups]
    y += 0.3 * rs.standard_normal(len(x))
    df = pd.DataFrame({"y": y, "x": x, "med": med, "id": groups})

    mediator_model = sm.MixedLM.from_formula("med ~ x", groups="id", data=df)
    outcome_model = sm.MixedLM.from_formula("y ~ med + x", groups="id", data=df)
    med = Mediation(outcome_model, mediator_model, "x", "med")
    res = med.fit(n_rep=50, rng=383628).summary()["Estimate"]

    params_om = outcome_model.fit().params
    acme = mediator_model.fit().params["x"] * params_om["med"]
    assert_allclose(res["ACME (average)"], acme, atol=0.05)
    assert_allclose(res["ADE (average)"], params_om["x"], atol=0.05)
    assert_allclose(res["Total effect"], acme + params_om["x"], atol=0.05)


def test_surv():

    rs = np.random.RandomState(2341)

    n = 1000

    # Generate exposures
    exp = rs.normal(size=n)

    # Generate mediators
    mn = np.exp(exp)
    mtime0 = -mn * np.log(rs.uniform(size=n))
    ctime = -2 * mn * np.log(rs.uniform(size=n))
    mstatus = (ctime >= mtime0).astype(int)
    mtime = np.where(mtime0 <= ctime, mtime0, ctime)

    for mt in "full", "partial", "no":

        # Outcome
        if mt == "full":
            lp = 0.5 * mtime0
        elif mt == "partial":
            lp = exp + mtime0
        else:
            lp = exp

        # Generate outcomes
        mn = np.exp(-lp)
        ytime0 = -mn * np.log(rs.uniform(size=n))
        ctime = -2 * mn * np.log(rs.uniform(size=n))
        ystatus = (ctime >= ytime0).astype(int)
        ytime = np.where(ytime0 <= ctime, ytime0, ctime)

        df = pd.DataFrame(
            {
                "ytime": ytime,
                "ystatus": ystatus,
                "mtime": mtime,
                "mstatus": mstatus,
                "exp": exp,
            }
        )

        fml = "ytime ~ exp + mtime"
        outcome_model = sm.PHReg.from_formula(fml, status="ystatus", data=df)
        fml = "mtime ~ exp"
        mediator_model = sm.PHReg.from_formula(fml, status="mstatus", data=df)

        med = Mediation(
            outcome_model,
            mediator_model,
            "exp",
            "mtime",
            outcome_predict_kwargs={"pred_only": True},
            outcome_fit_kwargs={"method": "lbfgs"},
            mediator_fit_kwargs={"method": "lbfgs"},
        )
        med_result = med.fit(n_rep=2, rng=rs)
        dr = med_result.summary()
        pm = dr.loc["Prop. mediated (average)", "Estimate"]
        if mt == "no":
            assert_allclose(pm, 0, atol=0.1, rtol=0.1)
        elif mt == "full":
            assert_allclose(pm, 1, atol=0.1, rtol=0.1)
        else:
            assert_allclose(pm, 0.5, atol=0.1, rtol=0.1)


# R mediation 4.5.1 and regmedint 1.0.2, see results/generate_results_mediation.R
# (interactions last, as in the coefficients of R)
_R_MODELS = {
    "linear": ("y ~ treat + m + x + treat:m", "m ~ treat + x"),
    "probit": ("ybin ~ treat + m + x", "m ~ treat + x"),
    "moderated": ("y ~ treat + x + m + treat:x + x:m", "m ~ treat*x"),
}


class _ReplayR(np.random.RandomState):
    # returns the random numbers that R used, in the order of Mediation.fit
    def __init__(self, params=(), rows=(), normal=()):
        super().__init__(0)
        self._params, self._rows = iter(params), iter(rows)
        self._normal = iter(normal)

    def multivariate_normal(self, *args, **kwargs):
        return next(self._params)

    def randint(self, *args, **kwargs):
        return next(self._rows)

    def uniform(self, *args, **kwargs):
        # Mediation.fit draws the mediator from its quantile function
        return stats.norm.cdf(next(self._normal))


def _r_mediation(name):
    path = Path(__file__).parent / "results" / "mediation_r.json"
    with path.open(encoding="utf-8") as fd:
        res = json.load(fd)
    data = pd.DataFrame(res["data"])
    outcome_formula, mediator_formula = _R_MODELS[name.split("_")[0]]
    if outcome_formula.startswith("ybin"):
        family = sm.families.Binomial(sm.families.links.Probit())
        outcome_model = sm.GLM.from_formula(outcome_formula, data, family=family)
        fit_kwargs = {"tol": 1e-14, "tol_criterion": "params"}
    else:
        outcome_model = sm.OLS.from_formula(outcome_formula, data)
        fit_kwargs = {}
    med = Mediation(
        outcome_model,
        sm.OLS.from_formula(mediator_formula, data),
        "treat",
        "m",
        moderators={"x": 1} if name == "moderated" else None,
        outcome_fit_kwargs=fit_kwargs,
    )
    return med, res


@pytest.mark.parametrize(
    "name", ["linear", "linear_boot", "probit", "probit_boot", "moderated"]
)
def test_replications_r(name):
    # The random numbers of R give the effects of R for each replication, and so
    # the same summary. The rtol is for a direct effect that is close to zero.
    med, res = _r_mediation(name)
    res = res[name]
    boot = name.endswith("boot")
    draws = {}
    if boot:
        # R refits both models to the same rows; Mediation.fit draws the rows of
        # the outcome model and those of the mediator model
        draws["rows"] = np.repeat(np.array(res["rows"]), 2, axis=0)
    else:
        params = zip(res["params_y"], res["params_m"], strict=True)
        draws["params"] = [np.array(p) for pair in params for p in pair]
    draws["normal"] = np.array(res["error"])
    n_rep = len(res["d0"])
    result = med.fit(
        method="bootstrap" if boot else "parametric", n_rep=n_rep, rng=_ReplayR(**draws)
    )
    assert_allclose(result.ACME_ctrl, res["d0"], rtol=1e-7)
    assert_allclose(result.ACME_tx, res["d1"], rtol=1e-7)
    assert_allclose(result.ADE_ctrl, res["z0"], rtol=1e-7)
    assert_allclose(result.ADE_tx, res["z1"], rtol=1e-7)

    # The rows of the summary are in the order of the R results
    for alpha, ci in [(0.05, "ci95"), (0.1, "ci90")]:
        smry = result.summary(alpha=alpha)
        assert_allclose(smry.iloc[:, 1:3], res[ci], rtol=1e-7)
    assert_allclose(smry["P-value"], res["pvalue"], rtol=1e-12)
    if not boot:
        # For the bootstrap, R has the estimates of the original sample. The
        # last row, the average proportion, is the mean of two medians in R and
        # the median of the mean in statsmodels.
        assert_allclose(smry["Estimate"].iloc[:-1], res["point"][:-1], rtol=1e-7)


def test_linear_closed_form():
    # With the estimated parameters and without simulation error, the effects of
    # linear models with an interaction are the natural effects of R regmedint
    # at the mean of the covariate.
    med, res = _r_mediation("linear")
    outcome = med.outcome_model.fit().params
    mediator = med.mediator_model.fit().params
    zeros = np.zeros(len(res["data"]["y"]))
    rng = _ReplayR(params=[outcome.to_numpy(), mediator.to_numpy()], normal=[zeros])
    result = med.fit(n_rep=1, rng=rng)
    closed = {key: value[0] for key, value in res["closed"].items()}
    assert_allclose(result.ACME_ctrl[0], closed["pnie"], rtol=1e-10)
    assert_allclose(result.ACME_tx[0], closed["tnie"], rtol=1e-10)
    assert_allclose(result.ADE_ctrl[0], closed["pnde"], rtol=1e-10)
    assert_allclose(result.ADE_tx[0], closed["tnde"], rtol=1e-10)
    assert_allclose(result.total_effect[0], closed["te"], rtol=1e-10)
    # the products of the coefficients
    assert_allclose(closed["pnie"], mediator["treat"] * outcome["m"], rtol=1e-10)


@pytest.mark.parametrize("method", ["parametric", "bootstrap"])
def test_mediated_effect_std_continuous_exposure(method):
    # The effect of one unit of an exposure with a large spread. With independent
    # draws of the mediator for the two values of the exposure, the standard
    # deviation of the replications was 10 times that of the delta method.
    rs = np.random.default_rng(0)
    n = 500
    age = rs.normal(40, 12, n)
    m = 0.05 * age + rs.normal(size=n)
    y = 0.5 * m + 0.01 * age + rs.normal(size=n)
    x = np.column_stack([np.ones(n), age, m])
    outcome_model, mediator_model = sm.OLS(y, x), sm.OLS(m, x[:, :2])
    med = Mediation(outcome_model, mediator_model, (1, 1), 2)
    res = med.fit(method=method, n_rep=500, rng=1)

    # The effect is the product of two independent coefficients
    outcome, mediator = outcome_model.fit(), mediator_model.fit()
    a, b = mediator.params[1], outcome.params[2]
    std = np.sqrt((a * outcome.bse[2]) ** 2 + (b * mediator.bse[1]) ** 2)
    # 500 replications have a relative standard error of 3%
    assert_allclose(res.ACME_avg.std(), std, rtol=0.12)
    total_std = sm.OLS(y, x[:, :2]).fit().bse[1]
    assert_allclose(res.total_effect.std(), total_std, rtol=0.12)


@pytest.mark.parametrize("method", ["parametric", "bootstrap"])
@pytest.mark.parametrize("kind", ["ols", "mixedlm", "binomial", "poisson", "phreg"])
def test_mediator_draws_shared(kind, method):
    # The mediator has the same random numbers with and without the exposure, so
    # that in each replication the exposure moves the mediator of all observations
    # in the same direction, and that of a linear model by the same amount.
    rs = np.random.default_rng(6217)
    n = 120
    x = np.column_stack([np.ones(n), rs.integers(0, 2, n)])
    groups = np.repeat(np.arange(n // 4), 4)
    lin_pred = 0.8 * x[:, 1] - 0.4
    if kind == "ols":
        m = lin_pred + rs.normal(size=n)
        mediator_model = sm.OLS(m, x)
    elif kind == "mixedlm":
        m = lin_pred + rs.normal(size=n // 4)[groups] + rs.normal(size=n)
        mediator_model = sm.MixedLM(m, x, groups=groups)
    elif kind == "binomial":
        m = rs.binomial(1, 1 / (1 + np.exp(-lin_pred)))
        mediator_model = sm.GLM(m, x, family=sm.families.Binomial())
    elif kind == "poisson":
        m = rs.poisson(np.exp(lin_pred))
        mediator_model = sm.GLM(m, x, family=sm.families.Poisson())
    else:
        m = rs.exponential(np.exp(-lin_pred))
        mediator_model = sm.PHReg(m, x[:, 1:])
    y = m + 0.5 * x[:, 1] + rs.normal(size=n)
    exposure = (1, 0) if kind == "phreg" else (1, 1)
    outcome_model = sm.OLS(y, np.column_stack([x, m]))
    med = Mediation(outcome_model, mediator_model, exposure, 2)
    res = med.fit(method=method, n_rep=10, rng=3)
    for effects in res.indirect_effects:
        assert np.ptp(effects.mean(0)) > 0
        if kind in ("ols", "mixedlm"):
            assert_allclose(effects, np.tile(effects[0], (n, 1)), rtol=1e-8)
        else:
            assert np.all((effects.min(0) >= 0) | (effects.max(0) <= 0))


def test_formula_missing_exposure():
    # The models are fit without the rows that have no exposure. The effects are
    # evaluated for all rows, because the exposure is set to 0 and 1.
    rs = np.random.default_rng(5823)
    n = 80
    df = pd.DataFrame({"exp": rs.integers(0, 2, n).astype(float)})
    df["med"] = 0.5 * df["exp"] + rs.normal(size=n)
    df["out"] = 0.3 * df["med"] + 0.2 * df["exp"] + rs.normal(size=n)
    df.loc[[3, 40], "exp"] = np.nan
    outcome_model = sm.OLS.from_formula("out ~ exp + med", df)
    mediator_model = sm.OLS.from_formula("med ~ exp", df)
    assert mediator_model.exog.shape[0] == n - 2
    res = Mediation(outcome_model, mediator_model, "exp", "med").fit(n_rep=5, rng=0)
    assert res.indirect_effects[0].shape == (n, 5)
    assert np.all(np.isfinite(res.summary().to_numpy()))
