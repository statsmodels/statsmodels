from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

import statsmodels.api as sm
from statsmodels.formula._manager import FormulaManager
from statsmodels.stats.mediation import Mediation

# Compare to mediation R package vignette
df = [
    ["index", "Estimate", "Lower CI bound", "Upper CI bound", "P-value"],
    ["ACME (control)", 0.085106, 0.029938, 0.141525, 0.00],
    ["ACME (treated)", 0.085674, 0.031089, 0.147762, 0.00],
    ["ADE (control)", 0.016938, -0.129157, 0.121945, 0.66],
    ["ADE (treated)", 0.017506, -0.139649, 0.130030, 0.66],
    ["Total effect", 0.102612, -0.036749, 0.227213, 0.20],
    ["Prop. mediated (control)", 0.698070, -6.901715, 2.725978, 0.20],
    ["Prop. mediated (treated)", 0.718648, -6.145419, 2.510750, 0.20],
    ["ACME (average)", 0.085390, 0.030272, 0.144768, 0.00],
    ["ADE (average)", 0.017222, -0.134465, 0.125987, 0.66],
    ["Prop. mediated (average)", 0.710900, -6.523567, 2.618364, 0.20],
]
framing_boot_4231 = pd.DataFrame(df[1:], columns=df[0]).set_index("index")

# Compare to mediation R package vignette
df = [
    ["index", "Estimate", "Lower CI bound", "Upper CI bound", "P-value"],
    ["ACME (control)", 0.075529, 0.024995, 0.132408, 0.00],
    ["ACME (treated)", 0.076348, 0.027475, 0.130138, 0.00],
    ["ADE (control)", 0.021389, -0.094323, 0.139148, 0.68],
    ["ADE (treated)", 0.022207, -0.101239, 0.145740, 0.68],
    ["Total effect", 0.097736, -0.025384, 0.225386, 0.16],
    ["Prop. mediated (control)", 0.656820, -3.664956, 4.845269, 0.16],
    ["Prop. mediated (treated)", 0.687690, -3.449415, 4.469289, 0.16],
    ["ACME (average)", 0.075938, 0.026109, 0.129450, 0.00],
    ["ADE (average)", 0.021798, -0.097781, 0.142444, 0.68],
    ["Prop. mediated (average)", 0.669659, -3.557185, 4.657279, 0.16],
]
framing_para_4231 = pd.DataFrame(df[1:], columns=df[0]).set_index("index")


df = [
    ["index", "Estimate", "Lower CI bound", "Upper CI bound", "P-value"],
    ["ACME (control)", 0.065989, 0.003366, 0.152261, 0.04],
    ["ACME (treated)", 0.081424, 0.008888, 0.199853, 0.04],
    ["ADE (control)", 0.240392, -0.026286, 0.470918, 0.08],
    ["ADE (treated)", 0.255827, -0.030681, 0.491535, 0.08],
    ["Total effect", 0.321816, 0.037238, 0.549530, 0.00],
    ["Prop. mediated (control)", 0.196935, 0.015232, 1.864804, 0.04],
    ["Prop. mediated (treated)", 0.248896, 0.032229, 1.738846, 0.04],
    ["ACME (average)", 0.073707, 0.006883, 0.169923, 0.04],
    ["ADE (average)", 0.248109, -0.028483, 0.478978, 0.08],
    ["Prop. mediated (average)", 0.226799, 0.028865, 1.801825, 0.04],
]
framing_moderated_4231 = pd.DataFrame(df[1:], columns=df[0]).set_index("index")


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
    diff = np.asarray(para_rslt.summary() - framing_para_4231)
    assert_allclose(diff, 0, atol=1e-6)

    rs = np.random.RandomState(4231)
    boot_rslt = med.fit(method="boot", n_rep=100, rng=rs)
    diff = np.asarray(boot_rslt.summary() - framing_boot_4231)
    assert_allclose(diff, 0, atol=1e-6)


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
    diff = np.asarray(med_rslt.summary() - framing_boot_4231)
    assert_allclose(diff, 0, atol=1e-6)

    rs = np.random.RandomState(4231)
    med_rslt = med.fit(method="parametric", n_rep=100, rng=rs)
    diff = np.asarray(med_rslt.summary() - framing_para_4231)
    assert_allclose(diff, 0, atol=1e-6)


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
    diff = np.asarray(med_rslt.summary() - framing_moderated_4231)
    assert_allclose(diff, 0, atol=1e-6)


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


def t_est_mixedlm():

    # check backwards compat of np.random
    rs = np.random.RandomState(3424)
    mn = rs.randn(5)
    c = 1e-4 * (rs.rand(5, 5) - 0.5)
    cov = np.eye(5) + c + c.T
    rvs = rs.multivariate_normal(mn, cov)
    rvs1 = [0.3357151, 1.26183927, 1.22539916, 0.85838887, -0.0493799]
    assert_allclose(rvs, rvs1, atol=1e-7)

    rs = np.random.RandomState(3424)

    n = 200

    # The exposure (not time varying)
    x = rs.normal(size=n)
    xv = np.outer(x, np.ones(3))

    # The mediator (with random intercept)
    mx = np.asarray([4.0, 4, 1])
    mx /= np.sqrt(np.sum(mx**2))
    med = mx[0] * np.outer(x, np.ones(3))
    med += mx[1] * np.outer(rs.normal(size=n), np.ones(3))
    med += mx[2] * rs.normal(size=(n, 3))

    # The outcome (exposure and mediator effects)
    ey = np.outer(x, np.r_[0, 0.5, 1]) + med

    # Random structure of the outcome (random intercept and slope)
    ex = np.asarray([5.0, 2, 2])
    ex /= np.sqrt(np.sum(ex**2))
    e = ex[0] * np.outer(rs.normal(size=n), np.ones(3))
    e += ex[1] * np.outer(rs.normal(size=n), np.r_[-1, 0, 1])
    e += ex[2] * rs.normal(size=(n, 3))
    y = ey + e

    # Group membership
    idx = np.outer(np.arange(n), np.ones(3))

    # Time
    tim = np.outer(np.ones(n), np.r_[-1, 0, 1])

    df = pd.DataFrame(
        {
            "y": y.flatten(),
            "x": xv.flatten(),
            "id": idx.flatten(),
            "time": tim.flatten(),
            "med": med.flatten(),
        }
    )

    # check data is unchanged, regression numbers
    dmean = [-0.13643661, -0.14266871, 99.5, 0.0, -0.15102166]
    assert_allclose(np.asarray(df.mean()), dmean, atol=1e-7)

    mediator_model = sm.MixedLM.from_formula("med ~ x", groups="id", data=df)
    outcome_model = sm.MixedLM.from_formula("y ~ med + x", groups="id", data=df)
    me = Mediation(outcome_model, mediator_model, "x", "med")
    rs = np.random.RandomState(383628)
    mr = me.fit(n_rep=100, rng=rs)
    st = mr.summary()

    # check model results unchanged, regression numbers
    params_om = me.outcome_model.fit().params.to_numpy()
    p_om = [0.08118371, 0.96107436, 0.50801102, 1.22452252]
    assert_allclose(params_om, p_om, atol=1e-7)
    params_mm = me.mediator_model.fit().params.to_numpy()
    p_mm = [-0.0547506, 0.67478745, 17.03184275]
    assert_allclose(params_mm, p_mm, atol=1e-7)

    # more regression numbers
    res_summ = np.array(
        [
            [0.64539794, 0.57652012, 0.71427576, 0.0],
            [0.64539794, 0.57652012, 0.71427576, 0.0],
            [0.59401941, 0.56963807, 0.61840074, 0.0],
            [0.59401941, 0.56963807, 0.61840074, 0.0],
            [1.23941735, 1.14615820, 1.33267651, 0.0],
            [0.51935169, 0.50285723, 0.53584615, 0.0],
            [0.51935169, 0.50285723, 0.53584615, 0.0],
            [0.64539794, 0.57652012, 0.71427576, 0.0],
            [0.59401941, 0.56963807, 0.61840074, 0.0],
            [0.51935169, 0.50285723, 0.53584615, 0.0],
        ]
    )

    assert_allclose(st.to_numpy(), res_summ, rtol=0.15)
    assert_allclose(st.iloc[-1, 0], 0.56, rtol=1e-2, atol=1e-2)

    pm = st.loc["Prop. mediated (average)", "Estimate"]
    assert_allclose(pm, 0.56, rtol=1e-2, atol=1e-2)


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
