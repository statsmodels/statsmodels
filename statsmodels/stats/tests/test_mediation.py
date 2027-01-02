from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import sparse

import statsmodels.api as sm
from statsmodels.formula._manager import FormulaManager
from statsmodels.regression.mixed_linear_model import VCSpec
from statsmodels.regression.process_regression import ProcessMLE
from statsmodels.stats.mediation import Mediation, _resample_exog_vc
from statsmodels.tools.sm_exceptions import ConvergenceWarning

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


def _moderated_formula_summary(data, moderator, value):
    # moderator is the term of the formulas that holds the moderator
    outcome_model = sm.OLS.from_formula(f"out ~ exp * {moderator} + med", data)
    mediator_model = sm.OLS.from_formula(f"med ~ exp * {moderator}", data)
    name = "group" if "group" in moderator else "age"
    med = Mediation(
        outcome_model, mediator_model, "exp", "med", moderators={name: value}
    )
    return med.fit(n_rep=30, rng=52).summary().to_numpy()


@pytest.fixture
def age_data():
    # age has mean 30 exactly
    rng = np.random.default_rng(6018)
    age = np.tile(np.arange(20, 41), 10)
    nobs = len(age)
    exp = rng.integers(0, 2, nobs)
    med = 0.5 * exp + 0.1 * exp * (age - 30) + rng.standard_normal(nobs)
    out = med + 0.3 * exp + rng.standard_normal(nobs)
    group = np.where(age > 30, "young", "old")
    return pd.DataFrame(
        {"exp": exp, "med": med, "out": out, "age": age, "group": group}
    )


@pytest.mark.parametrize("value", [25, 37.5])
def test_mediation_formula_centered_moderator(age_data, value):
    # center(age) was computed from the data with age set to the value, which
    # made it 0. A value that is not an int raised for an int column.
    expected = _moderated_formula_summary(age_data, "I(age - 30)", value)
    res = _moderated_formula_summary(age_data, "center(age)", value)
    assert_allclose(res, expected, rtol=1e-10)


def test_mediation_formula_categorical_moderator(age_data):
    # A categorical moderator raised, the data had only one of its levels
    data = age_data.assign(group_young=(age_data["group"] == "young") * 1.0)
    # the numeric dummy gives the same columns as the categorical group
    outcome_model = sm.OLS.from_formula(
        "out ~ group_young + exp + exp:group_young + med", data
    )
    mediator_model = sm.OLS.from_formula(
        "med ~ group_young + exp + exp:group_young", data
    )
    med = Mediation(
        outcome_model, mediator_model, "exp", "med", moderators={"group_young": 1.0}
    )
    expected = med.fit(n_rep=30, rng=52).summary().to_numpy()

    outcome_model = sm.OLS.from_formula("out ~ group + exp + exp:group + med", data)
    mediator_model = sm.OLS.from_formula("med ~ group + exp + exp:group", data)
    med = Mediation(
        outcome_model, mediator_model, "exp", "med", moderators={"group": "young"}
    )
    res = med.fit(n_rep=30, rng=52).summary().to_numpy()
    assert_allclose(res, expected, rtol=1e-10)


def test_mediation_formula_missing_response(age_data):
    # the effects of each observation are those of the rows of the outcome model
    data = age_data.copy()
    data.loc[data.index[:7], "out"] = np.nan
    outcome_model = sm.OLS.from_formula("out ~ exp + med", data)
    mediator_model = sm.OLS.from_formula("med ~ exp", data)
    res = Mediation(outcome_model, mediator_model, "exp", "med").fit(n_rep=5, rng=3)
    assert res.indirect_effects[0].shape == (outcome_model.nobs, 5)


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
