"""
Labelled start_params, exog for prediction, offset, exposure and exog_extra

Series of start values are matched to the parameter names, the columns of a
pandas exog for prediction to the columns of the exog of the model, and the
rows of pandas offset, exposure and exog_extra to the rows they belong to.
With the option ``future.match_labels`` off they are used by position, with
a ``LabelMatchingWarning`` where matching changes the result.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels import option_context
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import LabelMatchingWarning

NOBS = 100
NAMES = ["const", "x1", "x2"]
REORDERED = ["x2", "const", "x1"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(202612211)
    labels = [f"r{i}" for i in range(NOBS)]
    exog = pd.DataFrame(
        {
            "const": 1.0,
            "x1": rng.standard_normal(NOBS),
            "x2": rng.standard_normal(NOBS),
        },
        index=labels,
    )
    linpred = exog.to_numpy() @ [1.0, 0.5, -0.3]
    offset = pd.Series(rng.uniform(0, 0.5, NOBS), index=labels)
    endog = pd.Series(linpred + rng.standard_normal(NOBS), index=labels)
    return {
        "exog": exog,
        "endog": endog,
        "binary": (endog > 1).astype(float),
        "count": pd.Series(rng.poisson(np.exp(0.2 * linpred)), index=labels),
        "offset": offset,
        "groups": np.repeat(np.arange(NOBS // 4), 4),
        "extra": pd.DataFrame({"z": rng.standard_normal(NOBS)}, index=labels),
    }


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        return fn(*args, **kwargs)


def _warned(fn, *args, match="another order", **kwargs):
    with pytest.warns(LabelMatchingWarning, match=match) as rec:
        out = fn(*args, **kwargs)
    assert len(rec) == 1
    assert rec[0].filename == __file__
    return out, str(rec[0].message)


def _check(option, fn, by_position, matched, func, rtol=1e-10):
    # fn takes the labelled input in another order
    with option_context("future.match_labels", option):
        if option:
            assert_allclose(_quiet(fn), matched, rtol=rtol)
        else:
            value, msg = _warned(fn)
            assert_allclose(value, by_position, rtol=rtol)
            assert f"{func} pairs labelled inputs" in msg


FIT_MODELS = {
    "Logit": lambda d: sm.Logit(d["binary"], d["exog"]),
    "Poisson": lambda d: sm.Poisson(d["count"], d["exog"]),
    "GLM": lambda d: sm.GLM(d["count"], d["exog"], family=sm.families.Poisson()),
    "GEE": lambda d: sm.GEE(
        d["count"], d["exog"], groups=d["groups"], family=sm.families.Poisson()
    ),
}


def _fit(name, data, start_params):
    model = FIT_MODELS[name](data)
    if name in ("Logit", "Poisson"):
        kwds = {"disp": 0, "maxiter": 1, "warn_convergence": False}
    else:
        kwds = {"maxiter": 1}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Iteration limit|Maximum number")
        warnings.simplefilter("ignore", sm.tools.sm_exceptions.ConvergenceWarning)
        return np.asarray(model.fit(start_params=start_params, **kwds).params)


@pytest.mark.parametrize("name", list(FIT_MODELS))
@pytest.mark.parametrize("option", [False, True])
def test_start_params(data, name, option):
    start = pd.Series([0.3, 0.2, -0.1], index=NAMES)
    perm = start[REORDERED]
    by_position = _fit(name, data, perm.to_numpy())
    matched = _fit(name, data, start.to_numpy())
    assert not np.allclose(by_position, matched)
    _check(option, lambda: _fit(name, data, perm), by_position, matched, ".fit")
    with option_context("future.match_labels", option):
        for same in (start, start.reset_index(drop=True), start.to_numpy()):
            assert_allclose(_quiet(_fit, name, data, same), matched, rtol=1e-10)
        other = start.set_axis(["a", "b", "c"])
        if option:
            with pytest.raises(ValueError, match="different labels"):
                _fit(name, data, other)
        else:
            value, _ = _warned(_fit, name, data, other, match="will raise")
            assert_allclose(value, matched, rtol=1e-10)


PREDICT_MODELS = {
    "OLS": lambda d: sm.OLS(d["endog"], d["exog"]).fit(),
    "GLM": lambda d: sm.GLM(
        d["count"], d["exog"], family=sm.families.Poisson(), offset=d["offset"]
    ).fit(),
    "Logit": lambda d: sm.Logit(d["binary"], d["exog"]).fit(disp=0),
    "Poisson": lambda d: sm.Poisson(d["count"], d["exog"]).fit(disp=0),
    "NegativeBinomial": lambda d: sm.NegativeBinomial(d["count"], d["exog"]).fit(
        disp=0
    ),
    "GEE": lambda d: sm.GEE(d["endog"], d["exog"], groups=d["groups"]).fit(),
}
GET_PREDICTION = ("OLS", "GLM", "Logit", "Poisson")


def _predict(res, method, exog, **kwds):
    if method == "predict":
        return np.asarray(res.predict(exog, **kwds))
    return res.get_prediction(exog, **kwds).summary_frame().to_numpy()


@pytest.mark.parametrize(
    "name, method",
    [(name, "predict") for name in PREDICT_MODELS]
    + [(name, "get_prediction") for name in GET_PREDICTION],
)
@pytest.mark.parametrize("option", [False, True])
def test_predict_exog_columns(data, name, method, option):
    res = PREDICT_MODELS[name](data)
    new = data["exog"].iloc[:5] * 1.5
    new["const"] = 1.0
    perm = new[REORDERED]
    by_position = _predict(res, method, perm.to_numpy())
    matched = _predict(res, method, new.to_numpy())
    func = f"{type(res._results).__name__}.{method}"
    _check(option, lambda: _predict(res, method, perm), by_position, matched, func)
    # one row as a Series in another order
    row = new.iloc[0]
    _check(
        option,
        lambda: _predict(res, method, row[REORDERED]),
        _predict(res, method, row[REORDERED].to_numpy()),
        _predict(res, method, row.to_numpy()),
        func,
    )
    with option_context("future.match_labels", option):
        for same in (new, new.T.reset_index(drop=True).T, new.to_numpy()):
            assert_allclose(_quiet(_predict, res, method, same), matched, rtol=1e-10)
        other = new.set_axis(["const", "a", "b"], axis=1)
        if option:
            with pytest.raises(ValueError, match="different labels"):
                _predict(res, method, other)
        else:
            value, _ = _warned(_predict, res, method, other, match="will raise")
            assert_allclose(value, matched, rtol=1e-10)


@pytest.mark.parametrize("name", GET_PREDICTION)
@pytest.mark.parametrize("row_name", ["r7", None])
def test_get_prediction_series_row(data, name, row_name):
    # a Series that is one row of exog gives one prediction, labelled by its
    # name or by position; it was labelled by the index of the Series, so
    # that summary_frame had one row per explanatory variable
    res = PREDICT_MODELS[name](data)
    row = data["exog"].iloc[7].rename(row_name)
    expected = res.get_prediction(data["exog"].iloc[[7]]).summary_frame()
    frame = _quiet(res.get_prediction, row).summary_frame()
    assert frame.shape == expected.shape
    assert list(frame.index) == [0 if row_name is None else row_name]
    assert_allclose(frame.to_numpy(), expected.to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("name", list(PREDICT_MODELS))
@pytest.mark.parametrize("row_name", ["r7", None])
def test_predict_series_row(data, name, row_name):
    # predict labels the prediction for a one-row Series by its name, or 0,
    # as get_prediction does; it was labelled by the name of the index of
    # the Series, usually None
    res = PREDICT_MODELS[name](data)
    row = data["exog"].iloc[7].rename(row_name)
    expected = res.predict(data["exog"].iloc[[7]])
    result = _quiet(res.predict, row)
    assert list(result.index) == [0 if row_name is None else row_name]
    assert_allclose(np.asarray(result), np.asarray(expected), rtol=1e-10)
    if name in GET_PREDICTION:
        frame = res.get_prediction(row).summary_frame()
        assert list(frame.index) == list(result.index)


@pytest.mark.parametrize("name", ["OLS", "GLM"])
def test_get_prediction_series_one_column(data, name):
    # on a model with one explanatory variable, a Series is one column
    cls = sm.OLS if name == "OLS" else sm.GLM
    res = cls(data["endog"], data["exog"][["x1"]]).fit()
    column = data["exog"]["x1"].iloc[:4]
    frame = _quiet(res.get_prediction, column).summary_frame()
    assert list(frame.index) == list(column.index)
    assert list(_quiet(res.predict, column).index) == list(column.index)
    expected = res.get_prediction(column.to_frame()).summary_frame()
    assert_allclose(frame.to_numpy(), expected.to_numpy(), rtol=1e-10)


@pytest.mark.parametrize("option", [False, True])
def test_predict_unlabelled_model_and_formula(data, option):
    # a model fit with arrays has no labels: exog is used by position, and
    # the formula of a model matches the columns by name, without a warning
    exog = data["exog"]
    res = sm.OLS(data["endog"].to_numpy(), exog.to_numpy()).fit()
    new = exog.iloc[:5]
    res_f = smf.ols("y ~ x1 + x2", exog.assign(y=data["endog"])).fit()
    with option_context("future.match_labels", option):
        value = _quiet(res.predict, new[REORDERED])
        assert_allclose(value, res.predict(new[REORDERED].to_numpy()), rtol=1e-12)
        value = _quiet(res_f.predict, new[["x2", "x1"]])
        assert_allclose(value, res_f.predict(new), rtol=1e-12)


@pytest.mark.parametrize("cls", [sm.OrdinalGEE, sm.NominalGEE])
def test_predict_ordinal_nominal_gee(cls):
    # the exog of predict has the columns of the exog that the model was
    # given, not those of the expanded design
    rng = np.random.default_rng(3)
    exog = pd.DataFrame({"x1": rng.standard_normal(80), "x2": rng.standard_normal(80)})
    endog = np.digitize(exog["x1"] + rng.standard_normal(80), [-0.5, 0.5])
    res = cls(endog, exog, groups=np.repeat(np.arange(20), 4)).fit()
    expected = res.predict(exog.iloc[:3].to_numpy())
    assert_allclose(_quiet(res.predict, exog.iloc[:3]), expected, rtol=1e-12)


@pytest.mark.parametrize("name", ["GLM", "Poisson"])
@pytest.mark.parametrize("method", ["predict", "get_prediction"])
@pytest.mark.parametrize("option", [False, True])
def test_predict_offset_rows(data, name, method, option):
    res = PREDICT_MODELS[name](data)
    new = data["exog"].iloc[:5]
    offset = pd.Series([0.1, 0.2, 0.3, 0.4, 0.5], index=new.index)
    perm = offset.iloc[::-1]
    by_position = _predict(res, method, new, offset=perm.to_numpy())
    matched = _predict(res, method, new, offset=offset.to_numpy())
    assert not np.allclose(by_position, matched)
    func = f"{type(res._results).__name__}.{method}"
    _check(
        option,
        lambda: _predict(res, method, new, offset=perm),
        by_position,
        matched,
        func,
    )
    with option_context("future.match_labels", option):
        for same in (offset, offset.reset_index(drop=True), offset.to_numpy()):
            value = _quiet(_predict, res, method, new, offset=same)
            assert_allclose(value, matched, rtol=1e-10)
        # array exog: no row labels, the offset is used by position
        value = _quiet(_predict, res, method, new.to_numpy(), offset=perm)
        assert_allclose(value, by_position, rtol=1e-10)
        if method == "get_prediction":
            # row_labels relabel the output; the offset is matched to exog
            pred = _quiet(
                res.get_prediction, new, offset=offset, row_labels=list("abcde")
            )
            frame = pred.summary_frame()
            assert_allclose(frame.to_numpy(), matched, rtol=1e-10)
            assert list(frame.index) == list("abcde")


@pytest.mark.parametrize("option", [False, True])
@option_context("future.pandas_predict", True)
def test_predict_offset_in_sample(data, option):
    res = PREDICT_MODELS["GLM"](data)
    offset = data["offset"]
    perm = offset.iloc[::-1]
    by_position = np.asarray(res.predict(offset=perm.to_numpy()))
    matched = np.asarray(res.predict(offset=offset.to_numpy()))
    _check(
        option,
        lambda: np.asarray(res.predict(offset=perm)),
        by_position,
        matched,
        "GLMResults.predict",
    )


@pytest.mark.parametrize("option", [False, True])
def test_score_test_exog_extra(data, option):
    res = sm.GLM(data["count"], data["exog"], family=sm.families.Poisson()).fit()
    extra = data["extra"]
    perm = extra.iloc[::-1]

    def stat(exog_extra):
        return np.asarray(res.score_test(exog_extra=exog_extra)[0])

    by_position = stat(perm.to_numpy())
    matched = stat(extra.to_numpy())
    assert not np.allclose(by_position, matched)
    _check(option, lambda: stat(perm), by_position, matched, "GLMResults.score_test")
    with option_context("future.match_labels", option):
        for same in (extra, extra.reset_index(drop=True), extra.to_numpy()):
            assert_allclose(_quiet(stat, same), matched, rtol=1e-10)
