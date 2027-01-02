from statsmodels.compat.python import PYTHON_IMPL_WASM

import json
import os
import re
import subprocess
import sys

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas.testing import assert_index_equal
import pytest

import statsmodels
from statsmodels import get_option, option_context, set_option
import statsmodels.api as sm

OPTION = "future.match_labels"
ENV = "STATSMODELS_FUTURE_MATCH_LABELS"
UNKNOWN = (
    "Unknown option {!r}. The options are: 'future.match_labels', "
    "'future.pandas_predict', 'future.python_scalars'."
)
NOT_BOOL = r"future.match_labels must be a bool \(True, False or a NumPy bool\)"


@pytest.fixture
def restore_option():
    before = get_option(OPTION)
    yield
    set_option(OPTION, before)


@pytest.mark.parametrize("name", ["get_option", "option_context", "set_option"])
def test_exported(name):
    assert name in statsmodels.__all__
    assert name in sm.__all__
    assert getattr(sm, name) is getattr(statsmodels, name)


@pytest.mark.usefixtures("restore_option")
@pytest.mark.parametrize("value", [True, False, np.True_, np.False_, np.array(True)])
def test_set_get(value):
    set_option(OPTION, not value)
    set_option(OPTION, value)
    assert get_option(OPTION) is bool(value)


@pytest.mark.usefixtures("restore_option")
@pytest.mark.parametrize("value", [1, 0, "True", None, 1.0, [True], np.array([True])])
def test_set_not_bool(value):
    set_option(OPTION, True)
    with pytest.raises(TypeError, match=NOT_BOOL):
        set_option(OPTION, value)
    assert get_option(OPTION) is True


@pytest.mark.parametrize("name", ["match_labels", "future.match_label", "", None, 1])
def test_unknown_name(name):
    message = re.escape(UNKNOWN.format(name))
    with pytest.raises(ValueError, match=f"^{message}$"):
        get_option(name)
    with pytest.raises(ValueError, match=f"^{message}$"):
        set_option(name, True)
    with pytest.raises(ValueError, match=f"^{message}$"), option_context(name, True):
        pass


def test_python_scalars_option():
    # scalar results are plain floats with the option
    name = "future.python_scalars"
    assert get_option(name) is False
    exog = sm.add_constant(np.arange(10.0) ** 2)
    endog = np.arange(10.0) % 3
    with option_context(name, True):
        res = sm.OLS(endog, exog).fit()
        for value in (res.rsquared, res.aic, res.mse_resid, res.scale):
            assert type(value) is float
        with pytest.raises(AttributeError, match="has no attribute 'round'"):
            res.rsquared.round(3)
    res = sm.OLS(endog, exog).fit()
    for value in (res.rsquared, res.aic, res.mse_resid):
        assert isinstance(value, float)
        assert not isinstance(value, np.generic)
        with pytest.warns(FutureWarning, match="future.python_scalars"):
            rounded = value.round(3)
        assert rounded == round(value, 3)


def test_pandas_predict_option():
    # the predictions for pandas data are labelled with the option
    name = "future.pandas_predict"
    assert get_option(name) is False
    index = pd.Index([f"r{i}" for i in range(10)])
    exog = pd.DataFrame({"const": 1.0, "x": np.arange(10.0) ** 2}, index=index)
    res = sm.OLS(pd.Series(np.arange(10.0) % 3, index=index), exog).fit()
    with option_context(name, True):
        labelled = res.predict()
    assert isinstance(labelled, pd.Series)
    assert_index_equal(labelled.index, index)
    with pytest.warns(FutureWarning, match=name):
        predicted = res.predict()
    assert type(predicted) is np.ndarray
    assert_allclose(predicted, labelled, rtol=1e-12)


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="Can't start subprocess in WASM/Pyodide")
@pytest.mark.parametrize("env_value, expected", [("1", True), ("0", False)])
def test_pandas_predict_environment_variable(env_value, expected):
    env = os.environ.copy()
    env["STATSMODELS_FUTURE_PANDAS_PREDICT"] = env_value
    code = (
        "import statsmodels; "
        "print(statsmodels.get_option('future.pandas_predict'))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    # An editable install can print its rebuild command first
    assert out.stdout.strip().splitlines()[-1] == str(expected)


@pytest.mark.parametrize("outside", [False, True])
def test_option_context(outside):
    with option_context(OPTION, outside):
        assert get_option(OPTION) is outside
        with option_context(OPTION, not outside):
            assert get_option(OPTION) is (not outside)
            with option_context(OPTION, outside):
                assert get_option(OPTION) is outside
            assert get_option(OPTION) is (not outside)
        assert get_option(OPTION) is outside


@pytest.mark.parametrize("outside", [False, True])
def test_option_context_restores_on_exception(outside):
    with option_context(OPTION, outside):
        with pytest.raises(KeyError, match="raised inside"):
            with option_context(OPTION, not outside):
                raise KeyError("raised inside")
        assert get_option(OPTION) is outside


def test_option_context_bad_value():
    with option_context(OPTION, False):
        with pytest.raises(TypeError, match=NOT_BOOL), option_context(OPTION, "yes"):
            pass
        assert get_option(OPTION) is False


@pytest.mark.usefixtures("restore_option")
def test_option_context_set_inside():
    # set_option inside the block lasts until the block ends
    with option_context(OPTION, False):
        with option_context(OPTION, True):
            set_option(OPTION, False)
            assert get_option(OPTION) is False
        assert get_option(OPTION) is False


def test_option_context_decorator():
    @option_context(OPTION, True)
    def inside():
        return get_option(OPTION)

    with option_context(OPTION, False):
        assert inside() is True
        assert get_option(OPTION) is False


IMPORT = """
import json
import sys
import warnings

with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    import statsmodels

    value = statsmodels.get_option("future.match_labels")
    {after}
result = {{
    "value": value,
    "after": statsmodels.get_option("future.match_labels"),
    "warnings": [[w.category.__name__, str(w.message)] for w in record],
    "modules": sorted(m for m in ("numpy", "pandas", "scipy") if m in sys.modules),
}}
print(json.dumps(result))
"""


def run_import(env_value, after="pass"):
    env = os.environ.copy()
    env.pop(ENV, None)
    env.pop("PYTHONWARNINGS", None)
    if env_value is not None:
        env[ENV] = env_value
    code = IMPORT.format(after=after)
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="Can't start subprocess in WASM/Pyodide")
@pytest.mark.parametrize(
    "env_value, expected",
    [
        (None, False),
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("Yes", True),
        ("on", True),
        (" On ", True),
        ("0", False),
        ("false", False),
        ("No", False),
        ("OFF", False),
        ("", False),
    ],
)
def test_environment_variable(env_value, expected):
    result = run_import(env_value)
    assert result["value"] is expected
    assert result["warnings"] == []
    # import statsmodels stays light
    assert result["modules"] == []


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="Can't start subprocess in WASM/Pyodide")
@pytest.mark.parametrize("env_value", ["2", "maybe", "truth"])
def test_environment_variable_invalid(env_value):
    result = run_import(env_value)
    assert result["value"] is False
    assert result["warnings"] == [
        [
            "RuntimeWarning",
            (
                f"The environment variable {ENV} has the value {env_value!r}, "
                "which is not one of 1, true, yes, on, 0, false, no, off or "
                "empty (in any case). The default future.match_labels=False is "
                "used."
            ),
        ]
    ]


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="Can't start subprocess in WASM/Pyodide")
@pytest.mark.parametrize("env_value, value", [("1", False), ("0", True)])
def test_set_option_overrides_environment_variable(env_value, value):
    after = f'statsmodels.set_option("future.match_labels", {value})'
    result = run_import(env_value, after=after)
    assert result["value"] is (not value)
    assert result["after"] is value
