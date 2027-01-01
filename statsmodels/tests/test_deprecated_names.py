"""
Names and attribute paths of statsmodels 0.15 that are deprecated until 0.18
"""

from statsmodels.compat.python import PYTHON_IMPL_WASM
from statsmodels.compat.scipy import SP_LT_2

import importlib
import re
import subprocess
import sys
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
from packaging.version import Version, parse
import pandas as pd
import pytest

# (module, name, present home), all relative to statsmodels unless the home
# is in another package
NAMES = [
    ("compat", "asbytes", "compat.python:asbytes"),
    ("compat.numpy", "NP_LT_2", "compat.numpy:_NP_LT_2"),
    ("compat.numpy", "NP_LT_24", "compat.numpy:_NP_LT_24"),
    ("compat.numpy", "np_new_unique", "numpy:unique"),
    ("compat.pandas", "Appender", "tools.docstring_helpers:Appender"),
    ("compat.pandas", "cache_readonly", "pandas.util:cache_readonly"),
    ("compat.pandas", "FUTURE_STACK", "compat.pandas:_FUTURE_STACK"),
    ("compat.pandas", "MONTH_END", "compat.pandas:_MONTH_END"),
    ("compat.pandas", "PD_LT_2", "compat.pandas:_PD_LT_2"),
    ("compat.pandas", "PD_LT_2_1_0", "compat.pandas:_PD_LT_2_1_0"),
    ("compat.pandas", "PD_LT_2_2_0", "compat.pandas:_PD_LT_2_2_0"),
    ("compat.pandas", "QUARTER_END", "compat.pandas:_QUARTER_END"),
    ("compat.pandas", "YEAR_END", "compat.pandas:_YEAR_END"),
    ("compat.pandas", "to_numpy", "compat.pandas:_to_numpy"),
    ("compat.patsy", "PD_LT_2", "compat.pandas:_PD_LT_2"),
    ("compat.patsy", "ensure_patsy_compat", "compat.patsy:_ensure_patsy_compat"),
    ("compat.patsy", "monkey_patch_cat_dtype", "compat.patsy:_monkey_patch_cat_dtype"),
    ("compat.python", "asstr", "compat.python:_asstr"),
    ("compat.python", "asunicode", "compat.python:_asunicode"),
    ("compat.python", "with_metaclass", "compat.python:_with_metaclass"),
    ("compat.scipy", "SP_LT_110", "compat.scipy:_SP_LT_110"),
    ("compat.scipy", "SP_LT_112", "compat.scipy:_SP_LT_112"),
    ("compat.scipy", "SP_LT_114", "compat.scipy:_SP_LT_114"),
    ("compat.scipy", "SP_LT_19", "compat.scipy:_SP_LT_19"),
    (
        "datasets.danish_data.data",
        "variable_names",
        "datasets.danish_data.data:_variable_names",
    ),
    (
        "datasets.elec_equip.data",
        "variable_names",
        "datasets.elec_equip.data:_variable_names",
    ),
    (
        "datasets.interest_inflation.data",
        "first_season",
        "datasets.interest_inflation.data:_first_season",
    ),
    (
        "datasets.interest_inflation.data",
        "variable_names",
        "datasets.interest_inflation.data:_variable_names",
    ),
    ("discrete.count_model", "lm", "regression.linear_model"),
    (
        "discrete.diagnostic",
        "test_chisquare_binning",
        "stats.diagnostic_gen:test_chisquare_binning",
    ),
    ("discrete.truncated_model", "lm", "regression.linear_model"),
    ("distributions.discrete", "deprecate_kwarg", "compat.pandas:deprecate_kwarg"),
    (
        "gam.gam_cross_validation.cross_validators",
        "with_metaclass",
        "compat.python:_with_metaclass",
    ),
    (
        "gam.gam_cross_validation.gam_cross_validation",
        "with_metaclass",
        "compat.python:_with_metaclass",
    ),
    (
        "gam.generalized_additive_model",
        "PerfectSeparationError",
        "tools.sm_exceptions:PerfectSeparationError",
    ),
    ("gam.smooth_basis", "inplace_reshape", "compat.numpy:inplace_reshape"),
    ("gam.smooth_basis", "with_metaclass", "compat.python:_with_metaclass"),
    ("genmod.cov_struct", "check_random_state", "tools.rng_qrng:check_random_state"),
    ("genmod.families.family", "SP_LT_114", "compat.scipy:_SP_LT_114"),
    (
        "genmod.generalized_estimating_equations",
        "Substitution",
        "tools.docstring_helpers:Substitution",
    ),
    (
        "genmod.generalized_linear_model",
        "get_prediction_doc",
        "genmod.generalized_linear_model:_get_prediction_doc",
    ),
    (
        "graphics.regressionplots",
        "wls_prediction_std",
        "sandbox.regression.predstd:wls_prediction_std",
    ),
    (
        "imputation.ros",
        "SpecificationWarning",
        "tools.sm_exceptions:SpecificationWarning",
    ),
    ("iolib.summary2", "FUTURE_STACK", "compat.pandas:_FUTURE_STACK"),
    ("miscmodels.ordinal_model", "LikelihoodModel", "base.model:LikelihoodModel"),
    ("nonparametric.kde", "forrt", "nonparametric.kdetools:forrt"),
    ("nonparametric.kde", "revrt", "nonparametric.kdetools:revrt"),
    (
        "nonparametric.kde",
        "silverman_transform",
        "nonparametric.kdetools:silverman_transform",
    ),
    ("regression.linear_model", "ValueWarning", "tools.sm_exceptions:ValueWarning"),
    ("regression.linear_model", "pinv_extended", "tools.tools:pinv_extended"),
    ("regression.mixed_linear_model", "SP_LT_2", "compat.scipy:SP_LT_2"),
    ("sandbox.distributions.mv_normal", "np_log", "numpy:log"),
    ("sandbox.distributions.mv_normal", "np_pi", "numpy:pi"),
    ("sandbox.distributions.mv_normal", "sps_gamln", "scipy.special:gammaln"),
    (
        "sandbox.regression.gmm",
        "LikelihoodModelResults",
        "base.model:LikelihoodModelResults",
    ),
    ("sandbox.regression.gmm", "Model", "base.model:Model"),
    ("sandbox.regression.gmm", "approx_fprime", "tools.numdiff:approx_fprime"),
    ("sandbox.regression.gmm", "smcov", "stats.sandwich_covariance"),
    ("sandbox.regression.penalized", "GLS", "regression.linear_model:GLS"),
    ("sandbox.regression.penalized", "OLS", "regression.linear_model:OLS"),
    (
        "sandbox.regression.penalized",
        "RegressionResults",
        "regression.linear_model:RegressionResults",
    ),
    (
        "sandbox.regression.penalized",
        "atleast_2dcols",
        "regression.feasible_gls:atleast_2dcols",
    ),
    (
        "sandbox.regression.penalized",
        "cache_readonly",
        "tools._decorators:cache_readonly",
    ),
    ("sandbox.stats.multicomp", "SimpleTable", "iolib.table:SimpleTable"),
    ("sandbox.stats.multicomp", "ValueWarning", "tools.sm_exceptions:ValueWarning"),
    ("sandbox.stats.multicomp", "c", "sandbox.stats.multicomp:_c"),
    ("sandbox.stats.multicomp", "lzip", "compat.python:lzip"),
    ("sandbox.stats.multicomp", "res", "sandbox.stats.multicomp:_res"),
    (
        "sandbox.stats.multicomp",
        "string_like",
        "tools._validation.validation:string_like",
    ),
    ("sandbox.stats.multicomp", "utils", "graphics.utils"),
    ("sandbox.stats.runs", "array_like", "tools._validation.validation:array_like"),
    ("sandbox.stats.runs", "string_like", "tools._validation.validation:string_like"),
    ("stats.contrast", "string_like", "tools._validation.validation:string_like"),
    ("stats.descriptivestats", "PD_LT_2", "compat.pandas:_PD_LT_2"),
    ("stats.descriptivestats", "SP_LT_19", "compat.scipy:_SP_LT_19"),
    (
        "stats.dist_dependence_measures",
        "HypothesisTestWarning",
        "tools.sm_exceptions:HypothesisTestWarning",
    ),
    ("stats.gof", "lrange", "compat.python:lrange"),
    ("stats.multitest", "SP_LT_112", "compat.scipy:_SP_LT_112"),
    ("tools.data", "NP_LT_2", "compat.numpy:_NP_LT_2"),
    (
        "treatment.treatment_effects",
        "doc_params_returns2",
        "treatment.treatment_effects:_doc_params_returns2",
    ),
    ("tsa.ar_model", "to_numpy", "compat.pandas:_to_numpy"),
    ("tsa.ardl.model", "PredictionResults", "tsa.base.prediction:PredictionResults"),
    ("tsa.ardl.model", "arma2ma", "tsa.arima_process:arma2ma"),
    ("tsa.arima_process", "NP_LT_2", "compat.numpy:_NP_LT_2"),
    ("tsa.arima_process", "remove_parameters", "tools.docstring:remove_parameters"),
    ("tsa.deterministic", "PD_LT_2_2_0", "compat.pandas:_PD_LT_2_2_0"),
    (
        "tsa.deterministic",
        "required_int_like",
        "tools._validation.validation:required_int_like",
    ),
    ("tsa.deterministic", "to_numpy", "compat.pandas:_to_numpy"),
    (
        "tsa.exponential_smoothing.base",
        "PrecisionWarning",
        "tools.sm_exceptions:PrecisionWarning",
    ),
    ("tsa.exponential_smoothing.base", "aic", "tools.eval_measures:aic"),
    ("tsa.exponential_smoothing.base", "aicc", "tools.eval_measures:aicc"),
    ("tsa.exponential_smoothing.base", "approx_fprime", "tools.numdiff:approx_fprime"),
    (
        "tsa.exponential_smoothing.base",
        "approx_fprime_cs",
        "tools.numdiff:approx_fprime_cs",
    ),
    (
        "tsa.exponential_smoothing.base",
        "approx_hess_cs",
        "tools.numdiff:approx_hess_cs",
    ),
    ("tsa.exponential_smoothing.base", "bic", "tools.eval_measures:bic"),
    (
        "tsa.exponential_smoothing.base",
        "breakvar_heteroskedasticity_test",
        "tsa.stattools:breakvar_heteroskedasticity_test",
    ),
    ("tsa.exponential_smoothing.base", "hqic", "tools.eval_measures:hqic"),
    ("tsa.exponential_smoothing.base", "pinv_extended", "tools.tools:pinv_extended"),
    (
        "tsa.exponential_smoothing.base",
        "string_like",
        "tools._validation.validation:string_like",
    ),
    ("tsa.exponential_smoothing.base", "tsbase", "tsa.base.tsa_model"),
    ("tsa.filters.hp_filter", "SP_LT_2", "compat.scipy:SP_LT_2"),
    ("tsa.holtwinters.model", "py_smoothers", "tsa.holtwinters._smoothers"),
    (
        "tsa.regime_switching.markov_switching",
        "pinv_extended",
        "tools.tools:pinv_extended",
    ),
    ("tsa.statespace.dynamic_factor_mq", "MONTH_END", "compat.pandas:_MONTH_END"),
    ("tsa.statespace.dynamic_factor_mq", "QUARTER_END", "compat.pandas:_QUARTER_END"),
    (
        "tsa.statespace.mlemodel",
        "PrecisionWarning",
        "tools.sm_exceptions:PrecisionWarning",
    ),
    ("tsa.statespace.mlemodel", "aic", "tools.eval_measures:aic"),
    ("tsa.statespace.mlemodel", "aicc", "tools.eval_measures:aicc"),
    ("tsa.statespace.mlemodel", "approx_hess_cs", "tools.numdiff:approx_hess_cs"),
    ("tsa.statespace.mlemodel", "bic", "tools.eval_measures:bic"),
    (
        "tsa.statespace.mlemodel",
        "breakvar_heteroskedasticity_test",
        "tsa.stattools:breakvar_heteroskedasticity_test",
    ),
    ("tsa.statespace.mlemodel", "hqic", "tools.eval_measures:hqic"),
    ("tsa.statespace.mlemodel", "pinv_extended", "tools.tools:pinv_extended"),
    ("tsa.statespace.news", "FUTURE_STACK", "compat.pandas:_FUTURE_STACK"),
    ("tsa.statespace.tools", "Appender", "tools.docstring_helpers:Appender"),
    ("tsa.vector_ar.svar_model", "approx_fprime", "tools.numdiff:approx_fprime"),
]

# The attribute paths that imports of statsmodels 0.15 made usable
SUBMODULES = [
    "base",
    "sandbox",
    "base.optimizer",
    "compat.numpy",
    "compat.patsy",
    "compat.scipy",
    "nonparametric.kdetools",
    "regression.feasible_gls",
    "sandbox.nonparametric",
    "sandbox.regression",
    "sandbox.stats",
    "stats.descriptivestats",
    "stats.diagnostic_gen",
    "stats.effect_size",
    "tools.docstring",
    "tools.validation",
    "sandbox.nonparametric.kernels",
    "sandbox.regression.gmm",
    "sandbox.regression.predstd",
    "sandbox.stats.multicomp",
    "sandbox.stats.runs",
    "tools.validation.validation",
]

MODULES = sorted({module for module, _, _ in NAMES})


def import_module(name):
    """Import a module, without its own deprecation warning"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return importlib.import_module(name)


def resolve(home):
    module, _, attribute = home.partition(":")
    if module.split(".")[0] not in ("numpy", "pandas", "scipy"):
        module = f"statsmodels.{module}"
    obj = import_module(module)
    return getattr(obj, attribute) if attribute else obj


def run_python(code):
    """Run the code in a new interpreter, which has imported nothing yet"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("module, name, home", NAMES)
def test_deprecated_name(module, name, home):
    module = f"statsmodels.{module}"
    mod = import_module(module)
    expected = resolve(home)
    assert name not in dir(mod)
    assert name not in getattr(mod, "__all__", ())

    with pytest.warns(FutureWarning) as record:
        obj = getattr(mod, name)
    assert obj is expected
    assert len(record) == 1
    assert record[0].filename == __file__
    message = str(record[0].message)
    start = f"{module}.{name} is deprecated and will be removed in statsmodels 0.18. "
    assert message.startswith(start)

    namespace = {}
    with pytest.warns(FutureWarning, match=re.escape(start)) as record:
        exec(f"from {module} import {name}", namespace)  # noqa: S102
    assert len(record) == 1
    assert namespace[name] is expected

    # The import that the warning advises gives the same object, quietly
    advised = re.search(r"Use `((?:from|import) .*)` instead", message)
    if advised:
        code = advised.group(1)
        namespace = {}
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            exec(code, namespace)  # noqa: S102
        assert namespace[code.split()[-1]] is expected


@pytest.mark.parametrize("module", MODULES)
def test_other_names_raise(module):
    mod = import_module(f"statsmodels.{module}")
    with pytest.raises(AttributeError, match="has no attribute '_not_a_name'"):
        _ = mod._not_a_name


@pytest.mark.parametrize("module", MODULES)
def test_star_import(module):
    import_module(f"statsmodels.{module}")
    namespace = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        exec(f"from statsmodels.{module} import *", namespace)  # noqa: S102
    assert not [name for m, name, _ in NAMES if m == module and name in namespace]


@pytest.mark.parametrize("path", SUBMODULES)
def test_deprecated_submodule_attribute(path):
    path = f"statsmodels.{path}"
    parent, _, name = path.rpartition(".")
    expected = import_module(path)
    package = import_module(parent)
    # The attribute is set once the submodule is imported, so that only a
    # direct call reaches __getattr__ here
    with pytest.warns(FutureWarning) as record:
        obj = package.__getattr__(name)
    assert obj is expected
    assert len(record) == 1
    assert str(record[0].message) == (
        f"Using {path} without importing it is deprecated and will be removed in "
        f"statsmodels 0.18. Use `import {path}` instead."
    )


@pytest.mark.parametrize("path", SUBMODULES)
def test_from_import_of_submodule_is_silent(path, monkeypatch):
    # "from package import submodule" tests for the attribute before it imports
    path = f"statsmodels.{path}"
    parent, _, name = path.rpartition(".")
    import_module(path)
    package = import_module(parent)
    # delitem, as delattr would call __getattr__ if the attribute is not set
    monkeypatch.delitem(vars(package), name, raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        __import__(parent, fromlist=[name])


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="Can't start subprocess in WASM/Pyodide")
def test_imports_do_not_warn():
    imports = [f"from statsmodels.{path}".rpartition(".") for path in SUBMODULES]
    lines = [
        "import warnings",
        "warnings.simplefilter('error', FutureWarning)",
        # the warning of the deprecated statsmodels.tools.validation itself
        (
            "warnings.filterwarnings("
            "'ignore', r'statsmodels\\.tools\\.validation is', FutureWarning)"
        ),
        "import statsmodels",
        "from statsmodels import base, sandbox",
        *(
            f"{package} import {name}"
            for package, _, name in imports
            if package != "from statsmodels"
        ),
        *(f"import statsmodels.{path}" for path in SUBMODULES),
        "import statsmodels.api, statsmodels.formula.api, statsmodels.tsa.api",
        *(f"import statsmodels.{module}" for module in MODULES),
        "dir(statsmodels), hasattr(statsmodels, 'api')",
    ]
    run_python("\n".join(lines))


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="Can't start subprocess in WASM/Pyodide")
@pytest.mark.parametrize(
    "program, path",
    [
        ("import statsmodels", "base.optimizer"),
        ("import statsmodels", "sandbox.regression.gmm"),
        ("import statsmodels.api", "sandbox.stats.multicomp"),
        ("import statsmodels.api", "stats.descriptivestats"),
        ("from statsmodels.tools.tools import add_constant", "compat.numpy"),
    ],
)
def test_attribute_path_in_new_interpreter(program, path):
    run_python(
        f"""
import sys, warnings
{program}
import statsmodels
with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    obj = statsmodels.{path}
assert obj is sys.modules["statsmodels.{path}"]
assert any(
    "Using statsmodels.{path} without" in str(w.message) for w in record
), [str(w.message) for w in record]
"""
    )


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="Can't start subprocess in WASM/Pyodide")
@pytest.mark.parametrize(
    "statement",
    [
        "import statsmodels.iolib.stata_summary_examples as stata",
        "from statsmodels.iolib import stata_summary_examples as stata",
    ],
)
def test_stata_summary_examples(statement):
    run_python(
        f"""
import warnings
import statsmodels.iolib
with warnings.catch_warnings(record=True) as record:
    warnings.simplefilter("always")
    {statement}
messages = [str(w.message) for w in record if w.category is FutureWarning]
assert len(messages) == 1, messages
assert "statsmodels.iolib.stata_summary_examples is deprecated" in messages[0]
assert "0.18" in messages[0]
from statsmodels.iolib.tests.results import stata_summary_examples as home
assert stata is home
assert statsmodels.iolib.stata_summary_examples is home
"""
    )


def get(module, name):
    mod = import_module(f"statsmodels.{module}")
    with pytest.warns(FutureWarning):
        return getattr(mod, name)


@pytest.mark.parametrize(
    "module, name, value",
    [
        ("compat.numpy", "NP_LT_2", False),
        ("compat.numpy", "NP_LT_24", parse(np.__version__) < Version("2.3.99")),
        ("compat.pandas", "PD_LT_2", False),
        ("compat.pandas", "PD_LT_2_1_0", False),
        ("compat.pandas", "PD_LT_2_2_0", False),
        ("compat.pandas", "MONTH_END", "ME"),
        ("compat.pandas", "QUARTER_END", "QE"),
        ("compat.pandas", "YEAR_END", "YE"),
        ("compat.pandas", "FUTURE_STACK", {"future_stack": True}),
        ("compat.scipy", "SP_LT_19", False),
        ("compat.scipy", "SP_LT_110", False),
        ("compat.scipy", "SP_LT_112", False),
        ("compat.scipy", "SP_LT_114", False),
        ("regression.mixed_linear_model", "SP_LT_2", SP_LT_2),
        (
            "datasets.danish_data.data",
            "variable_names",
            ["lrm", "lry", "lpy", "ibo", "ide"],
        ),
        ("datasets.elec_equip.data", "variable_names", ["elec_equip"]),
        ("datasets.interest_inflation.data", "variable_names", ["Dp", "R"]),
        ("datasets.interest_inflation.data", "first_season", 1),
    ],
)
def test_constant_value(module, name, value):
    assert_equal(get(module, name), value)


def test_restored_functions():
    frame = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]])
    assert_allclose(get("compat.pandas", "to_numpy")(frame), frame.to_numpy())

    asstr = get("compat.python", "asstr")
    assert (asstr(b"caf\xe9"), asstr("a")) == ("caf\xe9", "a")
    assert get("compat.python", "asunicode")(1.5, "ascii") == "1.5"

    with_metaclass = get("compat.python", "with_metaclass")

    class Meta(type):
        pass

    class Model(with_metaclass(Meta, dict)):
        pass

    assert type(Model) is Meta
    assert Model.__bases__ == (dict,)


@pytest.mark.parametrize("name", ["monkey_patch_cat_dtype", "ensure_patsy_compat"])
def test_patsy_patch(name, monkeypatch):
    util = pytest.importorskip("patsy.util")
    monkeypatch.setattr(
        util,
        "safe_is_pandas_categorical_dtype",
        util.safe_is_pandas_categorical_dtype,
    )
    func = get("compat.patsy", name)
    if name == "ensure_patsy_compat":
        func.cache_clear()
    func()
    assert util.safe_is_pandas_categorical_dtype(pd.CategoricalDtype())
    assert not util.safe_is_pandas_categorical_dtype(np.float64)


def test_studentized_range_table():
    res = get("sandbox.stats.multicomp", "res")
    table = get("sandbox.stats.multicomp", "c")
    assert res[1] == [str(k) for k in range(2, 11)]
    assert table.shape == (len(res) - 3, 19)
    # 5 degrees of freedom and 3 groups at the 5% level
    assert_allclose(table[0, :4], [5, 3.64, 5.70, 4.60])


def test_docstring_constants():
    params = get("treatment.treatment_effects", "doc_params_returns2")
    assert "effect_group :" not in params
    assert "effect_group is" not in params
    assert "If False, just ATE, POM0 and POM1 are returned.\ndisp : bool" in params

    doc = str(get("genmod.generalized_linear_model", "get_prediction_doc"))
    if sys.flags.optimize < 2:
        assert "exog : array_like, optional" in doc
        assert "pred_kwds" not in doc
