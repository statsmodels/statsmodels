"""
The warnings of statsmodels point at the first caller outside statsmodels
"""

from statsmodels.compat.python import PYTHON_IMPL_WASM

import ast
from functools import partial
import importlib
import linecache
import os
from pathlib import Path
import re
import subprocess
import sys
import types
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import optimize

import statsmodels
from statsmodels import option_context
from statsmodels.base.distributed_estimation import (
    DistributedModel,
    _est_unregularized_naive,
    _join_naive,
)
from statsmodels.discrete.discrete_model import Logit
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.nonparametric import rank_compare_2ordinal
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.stattools import medcouple
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    LabelMatchingWarning,
    PerfectSeparationWarning,
    ValueWarning,
    _public_entry,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.mlemodel import MLEModel
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.statespace.varmax import VARMAX

PACKAGE = Path(statsmodels.__file__).parent

RNG = np.random.default_rng(12345)
ENDOG = RNG.standard_normal(60).cumsum()
EXOG = np.column_stack([np.ones(60), RNG.standard_normal(60)])
BINARY = (EXOG[:, 1] + RNG.standard_normal(60) > 0).astype(float)
# A large gap between the two groups, so that the optimizer reaches perfect
# prediction
SEPARATED = np.repeat([0.0, 1.0], 30)
SEPARATED_EXOG = np.column_stack([np.ones(60), 50 * (2 * SEPARATED - 1)])

# The calls that set the stacklevel in another way than
# stacklevel=_stacklevel_outside_statsmodels(), and what they pass. Add a call
# only if the helper would point at the wrong line.
EXCEPTIONS = {
    # runs during `import statsmodels`, which imports the standard library only
    ("_options.py", "_initial_value"): "4",
    # the `stacklevel` argument of the function, from the helper if not given
    ("tools/_validation/validation.py", "bool_like"): "stacklevel",
    ("tools/_validation/validation.py", "int_like"): "stacklevel",
    ("tools/_validation/validation.py", "float_like"): "stacklevel",
    ("tools/_validation/labels.py", "match_by_labels"): "level",
}
HELPER = "_stacklevel_outside_statsmodels()"


def _library_files(pattern):
    for path in sorted(PACKAGE.rglob(pattern)):
        relative = path.relative_to(PACKAGE)
        if "tests" not in relative.parts:
            yield relative.as_posix(), path.read_text(encoding="utf-8")


def _warn_calls(node, function="<module>"):
    """The calls of warnings.warn in a syntax tree, with their functions"""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        function = node.name
    if isinstance(node, ast.Call):
        if ast.unparse(node.func) in ("warnings.warn", "warn"):
            yield function, node
    for child in ast.iter_child_nodes(node):
        yield from _warn_calls(child, function)


def test_stacklevel_of_every_warning():
    other = {}
    wrong = []
    count = 0
    for name, source in _library_files("*.py"):
        for function, call in _warn_calls(ast.parse(source)):
            count += 1
            level = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}.get(
                "stacklevel"
            )
            if level == HELPER:
                continue
            if EXCEPTIONS.get((name, function)) == level:
                other[name, function] = level
            else:
                wrong.append(f"{name}:{call.lineno} stacklevel={level}")
    assert count > 100
    assert not wrong, (
        f"warnings.warn must pass stacklevel={HELPER}, so that the warning "
        "points at the code of the user:\n" + "\n".join(wrong)
    )
    # no entry of EXCEPTIONS is out of date
    assert other == EXCEPTIONS


def test_stacklevel_of_every_warning_in_cython():
    # Installations need not include the Cython sources
    wrong = []
    for pattern in ("*.pyx", "*.pyx.in"):
        for name, source in _library_files(pattern):
            for match in re.finditer(r"warnings\.warn\(", source):
                depth, end = 1, match.end()
                while depth:
                    depth += {"(": 1, ")": -1}.get(source[end], 0)
                    end += 1
                if f"stacklevel={HELPER}" not in source[match.start() : end]:
                    line = source.count("\n", 0, match.start()) + 1
                    wrong.append(f"{name}:{line}")
    assert not wrong


def _constructor():
    OLS(ENDOG + 1j, EXOG)


def _inherited_fit():
    Logit(BINARY, EXOG).fit(maxiter=1, disp=False)


def _cached_property_of_results():
    res = OLS(np.ones(10), np.ones((10, 1))).fit()
    _ = res.resid_pearson


def _unsupported_index_results():
    endog = pd.Series(ENDOG, index=np.arange(60)[::-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ValueWarning)
        return UnobservedComponents(endog, "llevel").smooth([1.0, 1.0])


def _property_of_results():
    res = _unsupported_index_results()
    _ = res.states


def _wrapped_method_of_results():
    res = UnobservedComponents(ENDOG, "llevel").smooth([1.0, 1.0])
    res.predict(0, 70, dynamic=65)


def _optimizer_callback():
    Logit(SEPARATED, SEPARATED_EXOG).fit(method="bfgs", disp=False)


def _numpy_callback():
    # medcouple calls numpy.apply_along_axis, which calls the code that warns
    medcouple(np.arange(5.0))


def _context_manager():
    model = ExponentialSmoothing(
        ENDOG, seasonal="add", seasonal_periods=4, initialization_method="estimated"
    )
    with model.fix_params({"initial_seasonal": 1.0}):
        pass


def _in_option_context():
    first = pd.Series([5, 6, 7], index=["a", "b", "c"])
    second = pd.Series([7, 5, 3], index=["c", "a", "b"])
    with option_context("future.match_labels", False):
        rank_compare_2ordinal(first, second)


def _pandas_decorator():
    # a warning of pandas, from the decorator that renames random_state
    mod = VARMAX(np.column_stack([ENDOG, EXOG[:, 1]]), order=(1, 0))
    res = mod.smooth(mod.start_params)
    res.simulate(3, random_state=1)


def _keyword_passed_on():
    # get_prediction passes its keywords to simulate, which renames them
    res = ETSModel(ENDOG).fit(disp=False)
    res.get_prediction(
        start=50,
        method="simulated",
        simulate_repetitions=2,
        random_state=np.random.RandomState(1),
    )


def _import_module():
    importlib.import_module("statsmodels.tools.sequences")


class _SemidefiniteObsCov(MLEModel):
    def __init__(self):
        super().__init__(np.column_stack([ENDOG, ENDOG]), k_states=1)
        self.ssm.initialize_stationary()
        self["design"] = np.ones((2, 1))
        self["transition", 0, 0] = 0.5
        self["selection", 0, 0] = 1.0
        self["state_cov", 0, 0] = 1.0
        self["obs_cov"] = np.ones((2, 2))


def _cython():
    _SemidefiniteObsCov().loglike([])


@pytest.mark.parametrize(
    "func, category, message, line",
    [
        pytest.param(
            _constructor,
            FutureWarning,
            "complex with a nonzero imaginary part",
            "OLS(ENDOG + 1j, EXOG)",
            id="constructor",
        ),
        pytest.param(
            _inherited_fit,
            ConvergenceWarning,
            "failed to converge",
            "Logit(BINARY, EXOG).fit(maxiter=1, disp=False)",
            id="inherited-method",
        ),
        pytest.param(
            _cached_property_of_results,
            RuntimeWarning,
            "All residuals are 0",
            "_ = res.resid_pearson",
            id="results-wrapper-cached-property",
        ),
        pytest.param(
            _property_of_results,
            ValueWarning,
            "No supported index",
            "_ = res.states",
            id="results-wrapper-property",
        ),
        pytest.param(
            _wrapped_method_of_results,
            ValueWarning,
            "Dynamic prediction specified",
            "res.predict(0, 70, dynamic=65)",
            id="results-wrapper-method",
        ),
        pytest.param(
            _optimizer_callback,
            PerfectSeparationWarning,
            "Perfect separation",
            'Logit(SEPARATED, SEPARATED_EXOG).fit(method="bfgs", disp=False)',
            id="scipy-optimizer-callback",
        ),
        pytest.param(
            _numpy_callback,
            UserWarning,
            "Fast medcouple algorithm",
            "medcouple(np.arange(5.0))",
            id="numpy-callback",
        ),
        pytest.param(
            _context_manager,
            FutureWarning,
            'The key "initial_seasonal" is deprecated',
            'with model.fix_params({"initial_seasonal": 1.0}):',
            id="context-manager",
        ),
        pytest.param(
            _in_option_context,
            LabelMatchingWarning,
            "pairs labelled inputs by position",
            "rank_compare_2ordinal(first, second)",
            id="option_context",
        ),
        pytest.param(
            _pandas_decorator,
            FutureWarning,
            "'random_state' keyword is deprecated",
            "res.simulate(3, random_state=1)",
            id="pandas-decorator",
        ),
        pytest.param(
            _keyword_passed_on,
            FutureWarning,
            "'random_state' keyword is deprecated",
            "res.get_prediction(",
            id="keyword-passed-on",
        ),
        pytest.param(
            _import_module,
            FutureWarning,
            "statsmodels.tools.sequences is deprecated",
            'importlib.import_module("statsmodels.tools.sequences")',
            id="import_module",
        ),
        pytest.param(
            _cython,
            UserWarning,
            "Positive semi-definite observation covariance",
            "_SemidefiniteObsCov().loglike([])",
            id="cython",
        ),
    ],
)
def test_warning_points_at_the_user_line(monkeypatch, func, category, message, line):
    if func is _import_module:
        # import it again, and restore the module of the other tests
        monkeypatch.delitem(sys.modules, "statsmodels.tools.sequences", raising=False)
    with pytest.warns(category, match=message) as record:
        func()
    found = [w for w in record if re.search(message, str(w.message))]
    for w in found:
        assert w.filename == __file__
        assert linecache.getline(__file__, w.lineno).strip() == line


def _fit_distributed(joblib):
    model = DistributedModel(
        2,
        model_class=Logit,
        estimation_method=_est_unregularized_naive,
        join_method=_join_naive,
    )
    data = zip(np.array_split(BINARY, 2), np.array_split(EXOG, 2), strict=True)
    model.fit(
        data,
        parallel_method="joblib",
        parallel_backend=joblib.parallel_backend("sequential"),
        fit_kwds={"maxiter": 1, "disp": False},
    )


@pytest.mark.joblib
def test_warning_in_joblib_called_by_statsmodels():
    joblib = pytest.importorskip("joblib")
    with pytest.warns(ConvergenceWarning) as record:
        _fit_distributed(joblib)
    for w in record.list:
        if issubclass(w.category, ConvergenceWarning):
            assert w.filename == __file__
            assert linecache.getline(__file__, w.lineno).strip() == "model.fit("


def test_warning_in_scipy_called_by_the_user():
    # statsmodels did not call scipy, so the line that calls the statsmodels
    # function is in scipy
    power = NormalIndPower().power
    with pytest.warns(FutureWarning, match="deprecated alias") as record:
        optimize.minimize_scalar(
            power, bounds=(0.1, 1.0), args=(50, 0.05, 1, "2s"), method="bounded"
        )
    for w in record:
        assert Path(w.filename).parent == Path(optimize.__file__).parent


@pytest.mark.joblib
def test_warning_in_joblib_called_by_the_user():
    joblib = pytest.importorskip("joblib")
    power = joblib.delayed(NormalIndPower().power)
    with pytest.warns(FutureWarning, match="deprecated alias") as record:
        joblib.Parallel(n_jobs=1)([power(0.5, 50, 0.05, 1, "2s")])
    for w in record:
        assert Path(w.filename).parent == Path(joblib.__file__).parent


def _objective(x):
    warnings.warn("here", UserWarning, stacklevel=_stacklevel_outside_statsmodels())
    ENTRIES.append(_public_entry()[0])
    return x**2


# the name that _minimize looks up, here and in the namespace of _as_library
objective = _objective


def _minimize():
    return optimize.minimize_scalar(objective, bounds=(-1, 1), method="bounded")


ENTRIES = []


def _as_library(*functions):
    # The functions above as if they were statsmodels code
    namespace = {
        "__name__": "statsmodels.tools._library",
        "__builtins__": __builtins__,
        "warnings": warnings,
        "optimize": optimize,
        "ENTRIES": ENTRIES,
        "_public_entry": _public_entry,
        "_stacklevel_outside_statsmodels": _stacklevel_outside_statsmodels,
    }
    for func in functions:
        name = func.__name__.lstrip("_")
        code = func.__code__.replace(co_name=name)
        namespace[name] = types.FunctionType(code, namespace, name)
    return namespace


@pytest.mark.parametrize("called_by_library", [True, False])
def test_public_entry_and_callbacks(called_by_library):
    library = _as_library(_objective, _minimize)
    ENTRIES.clear()
    if called_by_library:
        call = library["minimize"]
    else:
        call = partial(
            optimize.minimize_scalar,
            library["objective"],
            bounds=(-1, 1),
            method="bounded",
        )
    with pytest.warns(UserWarning, match="here") as record:
        call()
    if called_by_library:
        # the user called minimize, which calls scipy
        assert set(ENTRIES) == {"minimize"}
        assert {w.filename for w in record} == {__file__}
    else:
        # the user called scipy, which calls objective
        assert set(ENTRIES) == {"objective"}
        folders = {Path(w.filename).parent for w in record}
        assert folders == {Path(optimize.__file__).parent}


ENVIRONMENT_VARIABLE = """\
import warnings

warnings.simplefilter("always")
import statsmodels
"""


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="no subprocesses in Pyodide")
def test_warning_of_environment_variable(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(ENVIRONMENT_VARIABLE, encoding="utf-8")
    env = {**os.environ, "STATSMODELS_FUTURE_MATCH_LABELS": "maybe"}
    env["PYTHONPATH"] = os.pathsep.join(
        path for path in [str(PACKAGE.parent), env.get("PYTHONPATH")] if path
    )
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        env=env,
        cwd=tmp_path,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr.decode()
    assert f"{script}:4: RuntimeWarning" in proc.stderr.decode()
