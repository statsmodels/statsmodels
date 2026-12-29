#!/usr/bin/env python
"""
Run the examples in the docstrings of the installed statsmodels

Each docstring is written to a text file that pytest runs as a doctest. An
example in a text file starts with an empty namespace, so that it must import
and define all that it uses. ``pytest --doctest-modules`` would let it use the
names of the module that contains it.

Numbers are compared to the precision that the docstring shows. ``...``
matches any text. Use ``# doctest: +SKIP`` for a line that cannot run.

Examples
--------
Run all examples, or only those of some modules. All other arguments are passed
to pytest::

    python tools/check_docstring_examples.py -n auto
    python tools/check_docstring_examples.py statsmodels.tsa statsmodels.stats
"""
import importlib
import inspect
import os
from pathlib import Path
import pkgutil
import shutil
import subprocess
import sys
import tempfile
import warnings

# Docstrings whose examples fail, with the reason. Remove the entry in the pull
# request that fixes the example.
KNOWN_FAILURES = {
    "statsmodels.robust.tools._var_normal": "integrates across jumps",
    "statsmodels.sandbox.distributions.extras.mvstdnormcdf": "needs SciPy < 1.16",
    "statsmodels.sandbox.distributions.mv_normal.expect_mc_bounds": "random",
    "statsmodels.tsa.statespace.mlemodel.MLEResults.extend": "object dtype",
    "statsmodels.tsa.tsatools.lagmat": "gh-12529",
}

SKIP_PACKAGES = {"tests", "examples"}


def iter_modules(prefixes):
    """Import the modules of statsmodels, without tests and examples"""
    import statsmodels

    def walk(path, package):
        for info in pkgutil.iter_modules(path, package + "."):
            if info.name.rpartition(".")[2] in SKIP_PACKAGES | {"conftest"}:
                continue
            try:
                module = importlib.import_module(info.name)
            except ModuleNotFoundError as exc:
                # an optional dependency
                print(f"Skipping {info.name}: {exc}")
                continue
            yield module
            if info.ispkg:
                yield from walk(module.__path__, info.name)

    for module in [statsmodels, *walk(statsmodels.__path__, "statsmodels")]:
        name = module.__name__
        if not prefixes or any(f"{name}.".startswith(f"{p}.") for p in prefixes):
            yield module


def iter_docstrings(module):
    """Names and docstrings of a module and of what it defines"""

    def walk(obj, name):
        yield name, inspect.getdoc(obj)
        if inspect.isclass(obj):
            for key, member in vars(obj).items():
                if isinstance(member, (staticmethod, classmethod)):
                    member = member.__func__
                if inspect.isclass(member) and member.__module__ != module.__name__:
                    continue
                if not key.startswith("__") or key in ("__init__", "__call__"):
                    # vars, not getattr, to have the docstring of a property
                    yield from walk(member, f"{name}.{key}")

    yield module.__name__, module.__doc__
    for key, obj in vars(module).items():
        if getattr(obj, "__module__", None) == module.__name__ and callable(obj):
            yield from walk(obj, f"{module.__name__}.{key}")


def main():
    args = sys.argv[1:]
    modules = [arg for arg in args if arg.partition(".")[0] == "statsmodels"]
    pytest_args = [arg for arg in args if arg not in modules]

    os.environ["MPLBACKEND"] = "Agg"
    docstrings = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for module in iter_modules(modules):
            for name, doc in iter_docstrings(module):
                if isinstance(doc, str) and ">>>" in doc:
                    # an alias or an inherited docstring runs once
                    docstrings.setdefault(inspect.cleandoc(doc), name)

    with tempfile.TemporaryDirectory() as directory:
        for doc, name in docstrings.items():
            if name not in KNOWN_FAILURES:
                path = Path(directory) / f"{name}.txt"
                path.write_text(doc + "\n", encoding="utf-8")
        # As conftest.py it is also loaded by the workers of pytest-xdist
        shutil.copy(
            Path(__file__).with_name("retry_downloads.py"),
            Path(directory) / "conftest.py",
        )
        # pytest runs in the empty directory because some examples write files
        command = [
            sys.executable, "-m", "pytest", "--rootdir=.", "--doctest-glob=*.txt",
            "--doctest-continue-on-failure", "-p", "no:cacheprovider",
            "-p", "no:randomly", "-o",
            "doctest_optionflags=NUMBER ELLIPSIS NORMALIZE_WHITESPACE",
            *pytest_args,
        ]
        return subprocess.run(command, cwd=directory, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
