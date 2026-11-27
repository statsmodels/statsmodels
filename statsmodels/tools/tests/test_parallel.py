from math import sqrt
import multiprocessing
import sys
import warnings

from numpy import arange, testing
import pytest

from statsmodels.tools.parallel import parallel_func
from statsmodels.tools.sm_exceptions import ModuleUnavailableWarning


@pytest.mark.joblib
@pytest.mark.thread_unsafe(reason="uses joblib which is not thread safe")
def test_parallel():
    x = arange(10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parallel, p_func, n_jobs = parallel_func(sqrt, n_jobs=2, verbose=0)
        y = parallel(p_func(i**2) for i in range(10))
    testing.assert_equal(x, y)


def _cpu_count_unknown():
    raise NotImplementedError("cannot determine number of cpus")


@pytest.mark.joblib
@pytest.mark.thread_unsafe(reason="replaces multiprocessing.cpu_count")
def test_parallel_all_cpus(monkeypatch):
    # n_jobs=-1 is replaced by the number of CPUs
    joblib = pytest.importorskip("joblib")
    monkeypatch.setattr(multiprocessing, "cpu_count", lambda: 7)
    parallel, _, n_jobs = parallel_func(sqrt, n_jobs=-1, verbose=0)
    assert isinstance(parallel, joblib.Parallel)
    assert n_jobs == 7


@pytest.mark.joblib
@pytest.mark.thread_unsafe(reason="replaces multiprocessing.cpu_count")
def test_parallel_all_cpus_unknown(monkeypatch):
    # if the number of CPUs is unknown, n_jobs=-1 is replaced by 1
    pytest.importorskip("joblib")
    monkeypatch.setattr(multiprocessing, "cpu_count", _cpu_count_unknown)
    with pytest.warns(ModuleUnavailableWarning, match="multiprocessing"):
        _, _, n_jobs = parallel_func(sqrt, n_jobs=-1, verbose=0)
    assert n_jobs == 1


# Not marked joblib: joblib is never imported
@pytest.mark.thread_unsafe(reason="hides joblib by changing sys.modules")
def test_parallel_without_joblib(monkeypatch):
    # a None entry in sys.modules makes the import raise ImportError
    monkeypatch.setitem(sys.modules, "joblib", None)
    monkeypatch.setitem(sys.modules, "sklearn", None)
    with pytest.warns(ModuleUnavailableWarning, match="joblib"):
        parallel, p_func, n_jobs = parallel_func(sqrt, n_jobs=2, verbose=0)
    assert n_jobs == 1
    assert p_func is sqrt
    y = parallel(p_func(i**2) for i in range(10))
    assert isinstance(y, list)
    testing.assert_allclose(y, arange(10.0), rtol=1e-15)
