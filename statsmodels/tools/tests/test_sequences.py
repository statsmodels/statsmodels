from statsmodels.compat.scipy import SEED_RNG

import importlib
import sys
import warnings

import numpy as np
import numpy.testing as npt
import pytest
from scipy.stats import qmc

MODULE = "statsmodels.tools.sequences"


@pytest.fixture(scope="module")
def sequences():
    # The module is deprecated and warns when it is imported
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", r"statsmodels\.tools\.sequences is deprecated", FutureWarning
        )
        return importlib.import_module(MODULE)


@pytest.mark.thread_unsafe(reason="removes the module from sys.modules")
def test_import_deprecated(monkeypatch):
    # remove the module, so that it is executed again whichever test
    # imported it first
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    with pytest.warns(
        FutureWarning, match=r"tools\.sequences is deprecated.*scipy\.stats\.qmc"
    ) as record:
        import statsmodels.tools.sequences as module
    # the warning points at the import
    assert record[0].filename == __file__
    assert callable(module.halton)


def test_discrepancy(sequences):
    space_0 = [[0.1, 0.5], [0.2, 0.4], [0.3, 0.3], [0.4, 0.2], [0.5, 0.1]]
    space_1 = [[1, 3], [2, 6], [3, 2], [4, 5], [5, 1], [6, 4]]
    space_2 = [[1, 5], [2, 4], [3, 3], [4, 2], [5, 1], [6, 6]]

    corners = np.array([[0.5, 0.5], [6.5, 6.5]])

    npt.assert_allclose(sequences.discrepancy(space_0), 0.1353, atol=1e-4)

    # From Fang et al. Design and modeling for computer experiments, 2006
    npt.assert_allclose(sequences.discrepancy(space_1, corners), 0.0081, atol=1e-4)
    npt.assert_allclose(sequences.discrepancy(space_2, corners), 0.0105, atol=1e-4)


def test_van_der_corput(sequences):
    sample = sequences.van_der_corput(10)
    out = [0.0, 0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0625, 0.5625]
    npt.assert_almost_equal(sample, out)

    sample = sequences.van_der_corput(5, start_index=3)
    out = [0.75, 0.125, 0.625, 0.375, 0.875]
    npt.assert_almost_equal(sample, out)


def test_primes(sequences):
    primes = sequences.primes_from_2_to(50)
    out = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]
    npt.assert_allclose(primes, out)


def test_halton(sequences):
    corners = np.array([[0, 2], [10, 5]])
    sample = sequences.halton(dim=2, n_sample=5, bounds=corners)

    out = np.array([[5.0, 3.0], [2.5, 4.0], [7.5, 2.3], [1.25, 3.3], [6.25, 4.3]])
    npt.assert_almost_equal(sample, out, decimal=1)

    sample = sequences.halton(dim=2, n_sample=3, bounds=corners, start_index=2)
    out = np.array([[7.5, 2.3], [1.25, 3.3], [6.25, 4.3]])
    npt.assert_almost_equal(sample, out, decimal=1)


def test_halton_unit_cube(sequences):
    # Radical inverses of 1, ..., 5 in base 2 and base 3
    sample = sequences.halton(dim=2, n_sample=5)
    out = np.array(
        [[1 / 2, 1 / 3], [1 / 4, 2 / 3], [3 / 4, 1 / 9], [1 / 8, 4 / 9], [5 / 8, 7 / 9]]
    )
    npt.assert_allclose(sample, out, rtol=1e-15)


@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("start_index", [0, 7])
def test_halton_scipy(sequences, start_index, bounded):
    # The unscrambled Halton sequence of scipy starts with the point 0, which
    # halton skips, so it returns the points start_index + 1, ...
    dim, n_sample = 5, 40
    halton = qmc.Halton(d=dim, scramble=False, **{SEED_RNG: 0})
    expected = halton.random(start_index + n_sample + 1)
    expected = expected[start_index + 1 :]
    bounds = None
    if bounded:
        bounds = np.array([np.arange(dim), np.arange(dim) + np.arange(1, dim + 1)])
        expected = expected * np.arange(1, dim + 1) + np.arange(dim)
    sample = sequences.halton(dim, n_sample, bounds=bounds, start_index=start_index)
    npt.assert_allclose(sample, expected, rtol=1e-13)


def _is_prime(p):
    return p > 1 and all(p % d for d in range(2, int(p**0.5) + 1))


@pytest.mark.parametrize("n", [15, 168, 200])
def test_primes_array(sequences, n):
    # The first 168 primes are those below 1000, which come from a table, and
    # the 200th prime is 1223, which comes from the sieve
    primes = sequences.n_primes(n)
    assert isinstance(primes, np.ndarray)
    assert len(primes) == n
    assert all(_is_prime(p) for p in primes)
    assert np.all(np.diff(primes) > 0)
    assert primes[-1] == {15: 47, 168: 997, 200: 1223}[n]
