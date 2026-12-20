.. _testing:

Testing
=======

.. _dev-environment:

Setting up development environment locally
------------------------------------------
Follow our :ref:`installation instructions <install>` and set up a suitable
environment to build statsmodels from source. We recommend that you develop
using a development install of statsmodels in a `venv` by running:

.. code-block:: bash

    python -m venv .venv

Activate the environment before installing. On Linux/macOS:

.. code-block:: bash

    source .venv/bin/activate

On Windows:

.. code-block:: bash

    .venv\Scripts\activate

Then install the development dependencies, the ``dev`` dependency group of
``pyproject.toml``, and statsmodels in editable mode:

.. code-block:: bash

    python -m pip install --group dev
    python -m pip install --no-build-isolation -e .

from the root directory of the git repository. ``--group`` requires pip 25.1
or later, and the flag ``-e`` is for editable.

This command compiles the C code and adds statsmodels to your active python
environment by creating links from your python environment's libraries
to the statsmodels source code. Therefore, changes to pure python code will
be immediately available to the user without a re-install. Changes to C code or
Cython code are compiled the next time statsmodels is imported.

Test Driven Development
-----------------------
We strive to follow a `Test Driven Development (TDD) <https://en.wikipedia.org/wiki/Test-driven_development>`_ pattern.
All models or statistical functions that are added to the main code base are to have
tests versus an existing statistical package, if possible.

Introduction to pytest
----------------------
Like many packages, statsmodels uses the `pytest testing system <https://docs.pytest.org/en/latest/contents.html>`__ and the convenient extensions in `numpy.testing <https://numpy.org/doc/stable/reference/routines.testing.html>`__.  Pytest will find any file, directory, function, or class name that starts with ``test`` or ``Test`` (classes only). Test function should start with ``test``, test classes should start with ``Test``. These functions and classes should be placed in files with names beginning with ``test`` in a directory called ``tests``.

.. _run-tests:

Running Tests
-------------
Test are run from the command line by calling ``pytest``. Directly running tests using
pytest requires an editable install of statsmodels as described above.

Tests can be run at different levels of granularity:

* Project level, which runs all tests.  Running the entire test suite is slow
  and normally this would only be needed if making deep changes to statsmodels.

.. code-block:: bash

    pytest statsmodels

* Folder level, which runs all tests below a folder

.. code-block:: bash

    pytest statsmodels/regression/tests

* File level, which runs all tests in a file

.. code-block:: bash

    pytest statsmodels/regression/tests/test_regression.py

* Class level, which runs all tests in a class

.. code-block:: bash

    pytest statsmodels/regression/tests/test_regression.py::TestOLS

* Test level, which runs a single test.  The first example runs a test in a
  class.  The second runs a stand alone test.

.. code-block:: bash

    pytest statsmodels/regression/tests/test_regression.py::TestOLS::test_missing
    pytest statsmodels/regression/tests/test_regression.py::test_ridge

How To Write A Test
-------------------
New tests use plain ``pytest``: test functions, ``pytest.mark.parametrize``
for several cases, and ``pytest`` fixtures for shared setup. Do not use
``unittest.TestCase`` for new tests. Parts of the test suite still use older
patterns; follow the conventions below in new tests even when the
surrounding code does not. The project's
`AGENTS.md <https://github.com/statsmodels/statsmodels/blob/main/AGENTS.md>`__
lists these conventions in short form, and NumPy's
`testing guidelines <https://github.com/numpy/numpy/blob/main/doc/TESTS.rst>`__
are a good introduction to testing with ``pytest`` and ``numpy.testing``.

Compare against a reference
~~~~~~~~~~~~~~~~~~~~~~~~~~~
A test must check that a result is correct, not only that it runs or has
the right shape. Compare it with a closed-form result or with values from
another statistical package. Use ``pytest.mark.parametrize`` to cover the
cases that the code treats differently:

.. code-block:: python

    import numpy as np
    from numpy.testing import assert_allclose
    import pytest
    from scipy import stats

    from statsmodels.stats.proportion import proportion_confint


    @pytest.mark.parametrize("alpha", [0.01, 0.05, 0.1])
    @pytest.mark.parametrize("count", [5, 30, 95])
    def test_proportion_confint_wilson(count, alpha):
        # Closed form of the Wilson score interval
        nobs = 100
        p = count / nobs
        z = stats.norm.isf(alpha / 2)
        denom = 1 + z**2 / nobs
        center = (p + z**2 / (2 * nobs)) / denom
        half = z / denom * np.sqrt(p * (1 - p) / nobs + z**2 / (4 * nobs**2))
        lower, upper = proportion_confint(count, nobs, alpha=alpha, method="wilson")
        assert_allclose([lower, upper], [center - half, center + half], rtol=1e-12)

Compare floating point values with ``numpy.testing.assert_allclose`` and a
relative tolerance, ``rtol``, never with ``==``. The default absolute
tolerance of ``assert_allclose`` is 0; if you need an ``atol``, add a comment
that says why. Do not assert that a value is exactly zero when it is zero
only up to rounding. For example, with ``count=0`` the lower bound above is
exactly 0 in statsmodels but about ``3e-18`` in the closed form, so that
case needs an ``atol``.

Fixtures and random data
~~~~~~~~~~~~~~~~~~~~~~~~
Put setup that several tests share in a fixture. Simulate data with a
seeded ``numpy.random.Generator``:

.. code-block:: python

    import numpy as np
    from numpy.testing import assert_allclose
    import pytest

    import statsmodels.api as sm


    @pytest.fixture
    def regression_data():
        rng = np.random.default_rng(20261213)
        exog = sm.add_constant(rng.standard_normal((200, 2)))
        endog = exog @ np.array([1.0, 0.5, -0.5]) + rng.standard_normal(200)
        return endog, exog


    def test_ols_params(regression_data):
        endog, exog = regression_data
        res = sm.OLS(endog, exog).fit()
        expected = np.linalg.solve(exog.T @ exog, exog.T @ endog)
        assert_allclose(res.params, expected, rtol=1e-10)


    def test_ols_invalid_missing(regression_data):
        endog, exog = regression_data
        with pytest.raises(ValueError, match="missing must be one of"):
            sm.OLS(endog, exog, missing="unknown")

Do not use the global NumPy random state (``np.random.seed``,
``np.random.randn`` and so on). An automatic fixture in
``statsmodels/conftest.py`` fails every test that changes it. If a test must
use it, mark the test with ``@pytest.mark.singleton_randomstate``.

Errors and warnings
~~~~~~~~~~~~~~~~~~~
Check an expected exception with ``pytest.raises`` and an expected warning
with ``pytest.warns``, both with ``match=`` so that the test fails if a
different error or warning is raised. The ``filterwarnings`` setting in
``pyproject.toml`` turns a list of warnings into errors, among them
deprecation warnings of NumPy, SciPy and pandas and the ``FutureWarning`` of
deprecated statsmodels options, so a test that triggers one of them fails.
The list grows over time, so a test should not emit any warning that it
does not check.

Testing a model against reference results
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Often we want to test a whole model, with many results, against the results
of another package, and run the same checks for several models or fitting
methods. Many model tests, for example ``test_discrete.py``, use a mixin
class with the shared tests and one test class for each fit. A pared down
version looks like this:

.. code-block:: python

    from numpy.testing import assert_allclose

    import statsmodels.api as sm

    from .results.results_discrete import Spector


    class CheckDiscreteResults:
        # res1 is the statsmodels result, res2 holds the reference values
        rtol_tvalues = 1e-4

        def test_params(self):
            assert_allclose(self.res1.params, self.res2.params, rtol=1e-4)

        def test_tvalues(self):
            assert_allclose(self.res1.tvalues, self.res2.z, rtol=self.rtol_tvalues)


    class TestProbitNewton(CheckDiscreteResults):
        @classmethod
        def setup_class(cls):
            data = sm.datasets.spector.load()
            exog = sm.add_constant(data.exog, prepend=False)
            cls.res1 = sm.Probit(data.endog, exog).fit(method="newton", disp=0)
            cls.res2 = Spector.probit


    class TestLogitBFGS(CheckDiscreteResults):
        rtol_tvalues = 1e-3

        @classmethod
        def setup_class(cls):
            data = sm.datasets.spector.load()
            exog = sm.add_constant(data.exog, prepend=False)
            cls.res1 = sm.Logit(data.endog, exog).fit(method="bfgs", disp=0)
            cls.res2 = Spector.logit

The mixin class ``CheckDiscreteResults`` does not start with ``Test``, so
``pytest`` collects its tests only through the classes that inherit from it.
Each test class fits its model once in the ``setup_class`` class method,
which ``pytest`` calls once before the tests of the class, instead of once
for every test. A subclass can change a tolerance, as ``TestLogitBFGS``
does for ``rtol_tvalues``. These classes are plain ``pytest`` classes, not
``unittest.TestCase`` classes.

Test Results
------------
The test results are the final piece of the above example. For many tests, especially those for the
models, there are many results against which you would like to test. It makes sense then to separate
the hard-coded results from the actual tests to make the tests more readable. If there are only a few
results it's not necessary to separate the results. We often take results from some other statistical
package. It is important to document where you got the results from and why they might differ from
the results that we get. Each tests folder has a results subdirectory. Consider the folder structure
for the discrete models::

    tests/
        __init__.py
        test_discrete.py
        results/
            __init__.py
            results_discrete.py
            nbinom_resids.csv

It is up to you how best to structure the results. In the discrete model example, you will notice
that there are result classes based around particular datasets with a method for loading different
model results for that dataset. You can also include text files that hold results to be loaded by
results classes if it is easier than putting them in the class itself.

Speeding up full runs
---------------------
Running the full test suite is slow. Fortunately it is only necessary to run the full suite when
making low-level changes (e.g., to ``statsmodels.base``). There are two methods available to
speed up runs of the full test suite when needed.

* Run the tests in parallel with ``pytest-xdist``, which the ``test`` and
  ``dev`` dependency groups install. Limit the linear algebra library to one
  thread per process, so that the parallel test processes do not compete
  for the CPU cores. NumPy from PyPI uses OpenBLAS:

  .. code-block:: bash

     export OPENBLAS_NUM_THREADS=1
     pytest -n auto statsmodels

  In Windows PowerShell, set the variable with ``$env:OPENBLAS_NUM_THREADS=1``.
  If your NumPy uses MKL, set ``MKL_NUM_THREADS=1`` instead.

* Skip the slow tests and the tests that run example code, which are marked
  ``slow`` and ``example``:

  .. code-block:: bash

     pytest -m "not slow and not example" statsmodels

You can combine these two approaches for faster runs. This is the standard
command to run the full test suite:

.. code-block:: bash

   export OPENBLAS_NUM_THREADS=1
   pytest -n auto -m "not slow and not example" statsmodels


The ``test()`` method
---------------------
The root of statsmodels and all submodules expose a ``test()`` method which can
be used to run all tests either in the package (``statsmodels.test()``) or in
a module (``statsmodels.regression.test()``).  This method allows tests to be
run from an install copy of statsmodels even it is was not installed using the
*editable* flag as described above. This method is required for testing wheels in
release builds and is **not** recommended for development.

Using this method, all tests are run using:

.. code-block:: python

   import statsmodels.api as sm
   sm.test()

Submodules tests are run using:

.. code-block:: python

    sm.discrete.test()

.. autosummary::
   :toctree: generated/

   ~statsmodels.__init__.test
