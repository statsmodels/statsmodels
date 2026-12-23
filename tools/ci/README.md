# Continuous Integration Tools

These scripts are used to implement Continuous Integration on Azure and GitHub.
They should not be removed without careful consideration of the consequences.

## Slow tests

Tests marked `slow` run only in Linux jobs of the Azure pipeline on the oldest
and the newest combination of Python and dependencies:

* `python_311_slow`, Python 3.11 with the minimum versions of the
  dependencies, runs only the slow tests. `python_311` runs the other tests
  with the same versions. Together, with coverage, they took 52-54 minutes,
  close to the 60 minute limit of an Azure job, so they are two jobs.
* `python_315_no_formulaic`, Python 3.15 with the latest releases, runs all
  tests.
* `python_315_slow_x13`, Python 3.15, runs only the slow tests and the tests
  of the X-13 interface.

These jobs set `PYTEST_PATTERN` in `azure/azure_template_posix.yml` to select
the slow tests. Every other job skips the slow tests with
`-m "not slow and not joblib"` or `--skip-slow`. A new job skips the slow tests
unless it sets `PYTEST_PATTERN`.

## Coverage

Coverage is measured in the Linux jobs that set `coverage: true`:
`python_311`, `python_311_slow`, `python_314_pre`, `python_314t_latest`,
`python_315_slow_x13` and `python_315_no_formulaic`. Codecov merges the
reports of all jobs for a commit. On Python 3.14 and later, coverage.py
measures branch coverage with `sys.monitoring`, which adds little to the run
time. On older Python versions it uses a trace function: the Python 3.13 job
that measured coverage needed about 45% longer for its tests than the other
jobs that run the full test suite.
