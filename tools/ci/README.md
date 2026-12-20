# Continuous Integration Tools

These scripts are used to implement Continuous Integration on Azure and GitHub.
They should not be removed without careful consideration of the consequences.

## Slow tests

Tests marked `slow` run in only two Linux jobs of the Azure pipeline, the
oldest and the newest combination of Python and dependencies:

* `python_311`, Python 3.11 with the minimum versions of the dependencies
* `python_315_no_formulaic`, Python 3.15 with the latest releases

These jobs set `PYTEST_PATTERN` in `azure/azure_template_posix.yml` to select
all tests. Every other job skips the slow tests with
`-m "not slow and not joblib"` or `--skip-slow`. A new job skips the slow tests
unless it sets `PYTEST_PATTERN`.

## Coverage

Coverage is measured in two Linux jobs, `python_315_no_formulaic` and
`python_314t_latest`. On Python 3.14 and later, coverage.py measures branch
coverage with `sys.monitoring`, which adds little to the run time. On older
Python versions it uses a trace function: the Python 3.13 job that measured
coverage needed about 45% longer for its tests than the other jobs that run
the full test suite.
