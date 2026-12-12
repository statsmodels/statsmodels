"""
Deprecated sandbox

The tested parts of the sandbox moved into statsmodels. Everything else in
statsmodels.sandbox is deprecated and will be removed after statsmodels 0.18
is released. See the sandbox page of the documentation for where each part
went.
"""

from statsmodels.tools._test_runner import PytestTester

test = PytestTester()
