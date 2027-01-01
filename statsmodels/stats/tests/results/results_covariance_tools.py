"""
Data and R results of generate_results_covariance_tools.R

The data are simulated, 60 rounded observations in 12 groups of 5. The versions
of R and of the packages are in ``results_r["versions"]``.
"""

import json
from pathlib import Path

import pandas as pd

_path = Path(__file__).parent
data = pd.read_csv(_path / "covariance_tools_data.csv")
results_r = json.loads((_path / "covariance_tools_R.json").read_text(encoding="utf-8"))
