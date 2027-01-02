"""
Generate the synthetic multiple-seasonal series used in test_tbats.py.

Run from this directory. The series is saved to tbats_multiple_seasonal.csv
and is read by tbats.R and test_tbats.py.
"""

import numpy as np
import pandas as pd

rng = np.random.default_rng(289220)
nobs = 730
t = np.arange(1, nobs + 1)
noise = np.zeros(nobs)
eps = rng.standard_normal(nobs)
for i in range(1, nobs):
    noise[i] = 0.5 * noise[i - 1] + eps[i]
y = (
    100
    + 0.01 * t
    + 5 * np.sin(2 * np.pi * t / 7)
    + 2 * np.cos(4 * np.pi * t / 7)
    + 8 * np.sin(2 * np.pi * t / 30.4375)
    + noise
)
pd.DataFrame({"y": np.round(y, 6)}).to_csv(
    "tbats_multiple_seasonal.csv", index=False
)
