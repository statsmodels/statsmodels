"""
Generate the data of the tests of fit_collinear, fit_collinear_data.csv

The R script fit_collinear.R reads the data and writes the reference results
that are used in results_fit_collinear.py.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(6935)
nobs = 60

x1, x2, x4 = rng.standard_normal((3, nobs))
x3 = x1 + x2
y = 1.0 + 0.4 * x1 - 0.2 * x2 + 0.05 * x4 + rng.standard_normal(nobs)
w = rng.uniform(0.5, 2.0, nobs)

# two factors with an empty cell, the cell (a=3, b=3)
cells = [(i, j) for i in range(1, 4) for j in range(1, 4) if (i, j) != (3, 3)]
idx = rng.integers(0, len(cells), nobs)
idx[: len(cells)] = np.arange(len(cells))
a = np.array([cells[k][0] for k in idx])
b = np.array([cells[k][1] for k in idx])
yb = 1.0 + 0.5 * (a == 2) - 0.7 * (b == 3) + rng.standard_normal(nobs)

# a full set of dummy variables next to the constant
g = rng.integers(1, 4, nobs)
d1, d2, d3 = ((g == i).astype(float) for i in (1, 2, 3))
z = rng.standard_normal(nobs)
yd = 0.5 + 0.8 * d2 - 0.4 * d3 + 0.3 * z + rng.standard_normal(nobs)

data = pd.DataFrame(
    {
        "y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4, "w": w,
        "a": a, "b": b, "yb": yb,
        "d1": d1, "d2": d2, "d3": d3, "z": z, "yd": yd,
    }
)
data.to_csv("fit_collinear_data.csv", index=False, float_format="%.17g")
