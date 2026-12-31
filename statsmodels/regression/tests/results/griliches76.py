"""
Griliches (1976) wage data, the data set of the linear IV and GMM tests
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

from statsmodels.tools.tools import add_constant


def get_griliches76_data():
    curdir = os.path.split(__file__)[0]
    path = Path(curdir).joinpath("griliches76.dta")
    griliches76_data = pd.read_stata(path)

    # create year dummies
    years = griliches76_data["year"].unique().astype(int)
    N = griliches76_data.shape[0]

    for yr in years:
        griliches76_data[f"D_{yr:d}"] = np.zeros(N)
        for i in range(N):
            if griliches76_data.loc[griliches76_data.index[i], "year"] == yr:
                griliches76_data.loc[griliches76_data.index[i], f"D_{yr:d}"] = 1
            else:
                pass

    griliches76_data["const"] = 1

    X = add_constant(
        griliches76_data[
            [
                "s",
                "iq",
                "expr",
                "tenure",
                "rns",
                "smsa",
                "D_67",
                "D_68",
                "D_69",
                "D_70",
                "D_71",
                "D_73",
            ]
        ],
        # prepend=False)  # for Stata comparison
        prepend=True,
    )  # for R comparison

    Z = add_constant(
        griliches76_data[
            [
                "expr",
                "tenure",
                "rns",
                "smsa",
                "D_67",
                "D_68",
                "D_69",
                "D_70",
                "D_71",
                "D_73",
                "med",
                "kww",
                "age",
                "mrt",
            ]
        ]
    )
    Y = griliches76_data["lw"]

    return Y, X, Z
