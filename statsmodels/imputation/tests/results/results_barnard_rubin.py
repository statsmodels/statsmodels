"""
Reference values for pooling the fits to multiply imputed data sets

mi_imputed_datasets.csv holds five imputed data sets of n = 60
observations: y and x2 are complete, and the missing values of x1 (35%)
were imputed by MICEData. Columns x1_1, ..., x1_5 are x1 in each data set.

The fits of lm(y ~ x1 + x2) to the five data sets were pooled with
mice::pool (mice 3.19.0, R 4.6.2):

    fits <- lapply(datasets, function(d) lm(y ~ x1 + x2, data = d))
    p <- pool(as.mira(fits))  # dfcom = 57, the df.residual of lm
    summary(p, conf.int = TRUE, conf.level = 0.95)  # also 0.90
    p2 <- pool(as.mira(fits), dfcom = Inf)  # large-sample df
    summary(p2, conf.int = TRUE, conf.level = 0.95)  # also 0.90

The large-sample degrees of freedom and fractions of missing information
are also those of mitools::MIcombine (mitools 2.7) without df.complete.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def imputed_datasets():
    """The five imputed data sets, a list of DataFrames"""
    wide = pd.read_csv(Path(__file__).parent / "mi_imputed_datasets.csv")
    return [
        pd.DataFrame({"y": wide["y"], "x1": wide[f"x1_{i}"], "x2": wide["x2"]})
        for i in range(1, 6)
    ]


params = [1.037829200885213, 0.536961691769012, -0.509798552317032]
bse = [0.146403524434704, 0.184781193337761, 0.140575390928446]
# (1 + 1/m) B / T, the fraction of missing information without the df term
lam = [0.148466368895369, 0.281118593913425, 0.148855987956767]

# dfcom = 57
dfcom_57 = {
    "dfcom": 57.0,
    "df": [37.2805141780795, 22.2208233063863, 37.2267815886986],
    "fmi": [0.190746545724295, 0.338125567663132, 0.191173269053018],
    "pvalues": [2.07143026046052e-08, 8.13978707458438e-03, 8.55895610602228e-04],
    "conf_int_95": [
        [0.741262807328135, 1.334395594442291],
        [0.153969630455241, 0.919953753082783],
        [-0.794572791135975, -0.225024313498090],
    ],
    "conf_int_90": [
        [0.790880457803138, 1.284777943967288],
        [0.219804131299613, 0.854119252238411],
        [-0.746925307828377, -0.272671796805687],
    ],
}

# dfcom = Inf
dfcom_inf = {
    "dfcom": np.inf,
    "df": [181.4695730522562, 50.6151872071405, 180.5208510753181],
    "fmi": [0.157698608304992, 0.307934928744420, 0.158131707931429],
    "pvalues": [2.90486756909197e-11, 5.41921511550898e-03, 3.73624246573753e-04],
    "conf_int_95": [
        [0.748957086531791, 1.326701315238635],
        [0.165929477017434, 0.907993906520590],
        [-0.787180830075907, -0.232416274558157],
    ],
    "conf_int_90": [
        [0.795781169228653, 1.279877232541773],
        [0.227356994110663, 0.846566389427361],
        [-0.742217235034308, -0.277379869599757],
    ],
}
