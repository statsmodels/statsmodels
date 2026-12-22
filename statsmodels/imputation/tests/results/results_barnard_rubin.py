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

The t tests of single restrictions c'b = q (``contrasts``) are Rubin's rules
for the estimates of c'b in the five fits:

    Q <- sapply(fits, function(f) sum(cvec * coef(f)))
    U <- sapply(fits, function(f) t(cvec) %*% vcov(f) %*% cvec)
    p <- pool.scalar(Q, U, n = 60, k = 3)  # n = Inf for the large-sample df
    tval <- (p$qbar - q) / sqrt(p$t)
    2 * pt(-abs(tval), p$df)
    p$qbar + c(-1, 1) * qt(0.975, p$df) * sqrt(p$t)

The F tests of joint restrictions (``d1``) are mice::D1 (mitml 0.4.5), with
the large-sample degrees of freedom from mitml::testModels without df.com:

    fits0 <- lapply(datasets, function(d) lm(y ~ 1, data = d))
    D1(as.mira(fits), as.mira(fits0))  # x1 = 0, x2 = 0; dfcom = 57
    mitml::testModels(fits, fits0, method = "D1", df.com = NULL)

D1 tests that the parameters of the first model that are not in the second
are zero.  The other restrictions were written in that form:
Intercept = 1, x1 - x2 = 1 as the intercept and x1 of
lm(I(y - 1 - x1) ~ x1 + I(x1 + x2)) against lm(I(y - 1 - x1) ~ 0 + I(x1 + x2)),
and Intercept = 0.5, x1 = 0.5, x2 + 0.5 = 0 as all parameters of
lm(I(y - 0.5 - 0.5 * x1 + 0.5 * x2) ~ x1 + x2) against a model without
parameters (the key is written "x2 + 0.5 = 0" because formulaic cannot parse
"x2 = -0.5").  mitml::testConstraints gives the same values to 1e-8 (it
differentiates the constraints numerically).

``d1_few`` is x1 = 0, x2 = 0 with the first m = 2 and m = 3 data sets, where
k (m - 1) = 2 and 4.  The formula of Reiter (2007) needs k (m - 1) > 4, and
mice::D1 with dfcom = 57 gives the denominator degrees of freedom NaN for
m = 2 and 4, the limit of the formula, for m = 3.  The expected values are
instead those of the rule of Li, Raghunathan and Rubin (1991) for
k (m - 1) <= 4, which testModels uses without df.com, capped at the
complete-data degrees of freedom 57 when dfcom = 57: 377.63 becomes 57 for
m = 2, and 41.61 is kept for m = 3.  The F statistic is that of D1 and
testModels, and the p-values are computed with the capped degrees of
freedom (mice 3.19.0, mitml 0.4.5, R 4.6.2):

    D1(as.mira(fits[1:m]), as.mira(fits0[1:m]))  # df2 NaN (m = 2), 4 (m = 3)
    tm <- mitml::testModels(fits[1:m], fits0[1:m], method = "D1", df.com = NULL)
    df2 <- tm$test[1, "df2"]  # 377.63 (m = 2), 41.61 (m = 3); dfcom = Inf
    pf(tm$test[1, "F.value"], 2, min(df2, 57), lower.tail = FALSE)  # dfcom = 57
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

# t tests of single restrictions, with dfcom = 57 and dfcom = Inf
contrasts = {
    "x1 + x2 = 0": {
        "effect": 0.027163139451979512,
        "sd": 0.162008826016769,
        "tvalue": 0.16766456568957511,
        "df_57": 43.869350041584234,
        "pvalue_57": 0.86761771830574719,
        "conf_int_57": [-0.29937166208208138, 0.3536979409860404],
        "df_inf": 386.14704135066614,
        "pvalue_inf": 0.86693494692603945,
        "conf_int_inf": [-0.29136669011447491, 0.34569296901843394],
    },
    "Intercept - x1 = 1": {
        "effect": 0.50086750911620126,
        "sd": 0.27315146837909093,
        "tvalue": -1.8273102972709705,
        "df_57": 21.0774913725636,
        "pvalue_57": 0.081847514722262218,
        "conf_int_57": [-0.06705492875224095, 1.0687899469846434],
        "df_inf": 46.057608833603602,
        "pvalue_inf": 0.074136426727312313,
        "conf_int_inf": [-0.048939321489393284, 1.0506743397217959],
    },
}

# F tests of joint restrictions by D1, with dfcom = 57 and dfcom = Inf
d1 = {
    "x1 = 0, x2 = 0": {
        "F": 7.818513212257221,
        "df_num": 2,
        "df_57": 30.495230780118096,
        "pvalue_57": 0.0018150717070266563,
        "df_inf": 82.566372055896792,
        "pvalue_inf": 0.00077698666347851564,
    },
    "Intercept = 1, x1 - x2 = 1": {
        "F": 0.058198855049495304,
        "df_num": 2,
        "df_57": 28.415655769117709,
        "pvalue_57": 0.94357447643341974,
        "df_inf": 71.203548729415701,
        "pvalue_inf": 0.94350714864226071,
    },
    "Intercept = 0.5, x1 = 0.5, x2 + 0.5 = 0": {
        "F": 4.8847369293946299,
        "df_num": 3,
        "df_57": 43.654473733246988,
        "pvalue_57": 0.0051482449293455187,
        "df_inf": 260.74203818265414,
        "pvalue_inf": 0.0025425270785644871,
    },
}

# x1 = 0, x2 = 0 with the first m data sets (k (m - 1) = 2 and 4), with
# dfcom = 57 and dfcom = Inf.  With dfcom = 57, the degrees of freedom of Li,
# Raghunathan and Rubin (1991) capped at 57, not those of mice::D1 (NaN and 4).
d1_few = {
    2: {
        "F": 8.9397256096182112,
        "df_57": 57.0,
        "pvalue_57": 0.00041985350216913536,
        "df_inf": 377.62661706331386,
        "pvalue_inf": 0.00016092968563459465,
    },
    3: {
        "F": 6.0208902899572143,
        "df_57": 41.611053752659757,
        "pvalue_57": 0.0050513056264243862,
        "df_inf": 41.611053752659757,
        "pvalue_inf": 0.0050513056264243862,
    },
}
