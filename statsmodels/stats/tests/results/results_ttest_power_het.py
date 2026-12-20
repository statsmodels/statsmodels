"""
Simulated power of the pooled two-sample t-test with unequal group variances

Reference values for ``ttest_power_het``. Each row is
``(nobs1, nobs2, sd1, sd2, diff, power)``, the power of the two-sided pooled
two-sample t-test at alpha = 0.05 if the means of the two normal populations
differ by ``diff`` and their standard deviations are ``sd1`` and ``sd2``.

The power is the rejection rate in 200,000 simulated samples, with a Monte
Carlo standard error of about 0.001. They were computed with NumPy 2.5.2 and
SciPy 1.18.0 by

    import numpy as np
    from scipy import stats

    rng = np.random.default_rng(20261219)
    reps = 200_000
    for n1, n2, s1, s2, diff in [(10, 30, 1.0, 2.0, 1.0), (30, 10, 1.0, 2.0, 1.0),
                                 (15, 15, 1.0, 3.0, 1.5), (8, 40, 2.0, 1.0, 1.0)]:
        df = n1 + n2 - 2
        y1 = rng.normal(0, s1, (reps, n1))
        y2 = rng.normal(diff, s2, (reps, n2))
        sp2 = ((n1 - 1) * y1.var(1, ddof=1) + (n2 - 1) * y2.var(1, ddof=1)) / df
        t = (y2.mean(1) - y1.mean(1)) / np.sqrt(sp2 * (1 / n1 + 1 / n2))
        power = np.mean(np.abs(t) > stats.t.isf(0.025, df))
"""

pooled_ttest_power = [
    (10, 30, 1.0, 2.0, 1.0, 0.258495),
    (30, 10, 1.0, 2.0, 1.0, 0.52721),
    (15, 15, 1.0, 3.0, 1.5, 0.4319),
    (8, 40, 2.0, 1.0, 1.0, 0.539595),
]
