"""Power of two one-sided equivalence tests for normal mean differences."""

import math

from scipy import integrate, stats


def _validate(low, upp, mean, se, alpha):
    if not all(math.isfinite(x) for x in (low, upp, mean, se, alpha)):
        raise ValueError("All arguments must be finite.")
    if low >= upp or se <= 0 or not 0 < alpha < 0.5:
        raise ValueError("Require low < upp, se > 0 and 0 < alpha < 0.5.")


def _normal_interval(lower, upper):
    if upper <= lower:
        return 0.0
    if lower > 0:
        return float(stats.norm.sf(lower) - stats.norm.sf(upper))
    return float(stats.norm.cdf(upper) - stats.norm.cdf(lower))


def ztost_power(low, upp, mean, se, alpha=0.05):
    """Power of a z equivalence test with known standard error.

    Parameters
    ----------
    low, upp : float
        Lower and upper equivalence bounds.
    mean : float
        True mean or mean difference.
    se : float
        Known standard error of the estimated mean difference.
    alpha : float
        Significance level of each one-sided test.

    Returns
    -------
    float
        Probability that both one-sided tests reject.
    """
    _validate(low, upp, mean, se, alpha)
    critical = stats.norm.isf(alpha)
    return _normal_interval((low - mean) / se + critical,
                            (upp - mean) / se - critical)


def ttost_power(low, upp, mean, se, df, alpha=0.05):
    """Power of a t equivalence test for a normally distributed estimate.

    Parameters
    ----------
    low, upp, mean, se, alpha : float
        Equivalence bounds, true mean difference, population standard error,
        and significance level of each test.
    df : float
        Degrees of freedom of the independent chi-square variance estimate.
        This applies to one-sample, paired and pooled two-sample normal tests.

    Returns
    -------
    float
        Probability that both one-sided tests reject.
    """
    _validate(low, upp, mean, se, alpha)
    if not math.isfinite(df) or df <= 0:
        raise ValueError("df must be finite and positive.")
    critical = stats.t.isf(alpha, df)
    # Conditional on the estimated standard error, the rejection region
    # is an interval for the normally distributed mean estimate.
    max_scale = (upp - low) / (2 * critical * se)
    probability = stats.chi2.cdf(df * max_scale**2, df)
    if probability == 0:
        return 0.0

    def conditional_power(u):
        scale = math.sqrt(stats.chi2.ppf(u, df) / df)
        margin = critical * scale
        return _normal_interval((low - mean) / se + margin,
                                (upp - mean) / se - margin)

    return float(integrate.quad(conditional_power, 0, probability)[0])
