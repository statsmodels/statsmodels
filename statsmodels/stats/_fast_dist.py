"""
Distribution functions of scipy.stats without its argument processing

A method of a scipy.stats distribution checks and broadcasts its arguments in
Python, which takes tens of microseconds in each call, and then calls a ufunc
of scipy.special. The functions here call that ufunc for float64 arguments in
the domain on which both give the same result, and use scipy.stats otherwise,
for example for float32 arguments, which scipy.stats computes in single
precision.
"""

import numpy as np
from scipy import special, stats


def _is_positive(df):
    return np.all((df > 0) & (df < np.inf))


def norm_cdf(x):
    """``scipy.stats.norm.cdf(x)``"""
    x = np.asarray(x)
    if x.dtype == np.float64:
        return special.ndtr(x)
    return stats.norm.cdf(x)


def norm_sf(x):
    """``scipy.stats.norm.sf(x)``"""
    x = np.asarray(x)
    if x.dtype == np.float64:
        return special.ndtr(-x)
    return stats.norm.sf(x)


def norm_ppf(q):
    """``scipy.stats.norm.ppf(q)``"""
    q = np.asarray(q)
    if q.dtype == np.float64:
        return special.ndtri(q)
    return stats.norm.ppf(q)


def norm_isf(q):
    """``scipy.stats.norm.isf(q)``"""
    q = np.asarray(q)
    if q.dtype == np.float64:
        # subtract from 0 so that q = 0.5 gives 0.0 and not -0.0
        return 0.0 - special.ndtri(q)
    return stats.norm.isf(q)


def t_cdf(x, df):
    """``scipy.stats.t.cdf(x, df)``"""
    x, df = np.asarray(x), np.asarray(df)
    if x.dtype == np.float64:
        return special.stdtr(df, x)
    return stats.t.cdf(x, df)


def t_sf(x, df):
    """``scipy.stats.t.sf(x, df)``"""
    x, df = np.asarray(x), np.asarray(df)
    if x.dtype == np.float64:
        return special.stdtr(df, -x)
    return stats.t.sf(x, df)


def t_ppf(q, df):
    """``scipy.stats.t.ppf(q, df)``"""
    q, df = np.asarray(q), np.asarray(df)
    # at 0 and 1, and outside, scipy.special.stdtrit differs from scipy.stats
    if q.dtype == np.float64 and np.all((q > 0) & (q < 1)):
        return special.stdtrit(df, q)
    return stats.t.ppf(q, df)


def t_isf(q, df):
    """``scipy.stats.t.isf(q, df)``"""
    q, df = np.asarray(q), np.asarray(df)
    if q.dtype == np.float64 and np.all((q > 0) & (q < 1)):
        return 0.0 - special.stdtrit(df, q)
    return stats.t.isf(q, df)


def chi2_sf(x, df):
    """``scipy.stats.chi2.sf(x, df)``"""
    x, df = np.asarray(x), np.asarray(df)
    # for a negative x and for invalid df the ufunc differs from scipy.stats
    if x.dtype == np.float64 and np.all(x >= 0) and _is_positive(df):
        return special.chdtrc(df, x)
    return stats.chi2.sf(x, df)


def f_sf(x, dfn, dfd):
    """``scipy.stats.f.sf(x, dfn, dfd)``"""
    x, dfn, dfd = np.asarray(x), np.asarray(dfn), np.asarray(dfd)
    if x.dtype == np.float64 and np.all(x >= 0):
        if _is_positive(dfn) and _is_positive(dfd):
            return special.fdtrc(dfn, dfd, x)
    return stats.f.sf(x, dfn, dfd)
