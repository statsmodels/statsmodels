"""
Transformation of the Holt-Winters smoothing parameters

``ExponentialSmoothing`` optimizes the smoothing parameters alpha, beta and
gamma in an unrestricted space. ``to_restricted`` maps them to values that
satisfy their bounds and the constraints beta <= alpha, unless
``restrict_trend`` is False, and gamma <= 1 - alpha, and
``to_unrestricted`` is its inverse. The Cython
smoothers in ``_exponential_smoothers`` use their own copy of
``to_restricted``. The pure-Python twin of the smoothers in ``_smoothers``
uses this one.
"""

import numpy as np

LOWER_BOUND = np.sqrt(np.finfo(float).eps)


def to_restricted(p, sel, bounds, restrict_trend=True):
    """
    Transform parameters from the unrestricted [0,1] space
    to satisfy both the bounds and the 2 constraints
    beta <= alpha and gamma <= (1-alpha)

    Parameters
    ----------
    p : ndarray
        The parameters to transform
    sel : ndarray
        Array indicating whether a parameter is being estimated. If not
        estimated, not transformed.
    bounds : ndarray
        2-d array of bounds where bound for element i is in row i
        and stored as [lb, ub]
    restrict_trend : bool, optional
        Whether to impose beta <= alpha. If False, beta only has to satisfy
        its bounds. Default is True.

    Returns
    -------
    tuple
        The transformed (alpha, beta, gamma) parameters that satisfy the
        bounds and the constraints.
    """
    a, b, g = p[:3]

    if sel[0]:
        lb = max(LOWER_BOUND, bounds[0, 0])
        ub = min(1 - LOWER_BOUND, bounds[0, 1])
        a = lb + a * (ub - lb)
    if sel[1]:
        lb = bounds[1, 0]
        ub = min(a if restrict_trend else 1.0, bounds[1, 1])
        b = lb + b * (ub - lb)
    if sel[2]:
        lb = bounds[2, 0]
        ub = min(1.0 - a, bounds[2, 1])
        g = lb + g * (ub - lb)

    return a, b, g


def to_unrestricted(p, sel, bounds, restrict_trend=True):
    """
    Transform parameters to the unrestricted [0,1] space

    Parameters
    ----------
    p : ndarray
        Parameters that strictly satisfy the constraints
    sel : ndarray
        Array indicating whether a parameter is being estimated. If not
        estimated, not transformed.
    bounds : ndarray
        2-d array of bounds where bound for element i is in row i
        and stored as [lb, ub]
    restrict_trend : bool, optional
        Whether to impose beta <= alpha. If False, beta only has to satisfy
        its bounds. Default is True.

    Returns
    -------
    tuple
        The transformed (alpha, beta, gamma) parameters, all in (0,1).
    """
    # eps < a < 1 - eps
    # eps < b <= a, or b < 1 without restrict_trend
    # eps < g <= 1 - a

    a, b, g = p[:3]

    if sel[0]:
        lb = max(LOWER_BOUND, bounds[0, 0])
        ub = min(1 - LOWER_BOUND, bounds[0, 1])
        a = (a - lb) / (ub - lb)
    if sel[1]:
        lb = bounds[1, 0]
        ub = min(p[0] if restrict_trend else 1.0, bounds[1, 1])
        b = (b - lb) / (ub - lb)
    if sel[2]:
        lb = bounds[2, 0]
        ub = min(1.0 - p[0], bounds[2, 1])
        g = (g - lb) / (ub - lb)

    return a, b, g
