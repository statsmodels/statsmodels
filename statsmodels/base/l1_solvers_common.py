"""
Holds common functions for l1 solvers.
"""

import numpy as np

from statsmodels.tools._validation import string_like
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    _stacklevel_outside_statsmodels,
)


def qc_results(params, alpha, score, qc_tol, qc_verbose=False):
    """
    Theory dictates that one of two conditions holds:
        i) abs(score[i]) == alpha[i]  and  params[i] != 0
        ii) abs(score[i]) <= alpha[i]  and  params[i] == 0
    qc_results checks to see that (ii) holds, within qc_tol

    qc_results also checks for nan or results of the wrong shape.

    Parameters
    ----------
    params : ndarray
        model parameters.  Not including the added variables x_added.
    alpha : ndarray
        regularization coefficients
    score : callable
        Gradient of unregularized objective function
    qc_tol : float
        Tolerance to hold conditions (i) and (ii) to for QC check.
    qc_verbose : bool, optional
        If true, print out a full QC report upon failure

    Returns
    -------
    passed : bool
        True if QC check passed

    Notes
    -----
    A warning message is printed if the QC check fails.
    """
    # Check for fatal errors
    assert not np.isnan(params).max()
    assert (params == params.ravel("F")).min(), "params should have already been 1-d"

    # Start the theory compliance check
    fprime = score(params)
    k_params = len(params)

    passed_array = np.array([True] * k_params)
    for i in range(k_params):
        if alpha[i] > 0:
            # If |fprime| is too big, then something went wrong
            if (abs(fprime[i]) - alpha[i]) / alpha[i] > qc_tol:
                passed_array[i] = False
    qc_dict = dict(fprime=fprime, alpha=alpha, params=params, passed_array=passed_array)
    passed = passed_array.min()
    if not passed:
        num_failed = (~passed_array).sum()
        message = f"QC check did not pass for {num_failed:d} out of {k_params:d} parameters"
        message += (
            "\nTry increasing solver accuracy or number of iterations"
            ", decreasing alpha, or switch solvers"
        )
        if qc_verbose:
            message += _get_verbose_addon(qc_dict)

        import warnings

        warnings.warn(
            message, ConvergenceWarning, stacklevel=_stacklevel_outside_statsmodels()
        )

    return passed


def _get_verbose_addon(qc_dict):
    alpha = qc_dict["alpha"]
    params = qc_dict["params"]
    fprime = qc_dict["fprime"]
    passed_array = qc_dict["passed_array"]

    addon = "\n------ verbose QC printout -----------------"
    addon += "\n------ Recall the problem was rescaled by 1 / nobs ---"
    addon += "\n|{:<10}|{:<10}|{:<10}|{:<10}|".format("passed", "alpha", "fprime", "param")
    addon += "\n--------------------------------------------"
    for i in range(len(alpha)):
        addon += f"\n|{passed_array[i]!s:<10}|{alpha[i]:<10.3e}|{fprime[i]:<10.3e}|{params[i]:<10.3e}|"
    return addon


def do_trim_params(
    params, k_params, alpha, score, passed, trim_mode, size_trim_tol, auto_trim_tol
):
    """
    Trims (set to zero) params that are zero at the theoretical minimum.
    Uses heuristics to account for the solver not actually finding the minimum.

    In all cases, if alpha[i] == 0, then do not trim the ith param.
    In all cases, do nothing with the added variables.

    Parameters
    ----------
    params : ndarray
        model parameters.  Not including added variables.
    k_params : int
        Number of parameters
    alpha : ndarray
        regularization coefficients
    score : callable
        score(params) should return a 1-d vector of derivatives of the
        unpenalized objective function.
    passed : bool
        True if the QC check passed
    trim_mode : 'auto', 'size', or 'off'
        If not 'off', trim (set to zero) parameters that would have been zero
            if the solver reached the theoretical minimum.
        If 'auto', trim params using the Theory above. Nothing is trimmed if
            the trimmed params do not satisfy the Theory.
        If 'size', trim params if they have very small absolute value.
    size_trim_tol : float
        Threshold below which a parameter is trimmed. Used when
        trim_mode == 'size'.
    auto_trim_tol : float
        Threshold used to decide whether the theoretical condition (ii)
        above holds closely enough to trim a parameter. Used when
        trim_mode == 'auto'.

    Returns
    -------
    params : ndarray
        Trimmed model parameters
    trimmed : ndarray of bool
        trimmed[i] == True if the ith parameter was trimmed.
    """
    trim_mode = string_like(
        trim_mode, "trim_mode", options=("auto", "size", "off"), lower=False
    )
    # Trim the small params
    trimmed = [False] * k_params

    if trim_mode == "off":
        trimmed = np.array([False] * k_params)
    elif trim_mode == "auto" and not passed:
        import warnings

        msg = (
            "Could not trim params automatically due to failed QC check. "
            "Trimming using trim_mode == 'size' will still work."
        )
        warnings.warn(
            msg, ConvergenceWarning, stacklevel=_stacklevel_outside_statsmodels()
        )
        trimmed = np.array([False] * k_params)
    elif trim_mode == "auto" and passed:
        untrimmed = params.copy()
        fprime = score(params)
        for i in range(k_params):
            if alpha[i] != 0:
                if (alpha[i] - abs(fprime[i])) / alpha[i] > auto_trim_tol:
                    params[i] = 0.0
                    trimmed[i] = True
        # If the solver stopped before the minimum, abs(score[i]) < alpha[i] can
        # also hold for a param that is not zero at the minimum. Condition (ii)
        # then fails once the param is zero.
        if any(trimmed) and not np.all((np.abs(score(params)) <= alpha)[trimmed]):
            import warnings

            msg = (
                "Could not trim params automatically because the trimmed params "
                "are not a minimum. Try increasing solver accuracy or using "
                "other start_params. Trimming using trim_mode == 'size' will "
                "still work."
            )
            warnings.warn(
                msg, ConvergenceWarning, stacklevel=_stacklevel_outside_statsmodels()
            )
            params = untrimmed
            trimmed = [False] * k_params
    else:  # trim_mode == "size"
        for i in range(k_params):
            if alpha[i] != 0:
                if abs(params[i]) < size_trim_tol:
                    params[i] = 0.0
                    trimmed[i] = True

    return params, np.asarray(trimmed)
