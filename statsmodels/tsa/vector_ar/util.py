"""Miscellaneous utility code for VAR estimation"""
from statsmodels.compat.pandas import deprecate_kwarg, frequencies
from statsmodels.compat.python import asbytes

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy import linalg, stats

from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, int_like, is_int_like
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels
import statsmodels.tsa.tsatools as tsa

#
# Auxiliary functions for estimation
#


def get_var_endog(y, lags, trend="c", has_constant="skip"):
    """
    Make predictor matrix for VAR(p) process

    Z := (Z_0, ..., Z_T).T (T x Kp)
    Z_t = [1 y_t y_{t-1} ... y_{t - p + 1}] (Kp x 1)

    Ref: Lütkepohl p.70 (transposed)

    Parameters
    ----------
    y : ndarray
        The endogenous variables, of shape (nobs, neqs).
    lags : int
        The number of lags to include in each row of the predictor matrix.
    trend : {"n", "c", "ct", "ctt"}, optional
        The trend to add. 'n' adds no trend, 'c' adds a constant, 'ct' adds
        a constant and linear trend, and 'ctt' adds a constant and linear
        and quadratic trend. Default is "c".
    has_constant : {"raise", "add", "skip"}, optional
        Controls what happens when trend is 'c' and a constant column
        already exists. 'raise' will raise an error. 'add' will add a
        column of 1s. 'skip' will return the data without change. 'skip'
        is the default. See add_constant.

    Returns
    -------
    ndarray
        The predictor matrix Z.
    """
    nobs = len(y)
    # Ravel C order, need to put in descending order
    Z = np.array([y[t - lags : t][::-1].ravel() for t in range(lags, nobs)])

    # Add constant, trend, etc.
    if trend != "n":
        Z = tsa.add_trend(Z, prepend=True, trend=trend, has_constant=has_constant)

    return Z


def get_trendorder(trend="c"):
    """
    Map a trend string to the number of deterministic terms it implies.

    Parameters
    ----------
    trend : {"n", "c", "ct", "ctt"}, optional
        The trend to encode. 'n' adds no trend, 'c' adds a constant, 'ct'
        adds a constant and linear trend, and 'ctt' adds a constant and
        linear and quadratic trend. Default is "c".

    Returns
    -------
    int
        The number of deterministic terms implied by `trend`: 0 for "n",
        1 for "c", 2 for "ct", or 3 for "ctt".

    Raises
    ------
    ValueError
        If `trend` is not one of the recognized trend strings.

    Notes
    -----
    "nc" is also accepted as a legacy alias for "n".
    """
    # Handle constant, etc.
    if trend == "c":
        trendorder = 1
    elif trend in ("n", "nc"):
        trendorder = 0
    elif trend == "ct":
        trendorder = 2
    elif trend == "ctt":
        trendorder = 3
    else:
        raise ValueError(f"Unknown trend: {trend}")
    return trendorder


def make_lag_names(names, lag_order, trendorder=1, exog=None):
    """
    Produce list of lag-variable names

    Constant / trends go at the beginning of the list.

    Parameters
    ----------
    names : str or list of str
        The name or names of the endogenous variables to create lag names
        for.
    lag_order : int
        The number of lags to include.
    trendorder : int, optional
        The order of the trend to add at the beginning of the list. 0
        excludes a trend, 1 includes only a constant, 2 also includes a
        linear trend term, and 3 also includes a quadratic trend term.
        Default is 1.
    exog : array_like, optional
        Exogenous variables to include names for.

    Returns
    -------
    list of str
        The list of lag-variable names.

    Examples
    --------
    >>> from statsmodels.tsa.vector_ar.util import make_lag_names
    >>> make_lag_names(['foo', 'bar'], 2, 1)
    ['const', 'L1.foo', 'L1.bar', 'L2.foo', 'L2.bar']
    """
    lag_names = []
    if isinstance(names, str):
        names = [names]

    # take care of lagged endogenous names
    for i in range(1, lag_order + 1):
        for name in names:
            name_str = name if isinstance(name, str) else str(name)
            lag_names.append("L" + str(i) + "." + name_str)

    # handle the constant name
    if trendorder != 0:
        lag_names.insert(0, "const")
    if trendorder > 1:
        lag_names.insert(1, "trend")
    if trendorder > 2:
        lag_names.insert(2, "trend**2")
    if exog is not None:
        if isinstance(exog, pd.Series):
            exog = pd.DataFrame(exog)
        elif not hasattr(exog, "ndim"):
            exog = np.asarray(exog)
        if exog.ndim == 1:
            exog = exog[:, None]
        for i in range(exog.shape[1]):
            if isinstance(exog, pd.DataFrame):
                exog_name = str(exog.columns[i])
            else:
                exog_name = "exog" + str(i)
            lag_names.insert(trendorder + i, exog_name)
    return lag_names


def comp_matrix(coefs):
    """
    Return companion matrix for the VAR(1) representation for a VAR(p) process
    (companion form)

    A = [A_1 A_2 ... A_p-1 A_p
         I_K 0       0     0
         0   I_K ... 0     0
         0 ...       I_K   0]

    Parameters
    ----------
    coefs : ndarray
        Coefficient matrices, of shape (p, k, k).

    Returns
    -------
    ndarray
        The (kp, kp) companion matrix.
    """
    p, k1, k2 = coefs.shape
    if k1 != k2:
        raise ValueError("coefs must be 3-d with shape (p, k, k).")

    kp = k1 * p

    result = np.zeros((kp, kp))
    result[:k1] = np.concatenate(coefs, axis=1)

    # Set I_K matrices
    if p > 1:
        result[np.arange(k1, kp), np.arange(kp - k1)] = 1

    return result


#
# Miscellaneous stuff
#


def parse_lutkepohl_data(path):  # pragma: no cover
    """
    Parse data files from Lütkepohl (2005) book

    Source for data files: www.jmulti.de

    Parameters
    ----------
    path : str
        Path to the data file to parse.

    Returns
    -------
    data : recarray
        The parsed data.
    date_range : DatetimeIndex
        The dates corresponding to the parsed data.
    """

    from collections import deque
    from datetime import datetime
    import re

    regex = re.compile(asbytes(r"<(.*) (\w)([\d]+)>.*"))
    with Path(path).open("rb") as f:
        lines = deque(f)

    to_skip = 0
    while asbytes("*/") not in lines.popleft():
        # while '*/' not in lines.popleft():
        to_skip += 1

    while True:
        to_skip += 1
        line = lines.popleft()
        m = regex.match(line)
        if m:
            year, freq, start_point = m.groups()
            break

    data = pd.read_csv(path, delimiter=r"\s+", header=to_skip + 1).to_records(
        index=False
    )

    n = len(data)

    # generate the corresponding date range (using pandas for now)
    start_point = int(start_point)
    year = int(year)

    offsets = {
        asbytes("Q"): frequencies.BQuarterEnd(),
        asbytes("M"): frequencies.BMonthEnd(),
        asbytes("A"): frequencies.BYearEnd(),
    }

    # create an instance
    offset = offsets[freq]

    inc = offset * (start_point - 1)
    start_date = offset.rollforward(datetime(year, 1, 1)) + inc

    offset = offsets[freq]
    date_range = pd.date_range(start=start_date, freq=offset, periods=n)

    return data, date_range


def check_signif(signif):
    """
    Raise if a significance level is outside of [0, 1]

    Parameters
    ----------
    signif : float
        The significance level.

    Raises
    ------
    ValueError
        If `signif` is nan or outside of [0, 1], where quantiles are nan or
        the limits of a band change places.
    """
    if not np.all((signif >= 0) & (signif <= 1)):
        raise ValueError(f"signif must be between 0 and 1, got {signif}")


@_returns_python_scalars
def norm_signif_level(alpha=0.05):
    """
    Compute the two-sided critical value of the standard normal distribution.

    Parameters
    ----------
    alpha : float, optional
        The significance level. Default is 0.05.

    Returns
    -------
    float
        The value ``z`` such that ``P(-z < Z < z) = 1 - alpha`` for a
        standard normal random variable ``Z``.
    """
    check_signif(alpha)
    return stats.norm.ppf(1 - alpha / 2)


def acf_to_acorr(acf):
    """
    Scale an autocovariance function into an autocorrelation function.

    Parameters
    ----------
    acf : array_like
        Autocovariance function, of shape (nlags, neqs, neqs).

    Returns
    -------
    ndarray
        Autocorrelation function with the same shape as `acf`.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean `acf` are converted to double. The autocorrelations of int8
       and uint8 autocovariances were computed in half precision.
    """
    acf = array_like(acf, "acf", dtype=np.floating, mindim=0)
    diag = np.diag(acf[0])
    # numpy broadcasting sufficient
    return acf / np.sqrt(np.outer(diag, diag))


@deprecate_kwarg("seed", "rng")
def varsim(
    coefs,
    intercept,
    sig_u,
    steps=100,
    initial_values=None,
    rng=None,
    nsimulations=None,
):
    """
    Simulate VAR(p) process, given coefficients and assuming Gaussian noise

    Parameters
    ----------
    coefs : ndarray
        Coefficients for the VAR lags of endog, of shape (p, k, k).
    intercept : None or array_like
        This can be either the intercept for each equation or an offset.
        If None, then the VAR process has a zero intercept.
        If intercept is 1-D of shape (neqs,), then the same (endog specific)
        intercept is added to all observations.
        If intercept is 2-D of shape (steps, neqs), then it is treated as an
        offset and is added as an observation specific intercept to the
        autoregression. In this case, the intercept/offset should have same
        number of rows as steps, and the same number of columns as
        endogenous variables (neqs).
    sig_u : None or array_like
        Covariance matrix of the residuals or innovations, of shape
        (neqs, neqs). If sig_u is None, then an identity matrix is used.
    steps : int, optional
        Number of observations to simulate, this includes the initial
        observations to start the autoregressive process. Default is 100.
    initial_values : array_like, optional
        Initial values for use in the simulation. Shape should be
        (nlags, neqs) or (neqs,). Values should be ordered from less to
        most recent. Note that this values will be returned by the
        simulation as the first values of `endog_simulated` and they
        will count for the total number of steps.
    rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        Used to generate the random innovations for the simulation. If
        `rng` is None, a new ``Generator`` is created using fresh entropy
        from the operating system. If `rng` is an int, a new
        ``RandomState`` instance is created, seeded with `rng`; this
        integer-seeding behavior is deprecated and will change to
        creating a ``Generator`` in a future release. If `rng` is
        already a ``Generator`` or ``RandomState`` instance, that
        instance is used.
    seed : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        .. deprecated:: 0.15

           seed has been deprecated. In-line with SPEC-007, use
           rng for passing a random number generator or seed.
    nsimulations : None or int, optional
        Number of simulations to perform. If `nsimulations` is None it will
        perform one simulation and return value will have shape (steps, neqs).

    Returns
    -------
    endog_simulated : ndarray
        Endog of the simulated VAR process. Shape will be (nsimulations, steps, neqs)
        or (steps, neqs) if `nsimulations` is None.
    """
    rs = check_random_state(rng, deprecated=True, warn=False)
    rmvnorm = rs.multivariate_normal
    p, k, _ = coefs.shape
    nsimulations = int_like(
        nsimulations, "nsimulations", optional=True, bool_deprecated="numpy"
    )
    if isinstance(nsimulations, int) and nsimulations <= 0:
        raise ValueError("nsimulations must be a positive integer if provided")
    if nsimulations is None:
        result_shape = (steps, k)
        nsimulations = 1
    else:
        result_shape = (nsimulations, steps, k)
    if sig_u is None:
        sig_u = np.eye(k)
    ugen = rmvnorm(np.zeros(len(sig_u)), sig_u, steps * nsimulations).reshape(
        nsimulations, steps, k
    )
    result = np.zeros((nsimulations, steps, k))
    if intercept is not None:
        # intercept can be 2-D like an offset variable
        if np.ndim(intercept) > 1:
            if not len(intercept) == ugen.shape[1]:
                raise ValueError("2-D intercept needs to have length `steps`")
        # add intercept/offset also to intial values
        result += intercept
        result[:, p:] += ugen[:, p:]
    else:
        result[:, p:] = ugen[:, p:]

    initial_values = array_like(
        initial_values, "initial_values", optional=True, maxdim=2
    )
    if initial_values is not None:
        if initial_values.shape not in ((p, k), (k,)):
            raise ValueError(
                "initial_values should have shape (p, k) or (k,) where p is the number of lags and k is the number of equations."
            )
        result[:, :p] = initial_values

    # add in AR terms
    for t in range(p, steps):
        ygen = result[:, t]
        for j in range(p):
            ygen += np.dot(coefs[j], result[:, t - j - 1].T).T

    return result.reshape(result_shape)


def get_index(lst, name):
    """
    Resolve a variable name, or an already-integer position, to an index.

    Parameters
    ----------
    lst : sequence of str
        The list of variable names to search.
    name : str or int
        The variable name to look up. If `name` is already an int, it is
        returned as an int, interpreted as a position in `lst`.

        .. versionchanged:: 0.16.0

           A NumPy integer or a 0-d integer array is a position, as an int
           is. It raised a ValueError. A bool is not a position and raises
           a ValueError: True was returned unchanged.

    Returns
    -------
    int
        The index of `name` in `lst`, or `name` itself if it is an int.
    """
    try:
        result = lst.index(name)
    except Exception:
        if not is_int_like(name, strict=True):
            raise
        result = int(name)
    return result


def _causing_bool_to_int(causing):
    """
    Use a bool in `causing` of the Granger causality tests as an index

    Parameters
    ----------
    causing : object
        The argument of the caller.

    Returns
    -------
    object
        `causing`, with True and False replaced by 1 and 0.
    """
    values = causing if isinstance(causing, (list, tuple)) else [causing]
    if not any(isinstance(c, bool) for c in values):
        return causing
    warnings.warn(
        "A bool in causing is deprecated and will raise a TypeError in "
        "statsmodels 0.18. True is used as the index 1 and False as 0. Pass "
        "the index or the name of the variable instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return [int(c) if isinstance(c, bool) else c for c in values]


# method used repeatedly in Sims-Zha error bands
@_returns_python_scalars
def eigval_decomp(sym_array):
    """
    Compute the eigenvalue decomposition of a symmetric array

    Parameters
    ----------
    sym_array : array_like
        A symmetric array.

    Returns
    -------
    W : ndarray
        Array of eigenvectors.
    eigva : ndarray
        Array of eigenvalues.
    k : int
        Index of the largest eigenvalue.
    """
    # check if symmetric, do not include shock period
    eigva, W = linalg.eig(sym_array, left=True, right=False)
    # NumPy 2.5 and later return complex arrays even for real eigenvalues
    eigva = np.real_if_close(eigva)
    W = np.real_if_close(W)
    k = np.argmax(eigva)
    return W, eigva, k


def vech(A):
    """
    Simple vech operator

    Parameters
    ----------
    A : ndarray
        A 2-d array.

    Returns
    -------
    vechvec : ndarray
        Vector of all elements on and below the diagonal.
    """

    length = A.shape[1]
    vechvec = []
    for i in range(length):
        b = i
        while b < length:
            vechvec.append(A[b, i])
            b = b + 1
    vechvec = np.asarray(vechvec)
    return vechvec


def seasonal_dummies(n_seasons, len_endog, first_period=0, centered=False):
    """
    Construct seasonal dummy variables

    Parameters
    ----------
    n_seasons : int
        Number of seasons (e.g., 12 for monthly data and 4 for quarterly
        data). Must be non-negative.

        .. versionchanged:: 0.16.0

           A negative value raises a ValueError. It returned None.
    len_endog : int
        Total number of observations. Must be non-negative.
    first_period : int, optional
        Season of the first observation. As an example, suppose we have monthly
        data and the first observation is in March (third month of the year).
        In this case we pass 2 as first_period. (0 for the first season,
        1 for the second, ..., n_seasons-1 for the last season).
        An integer greater than n_seasons-1 are treated in the same way as the
        integer modulo n_seasons. Default is 0.
    centered : bool, optional
        If True, center (demean) the dummy variables. That is useful in order
        to get seasonal dummies that are orthogonal to the vector of constant
        dummy variables (a vector of ones). Default is False.

    Returns
    -------
    ndarray
        Seasonal dummy variables, of shape (len_endog, n_seasons - 1).
    """
    if n_seasons < 0:
        raise ValueError(f"n_seasons must be non-negative, got {n_seasons}")
    if n_seasons == 0:
        return np.empty((len_endog, 0))
    season_exog = np.zeros((len_endog, n_seasons - 1))
    for i in range(n_seasons - 1):
        season_exog[(i - first_period) % n_seasons :: n_seasons, i] = 1

    if centered:
        season_exog -= 1 / n_seasons
    return season_exog
