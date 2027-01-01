"""
Created on Thu Aug 30 12:26:38 2012
Author: Josef Perktold


function jc =  c_sja(n,p)
% PURPOSE: find critical values for Johansen maximum eigenvalue statistic
% ------------------------------------------------------------
% USAGE:  jc = c_sja(n,p)
% where:    n = dimension of the VAR system
%           p = order of time polynomial in the null-hypothesis
%                 p = -1, no deterministic part
%                 p =  0, for constant term
%                 p =  1, for constant plus time-trend
%                 p >  1  returns no critical values
% ------------------------------------------------------------
% RETURNS: a (3x1) vector of percentiles for the maximum eigenvalue
%          statistic for: [90% 95% 99%]
% ------------------------------------------------------------
% NOTES: for n > 12, the function returns a (3x1) vector of zeros.
%        The values returned by the function were generated using
%        a method described in MacKinnon (1996), using his FORTRAN
%        program johdist.f
% ------------------------------------------------------------
% SEE ALSO: johansen()
% ------------------------------------------------------------
% References: MacKinnon, Haug, Michelis (1996) 'Numerical distribution
% functions of likelihood ratio tests for cointegration',
% Queen's University Institute for Economic Research Discussion paper.
% -------------------------------------------------------
% written by:
% James P. LeSage, Dept of Economics
% University of Toledo
% 2801 W. Bancroft St,
% Toledo, OH 43606
% jlesage@spatial-econometrics.com

"""

import warnings

import numpy as np

from statsmodels.tools._validation import int_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

ss_ejcp0 = """\
         2.9762  4.1296  6.9406
         9.4748 11.2246 15.0923
        15.7175 17.7961 22.2519
        21.8370 24.1592 29.0609
        27.9160 30.4428 35.7359
        33.9271 36.6301 42.2333
        39.9085 42.7679 48.6606
        45.8930 48.8795 55.0335
        51.8528 54.9629 61.3449
        57.7954 61.0404 67.6415
        63.7248 67.0756 73.8856
        69.6513 73.0946 80.0937"""

ss_ejcp1 = """\
         2.7055   3.8415   6.6349
        12.2971  14.2639  18.5200
        18.8928  21.1314  25.8650
        25.1236  27.5858  32.7172
        31.2379  33.8777  39.3693
        37.2786  40.0763  45.8662
        43.2947  46.2299  52.3069
        49.2855  52.3622  58.6634
        55.2412  58.4332  64.9960
        61.2041  64.5040  71.2525
        67.1307  70.5392  77.4877
        73.0563  76.5734  83.7105"""

ss_ejcp2 = """\
         2.7055   3.8415   6.6349
        15.0006  17.1481  21.7465
        21.8731  24.2522  29.2631
        28.2398  30.8151  36.1930
        34.4202  37.1646  42.8612
        40.5244  43.4183  49.4095
        46.5583  49.5875  55.8171
        52.5858  55.7302  62.1741
        58.5316  61.8051  68.5030
        64.5292  67.9040  74.7434
        70.4630  73.9355  81.0678
        76.4081  79.9878  87.2395"""

ejcp0 = np.array(ss_ejcp0.split(), float).reshape(-1, 3)
ejcp1 = np.array(ss_ejcp1.split(), float).reshape(-1, 3)
ejcp2 = np.array(ss_ejcp2.split(), float).reshape(-1, 3)


def _check_p(p):
    # An integer outside -1 to 1 is valid and gives NaN, but a value that is
    # not an integer is an error. ValueError, not the TypeError of int_like,
    # as c_sjt raised a ValueError for 0.5 before.
    if isinstance(p, (bool, np.bool_)):
        # A bool selected the table of 0 or 1
        warnings.warn(
            "p must be an integer. Passing a bool is deprecated and will raise "
            "a ValueError after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return int(p)
    try:
        return int_like(p, "p", bool_deprecated=True)
    except TypeError:
        raise ValueError(f"p must be an integer, got {p!r}") from None


def c_sja(n, p):
    """
    Critical values for the Johansen maximum eigenvalue statistic

    Parameters
    ----------
    n : int
        The dimension of the VAR system. Must be between 1 and 12,
        inclusive.
    p : int
        The order of the time polynomial in the null hypothesis, -1 for no
        deterministic part, 0 for a constant term, or 1 for a constant and
        a linear trend.

        .. versionchanged:: 0.16.0

           A value that is not an integer raises ValueError. A value
           between -1 and 1 raised an UnboundLocalError, and a value
           outside returned NaN.

        .. deprecated:: 0.16.0

           A bool is deprecated and will raise a ValueError after
           statsmodels 0.18 is released. It is used as 0 or 1.

    Returns
    -------
    ndarray
        Array of critical values for the maximum eigenvalue statistic at
        the 90%, 95%, and 99% levels. NaNs are returned if ``n`` or ``p``
        is out of range.

        .. versionchanged:: 0.16.0

           A new array is returned. It used to be a view of the table, so
           changing it changed the values returned by later calls.

    Notes
    -----
    The values returned by this function were generated using a method
    described in MacKinnon (1996), using his FORTRAN program johdist.f.

    References
    ----------
    MacKinnon, Haug, Michelis (1996) 'Numerical distribution functions of
    likelihood ratio tests for cointegration', Queen's University Institute
    for Economic Research Discussion paper.
    """
    p = _check_p(p)
    if ((p > 1) or (p < -1)) or ((n > 12) or (n < 1)):
        jc = np.full(3, np.nan)
    elif p == -1:
        jc = ejcp0[n-1, :]
    elif p == 0:
        jc = ejcp1[n-1, :]
    else:
        jc = ejcp2[n-1, :]

    # A copy, so that changing the result does not change the table
    return jc.copy()


"""
function jc = c_sjt(n,p)
% PURPOSE: find critical values for Johansen trace statistic
% ------------------------------------------------------------
% USAGE:  jc = c_sjt(n,p)
% where:    n = dimension of the VAR system
%               NOTE: routine does not work for n > 12
%           p = order of time polynomial in the null-hypothesis
%                 p = -1, no deterministic part
%                 p =  0, for constant term
%                 p =  1, for constant plus time-trend
%                 p >  1  returns no critical values
% ------------------------------------------------------------
% RETURNS: a (3x1) vector of percentiles for the trace
%          statistic for [90% 95% 99%]
% ------------------------------------------------------------
% NOTES: for n > 12, the function returns a (3x1) vector of zeros.
%        The values returned by the function were generated using
%        a method described in MacKinnon (1996), using his FORTRAN
%        program johdist.f
% ------------------------------------------------------------
% SEE ALSO: johansen()
% ------------------------------------------------------------
% % References: MacKinnon, Haug, Michelis (1996) 'Numerical distribution
% functions of likelihood ratio tests for cointegration',
% Queen's University Institute for Economic Research Discussion paper.
% -------------------------------------------------------
% written by:
% James P. LeSage, Dept of Economics
% University of Toledo
% 2801 W. Bancroft St,
% Toledo, OH 43606
% jlesage@spatial-econometrics.com
% these are the values from Johansen's 1995 book
% for comparison to the MacKinnon values
%jcp0 = [ 2.98   4.14   7.02
%        10.35  12.21  16.16
%        21.58  24.08  29.19
%        36.58  39.71  46.00
%        55.54  59.24  66.71
%        78.30  86.36  91.12
%       104.93 109.93 119.58
%       135.16 140.74 151.70
%       169.30 175.47 187.82
%       207.21 214.07 226.95
%       248.77 256.23 270.47
%       293.83 301.95 318.14];
%
"""


ss_tjcp0 = """\
         2.9762   4.1296   6.9406
        10.4741  12.3212  16.3640
        21.7781  24.2761  29.5147
        37.0339  40.1749  46.5716
        56.2839  60.0627  67.6367
        79.5329  83.9383  92.7136
       106.7351 111.7797 121.7375
       137.9954 143.6691 154.7977
       173.2292 179.5199 191.8122
       212.4721 219.4051 232.8291
       255.6732 263.2603 277.9962
       302.9054 311.1288 326.9716"""


ss_tjcp1 = """\
          2.7055   3.8415   6.6349
         13.4294  15.4943  19.9349
         27.0669  29.7961  35.4628
         44.4929  47.8545  54.6815
         65.8202  69.8189  77.8202
         91.1090  95.7542 104.9637
        120.3673 125.6185 135.9825
        153.6341 159.5290 171.0905
        190.8714 197.3772 210.0366
        232.1030 239.2468 253.2526
        277.3740 285.1402 300.2821
        326.5354 334.9795 351.2150"""

ss_tjcp2 = """\
           2.7055   3.8415   6.6349
          16.1619  18.3985  23.1485
          32.0645  35.0116  41.0815
          51.6492  55.2459  62.5202
          75.1027  79.3422  87.7748
         102.4674 107.3429 116.9829
         133.7852 139.2780 150.0778
         169.0618 175.1584 187.1891
         208.3582 215.1268 228.2226
         251.6293 259.0267 273.3838
         298.8836 306.8988 322.4264
         350.1125 358.7190 375.3203"""

tjcp0 = np.array(ss_tjcp0.split(), float).reshape(-1, 3)
tjcp1 = np.array(ss_tjcp1.split(), float).reshape(-1, 3)
tjcp2 = np.array(ss_tjcp2.split(), float).reshape(-1, 3)


def c_sjt(n, p):
    """
    Critical values for the Johansen trace statistic

    Parameters
    ----------
    n : int
        The dimension of the VAR system. Must be between 1 and 12,
        inclusive.
    p : int
        The order of the time polynomial in the null hypothesis, -1 for no
        deterministic part, 0 for a constant term, or 1 for a constant and
        a linear trend.

        .. versionchanged:: 0.16.0

           A value that is not an integer raises ValueError. A value
           outside -1 to 1 returned NaN, and the error message for a value
           between them was "invalid p".

        .. deprecated:: 0.16.0

           A bool is deprecated and will raise a ValueError after
           statsmodels 0.18 is released. It is used as 0 or 1.

    Returns
    -------
    ndarray
        Array of critical values for the trace statistic at the 90%, 95%,
        and 99% levels. NaNs are returned if ``n`` or ``p`` is out of range.

        .. versionchanged:: 0.16.0

           A new array is returned. It used to be a view of the table, so
           changing it changed the values returned by later calls.

    Notes
    -----
    The values returned by this function were generated using a method
    described in MacKinnon (1996), using his FORTRAN program johdist.f.

    References
    ----------
    MacKinnon, Haug, Michelis (1996) 'Numerical distribution functions of
    likelihood ratio tests for cointegration', Queen's University Institute
    for Economic Research Discussion paper.
    """
    p = _check_p(p)
    if ((p > 1) or (p < -1)) or ((n > 12) or (n < 1)):
        jc = np.full(3, np.nan)
    elif p == -1:
        jc = tjcp0[n-1, :]
    elif p == 0:
        jc = tjcp1[n-1, :]
    else:
        jc = tjcp2[n-1, :]

    # A copy, so that changing the result does not change the table
    return jc.copy()

# Critical values of the Johansen tests with a constant (ci) or a linear trend (coli)
# within the cointegration relation, for 1 to 12 variables minus the rank in the
# null hypothesis, at the 90%, 95% and 99% levels. Simulated with 1,500,000
# replications by tools/johansen_critical_values.py. The largest standard error
# is 0.09 at the 90% and 95% levels and 0.15 at the 99% level.
# The same simulation reproduces tjcp0, tjcp1, ejcp0 and ejcp1 to within 0.21.
_RESTRICTED_CRIT_VALS = {
    ("ci", "trace"): np.array(
        [
            [7.56, 9.17, 12.79],
            [17.99, 20.27, 25.07],
            [32.28, 35.20, 41.20],
            [50.52, 54.06, 61.18],
            [72.76, 77.02, 85.33],
            [99.04, 103.84, 113.43],
            [129.27, 134.65, 145.47],
            [163.43, 169.60, 181.63],
            [201.68, 208.46, 221.63],
            [243.94, 251.22, 265.59],
            [290.19, 298.04, 313.66],
            [340.36, 349.04, 365.82],
        ]
    ),
    ("ci", "maxeig"): np.array(
        [
            [7.56, 9.17, 12.79],
            [13.91, 15.90, 20.17],
            [20.08, 22.32, 27.05],
            [26.13, 28.58, 33.71],
            [32.15, 34.81, 40.26],
            [38.16, 40.98, 46.74],
            [44.15, 47.04, 53.12],
            [50.08, 53.20, 59.55],
            [56.07, 59.28, 65.88],
            [62.02, 65.37, 72.18],
            [67.93, 71.33, 78.37],
            [73.84, 77.40, 84.43],
        ]
    ),
    ("coli", "trace"): np.array(
        [
            [10.68, 12.53, 16.59],
            [23.37, 25.88, 31.20],
            [39.77, 42.91, 49.36],
            [60.07, 63.87, 71.46],
            [84.33, 88.76, 97.55],
            [112.69, 117.65, 127.63],
            [144.88, 150.61, 161.76],
            [181.16, 187.45, 199.93],
            [221.36, 228.34, 241.84],
            [265.63, 273.27, 287.86],
            [313.90, 322.05, 338.07],
            [366.04, 375.01, 392.08],
        ]
    ),
    ("coli", "maxeig"): np.array(
        [
            [10.68, 12.53, 16.59],
            [17.23, 19.39, 24.00],
            [23.44, 25.84, 30.84],
            [29.53, 32.15, 37.50],
            [35.58, 38.28, 43.99],
            [41.59, 44.48, 50.45],
            [47.55, 50.62, 56.82],
            [53.54, 56.71, 63.21],
            [59.51, 62.78, 69.52],
            [65.43, 68.85, 75.74],
            [71.38, 74.83, 82.03],
            [77.28, 80.82, 88.20],
        ]
    ),
}


def _restricted_crit_vals(n, deterministic):
    """
    Critical values with a deterministic term within the cointegration relation

    Parameters
    ----------
    n : int
        The number of variables minus the rank in the null hypothesis.
    deterministic : {"ci", "coli"}
        Constant or linear trend within the cointegration relation.

    Returns
    -------
    trace : ndarray
        Critical values of the trace statistic at the 90%, 95% and 99% levels,
        NaN if ``n`` is larger than 12.
    maxeig : ndarray
        Critical values of the maximum eigenvalue statistic.
    """
    if n > 12:
        return np.full(3, np.nan), np.full(3, np.nan)
    return tuple(
        _RESTRICTED_CRIT_VALS[deterministic, stat][n - 1] for stat in ("trace", "maxeig")
    )
