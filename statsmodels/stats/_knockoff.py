"""
Control false discovery rates (FDR) in regression analysis using the knockoff approach

The knockoff approach does not require standard errors.  Thus one
application is to provide inference for parameter estimates that are
not smooth functions of the data.  For example, the knockoff approach
can be used to do inference for parameter estimates obtained from the
LASSO, or from stepwise variable selection.

The knockoff approach controls FDR for parameter estimates that may be
dependent, such as coefficient estimates in a multiple regression
model.

The knockoff approach is applicable whenever the test statistic can be
computed entirely from x'y and x'x, where x is the design matrix and y
is the vector of responses.

References
----------
Rina Foygel Barber, Emmanuel Candes (2015).  Controlling the False
Discovery Rate via Knockoffs.  Annals of Statistics 43:5.
https://candes.su.domains/publications/downloads/FDR_regression.pdf
"""

import warnings

import numpy as np
import pandas as pd

from statsmodels.iolib import summary2
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, match_by_labels, string_like
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


class RegressionFDR:
    """
    Control FDR in a regression procedure

    Parameters
    ----------
    endog : array_like
        The dependent variable of the regression
    exog : array_like
        The independent variables of the regression, one per column. A
        1-d array is a single variable. The columns are centered, as endog
        is, and scaled to unit norm.
    regeffects : RegressionEffects instance
        An instance of a RegressionEffects class that can compute
        effect sizes for the regression coefficients.
    method : str, optional
        The approach used to assess and control FDR, currently
        must be 'knockoff'.

        .. deprecated:: 0.16.0

           'knockoff' in another case, such as 'Knockoff', gives a
           FutureWarning and will raise a ValueError in statsmodels 0.18.
    rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
        If `rng` is None, a new ``Generator`` is created using fresh
        entropy from the operating system. If `rng` is an int or array
        of ints, a new ``Generator`` is created, seeded with `rng`. If
        `rng` is already a ``Generator`` or ``RandomState`` instance,
        that instance is used.
    **kwargs
        Additional keyword arguments.  Currently supports
        `design_method`, the approach used to construct the augmented
        design matrix, either 'equi' (the default) or 'sdp'.

    Returns
    -------
    Returns an instance of the RegressionFDR class.  The `fdr` attribute
    holds the estimated false discovery rates.

    Notes
    -----
    This class implements the knockoff method of Barber and Candes.
    This is an approach for controlling the FDR of a variety of
    regression estimation procedures, including correlation
    coefficients, OLS regression, OLS with forward selection, and
    LASSO regression.

    For other approaches to FDR control in regression, see the
    statsmodels.stats.multitest module.  Methods provided in that
    module use Z-scores or p-values, and therefore require standard
    errors for the coefficient estimates to be available.

    The default method for constructing the augmented design matrix is
    the 'equivariant' approach, set `design_method='sdp'` to use an
    alternative approach involving semidefinite programming.  See
    Barber and Candes for more information about both approaches.  The
    sdp approach requires that the cvxopt package be installed.

    .. versionchanged:: 0.16.0

        A `method` other than 'knockoff', a `design_method` other than
        'equi' or 'sdp' and any other keyword argument raise. Previously
        `method` and unknown keyword arguments were ignored. 'knockoff' in
        another case gives a FutureWarning until statsmodels 0.18.

    .. versionchanged:: 0.16.0

        The columns of `exog` are centered. They were only scaled, so that the
        false discovery rate was not controlled for columns with a nonzero
        mean: it could be far above the target, and the power was lower. The
        statistics of data with uncentered columns change.
    """

    def __init__(self, endog, exog, regeffects, method="knockoff", rng=None, **kwargs):

        if method != "knockoff":
            if not (isinstance(method, str) and method.lower() == "knockoff"):
                raise ValueError(f"method must be 'knockoff', got {method!r}")
            warnings.warn(
                f"method={method!r} is deprecated and will raise a ValueError "
                "in statsmodels 0.18. The knockoff method is used. Pass "
                "method='knockoff'.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        design_method = string_like(
            kwargs.pop("design_method", "equi"),
            "design_method",
            options=("equi", "sdp"),
            lower=False,
        )
        if kwargs:
            raise TypeError(f"unexpected keyword arguments: {', '.join(kwargs)}")

        m = match_by_labels(endog, exog, names=["endog", "exog"], func="RegressionFDR")
        endog, exog = m.arrays
        xnames = getattr(exog, "columns", None)
        exog = array_like(exog, "exog", ndim=2)
        endog = np.asarray(endog)
        if xnames is None:
            xnames = [f"x{j:d}" for j in range(exog.shape[1])]
        self.xnames = xnames

        # endog is centered below, and the knockoffs are only exchangeable if
        # the columns are centered too. Constant columns are kept, and so is a
        # design with the constant in its span, which would lose rank.
        means = np.where(np.ptp(exog, axis=0) == 0, 0, exog.mean(0))
        if np.linalg.matrix_rank(exog - means) == np.linalg.matrix_rank(exog):
            exog = exog - means

        self.rng = check_random_state(rng)
        if design_method == "equi":
            exog1, exog2, _ = _design_knockoff_equi(exog, self.rng)
        else:
            exog1, exog2, _ = _design_knockoff_sdp(exog, self.rng)
        endog = endog - np.mean(endog)

        self.endog = endog
        self.exog = np.concatenate((exog1, exog2), axis=1)
        self.exog1 = exog1
        self.exog2 = exog2

        self.stats = regeffects.stats(self)

        unq, inv, cnt = np.unique(self.stats, return_inverse=True, return_counts=True)

        # The denominator of the FDR
        cc = np.cumsum(cnt)
        denom = len(self.stats) - cc + cnt
        denom[denom < 1] = 1

        # The numerator of the FDR
        ii = np.searchsorted(unq, -unq, side="right") - 1
        numer = cc[ii]
        numer[ii < 0] = 0

        # The knockoff+ estimated FDR
        fdrp = (1 + numer) / denom

        # The knockoff estimated FDR
        fdr = numer / denom

        self.fdr = fdr[inv]
        self.fdrp = fdrp[inv]
        self._ufdr = fdr
        self._unq = unq

        df = pd.DataFrame(index=self.xnames)
        df["Stat"] = self.stats
        df["FDR+"] = self.fdrp
        df["FDR"] = self.fdr
        self.fdr_df = df

    @_returns_python_scalars
    def threshold(self, tfdr):
        r"""
        Return the threshold statistic for a given target FDR

        Parameters
        ----------
        tfdr : float
            The target false discovery rate.

        Returns
        -------
        float
            The threshold statistic corresponding to `tfdr`, or
            np.inf if no such threshold exists.

        Notes
        -----
        The threshold is the knockoff threshold of Barber and Candes
        (2015), the smallest t among the nonzero absolute values of the
        statistics W, ``abs(stats)``, at which the estimated FDR

        .. math::

           \frac{\#\{j: W_j \le -t\}}{\max(1, \#\{j: W_j \ge t\})}

        is at most `tfdr`. The variables with ``stats >= threshold`` are
        selected.

        .. versionchanged:: 0.16.0

            The threshold is taken over the nonzero absolute values of the
            statistics. Previously it was the smallest statistic whose
            estimated FDR was at most `tfdr`. It could be zero or negative,
            and then variables with a zero or negative statistic were
            selected.
        """
        stats = np.sort(self.stats)
        t = np.unique(np.abs(stats))
        t = t[t > 0]
        numer = np.searchsorted(stats, -t, side="right")
        denom = len(stats) - np.searchsorted(stats, t, side="left")
        below = numer / np.maximum(denom, 1) <= tfdr
        if np.any(below):
            return t[below][0]
        else:
            return np.inf

    def summary(self):
        """
        Summarize the knockoff statistics and estimated FDRs

        Returns
        -------
        Summary
            A summary instance with the table ``fdr_df``: for each
            covariate the knockoff statistic and the knockoff+ and
            knockoff estimates of the false discovery rate.
        """

        summ = summary2.Summary()
        summ.add_title("Regression FDR results")
        summ.add_df(self.fdr_df)

        return summ


def _design_knockoff_sdp(exog, rng):
    """
    Use semidefinite programming to construct a knockoff design matrix

    Requires cvxopt to be installed.
    """

    try:
        from cvxopt import matrix, solvers
    except ImportError as exc:
        raise ValueError("SDP knockoff designs require installation of cvxopt") from exc

    nobs, nvar = exog.shape

    # Standardize exog
    xnm = np.sum(exog**2, 0)
    xnm = np.sqrt(xnm)
    exog = exog / xnm

    Sigma = np.dot(exog.T, exog)

    c = matrix(-np.ones(nvar))

    h0 = np.concatenate((np.zeros(nvar), np.ones(nvar)))
    h0 = matrix(h0)
    G0 = np.concatenate((-np.eye(nvar), np.eye(nvar)), axis=0)
    G0 = matrix(G0)

    h1 = 2 * Sigma
    h1 = matrix(h1)
    i, j = np.diag_indices(nvar)
    G1 = np.zeros((nvar * nvar, nvar))
    G1[i * nvar + j, i] = 1
    G1 = matrix(G1)

    solvers.options["show_progress"] = False
    sol = solvers.sdp(c, G0, h0, [G1], [h1])
    sl = np.asarray(sol["x"]).ravel()

    xcov = np.dot(exog.T, exog)
    exogn = _get_knmat(exog, xcov, sl, rng)

    return exog, exogn, sl


def _design_knockoff_equi(exog, rng):
    """
    Construct an equivariant design matrix for knockoff analysis

    Follows the 'equi-correlated' knockoff approach of equation 2.4 in
    Barber and Candes.

    Constructs a pair of design matrices exogs, exogn such that exogs
    is a scaled/centered version of the input matrix exog, exogn is
    another matrix of the same shape with cov(exogn) = cov(exogs), and
    the covariances between corresponding columns of exogn and exogs
    are as small as possible.
    """

    nobs, nvar = exog.shape

    if nobs < 2 * nvar:
        msg = "The equivariant knockoff can ony be used when n >= 2*p"
        raise ValueError(msg)

    # Standardize exog
    xnm = np.sum(exog**2, 0)
    xnm = np.sqrt(xnm)
    exog = exog / xnm

    xcov = np.dot(exog.T, exog)
    # xcov is symmetric, so the symmetric eigenvalue solver applies; it returns
    # real eigenvalues, also repeated ones, which the general solver can
    # return as a complex pair whose imaginary part is rounding error.
    ev = np.linalg.eigvalsh(xcov)
    evmin = np.min(ev)

    sl = min(2 * evmin, 1)
    sl = sl * np.ones(nvar)

    exogn = _get_knmat(exog, xcov, sl, rng)

    return exog, exogn, sl


def _get_knmat(exog, xcov, sl, rng):
    # Utility function, see equation 2.2 of Barber & Candes.

    nobs, nvar = exog.shape

    ash = np.linalg.inv(xcov)
    # Change for numpy returning complex128
    ash = ash * -np.outer(sl, sl)

    i, j = np.diag_indices(nvar)
    ash[i, j] += 2 * sl

    umat = rng.normal(size=(nobs, nvar))
    u, _ = np.linalg.qr(exog)
    umat -= np.dot(u, np.dot(u.T, umat))
    umat, _ = np.linalg.qr(umat)
    ashr, xc, _ = np.linalg.svd(ash, 0)
    ashr *= np.sqrt(xc)
    ashr = ashr.T

    ex = (sl[:, None] * np.linalg.solve(xcov, exog.T)).T
    exogn = exog - ex + np.dot(umat, ashr)

    return exogn
