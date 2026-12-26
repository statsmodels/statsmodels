"""Canonical correlation analysis

author: Yichuan Liu
"""
import warnings

import numpy as np
from numpy.linalg import svd
import pandas as pd
import scipy

from statsmodels.base.model import Model
from statsmodels.formula.formulatools import advance_eval_env
from statsmodels.iolib import summary2
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from .multivariate_ols import _summary_table, multivariate_stats


def _check_collinear(data, tolerance, name):
    """
    Raise if the demeaned columns of data are collinear

    The columns are standardized first, so that the check does not depend on
    the units of the variables.
    """
    demeaned = data - data.mean(0)
    scale = np.sqrt(np.mean(demeaned**2, axis=0))
    # a column is constant when its variation is at the level of the rounding
    # errors of demeaning it
    eps = np.finfo(np.float64).eps
    if np.any(scale <= data.shape[0] * eps * np.max(np.abs(data), axis=0)):
        raise ValueError(f"{name} is collinear.")
    s = svd(demeaned / scale, compute_uv=False)
    if s[-1] <= tolerance * s[0]:
        raise ValueError(f"{name} is collinear.")


class CanCorr(Model):
    """
    Canonical correlation analysis using singular value decomposition

    For matrices exog=x and endog=y, with their column means removed, find
    projections x_cancoef and y_cancoef such that:

        x1 = x * x_cancoef, x1' * x1 is identity matrix
        y1 = y * y_cancoef, y1' * y1 is identity matrix

    and the correlation between x1 and y1 is maximized. The implementation is
    based on [1]_, [2]_, and [3]_.

    Parameters
    ----------
    endog : array_like
        The endogenous (left-hand-side) variables.

        .. versionchanged:: 0.16.0
           A single endog variable, 1-d or as one column, is accepted.
    exog : array_like
        The exogenous (right-hand-side) variables.
    tolerance : float, optional
        Relative tolerance of the collinearity check. A ValueError is raised
        if, after the columns of endog or of exog are demeaned and
        standardized, the smallest singular value is not larger than
        tolerance times the largest, or if a column is constant up to
        rounding errors.

        .. versionchanged:: 0.16.0
           The check is relative and does not depend on the scale of the
           data. Before, singular values of the demeaned data were compared
           with tolerance, so that collinear data with large values could
           pass, with wrong results, and data with small values could fail.
    missing : {"none", "drop", "raise"}, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no nan
        checking is done. If 'drop', any observations with nans are dropped.
        If 'raise', an error is raised. Default is 'none'.
    hasconst : None or bool, optional
        Indicates whether the RHS includes a user-supplied constant. If True,
        a constant is assumed. If False, no constant is checked for. If
        None, the code checks for a constant.
    **kwargs
        Extra arguments that are used to set model properties when using the
        formula interface.

    Attributes
    ----------
    endog : ndarray
        See Parameters.
    exog : ndarray
        See Parameters.
    cancorr : ndarray
        The k canonical correlations, largest first, where k is the smaller
        of the numbers of endog and exog variables.
    y_cancoef : ndarray
        The canonical coefficients for endog, k_endog by k.
    x_cancoef : ndarray
        The canonical coefficients for exog, k_exog by k.

    References
    ----------
    .. [1] http://numerical.recipes/whp/notes/CanonCorrBySVD.pdf
    .. [2] http://www.csun.edu/~ata20315/psy524/docs/Psy524%20Lecture%208%20CC.pdf
    .. [3] http://www.mathematica-journal.com/2014/06/canonical-correlation-analysis/
    """

    def __init__(
        self, endog, exog, tolerance=1e-8, missing="none", hasconst=None, **kwargs
    ):
        super().__init__(endog, exog, missing=missing, hasconst=hasconst, **kwargs)
        if self.endog.ndim == 1:
            # a single endog variable is stored as a 1-d array
            self.endog = self.endog[:, None]
        # Declared before `_fit` populates them, for a consistent attribute
        # set even if an exception occurs during fitting.
        self.cancorr = None
        self.x_cancoef = None
        self.y_cancoef = None
        self._fit(tolerance)

    @classmethod
    def from_formula(cls, formula, data, subset=None, drop_cols=None, *args, **kwargs):
        """
        Create a CanCorr model from a formula and dataframe

        .. deprecated:: 0.16.0

           ``from_formula`` is deprecated and will be removed after
           statsmodels 0.18 is released. It works only for a single endog
           variable and a formula without an intercept, such as
           ``"y ~ x1 + x2 - 1"``: an intercept is a constant column of exog,
           which makes exog collinear, and a formula with more than one
           endog variable is refused. Create the model from the variables
           instead, for example ``CanCorr(data[["y1", "y2"]], data[["x1",
           "x2"]])``.

        Parameters
        ----------
        formula : str or generic Formula object
            The formula specifying the model.
        data : array_like
            The data for the model, with the variables of the formula.
        subset : array_like, optional
            An array-like object of booleans, integers, or index values that
            indicate the subset of data to use in the model. Assumes data is a
            `pandas.DataFrame`.
        drop_cols : array_like, optional
            Columns to drop from the design matrix.
        *args
            Additional positional arguments that are passed to the model.
        **kwargs
            Additional keyword arguments that are passed to the model, and
            ``eval_env``, as in ``statsmodels.base.model.Model.from_formula``.

        Returns
        -------
        CanCorr
            The model instance.
        """
        warnings.warn(
            "CanCorr.from_formula is deprecated and will be removed after "
            "statsmodels 0.18 is released. It works only for a single endog "
            "variable and a formula without an intercept. Create the model "
            "from the endog and exog variables instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        # the call of the parent's from_formula adds a stack frame
        advance_eval_env(kwargs)
        return super().from_formula(
            formula, data, subset, drop_cols, *args, **kwargs
        )

    def _fit(self, tolerance=1e-8):
        """
        Fit the model

        A ValueError is raised if endog or exog is collinear. The treatment
        of singular arrays might change in future.

        Parameters
        ----------
        tolerance : float, optional
            Relative tolerance of the collinearity check.
        """
        nobs, k_yvar = self.endog.shape
        nobs, k_xvar = self.exog.shape
        k = np.min([k_yvar, k_xvar])

        _check_collinear(np.asarray(self.exog), tolerance, "exog")
        _check_collinear(np.asarray(self.endog), tolerance, "endog")
        x = np.array(self.exog)
        x = x - x.mean(0)
        y = np.array(self.endog)
        y = y - y.mean(0)

        ux, sx, vx = svd(x, 0)
        # vx_ds = vx.T divided by sx
        vx_ds = vx.T / sx
        uy, sy, vy = svd(y, 0)
        # vy_ds = vy.T divided by sy
        vy_ds = vy.T / sy
        u, s, v = svd(ux.T.dot(uy), 0)

        # Correct any roundoff
        self.cancorr = np.array([max(0, min(s[i], 1)) for i in range(len(s))])

        self.x_cancoef = vx_ds.dot(u[:, :k])
        self.y_cancoef = vy_ds.dot(v.T[:, :k])

    def corr_test(self):
        """
        Approximate F test

        Perform multivariate statistical tests of the hypothesis that
        there is no canonical correlation between endog and exog.
        For each canonical correlation, testing its significance based on
        Wilks' lambda.

        .. versionchanged:: 0.16.0
           The F approximations of the tests of the individual canonical
           correlations use the correct denominator degrees of freedom when
           endog and exog have different numbers of variables. Before, their
           denominator degrees of freedom, F values and p-values were wrong
           in that case.

        Returns
        -------
        CanCorrTestResults
            Instance holding the canonical correlation test results.
        """
        nobs, k_yvar = self.endog.shape
        nobs, k_xvar = self.exog.shape
        eigenvals = np.power(self.cancorr, 2)
        stats = pd.DataFrame(columns=["Canonical Correlation", "Wilks' lambda",
                                      "Num DF", "Den DF", "F Value", "Pr > F"],
                             index=list(range(len(eigenvals) - 1, -1, -1)))
        prod = 1
        for i in range(len(eigenvals) - 1, -1, -1):
            prod *= 1 - eigenvals[i]
            p = k_yvar - i
            q = k_xvar - i
            # Rao's F approximation: r uses the residual degrees of freedom of
            # the regression of endog on exog, as multivariate_stats does,
            # and is the same for every i
            r = (nobs - k_xvar - 1) - (p - q + 1) / 2
            u = (p * q - 2) / 4
            df1 = p * q
            if p ** 2 + q ** 2 - 5 > 0:
                t = np.sqrt(((p * q) ** 2 - 4) / (p ** 2 + q ** 2 - 5))
            else:
                t = 1
            df2 = r * t - 2 * u
            lmd = np.power(prod, 1 / t)
            F = (1 - lmd) / lmd * df2 / df1
            stats.loc[i, "Canonical Correlation"] = self.cancorr[i]
            stats.loc[i, "Wilks' lambda"] = prod
            stats.loc[i, "Num DF"] = df1
            stats.loc[i, "Den DF"] = df2
            stats.loc[i, "F Value"] = F
            pval = scipy.stats.f.sf(F, df1, df2)
            stats.loc[i, "Pr > F"] = pval
            """
            # Wilk's Chi square test of each canonical correlation
            df = (p - i + 1) * (q - i + 1)
            chi2 = a * np.log(prod)
            pval = stats.chi2.sf(chi2, df)
            stats.loc[i, 'Canonical correlation'] = self.cancorr[i]
            stats.loc[i, 'Chi-square'] = chi2
            stats.loc[i, 'DF'] = df
            stats.loc[i, 'Pr > ChiSq'] = pval
            """
        ind = stats.index.values[::-1]
        stats = stats.loc[ind, :]

        # Multivariate tests (remember x has mean removed)
        stats_mv = multivariate_stats(eigenvals,
                                      k_yvar, k_xvar, nobs - k_xvar - 1)
        return CanCorrTestResults(stats, stats_mv)


class CanCorrTestResults:
    """
    Canonical correlation results class

    Parameters
    ----------
    stats : DataFrame
        Contains statistical test results for each canonical correlation.
    stats_mv : DataFrame
        Contains the multivariate statistical test results.

    Attributes
    ----------
    stats : DataFrame
        Contains statistical test results for each canonical correlation,
        with float columns.

        .. versionchanged:: 0.16.0
           The columns have dtype float64. They had dtype object before.
    stats_mv : DataFrame
        Contains the multivariate statistical test results, with float
        columns.

        .. versionchanged:: 0.16.0
           The columns have dtype float64. They had dtype object before.

    Notes
    -----
    The summary shows the degrees of freedom that are integers without
    decimals and the other values with 4 decimals.

    .. versionchanged:: 0.16.0
       All degrees of freedom that are integers, such as those of Pillai's
       trace, are shown without decimals. Before, only those computed as
       integers were.
    """
    def __init__(self, stats, stats_mv):
        self.stats = stats.astype(float)
        self.stats_mv = stats_mv.astype(float)

    def __str__(self):
        return self.summary().__str__()

    def summary(self):
        """
        Summary of the canonical correlation tests

        Returns
        -------
        Summary
            Tables of the tests of each canonical correlation and of the
            multivariate statistics.
        """
        summ = summary2.Summary()
        summ.add_title("Cancorr results")
        summ.add_df(_summary_table(self.stats))
        summ.add_dict({"": ""})
        summ.add_dict({"Multivariate Statistics and F Approximations": ""})
        summ.add_df(_summary_table(self.stats_mv))
        return summ
