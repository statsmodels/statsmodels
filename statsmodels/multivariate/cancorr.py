"""Canonical correlation analysis

author: Yichuan Liu
"""
from itertools import islice
import warnings

import numpy as np
from numpy.linalg import svd
import pandas as pd
import scipy

from statsmodels.base.model import Model
from statsmodels.formula.formulatools import advance_eval_env
from statsmodels.iolib import summary2
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    int_like,
    match_by_labels,
)
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    HypothesisTestWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import Bunch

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


def _validate_penalty(penalty):
    values = array_like(penalty, "penalty", maxdim=1, mindim=0)
    if values.ndim == 0:
        values = np.repeat(values, 2)
    if values.shape != (2,) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("penalty must contain two finite nonnegative values")
    return tuple(float(value) for value in values)


def _validate_views(exog, endog, min_rows):
    x = array_like(exog, "exog", ndim=2)
    y = array_like(endog, "endog", ndim=2)
    if x.ndim != 2 or y.ndim != 2 or not x.shape[1] or not y.shape[1]:
        raise ValueError("Views must be nonempty two-dimensional arrays")
    if len(x) != len(y) or len(x) < min_rows:
        raise ValueError(
            f"Views need matching rows and at least {min_rows} observations"
        )
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Views must contain only finite values")
    return x, y


def _paired_correlations(x, y):
    xc, yc = x - x.mean(0), y - y.mean(0)
    denominator = np.linalg.norm(xc, axis=0) * np.linalg.norm(yc, axis=0)
    if len(x) < 2 or np.any(denominator == 0):
        raise ValueError(
            "Correlation requires at least two nonconstant score observations"
        )
    return np.clip(np.sum(xc * yc, axis=0) / denominator, -1, 1)


def _permutation_cca_basis(x, y):
    """Full orthonormal canonical bases, including unequal-view complements."""
    if len(x) <= x.shape[1] + y.shape[1]:
        raise ValueError(
            "Inference requires more observations than the sum of view dimensions; "
            "use fewer variables or more independent observations"
        )
    bases = []
    for z in (x, y):
        centered = z - z.mean(0)
        scale = np.linalg.norm(centered, axis=0)
        u, s, _ = svd(centered / scale, full_matrices=False)
        if s[-1] <= s[0] * max(z.shape) * np.finfo(float).eps or s[0] == 0:
            raise ValueError("Inference views must have full column rank")
        bases.append(u)
    left, roots, right = svd(bases[0].T @ bases[1], full_matrices=True)
    return bases[0] @ left, bases[1] @ right.T, np.clip(roots, 0, 1)


def _log_wilks(roots, axis=None):
    """Negative log Wilks lambda, stable for small roots and perfect links."""
    roots = np.clip(roots, 0, 1)
    # SVD roundoff must not break ties between numerically perfect links.
    roots = np.where(1 - roots <= 10 * np.finfo(float).eps, 1, roots)
    with np.errstate(divide="ignore"):
        return -np.log1p(-roots**2).sum(axis=axis)


def _permutation_cca_distribution(u, v, permutations, n_tests):
    """Re-estimate each canonical tail after a paired-row permutation."""
    values = []
    iterator = iter(permutations)
    while indices := list(islice(iterator, 64)):
        cross = np.swapaxes(u[np.asarray(indices)], 1, 2) @ v
        values.append(np.column_stack([
            _log_wilks(svd(cross[:, k:, k:], compute_uv=False), axis=1)
            for k in range(n_tests)
        ]))
    return np.vstack(values)


class CanCorr(Model):
    """
    Canonical correlation analysis using singular value decomposition.

    In ordinary CCA, for matrices exog=x and endog=y with column means removed,
    find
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

        With a positive penalty, tolerance instead determines the numerical
        rank relative to the largest singular value of the preprocessed view.
    missing : {"none", "drop", "raise"}, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no nan
        checking is done. If 'drop', any observations with nans are dropped.
        If 'raise', an error is raised. Default is 'none'.
    hasconst : None or bool, optional
        Indicates whether the RHS includes a user-supplied constant. If True,
        a constant is assumed. If False, no constant is checked for. If
        None, the code checks for a constant.
    penalty : float or pair of float, optional
        Nonnegative trace-relative ridge penalties for exog and endog,
        respectively. A scalar applies to both views. The default is zero.
        The covariance penalty is ``penalty * trace(S) / n_features``, where
        S is the sample covariance after training preprocessing. Positive
        penalties allow collinear views and more variables than observations.

        .. versionadded:: 0.16.0
    standardize : bool, optional
        Divide each view by its training sample standard deviations before
        fitting. The default is False. Constant columns have scale one;
        an unpenalized view must still have full column rank.

        .. versionadded:: 0.16.0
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
        Pearson correlations of the training score pairs. In ordinary CCA,
        these decrease and there are min(k_endog, k_exog) pairs. Penalized
        fits retain the smaller numerical rank of the two training views;
        pairs are ordered by penalized_roots, so their Pearson correlations
        need not decrease.
    y_cancoef : ndarray
        The canonical coefficients for endog, k_endog by k.
    x_cancoef : ndarray
        The canonical coefficients for exog, k_exog by k.
    penalized_roots : ndarray
        Singular values of the penalized CCA problem, in decreasing order.
        They coincide with cancorr for the default unpenalized fit.
    penalty : tuple of float
        Trace-relative penalties for exog and endog.
    standardize : bool
        Whether training sample standard deviations are used.
    x_mean, y_mean : ndarray
        Column means estimated on the fitting observations.
    x_scale, y_scale : ndarray
        Training standard deviations, or ones without standardization.
    lambda_x, lambda_y : float
        Absolute covariance penalties after trace scaling.

    See Also
    --------
    select_cancorr_penalty : Select ridge penalties using training folds.

    Notes
    -----
    Ridge fitting uses covariance matrices Sxx + lambda_x I and
    Syy + lambda_y I. The coefficients have unit penalized sum of squares;
    their unpenalized score covariance is not an identity matrix. Penalized
    objective values and Pearson score correlations are stored separately.
    The classical F approximation in corr_test is unavailable with a
    positive penalty. See [4]_ for canonical ridge analysis.

    References
    ----------
    .. [1] http://numerical.recipes/whp/notes/CanonCorrBySVD.pdf
    .. [2] http://www.csun.edu/~ata20315/psy524/docs/Psy524%20Lecture%208%20CC.pdf
    .. [3] http://www.mathematica-journal.com/2014/06/canonical-correlation-analysis/
    .. [4] Vinod, H. D. (1976). Canonical ridge and econometrics of joint
       production. Journal of Econometrics, 4(2), 147-166.
       doi:10.1016/0304-4076(76)90010-5.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.multivariate.cancorr import CanCorr

    Fit a penalized model with more exog variables than observations:

    >>> rng = np.random.default_rng(123)
    >>> x = rng.normal(size=(20, 30))
    >>> y = rng.normal(size=(20, 5))
    >>> model = CanCorr(y, x, penalty=(0.1, 1))
    >>> model.cancorr.shape
    (5,)
    """

    def __init__(
        self, endog, exog, tolerance=1e-8, missing="none", hasconst=None,
        *, penalty=0.0, standardize=False, **kwargs
    ):
        self.penalty = _validate_penalty(penalty)
        self.standardize = bool_like(standardize, "standardize", strict=True)
        super().__init__(endog, exog, missing=missing, hasconst=hasconst, **kwargs)
        if self.endog.ndim == 1:
            # a single endog variable is stored as a 1-d array
            self.endog = self.endog[:, None]
        # Declared before `_fit` populates them, for a consistent attribute
        # set even if an exception occurs during fitting.
        self.cancorr = None
        self.x_cancoef = None
        self.y_cancoef = None
        self._init_keys.extend(["penalty", "standardize"])
        self.x_mean = np.asarray(self.exog).mean(0)
        self.y_mean = np.asarray(self.endog).mean(0)
        self.x_scale = np.ones(self.exog.shape[1])
        self.y_scale = np.ones(self.endog.shape[1])
        self.lambda_x = self.lambda_y = 0.0
        if self.penalty == (0.0, 0.0) and not self.standardize:
            self._fit(tolerance)
            self.penalized_roots = self.cancorr.copy()
        else:
            self._fit_ridge(tolerance)

    def _fit_ridge(self, tolerance):
        x, y = _validate_views(self.exog, self.endog, min_rows=3)
        xc, yc = x - self.x_mean, y - self.y_mean
        if self.standardize:
            self.x_scale = xc.std(0, ddof=1)
            self.y_scale = yc.std(0, ddof=1)
            self.x_scale[self.x_scale == 0] = 1
            self.y_scale[self.y_scale == 0] = 1
        xc, yc = xc / self.x_scale, yc / self.y_scale
        n_minus_one = len(x) - 1

        def factors(z, alpha, name):
            u, s, vt = svd(z, full_matrices=False)
            threshold = s[0] * max(tolerance, max(z.shape) * np.finfo(float).eps)
            if alpha == 0:
                _check_collinear(z, tolerance, name)
                rank = z.shape[1]
            else:
                rank = int(np.sum(s > threshold))
            if not rank:
                raise ValueError("Each view must have nonzero numerical rank")
            if alpha == 0 and rank < z.shape[1]:
                raise ValueError("A view with zero penalty must have full column rank")
            lam = float(alpha * np.sum(s ** 2) / n_minus_one / z.shape[1])
            if not np.isfinite(lam * n_minus_one):
                raise ValueError("The covariance penalty is too large")
            s, u, vt = s[:rank], u[:, :rank], vt[:rank]
            denominator = np.sqrt(s ** 2 + n_minus_one * lam)
            return u, s / denominator, vt.T / denominator, lam

        ux, fx, wx, self.lambda_x = factors(xc, self.penalty[0], "exog")
        uy, fy, wy, self.lambda_y = factors(yc, self.penalty[1], "endog")
        left, roots, right = svd(
            fx[:, None] * (ux.T @ uy) * fy[None, :], full_matrices=False
        )
        self.x_cancoef = (wx @ left) / self.x_scale[:, None]
        self.y_cancoef = (wy @ right.T) / self.y_scale[:, None]
        self.penalized_roots = roots
        u, v = self.transform(x, y)
        self.cancorr = _paired_correlations(u, v)

    def transform(self, exog, endog):
        """Project paired observations using the fitted training preprocessing.

        .. versionadded:: 0.16.0

        Parameters
        ----------
        exog : array_like
            New exog observations, with the training feature count.
        endog : array_like
            Paired new endog observations, with the training feature count.

        Returns
        -------
        x_scores : ndarray
            Canonical scores for exog.
        y_scores : ndarray
            Canonical scores for endog, in the training component order.

        See Also
        --------
        CanCorr : Fit the training projections.

        Examples
        --------
        >>> import numpy as np
        >>> from statsmodels.multivariate.cancorr import CanCorr

        >>> rng = np.random.default_rng(123)
        >>> model = CanCorr(rng.normal(size=(20, 2)),
        ...                 rng.normal(size=(20, 4)), penalty=1)
        >>> u, v = model.transform(np.zeros((1, 4)), np.zeros((1, 2)))
        >>> u.shape, v.shape
        ((1, 2), (1, 2))
        """
        m = match_by_labels(exog, endog, names=["exog", "endog"], func="CanCorr.transform")
        exog, endog = m.arrays
        x, y = _validate_views(exog, endog, min_rows=1)
        if x.shape[1] != self.exog.shape[1] or y.shape[1] != self.endog.shape[1]:
            raise ValueError("Feature counts must match the training views")
        return (
            (x - self.x_mean) @ self.x_cancoef,
            (y - self.y_mean) @ self.y_cancoef,
        )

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

    def permutation_test(self, *, n_components=None,
                         n_resamples=999, rng=None):
        """Test ordered canonical rank hypotheses using permutations.

        .. versionadded:: 0.16.0

        Parameters
        ----------
        n_components : int, optional
            Number of leading ordered hypotheses to report. Defaults to all
            canonical correlations. All original view dimensions are retained
            in each tail calculation, even when fewer hypotheses are reported.
        n_resamples : int, optional
            Number of random row permutations, excluding the observed
            arrangement. The default is 999. Minimum possible p-value is
            ``1 / (n_resamples + 1)``.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            Entropy for permutations. Global NumPy state is not used.

        Returns
        -------
        CanCorrRankTestResults
            Ordered rank tests, raw and closure-adjusted p-values, and the
            permutation null statistics.

        Raises
        ------
        NotImplementedError
            If either fitted ridge penalty is positive. This method tests
            ordinary CCA only.

        Warns
        -----
        HypothesisTestWarning
            If more than one ordered correlation is tested. Later rank-null
            tests have no general finite-sample level guarantee. No universal
            safe sample-size cutoff is established for this procedure.

        See Also
        --------
        corr_test : Wilks' lambda tests using Rao's F approximation.

        Notes
        -----
        Tests ``H_k: rho_k = ... = rho_m = 0``, allowing the preceding
        correlations to be nonzero. Uses the stepwise ordinary-CCA procedure
        of Winkler et al. [1]_, negative log Wilks lambda, and closed testing
        (cumulative maximum of raw p-values). Full canonical bases preserve
        complementary dimensions when view dimensions differ. Complements
        are orthogonal in score space, equivalent to applying the procedure
        after separate within-view whitening; a raw-feature Euclidean
        coefficient complement can give different permutation statistics.

        This method tests ordinary CCA only and rejects a positive penalty.
        For ridge, learn projections on separate training observations, apply
        ``transform`` to independent inference observations, and fit an
        unpenalized CanCorr to those scores before calling this method.
        Its rank hypotheses then concern the retained projected spaces.

        Requires independent, identically distributed paired rows and full
        inference column rank, with n greater than the sum of dimensions.
        No nuisance regressors, repeated-measures blocks, or clustered-row
        adjustments are implemented. The global independence null permits
        an exact randomization argument. Later rank-null tests use estimated
        canonical coordinates and have no general finite-sample exactness
        guarantee here; small samples and strong preceding roots require
        calibration. Zero covariance implies independence for jointly Gaussian views,
        but not for arbitrary distributions. Do not interpret these tests as
        distribution-free tests of zero Pearson correlation. Roots within ten
        machine epsilons of one are treated as perfect links when computing the
        statistic, so numerical roundoff does not break permutation ties.

        References
        ----------
        .. [1] Winkler AM, Renaud O, Smith SM, Nichols TE (2020).
           Permutation inference for canonical correlation analysis.
           NeuroImage 220, 117065. doi:10.1016/j.neuroimage.2020.117065.

        Examples
        --------
        >>> import numpy as np
        >>> from statsmodels.multivariate.cancorr import CanCorr

        >>> generator = np.random.default_rng(42)
        >>> x = generator.normal(size=(40, 2))
        >>> y = x[:, :1] + generator.normal(size=(40, 1))
        >>> result = CanCorr(y, x).permutation_test(n_resamples=99, rng=3)
        >>> result.pvalues.shape
        (1,)
        """
        if self.penalty != (0.0, 0.0):
            raise NotImplementedError(
                "Permutation rank tests are available for ordinary CCA only. "
                "For ridge, fit an unpenalized CanCorr on independent "
                "held-out scores obtained with transform."
            )
        n_resamples = int_like(n_resamples, "n_resamples")
        if n_resamples < 1:
            raise ValueError("n_resamples must be a positive integer")
        x = array_like(self.exog, "exog", ndim=2)
        y = array_like(self.endog, "endog", ndim=2)
        n_components = int_like(n_components, "n_components", optional=True)
        if n_components is None:
            n_components = min(x.shape[1], y.shape[1])
        if not 1 <= n_components <= min(x.shape[1], y.shape[1]):
            raise ValueError("n_components must be between 1 and the number "
                             "of canonical correlations")
        u, v, roots = _permutation_cca_basis(x, y)
        if n_components > 1:
            warnings.warn(
                "Later canonical rank permutation tests have no general "
                "finite-sample level guarantee; small samples and strong "
                "preceding correlations can inflate false positives "
                f"(n={len(x)}, p={x.shape[1]}, q={y.shape[1]}). "
                "No universal safe sample-size cutoff is established.",
                HypothesisTestWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        # Use the same numerical path as a permuted identity. Near unit roots,
        # log Wilks amplifies rounding between the first and repeated SVDs.
        observed = _permutation_cca_distribution(
            u, v, [np.arange(len(x))], n_components
        )[0]
        generator = check_random_state(rng)
        permutations = (generator.permutation(len(x)) for _ in range(n_resamples))
        null = _permutation_cca_distribution(u, v, permutations, n_components)
        exceed = (null >= observed) | np.isclose(null, observed, rtol=1e-12, atol=1e-14)
        raw = (1 + exceed.sum(0)) / (n_resamples + 1)
        return CanCorrRankTestResults(
            roots[:n_components], observed, raw, null, len(x)
        )

    def corr_test(self):
        """
        Approximate F test

        Perform multivariate statistical tests of the hypothesis that
        there is no canonical correlation between endog and exog.
        For each canonical correlation, testing its significance based on
        Wilks' lambda. This approximation is only available when both
        penalties are zero.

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
        if self.penalty != (0.0, 0.0):
            raise NotImplementedError(
                "The classical F approximation is not available for regularized fits"
            )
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


class CanCorrRankTestResults:
    """Ordered canonical rank test results.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    cancorr : ndarray
        Ordered ordinary canonical correlations of the inference views.
    statistic : ndarray
        Negative log Wilks lambda.
    pvalues_raw : ndarray
        Unadjusted plus-one Monte Carlo p-values. The additional count prevents
        zero permutation p-values.
    null_distribution : ndarray
        Reference statistics, with shape (n_resamples, n_components).
    nobs : int
        Number of inference observations.

    Attributes
    ----------
    cancorr, statistic, pvalues_raw, null_distribution : ndarray
        See Parameters.
    pvalues : ndarray
        Closure-adjusted p-values, the cumulative maximum of pvalues_raw.
    nobs : int
        Number of inference observations.
    n_resamples : int
        Number of random reference draws.
    stats : DataFrame
        Correlations, observed statistics, and both sets of p-values.
        One-based row k tests rank <= k-1.

    See Also
    --------
    CanCorr.permutation_test : Calculate these rank tests.

    Notes
    -----
    Rows are ordered hypotheses, not tests of isolated score pairs. A rejection
    in row k supports at least k nonzero population canonical correlations.
    See `CanCorr.permutation_test` for assumptions and finite-sample limitations.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.multivariate.cancorr import CanCorr

    >>> generator = np.random.default_rng(42)
    >>> x = generator.normal(size=(40, 2))
    >>> y = generator.normal(size=(40, 1))
    >>> result = CanCorr(y, x).permutation_test(n_resamples=19, rng=2)
    >>> result.n_resamples
    19
    """

    def __init__(self, cancorr, statistic, pvalues_raw, null_distribution,
                 nobs):
        self.cancorr = cancorr
        self.statistic = statistic
        self.pvalues_raw = pvalues_raw
        self.pvalues = np.maximum.accumulate(pvalues_raw)
        self.null_distribution = null_distribution
        self.nobs = nobs
        self.n_resamples = len(null_distribution)
        self.stats = pd.DataFrame({
            "Canonical Correlation": cancorr,
            "Statistic": statistic,
            "p-value (raw)": pvalues_raw,
            "p-value (closed)": self.pvalues,
        }, index=pd.Index(np.arange(1, len(cancorr) + 1), name="k"))

    def summary(self):
        """Return a summary table of the ordered rank hypotheses.

        The table reports the nested rank hypotheses in canonical order.

        Returns
        -------
        Summary
            Table including raw and closure-adjusted Monte Carlo p-values.

        See Also
        --------
        CanCorr.permutation_test : Calculate these rank tests.

        Examples
        --------
        >>> import numpy as np
        >>> from statsmodels.multivariate.cancorr import CanCorr

        >>> generator = np.random.default_rng(42)
        >>> x = generator.normal(size=(40, 2))
        >>> y = generator.normal(size=(40, 1))
        >>> result = CanCorr(y, x).permutation_test(n_resamples=19, rng=2)
        >>> "Canonical rank permutation tests" in result.summary().as_text()
        True
        """
        summ = summary2.Summary()
        summ.add_title("Canonical rank permutation tests")
        summ.add_dict({"Inference observations": self.nobs,
                       "Reference draws": self.n_resamples})
        summ.add_df(self.stats)
        summ.add_text("H_k: rank <= k-1.")
        if len(self.cancorr) > 1:
            summ.add_text(
                "Later-root permutation p-values have no general finite-sample "
                "level guarantee; no universal safe sample-size cutoff is known."
            )
        return summ

    def __str__(self):
        return str(self.summary())


def _positive_penalty_fold_scores(x, y, xv, yv, penalties, standardize):
    """Reuse training SVDs across a strictly positive penalty grid."""
    prepared = []
    for z, zv in ((x, xv), (y, yv)):
        mean = z.mean(0)
        centered = z - mean
        scale = centered.std(0, ddof=1) if standardize else np.ones(z.shape[1])
        scale[scale == 0] = 1
        u, s, vt = svd(centered / scale, full_matrices=False)
        rank = np.sum(s > s[0] * max(1e-8, max(z.shape) * np.finfo(float).eps))
        if not rank:
            raise ValueError("Each view must have nonzero numerical rank")
        trace_per_feature = np.sum(s ** 2) / z.shape[1]
        validation = ((zv - mean) / scale) @ vt[:rank].T
        prepared.append((u[:, :rank], s[:rank], validation, trace_per_feature))
    cross = prepared[0][0].T @ prepared[1][0]
    scores = []
    for penalty in penalties:
        factors, projections = [], []
        for (_, s, validation, trace), alpha in zip(prepared, penalty, strict=True):
            lam_n = alpha * trace
            if not np.isfinite(lam_n):
                raise ValueError("The covariance penalty is too large")
            denominator = np.sqrt(s ** 2 + lam_n)
            factors.append(s / denominator)
            projections.append(validation / denominator)
        left, _, right = svd(factors[0][:, None] * cross * factors[1][None, :],
                              full_matrices=False)
        u = projections[0] @ left[:, :1]
        v = projections[1] @ right.T[:, :1]
        scores.append(_paired_correlations(u, v)[0])
    return scores


def select_cancorr_penalty(
    endog, exog, penalty_grid, cv=5, standardize=False, rng=None
):
    """Select ridge penalties by K-fold held-out canonical correlation.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    endog, exog : array_like
        Complete, finite paired training views. No external test data are
        accepted. Centering, scaling and covariance penalties are estimated
        separately on each fold's training observations.
    penalty_grid : sequence of pair of float
        Candidate (exog, endog) trace-relative penalties.
    cv : int, optional
        Number of shuffled folds. The default is 5. Each validation fold must
        contain at least two rows and each training fold at least three.
    standardize : bool, optional
        Standardize within each training fold. The default is False.
    rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        Entropy for shuffling rows. The global NumPy state is not used.

    Returns
    -------
    Bunch
        ``model`` is a CanCorr refit on all supplied training data; ``penalty``
        is the selected pair; ``penalties`` contains the candidates;
        ``cv_scores`` and ``mean_scores`` contain signed first-component
        validation correlations. ``folds`` contains training/validation index
        pairs, and ``failures`` records inapplicable candidate/fold fits.

    See Also
    --------
    CanCorr : Fit a model with a fixed pair of penalties.

    Notes
    -----
    A candidate failing any fold is excluded, with a NaN mean score. If all
    candidates fail, a ValueError is raised. Scores equal within 1e-12 prefer
    the larger total penalty. Fold scores are averaged without aligning or
    concatenating canonical scores across folds. This helper selects
    penalties; it does not produce a p-value or an unbiased performance
    estimate for the selected model. Evaluate that model on separate data.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.multivariate.cancorr import select_cancorr_penalty

    >>> rng = np.random.default_rng(123)
    >>> x = rng.normal(size=(30, 4))
    >>> y = x[:, :2] + rng.normal(size=(30, 2))
    >>> selected = select_cancorr_penalty(
    ...     y, x, [(0.1, 1), (1, 1)], cv=3, rng=123)
    >>> selected.cv_scores.shape
    (2, 3)
    """
    m = match_by_labels(exog, endog, names=["exog", "endog"], func="select_cancorr_penalty")
    exog, endog = m.arrays
    x, y = _validate_views(exog, endog, min_rows=3)
    nobs = len(x)
    cv = int_like(cv, "cv")
    if cv < 2 or nobs // cv < 2 or nobs - int(np.ceil(nobs / cv)) < 3:
        raise ValueError(
            "cv must provide at least two validation and three training rows per fold"
        )
    penalties = [_validate_penalty(pair) for pair in penalty_grid]
    if not penalties:
        raise ValueError("penalty_grid must contain at least one candidate")
    standardize = bool_like(standardize, "standardize", strict=True)
    generator = check_random_state(rng)
    parts = np.array_split(generator.permutation(nobs), cv)
    folds = [(np.concatenate(parts[:j] + parts[j + 1:]), part)
             for j, part in enumerate(parts)]
    scores = np.full((len(penalties), cv), np.nan)
    failures = []
    for j, (train, validation) in enumerate(folds):
        if all(min(penalty) > 0 for penalty in penalties):
            try:
                scores[:, j] = _positive_penalty_fold_scores(
                    x[train], y[train], x[validation], y[validation],
                    penalties, standardize
                )
                continue
            except ValueError:
                # Preserve candidate-specific failure handling below.
                pass
        for i, penalty in enumerate(penalties):
            try:
                model = CanCorr(y[train], x[train], penalty=penalty,
                                standardize=standardize)
                u, v = model.transform(x[validation], y[validation])
                scores[i, j] = _paired_correlations(u[:, :1], v[:, :1])[0]
            except ValueError as exc:
                failures.append({"candidate": i, "fold": j, "reason": str(exc)})
    means = scores.mean(1)
    eligible = np.flatnonzero(np.isfinite(means))
    if not len(eligible):
        raise ValueError("No penalty candidate could be evaluated on every fold")
    best = eligible[0]
    for i in eligible[1:]:
        tied = np.isclose(means[i], means[best], rtol=1e-12, atol=1e-12)
        if (means[i] > means[best] and not tied) or (
            tied and sum(penalties[i]) > sum(penalties[best])
        ):
            best = i
    model = CanCorr(y, x, penalty=penalties[best], standardize=standardize)
    return Bunch(
        model=model, penalty=penalties[best], penalties=penalties,
        cv_scores=scores, mean_scores=means, folds=folds, failures=failures,
    )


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
