from statsmodels.compat.numpy import inplace_reshape

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import f as fdist, t as student_t

from statsmodels._deprecated_names import NO_PUBLIC_VALIDATION, deprecated_getattr
from statsmodels.formula._manager import FormulaManager
from statsmodels.stats.multitest import (
    _multipletests_nan_as_1,
    multipletests,  # noqa: F401 (can be imported from this module)
)
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, bool_like, float_like
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.sm_exceptions import (
    HypothesisTestWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import clean0, fullrank


def _apply_future_shape(res, future_shape, method):
    """
    Shapes of a result with one statistic, as selected by future_shape

    Parameters
    ----------
    res : ContrastResults
        The results, with 1-d arrays of shape (1,). Changed in place.
    future_shape : bool or None
        True keeps these shapes. False and None give the shapes of
        statsmodels 0.15: ``sd``, ``tvalue``, ``fvalue`` and ``statistic``
        have shape (1, 1) and ``pvalue`` is a 0-d array. None also warns.
    method : {"t_test", "wald_test"}
        The method that the user called.

    Returns
    -------
    ContrastResults
        `res`.
    """
    if future_shape:
        return res
    for name in ("sd", "tvalue", "fvalue", "statistic"):
        value = getattr(res, name, None)
        if value is not None:
            setattr(res, name, value.reshape(1, 1))
    res.pvalue = res.pvalue.reshape(())
    if future_shape is None:
        _warn_future_shape(method)
    return res


def _warn_future_shape(method):
    """
    Warn that the shapes of a result with one statistic will change

    Parameters
    ----------
    method : {"t_test", "wald_test", "wald_test_terms"}
        The method that the user called.
    """
    if method == "t_test":
        call = "t_test with a single restriction"
        new = (
            "sd, tvalue, statistic and pvalue will be 1-d arrays with one "
            "element per restriction, shape (1,), instead of shape (1, 1) "
            "and a 0-d pvalue"
        )
    elif method == "wald_test":
        call = "wald_test with scalar=False"
        new = (
            "statistic and pvalue will be 1-d arrays with one element, "
            "shape (1,), instead of shape (1, 1) and a 0-d pvalue"
        )
    else:
        call = "wald_test_terms with scalar=False"
        new = (
            "the statistic and the p-value of each term will be 1-d arrays "
            "with one element, shape (1,), instead of shape (1, 1) and a 0-d "
            "p-value"
        )
    warnings.warn(
        f"The shapes of the results of {call} are deprecated. In statsmodels "
        f"0.18, {new}. Pass future_shape=True to get the new shapes now, or "
        "future_shape=False to keep the old shapes until then without this "
        "warning.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


# TODO: should this be public if it's just a container?
class ContrastResults:
    """
    Class for results of tests of linear restrictions on coefficients in a model

    This class functions mainly as a container for `t_test`, `f_test` and
    `wald_test` for the parameters of a model.

    The attributes depend on the statistical test and are either based on the
    normal, the t, the F or the chisquare distribution.

    Parameters
    ----------
    t : array_like, optional
        The t statistics of a t test. Used if ``F`` is None.
    F : float, optional
        The F statistic of an F test. If it is given, the test is an F test.
    sd : array_like, optional
        The standard errors of ``effect``, for t and normal tests.
    effect : array_like, optional
        The estimated values of the constraints, for t and normal tests.
        Confidence intervals and the parameter table are only available if
        ``effect`` is given.
    df_denom : float, optional
        The denominator degrees of freedom of a t or F test, or the degrees
        of freedom of a chi2 test. If it is infinite in an F test, the
        p-value is that of the chi2 test of ``df_num * F``.
    df_num : float, optional
        The numerator degrees of freedom of an F test.
    alpha : float, optional
        Not used.
    **kwds
        If neither ``F`` nor ``t`` is given, ``statistic`` and
        ``distribution`` define the test. ``distribution`` is "chi2", with
        ``df_denom`` degrees of freedom, or "norm", for which ``statistic``
        is a float or array_like. ``dist_args`` holds the shape parameters
        of the distribution. Other keywords are ignored. Without any test
        statistic, ``distribution`` and ``statistic`` are None and
        ``pvalue`` is nan.
    """

    def __init__(
        self,
        t=None,
        F=None,
        sd=None,
        effect=None,
        df_denom=None,
        df_num=None,
        alpha=0.05,
        **kwds,
    ):

        self.effect = effect  # Let it be None for F
        if F is not None:
            self.distribution = "F"
            self.fvalue = F
            self.statistic = self.fvalue
            self.df_denom = df_denom
            self.df_num = df_num
            self.dist = fdist
            self.dist_args = (df_num, df_denom)
            if np.isinf(df_denom):
                # the limit of the F distribution, for which scipy returns nan
                self.pvalue = stats.chi2.sf(df_num * F, df_num)
            else:
                self.pvalue = fdist.sf(F, df_num, df_denom)
        elif t is not None:
            self.distribution = "t"
            self.tvalue = t
            self.statistic = t  # generic alias
            self.sd = sd
            self.df_denom = df_denom
            self.dist = student_t
            self.dist_args = (df_denom,)
            self.pvalue = self.dist.sf(np.abs(t), df_denom) * 2
        elif "statistic" in kwds:
            # TODO: currently targeted to normal distribution, and chi2
            self.distribution = kwds["distribution"]
            self.statistic = kwds["statistic"]
            self.tvalue = value = kwds["statistic"]  # keep alias
            # TODO: for results instance we decided to use tvalues also for normal
            self.sd = sd
            self.dist = getattr(stats, self.distribution)
            self.dist_args = kwds.get("dist_args", ())
            if self.distribution == "chi2":
                self.pvalue = self.dist.sf(self.statistic, df_denom)
                self.df_denom = df_denom
            else:
                # "norm", the statistic can be a float or a sequence
                value = np.asarray(value, dtype=float)
                self.pvalue = np.full_like(value, np.nan)
                not_nan = ~np.isnan(value)
                self.pvalue[not_nan] = self.dist.sf(np.abs(value[not_nan])) * 2
        else:
            # no test statistic, as in ContrastResults()
            self.distribution = None
            self.statistic = None
            self.pvalue = np.nan

        # a float for a scalar statistic, otherwise 1-d also with one element
        self.pvalue = np.squeeze(self.pvalue)
        if np.ndim(self.statistic) == np.ndim(self.pvalue) == 0:
            self.pvalue = float(self.pvalue)
        else:
            self.pvalue = np.atleast_1d(self.pvalue)

        if self.effect is not None:
            self.c_names = [f"c{ii:d}" for ii in range(len(self.effect))]
        else:
            self.c_names = None

    def conf_int(self, alpha=0.05):
        """
        Return the confidence interval of the value, `effect` of the constraint

        This is currently only available for t and z tests.

        Parameters
        ----------
        alpha : float, optional
            The significance level for the confidence interval.
            ie., The default `alpha` = .05 returns a 95% confidence interval.

            .. deprecated:: 0.16.0

               A 1-d array of several `alpha` values gives a
               ``FutureWarning`` and will raise a ``TypeError`` in statsmodels
               0.18. `summary` and `summary_frame` do not accept it.

        Returns
        -------
        ci : ndarray, (k_constraints, 2)
            The array has the lower and the upper limit of the confidence
            interval in the columns.
        """
        if (
            isinstance(alpha, (np.ndarray, pd.Series))
            and alpha.ndim == 1
            and alpha.size > 1
            and alpha.dtype.kind == "f"
            and np.all((alpha > 0) & (alpha < 1))
            # one interval per level, and no nan limits, as with df_denom=0
            and np.ndim(self.effect) == 1
            and len(self.effect) in (1, alpha.size)
            and np.all(np.isfinite(self.effect) & np.isfinite(self.sd))
            and np.all(np.isfinite(self.dist.ppf(alpha / 2, *self.dist_args)))
        ):
            warnings.warn(
                "An array of alpha values is deprecated and will raise a "
                "TypeError in statsmodels 0.18. The values are broadcast "
                "against the constraints. Call conf_int once for each alpha.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            alpha = np.asarray(alpha)
        else:
            alpha = float_like(alpha, "alpha")
            if not 0 < alpha < 1:
                raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")

        if self.effect is not None:
            # confidence intervals
            q = self.dist.ppf(1 - alpha / 2.0, *self.dist_args)
            lower = self.effect - q * self.sd
            upper = self.effect + q * self.sd
            return np.column_stack((lower, upper))
        else:
            raise NotImplementedError("Confidence Interval not available")

    def __str__(self):
        return self.summary().__str__()

    def __repr__(self):
        return str(self.__class__) + "\n" + self.__str__()

    def summary(self, xname=None, alpha=0.05, title=None):
        """
        Summarize the results of the hypothesis test

        Parameters
        ----------
        xname : list of str, optional
            Names of the constraints. Default is `c#` for # in the number of
            constraints.
        alpha : float, optional
            Significance level for the confidence intervals. Default is
            alpha = 0.05 which implies a confidence level of 95%.
        title : str, optional
            Title for the params table. If not None, then this replaces the
            default title. An empty string gives a table without a title.

        Returns
        -------
        smry : str or Summary instance
            This contains a parameter results table in the case of t or z test
            in the same form as the parameter results table in the model
            results summary.
            For F or Wald test, the return is a string.
        """
        if self.effect is not None:
            # TODO: should also add some extra information, e.g., robust cov ?
            # TODO: can we infer names for constraints, xname in __init__ ?
            if title is None:
                title = "Test for Constraints"
            elif title == "":
                # do not add any title,
                # I think SimpleTable skips on None - check
                title = None
            # we have everything for a params table
            use_t = self.distribution == "t"
            if xname is None:
                xname = self.c_names
            from statsmodels.iolib.summary import summary_params

            pvalues = np.atleast_1d(self.pvalue)
            summ = summary_params(
                (
                    self,
                    self.effect,
                    self.sd,
                    self.statistic,
                    pvalues,
                    # one level only, the table has one pair of limits
                    self.conf_int(float_like(alpha, "alpha")),
                ),
                xname=xname,
                use_t=use_t,
                title=title,
                alpha=alpha,
            )
            return summ
        elif hasattr(self, "fvalue"):
            # TODO: create something nicer for these casee
            return f"<F test: F={self.fvalue!r}, p={self.pvalue}, df_denom={self.df_denom:.3g}, df_num={self.df_num:.3g}>"
        elif self.distribution == "chi2":
            return f"<Wald test ({self.distribution}): statistic={self.statistic}, p-value={self.pvalue}, df_denom={self.df_denom:.3g}>"
        else:
            # generic
            return f"<Wald test: statistic={self.statistic}, p-value={self.pvalue}>"

    def summary_frame(self, xname=None, alpha=0.05):
        """
        Return the parameter table as a pandas DataFrame

        This is only available for t and normal tests.

        Parameters
        ----------
        xname : list of str, optional
            Names of the constraints, used as the index. Default is `c#` for
            # in the number of constraints.
        alpha : float, optional
            Significance level for the confidence intervals. Default is
            alpha = 0.05 which implies a confidence level of 95%.

        Returns
        -------
        DataFrame
            The parameter results table as a pandas DataFrame.
        """
        if self.effect is not None:
            # we have everything for a params table
            use_t = self.distribution == "t"
            if xname is None:
                xname = self.c_names
            from statsmodels.iolib.summary import summary_params_frame

            summ = summary_params_frame(
                (
                    self,
                    self.effect,
                    self.sd,
                    self.statistic,
                    self.pvalue,
                    self.conf_int(float_like(alpha, "alpha")),
                ),
                xname=xname,
                use_t=use_t,
                alpha=alpha,
            )
            return summ
        else:
            # TODO: create something nicer
            raise NotImplementedError("only available for t and z")


class Contrast:
    """
    This class is used to construct contrast matrices in regression models

    They are specified by a (term, design) pair.  The term, T, is a linear
    combination of columns of the design matrix. The matrix attribute of
    Contrast is a contrast matrix C so that

    colspan(dot(D, C)) = colspan(dot(D, dot(pinv(D), T)))

    where pinv(D) is the generalized inverse of D. Further, the matrix

    Tnew = dot(C, D)

    is full rank. The rank attribute is the rank of

    dot(D, dot(pinv(D), T))

    In a regression model, the contrast tests that E(dot(Tnew, Y)) = 0
    for each column of Tnew.

    Parameters
    ----------
    term : array_like
        The term, T, a linear combination of columns of the design matrix.
    design : array_like
        The design matrix, D.

    Attributes
    ----------
    contrast_matrix : ndarray
        The contrast matrix, C.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``term`` and ``design`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> from statsmodels.stats.contrast import Contrast
    >>> import numpy as np
    >>> rng = np.random.default_rng(12345)
    >>> X = rng.standard_normal((40,10))

    Get a contrast

    >>> new_term = np.column_stack((X[:,0], X[:,2]))
    >>> c = Contrast(new_term, X)
    >>> test = [[1] + [0]*9, [0]*2 + [1] + [0]*7]
    >>> np.allclose(c.contrast_matrix, test)
    True

    Get another contrast

    >>> P = np.dot(X, np.linalg.pinv(X))
    >>> resid = np.identity(40) - P
    >>> noise = np.dot(resid, rng.standard_normal((40,5)))
    >>> new_term2 = np.column_stack((noise,X[:,2]))
    >>> c2 = Contrast(new_term2, X)
    >>> print(np.abs(c2.contrast_matrix).round(2))
    [0.   0.   0.15 0.   0.   0.   0.   0.   0.   0.  ]

    The noise columns are orthogonal to ``X``, so only the contrast for
    ``X[:, 2]`` remains. Its sign and scale are arbitrary.

    Get another contrast

    >>> zero = np.zeros((40,))
    >>> new_term3 = np.column_stack((zero,X[:,2]))
    >>> c3 = Contrast(new_term3, X)
    >>> test2 = [0]*2 + [1] + [0]*7
    >>> np.allclose(c3.contrast_matrix, test2)
    True
    """

    def _get_matrix(self):
        """Get the contrast_matrix property"""
        if self._contrast_matrix is None:
            self.compute_matrix()
        return self._contrast_matrix

    contrast_matrix = property(_get_matrix)

    def __init__(self, term, design):
        self.term = array_like(term, "term", dtype=np.floating, allow_complex=False)
        self.design = array_like(
            design, "design", dtype=np.floating, allow_complex=False
        )
        # Populated by `compute_matrix`; declared here so they exist (as
        # None) even before `compute_matrix`/`contrast_matrix` has been
        # accessed.
        self.T = None
        self.D = None
        self._contrast_matrix = None
        self.rank = None

    def compute_matrix(self):
        """
        Construct a contrast matrix C so that

        colspan(dot(D, C)) = colspan(dot(D, dot(pinv(D), T)))

        where pinv(D) is the generalized inverse of D=design.
        """

        T = self.term
        if T.ndim == 1:
            T = T[:, None]

        self.T = clean0(T)
        self.D = self.design
        self._contrast_matrix = contrastfromcols(self.T, self.D)
        try:
            self.rank = self._contrast_matrix.shape[1]
        except IndexError:
            self.rank = 1


def contrastfromcols(L, D, pseudo=None):
    """
    From an n x p design matrix D and a matrix L, tries
    to determine a q x p contrast matrix C which
    determines a contrast of full rank, i.e., the
    n x q matrix

    dot(D, transpose(C))

    is full rank.

    L must satisfy either L.shape[0] == n or L.shape[1] == p.

    If L.shape[0] == n, then L is thought of as representing
    columns in the column space of D.

    If L.shape[1] == p, then L is thought of as what is known
    as a contrast matrix. In this case, this function returns an estimable
    contrast corresponding to the dot(D, L.T)

    A 1-d L of length n is a single column, and a 1-d L of length p is a
    single row of a contrast matrix. When n == p, a 1-d L is a column.

    Note that this always produces a meaningful contrast, not always
    with the intended properties because q is always non-zero unless
    L is identically 0. That is, it produces a contrast that spans
    the column space of L (after projection onto the column space of D).

    Parameters
    ----------
    L : array_like
        Matrix used to determine the contrast, either representing columns
        in the column space of D (if L.shape[0] == n) or a contrast matrix
        (if L.shape[1] == p).

        .. versionchanged:: 0.16.0

           A 1-d L of length p is a single contrast row; it raised an
           IndexError. A scalar L or a 1-d L of another length raises a
           ValueError instead of an IndexError.
    D : array_like
        The n x p design matrix.
    pseudo : ndarray, optional
        The generalized inverse of D. If not provided, it is computed from
        D.

    Returns
    -------
    ndarray
        The q x p contrast matrix C, with one contrast in each row.
        Dimensions of length 1 are removed, so that a single contrast
        (q = 1) has shape (p,).

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean `D` are converted to double. Products of small integer
       designs and contrasts, such as int8, overflowed.
    """
    L = np.asarray(L)
    D = array_like(D, "D", dtype=np.floating, mindim=0)

    n, p = D.shape

    if L.ndim == 1:
        valid = L.shape[0] in (n, p)
    else:
        valid = L.ndim == 2 and (L.shape[0] == n or L.shape[1] == p)
    if not valid:
        raise ValueError(
            "L must be 2-d with L.shape[0] == n or L.shape[1] == p, or 1-d "
            f"with length n or p, where D has shape (n, p) = {D.shape}. L has "
            f"shape {L.shape}."
        )

    if pseudo is None:
        pseudo = np.linalg.pinv(D)  # D^+ \approx= ((dot(D.T,D))^(-1),D.T)

    if L.shape[0] == n:
        C = np.dot(pseudo, L).T
    else:
        C = L
        C = np.dot(pseudo, np.dot(D, C.T)).T

    Lp = np.dot(D, C.T)

    if len(Lp.shape) == 1:
        Lp = inplace_reshape(Lp, (n, 1))

    if np.linalg.matrix_rank(Lp) != Lp.shape[1]:
        Lp = fullrank(Lp)
        C = np.dot(pseudo, Lp).T

    return np.squeeze(C)


# TODO: this is currently a minimal version, stub
class WaldTestResults:
    """
    Results of several F or chi2 tests of joint hypotheses

    This is a minimal container, returned for example by `wald_test_terms`
    of model results.

    Parameters
    ----------
    statistic : array_like
        The test statistics. Not used if ``table`` is given.
    distribution : {"F", "chi2"}
        The distribution of the test statistics.
    dist_args : tuple
        The degrees of freedom, ``(df_constraints,)`` for "chi2" and
        ``(df_constraints, df_denom)`` for "F". Not used if ``table`` is
        given.
    table : DataFrame, optional
        A table with the columns "statistic", "pvalue", "df_constraint"
        and, for "F", "df_denom", one row for each test. If it is given,
        the attributes are taken from it.
    pvalues : array_like, optional
        The p-values of the tests. If None, they are computed from
        ``statistic`` and ``dist_args``. Not used if ``table`` is given.

    Attributes
    ----------
    statistic : array_like
        The test statistics, as given or from ``table``.
    pvalues : array_like
        The p-values of the tests, as given, computed or from ``table``.
    df_constraints : int or ndarray
        The number of constraints of each test.
    df_denom : float or ndarray
        The denominator degrees of freedom, only for "F".
    """

    def __init__(self, statistic, distribution, dist_args, table=None, pvalues=None):
        self.table = table

        self.distribution = distribution
        self.statistic = statistic
        # self.sd = sd
        self.dist_args = dist_args
        # Cache populated by `summary_frame`.
        self.dframe = None

        # The following is because I do not know which we want
        if table is not None:
            self.statistic = table["statistic"].values
            self.pvalues = table["pvalue"].values
            self.df_constraints = table["df_constraint"].values
            if self.distribution == "F":
                self.df_denom = table["df_denom"].values

        else:
            if self.distribution == "chi2":
                self.dist = stats.chi2
                self.df_constraints = self.dist_args[0]  # assumes tuple
                # using dist_args[0] is a bit dangerous,
            elif self.distribution == "F":
                self.dist = stats.f
                self.df_constraints, self.df_denom = self.dist_args

            else:
                raise ValueError("only F and chi2 are possible distribution")

            if pvalues is None:
                self.pvalues = self.dist.sf(np.abs(statistic), *dist_args)
            else:
                self.pvalues = pvalues

    @property
    def col_names(self):
        """column names for summary table"""

        pr_test = f"P>{self.distribution}"
        col_names = [self.distribution, pr_test, "df constraint"]
        if self.distribution == "F":
            col_names.append("df denom")
        return col_names

    def summary_frame(self):
        """
        Return the table of the tests as a pandas DataFrame

        If the instance was created without a ``table``, the frame is built
        from `statistic`, `pvalues` and the degrees of freedom.

        Returns
        -------
        DataFrame
            The table with the columns renamed to `col_names`. It is created
            once and then reused.
        """
        # needs to be a method for consistency
        if self.dframe is not None:
            return self.dframe
        table = self.table
        if table is None:
            # the same columns as a table, from the attributes
            data = {
                "statistic": np.ravel(self.statistic),
                "pvalue": np.ravel(self.pvalues),
                "df_constraint": self.df_constraints,
            }
            if self.distribution == "F":
                data["df_denom"] = self.df_denom
            table = pd.DataFrame(data)
        # rename the column nambes, but do not copy data
        renaming = dict(zip(table.columns, self.col_names, strict=True))
        self.dframe = table.rename(columns=renaming)
        return self.dframe

    def __str__(self):
        return self.summary_frame().to_string()

    def __repr__(self):
        return str(self.__class__) + "\n" + self.__str__()


# t_test for pairwise comparison and automatic contrast/restrictions


def _get_pairs_labels(k_level, level_names):
    """
    Helper function for labels for pairwise comparisons

    Parameters
    ----------
    k_level : int
        Number of levels or categories.
    level_names : sequence of str
        Names of the levels or categories.

    Returns
    -------
    list of str
        Labels for the pairwise comparisons of the levels.
    """
    idx_pairs_all = np.triu_indices(k_level, 1)
    labels = [
        f"{level_names[name[1]]}-{level_names[name[0]]}" for name in zip(*idx_pairs_all, strict=True)
    ]
    return labels


def _contrast_allpairs(nm):
    """
    Contrast matrix for all pairs of nm levels

    Parameters
    ----------
    nm : int
        Number of levels or categories.

    Returns
    -------
    ndarray
        Contrast matrix with shape (nm * (nm - 1) / 2, nm). The row of the
        pair (i, j), i < j, in the order of ``numpy.triu_indices(nm, 1)``, is
        1 at i and -1 at j.
    """
    contr = []
    for i in range(nm):
        for j in range(i + 1, nm):
            contr_row = np.zeros(nm)
            contr_row[i] = 1
            contr_row[j] = -1
            contr.append(contr_row)
    return np.array(contr)


def t_test_multi(
    result, contrasts, method="hs", alpha=0.05, ci_method=None, contrast_names=None
):
    """
    Perform t_test and add multiplicity correction to results dataframe

    Parameters
    ----------
    result : results instance
        Results of an estimated model.
    contrasts : array_like or str
        Restriction matrix for t_test, or any other form of the constraints
        that the ``t_test`` method of ``result`` accepts, for example a string
        of linear constraints on the parameter names.
    method : str or list of str, optional
        Method for multiple testing p-value correction, default is 'hs'.
        Each method adds a column with the corrected p-values and a column
        with the reject decisions, see `multipletests`.
    alpha : float, optional
        Significance level for multiple testing reject decision.
    ci_method : None, optional
        Not used yet, will be for multiplicity corrected confidence intervals.
    contrast_names : list of str, optional
        If contrast_names are provided, then they are used in the index of the
        returned dataframe, otherwise some generic default names are created.

    Returns
    -------
    res_df : pandas DataFrame
        The dataframe contains the results of the t_test and additional columns
        for multiplicity corrected p-values and boolean indicator for whether
        the Null hypothesis is rejected.

    Notes
    -----
    A contrast with a NaN p-value is not rejected and its corrected p-value
    is NaN. The other p-values are corrected as if this p-value was 1.

    .. versionchanged:: 0.16.0

       This also holds for ``fdr_bh`` and the other methods that returned NaN
       for all corrected p-values, and could still reject, if one was NaN.
    """
    # the same table and p-values for both shapes, and True does not warn
    tt = result.t_test(contrasts, future_shape=True)
    res_df = tt.summary_frame(xname=contrast_names)

    if type(method) is not list:
        method = [method]
    for meth in method:
        mt = _multipletests_nan_as_1(tt.pvalue, method=meth, alpha=alpha)
        res_df[f"pvalue-{meth}"] = mt[1]
        res_df[f"reject-{meth}"] = mt[0]
    return res_df


class MultiCompResult:
    """
    Class to hold return of t_test_pairwise

    Currently just a minimal class to hold attributes.

    Attributes
    ----------
    result_frame : DataFrame
        The results of the pairwise t_test and additional columns for
        multiplicity corrected p-values, as returned by `t_test_multi`.
    contrasts : ndarray
        Restriction matrix of constraints used in the pairwise t_test.
    term : object
        The model_spec term for which pairwise comparisons were computed.
    contrast_labels : list of str
        Labels for the pairwise comparisons of the levels.
    term_encoding_matrix : ndarray
        Contrast matrix for the encoding of the factor as defined by patsy.
    """

    def __init__(
        self,
        result_frame,
        contrasts,
        term,
        contrast_labels,
        term_encoding_matrix,
    ):
        self.result_frame = result_frame
        self.contrasts = contrasts
        self.term = term
        self.contrast_labels = contrast_labels
        self.term_encoding_matrix = term_encoding_matrix


def _embed_constraints(contrasts, k_params, idx_start):
    """
    Helper function to expand constraints to a full restriction matrix

    Parameters
    ----------
    contrasts : ndarray
        Restriction matrix for t_test.
    k_params : int
        Number of parameters.
    idx_start : int
        Index of the first parameter of this factor. The restrictions on the
        factor are inserted as a block in the full restriction matrix starting
        at column with index `idx_start`.

    Returns
    -------
    contrasts : ndarray
        Restriction matrix with k_params columns and number of rows equal to
        the number of restrictions.
    """

    k_c, k_p = contrasts.shape
    c = np.zeros((k_c, k_params))
    c[:, idx_start : idx_start + k_p] = contrasts
    return c


def _get_formula_param_offset(result, model_spec):
    """
    Position of the first formula column among the parameters

    Zero-inflated and hurdle models put the parameters of the inflation or
    zero model in front of the coefficients of the formula's columns. The term
    slices of the formula start at the first column, not at the first
    parameter.

    Parameters
    ----------
    result : Results instance
        Results of a model fit with a formula.
    model_spec : ModelSpec or DesignInfo
        The model specification of the formula.

    Returns
    -------
    int
        Index of the first column in the parameters, or 0 if the column is
        not among the model's exog_names.
    """
    cols = list(FormulaManager().get_column_names(model_spec))
    names = list(result.model.exog_names)
    if cols and cols[0] in names:
        return names.index(cols[0])
    return 0


def t_test_pairwise(
    result, term_name, method="hs", alpha=0.05, factor_labels=None, ignore=None
):
    """
    Perform pairwise t_test with multiple testing corrected p-values

    This uses the formula's model_spec encoding contrast matrix and should
    work for all encodings of a main effect.

    Parameters
    ----------
    result : result instance
        The results of an estimated model with a categorical main effect.
    term_name : str
        name of the term for which pairwise comparisons are computed.
        Term names for categorical effects are created by patsy and
        correspond to the main part of the exog names.
    method : str or list of str, optional
        multiple testing p-value correction, default is 'hs',
        see `multipletests`.
    alpha : float, optional
        significance level for multiple testing reject decision.
    factor_labels : sequence of str, optional
        Labels for the factor levels used for pairwise labels, one for each
        level. If not provided, then the labels from the formula's
        model_spec are used.
    ignore : bool, optional
        Has no effect. An interaction term raises a ValueError whatever the
        value of `ignore`.

        .. deprecated:: 0.16.0
           Passing ``ignore`` gives a FutureWarning. The keyword will be
           removed after statsmodels 0.18 is released.

    Returns
    -------
    MultiCompResult
        The results are stored as attributes, the main attributes are the
        following two. Other attributes are added for debugging purposes
        or as background information.

        - result_frame : pandas DataFrame with t_test results and multiple
          testing corrected p-values.
        - contrasts : matrix of constraints of the null hypothesis in the
          t_test.

    Notes
    -----
    Status: experimental. The pairwise differences do not depend on the
    coding of the factor. This is checked for treatment coding with and
    without specified reference level, and for sum, difference, Helmert and
    polynomial coding.

    Currently there are no multiple testing corrected confidence intervals
    available.

    A comparison with a NaN p-value is not rejected and its corrected p-value
    is NaN. The other p-values are corrected as if this p-value was 1.

    Interaction terms are not supported. If the factor of `term_name` also
    appears in an interaction term, the comparisons use only the
    coefficients of `term_name`, so they depend on the coding of the other
    variables of the interaction. With treatment coding, they compare the
    levels at the reference levels of the other factors. A
    HypothesisTestWarning says so.

    .. versionchanged:: 0.16.0

       An interaction term raises a ValueError also with ``ignore=True``,
       which returned comparisons that used only part of the interaction
       coefficients. A main effect whose factor also appears in an
       interaction term gives a HypothesisTestWarning.

       Zero-inflated and hurdle models compare the coefficients of the
       factor's columns. Before, the positions of the columns were taken as
       positions in the parameters, which start with those of the inflation
       or zero model. MixedLM results raised.

       A NaN p-value is treated in the same way by all methods. ``fdr_bh``
       and others returned NaN for all corrected p-values, and could still
       reject.
    """
    if ignore is not None:
        bool_like(ignore, "ignore")
        warnings.warn(
            "ignore has no effect and is deprecated: an interaction term "
            "raises a ValueError whatever its value. The keyword will be "
            "removed after statsmodels 0.18 is released. Remove ignore "
            "from the call to silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    mgr = FormulaManager()
    model_spec = result.model.data.model_spec
    term_names = mgr.get_term_names(model_spec)
    if term_name not in term_names:
        raise ValueError(
            f"term_name {term_name!r} is not a term of the model. The terms "
            f"are {term_names}."
        )
    term_idx = term_names.index(term_name)
    term = model_spec.terms[term_idx]
    idx_start = model_spec.term_slices[term].start
    idx_start += _get_formula_param_offset(result, model_spec)
    if len(term.factors) > 1:
        raise ValueError(
            f"interaction effects are not supported: {term_name!r} is an "
            "interaction term."
        )
    factor = term.factors[0]
    interactions = [
        name
        for name, other in zip(term_names, model_spec.terms, strict=True)
        if len(other.factors) > 1 and factor in other.factors
    ]
    if interactions:
        warnings.warn(
            f"{term_name!r} also appears in the interaction term(s) "
            f"{', '.join(interactions)}. The pairwise comparisons use only "
            f"the coefficients of {term_name!r}, so they depend on the coding "
            "of the other variables of the interaction: with treatment "
            "coding, they compare the levels at the reference levels of the "
            "other factors.",
            HypothesisTestWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    cat = mgr.get_factor_categories(factor, model_spec)
    # cat = model_spec.encoder_state[factor][1]["categories"]
    # model_spec.factor_infos[factor].categories
    if factor_labels is not None:
        if len(factor_labels) == len(cat):
            cat = factor_labels
        else:
            raise ValueError(
                f"factor_labels has the wrong length, should be {len(cat):d}"
            )

    k_level = len(cat)
    cm = mgr.get_contrast_matrix(term, factor, model_spec)

    # MixedLM t_test takes the fixed effects only and pads the variances
    k_params = getattr(result, "k_fe", len(result.params))
    labels = _get_pairs_labels(k_level, cat)

    c_all_pairs = -_contrast_allpairs(k_level)
    contrasts_sub = c_all_pairs.dot(cm)
    contrasts = _embed_constraints(contrasts_sub, k_params, idx_start)
    res_df = t_test_multi(
        result,
        contrasts,
        method=method,
        ci_method=None,
        alpha=alpha,
        contrast_names=labels,
    )
    res = MultiCompResult(
        result_frame=res_df,
        contrasts=contrasts,
        term=term,
        contrast_labels=labels,
        term_encoding_matrix=cm,
    )
    return res


def _offset_constraint(r_matrix, params_est, params_alt):
    """
    Offset to the value of a linear constraint for new params

    usage:
    (cm, v) is original constraint

    vo = offset_constraint(cm, res2.params, params_alt)
    fs = res2.wald_test((cm, v + vo))
    nc = fs.statistic * fs.df_num

    Parameters
    ----------
    r_matrix : ndarray
        Restriction matrix or contrasts for the linear constraint.
    params_est : ndarray
        Estimated parameters of the model.
    params_alt : ndarray
        Parameters under the alternative for which the offset is computed.

    Returns
    -------
    ndarray
        The offset, i.e., the difference between the value of the linear
        constraint at `params_est` and at `params_alt`.
    """
    diff_est = r_matrix @ params_est
    diff_alt = r_matrix @ params_alt
    return diff_est - diff_alt


@_returns_python_scalars
def wald_test_noncent(params, r_matrix, value, results, diff=None, joint=True):
    """
    Noncentrality parameter for a wald test in model results

    The null hypothesis is ``diff = r_matrix @ params - value = 0``

    Parameters
    ----------
    params : ndarray
        Parameters of the model at which to evaluate noncentrality. This can
        be estimated parameters or parameters under an alternative.
    r_matrix : ndarray
        Restriction matrix or contrasts for the Null hypothesis.
    value : None or ndarray
        Value of the linear combination of parameters under the null
        hypothesis. If value is None, then it will be replaced by zero.
    results : Results instance of a model
        The results instance is used to compute the covariance matrix of the
        linear constraints using `cov_params`.
    diff : None or ndarray, optional
        If diff is not None, then it will be used instead of
        ``diff = r_matrix @ params - value``.
    joint : bool, optional
        If joint is True, then the noncentrality parameter for the joint
        hypothesis will be returned.
        If joint is False, then an array of noncentrality parameters will be
        returned, where elements correspond to rows of the restriction matrix.
        This corresponds to the `t_test` in models and is not a quadratic
        form.

    Returns
    -------
    nc : float or ndarray
        Noncentrality parameter for Wald tests, corresponding to `wald_test`
        or `t_test` depending on whether `joint` is true or not.
        It needs to be divided by nobs to obtain effect size.

    Notes
    -----
    Status : experimental, API will likely change
    """
    if value is None:
        value = 0
    if diff is None:
        diff = r_matrix @ params - value  # at parameter under alternative

    cov_c = results.cov_params(r_matrix=r_matrix)
    if joint:
        nc = diff @ np.linalg.solve(cov_c, diff)
    else:
        nc = diff / np.sqrt(np.diag(cov_c))
    return nc


@_returns_python_scalars
def wald_test_noncent_generic(
    params, r_matrix, value, cov_params, diff=None, joint=True
):
    """
    Noncentrality parameter for a wald test

    The null hypothesis is ``diff = r_matrix @ params - value = 0``

    Parameters
    ----------
    params : ndarray
        Parameters of the model at which to evaluate noncentrality. This can
        be estimated parameters or parameters under an alternative.
    r_matrix : ndarray
        Restriction matrix or contrasts for the Null hypothesis.
    value : None or ndarray
        Value of the linear combination of parameters under the null
        hypothesis. If value is None, then it will be replaced by zero.
    cov_params : ndarray
        Covariance matrix of the parameter estimates.
    diff : None or ndarray, optional
        If diff is not None, then it will be used instead of
        ``diff = r_matrix @ params - value``.
    joint : bool, optional
        If joint is True, then the noncentrality parameter for the joint
        hypothesis will be returned.
        If joint is False, then an array of noncentrality parameters will be
        returned, where elements correspond to rows of the restriction matrix.
        This corresponds to the `t_test` in models and is not a quadratic
        form.

    Returns
    -------
    nc : float or ndarray
        Noncentrality parameter for Wald tests, corresponding to `wald_test`
        or `t_test` depending on whether `joint` is true or not.
        It needs to be divided by nobs to obtain effect size.

    Notes
    -----
    Status : experimental, API will likely change

    .. versionchanged:: 0.16.0

       Complex ``params`` and ``cov_params`` with a nonzero imaginary part are
       deprecated and give a ``FutureWarning``. They will raise a ``TypeError`` after
       statsmodels 0.18 is released.
    """
    params = _check_complex(params, "params")
    cov_params = _check_complex(cov_params, "cov_params")
    if value is None:
        value = 0
    if diff is None:
        # at parameter under alternative
        diff = r_matrix @ params - value

    c = r_matrix
    cov_c = c.dot(cov_params).dot(c.T)
    if joint:
        nc = diff @ np.linalg.solve(cov_c, diff)
    else:
        nc = diff / np.sqrt(np.diag(cov_c))
    return nc


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "string_like": (
            "statsmodels.tools._validation.validation:string_like",
            NO_PUBLIC_VALIDATION,
        ),
    },
)
