"""General linear model

author: Yichuan Liu
"""
from statsmodels.compat.pandas import Substitution

import warnings

import numpy as np
from numpy.linalg import eigvals, inv, matrix_rank, pinv, solve, svd
import pandas as pd
from scipy import stats

from statsmodels._options import get_option
from statsmodels.base.covtype import _stacklevel_outside_statsmodels
from statsmodels.base.data import PandasData
from statsmodels.base.model import LikelihoodModelResults, Model
import statsmodels.base.wrapper as wrap
from statsmodels.formula._manager import FormulaManager
from statsmodels.iolib import summary2
from statsmodels.regression.linear_model import RegressionResultsWrapper
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    int_like,
    match_by_labels,
    string_like,
)

__docformat__ = "restructuredtext en"

_hypotheses_doc = """\
hypotheses : list of tuple, optional
    Hypothesis `L*B*M = C` to be tested where B is the parameters in
    regression Y = X*B. Each element is a tuple of length 2, 3, or 4:

      * (name, contrast_L)
      * (name, contrast_L, transform_M)
      * (name, contrast_L, transform_M, constant_C)

    containing a string `name`, the contrast matrix L, the transform
    matrix M (for transforming dependent variables), and right-hand side
    constant matrix constant_C, respectively.

    contrast_L : ndarray, str or sequence of str
        Left-hand side contrast matrix for hypotheses testing.
        If 2D array, each row is a hypothesis and each column is an
        independent variable. At least 1 row
        (1 by k_exog, the number of independent variables) is required.
        If a str or a sequence of str, the linear constraints written in
        terms of exog_names, for example ``"x1 = x2"``, which the formula
        engine converts to a contrast matrix. The columns of a DataFrame are
        matched to exog_names, see :ref:`labelled_inputs`.

        .. versionchanged:: 0.16.0

           A DataFrame whose column labels are not strings, such as the
           default labels 0, 1, ..., is used as the matrix L. Before, it
           raised a ValueError.

    transform_M : ndarray, DataFrame, str or sequence of str, optional
        Left hand side transform matrix.
        If `None` or left out, it is set to a k_endog by k_endog
        identity matrix (i.e., do not transform y matrix).
        If a str or a sequence of str, the linear combinations written in
        terms of endog_names, one column of M for each, for example
        ``"y1 - y2"``. The index of a DataFrame is matched to endog_names,
        see :ref:`labelled_inputs`.

        .. versionchanged:: 0.16.0

           A DataFrame is used as the matrix M. Before, a DataFrame whose
           column labels are strings was read as linear combinations and
           used transposed, so that one that is not square raised, and
           other DataFrames raised.

    constant_C : ndarray, optional
        Right-hand side constant matrix.
        If `None` or left out it is set to a matrix of zeros.
        Must have the same number of rows as contrast_L and the same
        number of columns as transform_M.

    If `hypotheses` is None: 1) the effect of each independent variable
    on the dependent variables will be tested. Or 2) if model is created
    using a formula, `hypotheses` will be created according to
    `design_info`. 1) and 2) are equivalent if no additional variables
    are created by the formula (e.g., dummy variables for categorical
    variables and interaction terms)
"""


def _multivariate_ols_fit(endog, exog, method="svd", tolerance=1e-8):
    """
    Solve a multivariate linear model y = x * params

    Parameters
    ----------
    endog : ndarray
        Each column is a dependent variable.
    exog : ndarray
        Each column is an independent variable.
    method : {"svd", "pinv"}, optional
        The fitting method. "svd" uses the singular value decomposition and
        "pinv" uses the Moore-Penrose pseudoinverse.
    tolerance : float, optional
        Tolerance for eigenvalue. Values smaller than tolerance are
        considered zero.

    Returns
    -------
    tuple
        A tuple of matrices or values necessary for hypotheses testing,
        (params, df_resid, inv_cov, sscpr).

    Notes
    -----
    Status: experimental and incomplete

    References
    ----------
    .. [1] https://support.sas.com/documentation/cdl/en/statug/63033/HTML/default/viewer.htm#statug_introreg_sect012.htm
    """
    y = endog
    x = exog
    nobs = y.shape[0]
    k_exog = x.shape[1]

    method = string_like(method, "method", options=("svd", "pinv"), lower=False)

    # Calculate the matrices necessary for hypotheses testing
    df_resid = nobs - k_exog
    if method == "pinv":
        # Regression coefficients matrix
        pinv_x = pinv(x)
        params = pinv_x.dot(y)

        # inverse of x'x
        inv_cov = pinv_x.dot(pinv_x.T)
        # same check as svd: the singular values of x, not of inv(x'x), whose
        # small eigenvalues only reflect large values in x
        if matrix_rank(x, tol=tolerance) < k_exog:
            raise ValueError("Covariance of x singular!")

        # Sums of squares and cross-products of residuals
        # Y'Y - (X * params)'B * params
        t = x.dot(params)
        sscpr = np.subtract(y.T.dot(y), t.T.dot(t))
        return (params, df_resid, inv_cov, sscpr)
    else:  # method == "svd"
        u, s, v = svd(x, 0)
        if (s > tolerance).sum() < len(s):
            raise ValueError("Covariance of x singular!")
        invs = 1. / s

        params = v.T.dot(np.diag(invs)).dot(u.T).dot(y)
        inv_cov = v.T.dot(np.diag(np.power(invs, 2))).dot(v)
        t = np.diag(s).dot(v).dot(params)
        sscpr = np.subtract(y.T.dot(y), t.T.dot(t))
        return (params, df_resid, inv_cov, sscpr)


def multivariate_stats(eigenvals,
                       r_err_sscp,
                       r_contrast, df_resid, tolerance=1e-8):
    """
    Compute multivariate test statistics for a linear hypothesis

    Parameters
    ----------
    eigenvals : ndarray
        The eigenvalues of inv(E + H)*H.
    r_err_sscp : int
        Rank of E + H.
    r_contrast : int
        Rank of T matrix.
    df_resid : int
        Residual degree of freedom (n_samples minus n_variables of X).
    tolerance : float, optional
        Eigenvalues smaller than tolerance are considered 0.

    Returns
    -------
    DataFrame
        DataFrame containing the value, numerator and denominator degrees
        of freedom, F value and p-value for Wilks' lambda, Pillai's trace,
        the Hotelling-Lawley trace, and Roy's greatest root.

    Notes
    -----
    For the multivariate linear model Y = X * B, testing the hypothesis
    L*B*M = 0, where L is the contrast matrix, B is the parameters of the
    multivariate linear model and M is the dependent variable transform
    matrix::

        T = L*inv(X'X)*L'
        H = M'B'L'*inv(T)*LBM
        E = M'(Y'Y - B'X'XB)M

    With p = r_err_sscp, q = r_contrast, s = min(p, q),
    m = (abs(p - q) - 1) / 2 and n = (df_resid - p - 1) / 2, the F value of
    the Hotelling-Lawley trace U is McKeon's approximation if n > 0, and
    otherwise 2 (s n + 1) U / (s**2 (2 m + s + 1)) with s (2 m + s + 1) and
    2 (s n + 1) degrees of freedom.

    .. versionchanged:: 0.16.0

       When n <= 0, the Hotelling-Lawley trace has 2 (s n + 1) denominator
       degrees of freedom. They were s (s n + 1), so that its F value and
       p-value were wrong unless s = 2.

       `r_err_sscp` and `r_contrast` are converted to int. With uint8 values
       and `r_err_sscp` smaller than `r_contrast` the results were wrong.

    References
    ----------
    .. [1] https://support.sas.com/documentation/cdl/en/statug/63033/HTML/default/viewer.htm#statug_introreg_sect012.htm
    """
    v = df_resid
    # unsigned ranks wrap around in p - q
    p = int_like(r_err_sscp, "r_err_sscp", bool_deprecated=True)
    q = int_like(r_contrast, "r_contrast", bool_deprecated=True)
    s = np.min([p, q])
    ind = eigenvals > tolerance
    # n_e = ind.sum()
    eigv2 = eigenvals[ind]
    eigv1 = np.array([i / (1 - i) for i in eigv2])
    m = (np.abs(p - q) - 1) / 2
    n = (v - p - 1) / 2

    cols = ["Value", "Num DF", "Den DF", "F Value", "Pr > F"]
    index = ["Wilks' lambda", "Pillai's trace",
             "Hotelling-Lawley trace", "Roy's greatest root"]
    results = pd.DataFrame(columns=cols,
                           index=index)

    def fn(x):
        return np.real([x])[0]

    results.loc["Wilks' lambda", "Value"] = fn(np.prod(1 - eigv2))

    results.loc["Pillai's trace", "Value"] = fn(eigv2.sum())

    results.loc["Hotelling-Lawley trace", "Value"] = fn(eigv1.sum())

    results.loc["Roy's greatest root", "Value"] = fn(eigv1.max())

    r = v - (p - q + 1)/2
    u = (p*q - 2) / 4
    df1 = p * q
    if p*p + q*q - 5 > 0:
        t = np.sqrt((p*p*q*q - 4) / (p*p + q*q - 5))
    else:
        t = 1
    df2 = r*t - 2*u
    lmd = results.loc["Wilks' lambda", "Value"]
    lmd = np.power(lmd, 1 / t)
    F = (1 - lmd) / lmd * df2 / df1
    results.loc["Wilks' lambda", "Num DF"] = df1
    results.loc["Wilks' lambda", "Den DF"] = df2
    results.loc["Wilks' lambda", "F Value"] = F
    pval = stats.f.sf(F, df1, df2)
    results.loc["Wilks' lambda", "Pr > F"] = pval

    V = results.loc["Pillai's trace", "Value"]
    df1 = s * (2*m + s + 1)
    df2 = s * (2*n + s + 1)
    F = df2 / df1 * V / (s - V)
    results.loc["Pillai's trace", "Num DF"] = df1
    results.loc["Pillai's trace", "Den DF"] = df2
    results.loc["Pillai's trace", "F Value"] = F
    pval = stats.f.sf(F, df1, df2)
    results.loc["Pillai's trace", "Pr > F"] = pval

    U = results.loc["Hotelling-Lawley trace", "Value"]
    if n > 0:
        # McKeon's 4 + (p q + 2) / (b - 1) with
        # b = (p + 2 n) (q + 2 n) / (2 (2 n + 1) (n - 1)), written without
        # the division by n - 1. It is 2 n + 2 if s = 1, and 4 if n = 1
        df1 = p * q
        df2 = 4 + 2*(p*q + 2)*(2*n + 1)*(n - 1) / (p*q + 2 + 2*n*(p + q + 1))
        c = (df2 - 2) / 2 / n
        F = df2 / df1 * U / c
    else:
        df1 = s * (2*m + s + 1)
        df2 = 2 * (s*n + 1)
        F = df2 / df1 / s * U
    results.loc["Hotelling-Lawley trace", "Num DF"] = df1
    results.loc["Hotelling-Lawley trace", "Den DF"] = df2
    results.loc["Hotelling-Lawley trace", "F Value"] = F
    pval = stats.f.sf(F, df1, df2)
    results.loc["Hotelling-Lawley trace", "Pr > F"] = pval

    sigma = results.loc["Roy's greatest root", "Value"]
    r = np.max([p, q])
    df1 = r
    df2 = v - r + q
    F = df2 / df1 * sigma
    results.loc["Roy's greatest root", "Num DF"] = df1
    results.loc["Roy's greatest root", "Den DF"] = df2
    results.loc["Roy's greatest root", "F Value"] = F
    pval = stats.f.sf(F, df1, df2)
    results.loc["Roy's greatest root", "Pr > F"] = pval
    return results


def _summary_table(table):
    """
    Prepare a table of test statistics for a summary

    Parameters
    ----------
    table : DataFrame
        The test statistics, with the float columns "Num DF" and "Den DF".

    Returns
    -------
    DataFrame
        A copy in which the columns "Num DF" and "Den DF" have dtype object
        and the degrees of freedom that are integers are int, so that the
        summary shows them without decimals.
    """
    table = table.copy()
    for col in ("Num DF", "Den DF"):
        # object columns in results pickled by statsmodels 0.15
        values = table[col].to_numpy(dtype=np.float64)
        rounded = np.round(values)
        # Some degrees of freedom that are integers, such as the Den DF of the
        # Hotelling-Lawley trace, are computed with a rounding error
        integral = np.abs(values - rounded) <= 1e-10 * np.abs(values)
        table[col] = pd.Series(
            [
                int(r) if i else v
                for v, r, i in zip(values, rounded, integral, strict=True)
            ],
            index=table.index,
            dtype=object,
        )
    return table


def _rank_any_units(matrix):
    """
    Rank of a covariance or cross-products matrix, for any units

    Parameters
    ----------
    matrix : ndarray
        A symmetric positive semidefinite matrix.

    Returns
    -------
    int
        The rank of `matrix` after its rows and columns are divided by the
        square roots of its diagonal elements. The rank of `matrix` itself is
        too small if its variables are in very different units.
    """
    scale = np.sqrt(np.abs(np.diag(matrix)))
    scale = np.where(scale > 0, scale, 1.0)
    return matrix_rank(matrix / np.outer(scale, scale))


def _multivariate_ols_test(hypotheses, fit_results, exog_names, endog_names):
    def fn(L, M, C):
        # .. [1] https://support.sas.com/documentation/cdl/en/statug/63033
        #        /HTML/default/viewer.htm#statug_introreg_sect012.htm

        params, df_resid, inv_cov, sscpr = fit_results
        # t1 = (L * params)M

        t1 = L.dot(params).dot(M) - C
        # H = t1'L(X'X)^L't1

        t2 = L.dot(inv_cov).dot(L.T)
        q = _rank_any_units(t2)
        H = t1.T.dot(inv(t2)).dot(t1)

        # E = M'(Y'Y - B'(X'X)B)M

        E = M.T.dot(sscpr).dot(M)
        return E, H, q, df_resid

    return _multivariate_test(hypotheses, exog_names, endog_names, fn)


@Substitution(hypotheses_doc=_hypotheses_doc)
def _multivariate_test(hypotheses, exog_names, endog_names, fn):
    """
    Multivariate linear model hypotheses testing

    For y = x * params, where y are the dependent variables and x are the
    independent variables, testing L * params * M = 0 where L is the contrast
    matrix for hypotheses testing and M is the transformation matrix for
    transforming the dependent variables in y.

    Parameters
    ----------
    %(hypotheses_doc)s
    exog_names : list[str]
        The names of the independent variables.
    endog_names : list[str]
        The names of the dependent variables.
    fn : callable
        A function fn(contrast_L, transform_M, constant_C) that returns
        E, H, q, df_resid where q is the rank of T matrix.

    Returns
    -------
    dict
        A dictionary keyed by hypothesis name. Each value is itself a
        dictionary containing the test statistics ("stat"), the contrast
        matrix ("contrast_L"), the transform matrix ("transform_M"), the
        constant matrix ("constant_C"), and the intermediate "E" and "H"
        matrices.

    Notes
    -----
    ::

        T = L*inv(X'X)*L'
        H = M'B'L'*inv(T)*LBM
        E = M'(Y'Y - B'X'XB)M

    where H and E correspond to the numerator and denominator of a
    univariate F-test. Then find the eigenvalues of inv(H + E)*H from which
    the multivariate test statistics are calculated.

    References
    ----------
    .. [1] https://support.sas.com/documentation/cdl/en/statug/63033/HTML
           /default/viewer.htm#statug_introreg_sect012.htm
    """

    k_xvar = len(exog_names)
    k_yvar = len(endog_names)
    results = {}
    for hypo in hypotheses:
        if len(hypo) == 2:
            name, L = hypo
            M = None
            C = None
        elif len(hypo) == 3:
            name, L, M = hypo
            C = None
        elif len(hypo) == 4:
            name, L, M, C = hypo
        else:
            raise ValueError("hypotheses must be a tuple of length 2, 3 or 4."
                             f" len(hypotheses)={len(hypo):d}")
        mgr = FormulaManager()
        if isinstance(L, pd.DataFrame) or any(isinstance(j, str) for j in L):
            # the columns of a DataFrame L are matched to exog_names, also
            # if they are not strings
            L = mgr.get_linear_constraints(
                L, variable_names=exog_names, func="mv_test", names="contrast_L"
            ).constraint_matrix
        elif not isinstance(L, np.ndarray) or len(L.shape) != 2:
            raise ValueError("Contrast matrix L must be a 2-d array!")
        if L.shape[1] != k_xvar:
            raise ValueError("Contrast matrix L should have the same "
                             f"number of columns as exog! {L.shape[1]:d} != {k_xvar:d}")
        if isinstance(M, pd.DataFrame):
            # a DataFrame is the matrix M, not linear combinations given by
            # its column labels; its rows belong to endog_names
            M = match_by_labels(
                M,
                names=["transform_M"],
                func="mv_test",
                reference=pd.Index(endog_names),
                reference_name="endog_names",
                stacklevel=None,
            ).arrays[0]
            M = np.asarray(M)
        if M is None:
            M = np.eye(k_yvar)
        elif any(isinstance(j, str) for j in M):
            M = mgr.get_linear_constraints(M, variable_names=endog_names).constraint_matrix.T
        else:
            if not isinstance(M, np.ndarray) or len(M.shape) != 2:
                raise ValueError("Transform matrix M must be a 2-d array!")
            if M.shape[0] != k_yvar:
                raise ValueError("Transform matrix M should have the same "
                                 "number of rows as the number of columns "
                                 f"of endog! {M.shape[0]:d} != {k_yvar:d}")
        if C is None:
            C = np.zeros([L.shape[0], M.shape[1]])
        elif not isinstance(C, np.ndarray):
            raise ValueError("Constant matrix C must be a 2-d array!")

        if C.shape[0] != L.shape[0]:
            raise ValueError("contrast L and constant C must have the same "
                             f"number of rows! {L.shape[0]:d}!={C.shape[0]:d}")
        if C.shape[1] != M.shape[1]:
            raise ValueError("transform M and constant C must have the same "
                             f"number of columns! {M.shape[1]:d}!={C.shape[1]:d}")
        E, H, q, df_resid = fn(L, M, C)
        EH = np.add(E, H)
        p = _rank_any_units(EH)

        # eigenvalues of inv(E + H)H
        eigv2 = np.sort(eigvals(solve(EH, H)))
        stat_table = multivariate_stats(eigv2, p, q, df_resid)

        results[name] = {"stat": stat_table, "contrast_L": L,
                         "transform_M": M, "constant_C": C,
                         "E": E, "H": H}
    return results


class _MultivariateOLS(Model):
    """
    Multivariate linear model via least squares

    Parameters
    ----------
    endog : array_like
        Dependent variables. A nobs x k_endog array where nobs is
        the number of observations and k_endog is the number of dependent
        variables
    exog : array_like
        Independent variables. A nobs x k_exog array where nobs is the
        number of observations and k_exog is the number of independent
        variables. An intercept is not included by default and should be added
        by the user (models specified using a formula include an intercept by
        default)
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no nan
        checking is done. If 'drop', any observations with nans are dropped.
        If 'raise', an error is raised. Default is 'none'.
    hasconst : None or bool, optional
        Indicates whether the RHS includes a user-supplied constant. If None,
        exog is checked for a constant. If True, a constant is not checked
        for and k_constant is set to 1. If False, a constant is not checked
        for and k_constant is set to 0.
    **kwargs
        Extra arguments that are used to set model properties when using the
        formula interface.

    Attributes
    ----------
    endog : ndarray
        See Parameters.
    exog : ndarray
        See Parameters.
    """
    _formula_max_endog = None

    def __init__(self, endog, exog, missing="none", hasconst=None, **kwargs):
        super().__init__(endog, exog, missing=missing, hasconst=hasconst, **kwargs)
        # self.endog is the ndarray of any array_like endog, with an (n, 1)
        # endog squeezed to 1-d
        if self.endog.ndim == 1:
            raise ValueError(
                "There must be more than one dependent variable"
                " to fit multivariate OLS!"
            )

        self.nobs, self.k_endog = self.endog.shape
        self.k_exog = self.exog.shape[1]
        idx = pd.MultiIndex.from_product((self.endog_names, self.exog_names))
        self.data.cov_names = idx

        # Populated by `fit`; declared here so it exists (as None) even
        # before `fit` has been called.
        self._fittedmod = None

    def fit(self, method="svd"):
        """
        Fit the model by least squares

        Parameters
        ----------
        method : {"svd", "pinv"}, optional
            The method used to solve the least squares problem. "svd" uses
            the singular value decomposition of exog and "pinv" its
            Moore-Penrose pseudoinverse.

        Returns
        -------
        _MultivariateOLSResults
            The results instance, which provides the multivariate hypothesis
            tests in ``mv_test``.
        """
        self._fittedmod = _multivariate_ols_fit(
            self.endog, self.exog, method=method)
        return _MultivariateOLSResults(self)


class _MultivariateOLSResults(LikelihoodModelResults):
    """
    _MultivariateOLS results class

    Parameters
    ----------
    fitted_mv_ols : _MultivariateOLS
        The model instance after ``fit`` has been called.

    Attributes
    ----------
    exog_names : list of str
        The names of the independent variables.
    endog_names : list of str
        The names of the dependent variables.
    model_spec : ModelSpec, DesignInfo or None
        The formula engine's model specification if the model was created
        with ``from_formula``, otherwise None.

    Notes
    -----
    The results class only provides the multivariate hypothesis tests in
    ``mv_test``; ``summary`` is not implemented, and ``str`` gives the
    default representation of the object.

    .. versionchanged:: 0.16.0

       ``str`` returns the default representation of the object. It raised
       NotImplementedError before.
    """
    def __init__(self, fitted_mv_ols):
        if (hasattr(fitted_mv_ols, "data") and
                hasattr(fitted_mv_ols.data, "model_spec")):
            self.model_spec = fitted_mv_ols.data.model_spec
        else:
            self.model_spec = None
        self.exog_names = fitted_mv_ols.exog_names
        self.endog_names = fitted_mv_ols.endog_names
        self._fittedmod = fitted_mv_ols._fittedmod

    @Substitution(hypotheses_doc=_hypotheses_doc)
    def mv_test(self, hypotheses=None, skip_intercept_test=False):
        """
        Linear hypotheses testing

        Parameters
        ----------
        %(hypotheses_doc)s
        skip_intercept_test : bool, optional
            If true, then testing the intercept is skipped, the model is not
            changed.
            Note: If a term has a numerically insignificant effect, then
            an exception because of empty arrays may be raised. This can
            happen for the intercept if the data has been demeaned.

        Returns
        -------
        results : MultivariateTestResults
            The results of the multivariate hypotheses tests.

        Notes
        -----
        Tests hypotheses of the form

            L * params * M = C

        where `params` is the regression coefficient matrix for the
        linear model y = x * params, `L` is the contrast matrix, `M` is the
        dependent variable transform matrix and C is the constant matrix.
        """
        mgr = FormulaManager()
        k_xvar = len(self.exog_names)
        if hypotheses is None:
            if self.model_spec is not None:
                terms = mgr.get_term_name_slices(self.model_spec)
                hypotheses = []
                for key in terms:
                    if skip_intercept_test and (
                        key in ("Intercept", mgr.intercept_term)
                    ):
                        continue
                    L_contrast = np.eye(k_xvar)[terms[key], :]
                    test_name = str(key)
                    if key == mgr.intercept_term:
                        test_name = "Intercept"
                    hypotheses.append([test_name, L_contrast, None])
            else:
                hypotheses = []
                for i in range(k_xvar):
                    name = f"x{i:d}"
                    L = np.zeros([1, k_xvar])
                    L[0, i] = 1
                    hypotheses.append([name, L, None])

        results = _multivariate_ols_test(
            hypotheses, self._fittedmod, self.exog_names, self.endog_names
        )

        return MultivariateTestResults(results, self.endog_names, self.exog_names)


class MultivariateLS(_MultivariateOLS):
    """Multivariate Linear Model estimated by least squares.

    Parameters
    ----------
    endog : array_like
        Dependent variables. A nobs x k_endog array where nobs is
        the number of observations and k_endog is the number of dependent
        variables
    exog : array_like
        Independent variables. A nobs x k_exog array where nobs is the
        number of observations and k_exog is the number of independent
        variables. An intercept is not included by default and should be added
        by the user (models specified using a formula include an intercept by
        default)
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no nan
        checking is done. If 'drop', any observations with nans are dropped.
        If 'raise', an error is raised. Default is 'none'.
    hasconst : None or bool, optional
        Indicates whether the RHS includes a user-supplied constant. If None,
        exog is checked for a constant. If True, a constant is not checked
        for and k_constant is set to 1. If False, a constant is not checked
        for and k_constant is set to 0.
    **kwargs
        Extra arguments that are used to set model properties when using the
        formula interface.
    """

    def __init__(self, endog, exog, missing="none", hasconst=None, **kwargs):
        super().__init__(endog, exog, missing=missing, hasconst=hasconst, **kwargs)
        # Populated by `fit`; declared here so it exists (as None) even
        # before `fit` has been called.
        self.df_resid = None

    def fit(self, method="svd", use_t=True, use_endog_names=None):
        """
        Fit the model by least squares

        Parameters
        ----------
        method : {"svd", "pinv"}, optional
            The method used to solve the least squares problem. "svd" uses
            the singular value decomposition of exog and "pinv" its
            Moore-Penrose pseudoinverse.
        use_t : bool, optional
            If True (default), inference (p-values, confidence intervals and
            the tests of ``t_test`` and ``wald_test``) uses the t and F
            distributions with df_resid degrees of freedom. If False, it uses
            the normal and chi-square distributions.
        use_endog_names : bool, optional
            If True, the columns of ``params``, ``bse``, ``tvalues`` and
            ``pvalues``, and of a DataFrame returned by ``predict``, are the
            endog names, ``model.endog_names``. If False, they are 0, 1, ...,
            k_endog - 1. If None, uses False and warns once that the default
            will change to True after statsmodels 0.18 is released, unless
            the endog names are 0, 1, ..., k_endog - 1. ``fit`` warns if the
            data are pandas objects, and otherwise the first ``predict`` that
            returns a DataFrame warns. With pandas data, ``resid``,
            ``fittedvalues``, ``conf_int`` and ``cov_params`` use the endog
            names in all cases.

            .. versionadded:: 0.16.0

            .. deprecated:: 0.16.0

               The default, False, is deprecated and will change to True.
               Pass True to use the future default now, or False to keep the
               current columns and silence the warning.

        Returns
        -------
        MultivariateLSResults
            The results instance.
        """
        use_endog_names = bool_like(
            use_endog_names, "use_endog_names", optional=True, strict=True
        )
        _fittedmod = _multivariate_ols_fit(
            self.endog, self.exog, method=method)

        params, df_resid, inv_cov, sscpr = _fittedmod
        normalized_cov_params = np.kron(sscpr, inv_cov) / df_resid
        self.df_resid = df_resid
        res = MultivariateLSResults(
            self,
            params,
            normalized_cov_params=normalized_cov_params,
            scale=1,
            use_t=use_t,
            # extra kwargs are currently ignored
            )

        res._fittedmod = _fittedmod
        res.cov_resid = sscpr / df_resid
        if use_endog_names:
            res._use_endog_names = True
        elif use_endog_names is None and list(self.endog_names) != list(
            range(self.k_endog)
        ):
            if isinstance(self.data, PandasData):
                # params, bse, tvalues and pvalues are DataFrames
                _warn_endog_names_default()
            else:
                # only a DataFrame returned by predict has these columns
                res._warn_endog_names_on_predict = True
        return MultivariateLSResultsWrapper(res)

    def predict(self, params, exog=None):
        """
        Return the linear predictions

        Parameters
        ----------
        params : array_like
            The parameters, with shape (k_exog, k_endog).
        exog : array_like, optional
            The exog for the predictions, with k_exog columns. The default
            is the exog of the model.

        Returns
        -------
        ndarray
            The predicted values, exog @ params, with shape (nobs, k_endog).
        """
        if exog is None:
            exog = self.exog
        else:
            exog = array_like(exog, "exog", dtype=np.floating)
        return exog @ params


class MultivariateLSResults(LikelihoodModelResults):
    """
    Results for multivariate linear regression

    Parameters
    ----------
    model : MultivariateLS
        The fitted model.
    params : ndarray
        The estimated parameters, with shape (k_exog, k_endog), one column
        for each endog.
    normalized_cov_params : ndarray, optional
        The covariance of the parameters stacked column by column
        (``params.ravel(order="F")``), divided by scale.
    scale : float, optional
        The scale of normalized_cov_params.
    **kwargs
        Passed to LikelihoodModelResults, for example use_t.

    Attributes
    ----------
    cov_resid : ndarray
        The covariance of the residuals, the residual sums of squares and
        cross-products divided by df_resid, with shape (k_endog, k_endog).
    df_model : int
        The model degrees of freedom, k_endog * (k_exog - k_constant), the
        number of parameters other than the constant in all equations.

        .. versionchanged:: 0.16.0

           A model without a constant counts all k_exog parameters of each
           equation. Before, df_model was k_endog * (k_exog - 1) for every
           model, which is too small by k_endog without a constant.
    df_resid : int
        The residual degrees of freedom of each equation, nobs - k_exog.
    method : str
        The estimation method, "Least Squares".
    nobs : int
        The number of observations.

    Notes
    -----
    With pandas data, params, bse, tvalues and pvalues are DataFrames with
    the exog names as index. Their columns, one for each endog, are the endog
    names if the model was fit with ``use_endog_names=True``, and 0, 1, ...,
    k_endog - 1 otherwise. A DataFrame returned by predict has the same
    columns.

    .. versionchanged:: 0.16.0

       The columns can be the endog names, see ``use_endog_names`` of
       ``MultivariateLS.fit``. Their default will change from 0, 1, ...,
       k_endog - 1 to the endog names after statsmodels 0.18 is released.
    """

    # Set by MultivariateLS.fit
    _use_endog_names = False
    _warn_endog_names_on_predict = False

    def __init__(self, model, params, normalized_cov_params=None, scale=1.,
                 **kwargs):
        super().__init__(model, params,
                         normalized_cov_params=normalized_cov_params,
                         scale=scale,
                         **kwargs)

        self.method = "Least Squares"
        # model.df_resid is set by `fit` before this is constructed.
        self.df_resid = model.df_resid
        # used in generic part of io summary; computed here (rather than
        # only when `summary` is called) since they depend only on the
        # model, not on any argument to `summary`.
        self.nobs = model.nobs
        # rank - k_constant parameters per equation, as in OLS; fit raises for
        # an exog without full column rank, so that the rank is k_exog
        self.df_model = model.k_endog * (model.k_exog - model.k_constant)

    @cache_readonly
    def bse(self):
        """The standard errors of params, with shape (k_exog, k_endog)"""
        bse = np.sqrt(np.diag(self.cov_params()))
        return bse.reshape(self.params.shape, order="F")

    @cache_readonly
    def fittedvalues(self):
        """The fitted values, with shape (nobs, k_endog)"""
        return self.model.predict(self.params)

    @cache_readonly
    def resid(self):
        """The residuals, endog - fittedvalues, with shape (nobs, k_endog)"""
        return self.model.endog - self.fittedvalues

    @cache_readonly
    def resid_distance(self):
        """
        The squared Mahalanobis distance of the residuals

        For each observation, resid_i' inv(cov_resid) resid_i, with shape
        (nobs,).

        .. versionchanged:: 0.16.0

           A Series with pandas data. It was an array.
        """
        resid = self.resid
        cov = self.cov_resid
        dist = (resid * np.linalg.solve(cov, resid.T).T).sum(1)
        return dist

    @cache_readonly
    def _hat_matrix_diag(self):
        """Diagonal of the hat_matrix for OLS"""
        # TODO: temporarily calcu here, should go to model or influence class
        # computation base on OLSInfluence method
        exog = self.model.exog
        pinv_wexog = np.linalg.pinv(exog)
        return (exog * pinv_wexog.T).sum(1)

    @Substitution(hypotheses_doc=_hypotheses_doc)
    def mv_test(self, hypotheses=None, skip_intercept_test=False):
        """
        Linear hypotheses testing

        Parameters
        ----------
        %(hypotheses_doc)s
        skip_intercept_test : bool, optional
            If true, then testing the intercept is skipped, the model is not
            changed.
            Note: If a term has a numerically insignificant effect, then
            an exception because of empty arrays may be raised. This can
            happen for the intercept if the data has been demeaned.

        Returns
        -------
        results : MultivariateTestResults
            The results of the multivariate hypotheses tests.

        Notes
        -----
        Tests hypotheses of the form

            L * params * M = C

        where `params` is the regression coefficient matrix for the
        linear model y = x * params, `L` is the contrast matrix, `M` is the
        dependent variable transform matrix and C is the constant matrix.

        .. versionchanged:: 0.16.0

           The degrees of freedom do not depend on the units of the variables.
           Before, variables in very different units, for example GDP in
           dollars and an interest rate, could be counted as linearly
           dependent, which changed the degrees of freedom, F values and
           p-values.
        """
        k_xvar = len(self.model.exog_names)
        if hypotheses is None:
            model_spec = getattr(self.model.data, "model_spec", None)
            if model_spec is not None:
                mgr = FormulaManager()
                terms = mgr.get_term_name_slices(model_spec)
                hypotheses = []
                for key in terms:
                    if skip_intercept_test and (
                        key in ("Intercept", mgr.intercept_term)
                    ):
                        continue
                    L_contrast = np.eye(k_xvar)[terms[key], :]
                    test_name = str(key)
                    if key == mgr.intercept_term:
                        test_name = "Intercept"
                    hypotheses.append([test_name, L_contrast, None])
            else:
                hypotheses = []
                for i in range(k_xvar):
                    name = f"x{i:d}"
                    L = np.zeros([1, k_xvar])
                    L[0, i] = 1
                    hypotheses.append([name, L, None])

        results = _multivariate_ols_test(
            hypotheses, self._fittedmod, self.model.exog_names, self.model.endog_names
        )

        return MultivariateTestResults(
            results, self.model.endog_names, self.model.exog_names
        )

    def conf_int(self, alpha=0.05):
        """
        Confidence intervals of the parameters

        Parameters
        ----------
        alpha : float, optional
            The significance level; the intervals have coverage 1 - alpha.

        Returns
        -------
        ndarray or DataFrame
            An array with shape (k_endog, k_exog, 2) holding the lower and
            upper bound for each endog and exog. With pandas data, a
            DataFrame with a row for each (endog, exog) pair and the columns
            "lower" and "upper".
        """
        confint = super().conf_int(alpha=alpha)
        return confint.transpose(2, 0, 1)

    def predict(self, exog=None, transform=True, *args, **kwargs):
        """
        Predict the endog variables

        Parameters
        ----------
        exog : array_like, optional
            The exog for the predictions, with the k_exog columns of the
            model, or the data that the formula is applied to if the model
            was created with ``from_formula``. The default is the exog of the
            model.
        transform : bool, optional
            If True (default) and the model was created with
            ``from_formula``, the formula is applied to exog. If False, exog
            is used as it is.
        *args
            Additional arguments passed to the predict method of the model.
        **kwargs
            Additional keyword arguments passed to the predict method of the
            model.

        Returns
        -------
        ndarray or DataFrame
            The predictions, with shape (nobs, k_endog). A DataFrame if exog
            is a pandas object or the formula is applied to it, with the row
            labels of exog. If exog is None, the model was fit with pandas
            data and the option ``future.pandas_predict`` is True, it is a
            DataFrame with the row labels of the data. Its columns are the
            endog names if the model was fit with ``use_endog_names=True``,
            and 0, 1, ..., k_endog - 1 otherwise.

            .. versionchanged:: 0.16.0

               The columns can be the endog names, see ``use_endog_names``
               of ``MultivariateLS.fit``. With the option
               ``future.pandas_predict``, and in statsmodels 0.18, the
               predictions for the data of the model are a DataFrame if the
               data are pandas objects.

            .. deprecated:: 0.16.0

               An ndarray for the data of a model with pandas data gives a
               ``FutureWarning``.
        """
        pred = super().predict(exog, transform, *args, **kwargs)
        # without the option, the wrapper of the results warns that the
        # predictions for the data of the model will be labelled
        if exog is None and get_option("future.pandas_predict"):
            pred = self.model.data.attach_in_sample(pred)
        if isinstance(pred, pd.DataFrame):
            if self._use_endog_names:
                pred.columns = self.model.endog_names
            elif self._warn_endog_names_on_predict:
                # warn once, at the first DataFrame prediction
                self._warn_endog_names_on_predict = False
                _warn_endog_names_default()
        return pred

    # copied from discrete
    def _get_endog_name(self, yname, yname_list):
        if yname is None:
            yname = self.model.endog_names
        if yname_list is None:
            yname_list = self.model.endog_names
        return yname, yname_list

    def summary(self, yname=None, xname=None, title=None, alpha=0.05, yname_list=None):
        """
        Summarize the Regression Results.

        Parameters
        ----------
        yname : str, optional
            The name of the dependent variables shown in the top table. The
            default is the list of the names of the endog variables.
        xname : sequence of str, optional
            The names of the exogenous variables, one for each row of params
            (k_exog names). The default is the names of the exog variables of
            the model.
        title : str, optional
            Title for the top table. If not None, then this replaces the
            default title.
        alpha : float, optional
            The significance level for the confidence intervals.
        yname_list : sequence of str, optional
            The names of the endogenous variables that label the tables of
            parameter estimates, one for each column of params (k_endog
            names). The default is the names of the endog variables of the
            model.

        Returns
        -------
        Summary
            Class that holds the summary tables and text, which can be printed
            or converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary : Class that hold summary results.
        """
        top_left = [
            ("Dep. Variable:", None),
            ("Model:", [self.model.__class__.__name__]),
            ("Method:", [self.method]),
            ("Date:", None),
            ("Time:", None),
            # ('converged:', ["%s" % self.mle_retvals['converged']]),
        ]

        top_right = [
            ("No. Observations:", None),
            ("Df Residuals:", None),
            ("Df Model:", None),
            # ('Pseudo R-squ.:', ["%#6.4g" % self.prsquared]),
            # ('Log-Likelihood:', None),
            # ('LL-Null:', ["%#8.5g" % self.llnull]),
            # ('LLR p-value:', ["%#6.4g" % self.llr_pvalue])
        ]

        if title is None:
            title = self.model.__class__.__name__ + " " + "Regression Results"

        # boiler plate
        from statsmodels.iolib.summary import Summary

        smry = Summary()
        yname, yname_list = self._get_endog_name(yname, yname_list)

        # for top of table
        smry.add_table_2cols(
            self,
            gleft=top_left,
            gright=top_right,
            yname=yname,
            title=title,
        )

        # for parameters, etc
        smry.add_table_params(
            self, yname=yname_list, xname=xname, alpha=alpha, use_t=self.use_t
        )

        return smry


class MultivariateTestResults:
    """
    Multivariate test results class

    Returned by the `mv_test` method of `MANOVA`, `MultivariateLSResults`
    and `_MultivariateOLSResults`.

    Parameters
    ----------
    results : dict of str to dict
        Dictionary containing test results. See the description
        below for the expected format.
    endog_names : sequence of str
        A list or other sequence of endogenous variables names
    exog_names : sequence of str
        A list or other sequence of exogenous variables names

    Attributes
    ----------
    results : dict
        Each hypothesis is contained in a single `key`. Each test must
        have the following keys:

        * 'stat' - contains the multivariate test results
        * 'contrast_L' - contains the contrast_L matrix
        * 'transform_M' - contains the transform_M matrix
        * 'constant_C' - contains the constant_C matrix
        * 'H' - contains an intermediate Hypothesis matrix,
          or the between groups sums of squares and cross-products matrix,
          corresponding to the numerator of the univariate F test.
        * 'E' - contains an intermediate Error matrix,
          corresponding to the denominator of the univariate F test.
          The Hypotheses and Error matrices can be used to calculate
          the same test statistics in 'stat', as well as to calculate
          the discriminant function (canonical correlates) from the
          eigenvectors of inv(E)H.

    endog_names : list of str
        The endogenous names
    exog_names : list of str
        The exogenous names
    summary_frame : DataFrame
        Returns results as a MultiIndex DataFrame

    Notes
    -----
    The tables of test statistics, ``results[key]["stat"]``, and
    ``summary_frame`` have float columns.

    .. versionchanged:: 0.16.0
       The columns have dtype float64. They had dtype object before.

    The summary shows the degrees of freedom that are integers without
    decimals and the other values with 4 decimals.

    .. versionchanged:: 0.16.0
       All degrees of freedom that are integers, such as those of Pillai's
       trace, are shown without decimals. Before, only those computed as
       integers were.
    """

    def __init__(self, results, endog_names, exog_names):
        self.results = {
            key: {**value, "stat": value["stat"].astype(float)}
            for key, value in results.items()
        }
        self.endog_names = list(endog_names)
        self.exog_names = list(exog_names)

    def __str__(self):
        return self.summary().__str__()

    def __getitem__(self, item):
        return self.results[item]

    @property
    def summary_frame(self):
        """Return results as a multiindex dataframe"""
        df = []
        for key in self.results:
            tmp = self.results[key]["stat"].copy()
            tmp.loc[:, "Effect"] = key
            df.append(tmp.reset_index())
        df = pd.concat(df, axis=0)
        df = df.set_index(["Effect", "index"])
        df.index = df.index.set_names(["Effect", "Statistic"])
        return df

    def summary(self, show_contrast_L=False, show_transform_M=False,
                show_constant_C=False):
        """
        Summary of test results

        Parameters
        ----------
        show_contrast_L : bool, optional
            Whether to show contrast_L matrix
        show_transform_M : bool, optional
            Whether to show transform_M matrix
        show_constant_C : bool, optional
            Whether to show the constant_C

        Returns
        -------
        statsmodels.iolib.summary2.Summary
            Summary instance containing the tables of test statistics for
            each hypothesis.
        """
        summ = summary2.Summary()
        summ.add_title("Multivariate linear model")
        for key in self.results:
            summ.add_dict({"": ""})
            df = _summary_table(self.results[key]["stat"])
            df = df.reset_index()
            c = list(df.columns)
            c[0] = key
            df.columns = c
            df.index = ["", "", "", ""]
            summ.add_df(df)
            if show_contrast_L:
                summ.add_dict({key: " contrast L="})
                df = pd.DataFrame(self.results[key]["contrast_L"],
                                  columns=self.exog_names)
                summ.add_df(df)
            if show_transform_M:
                summ.add_dict({key: " transform M="})
                df = pd.DataFrame(self.results[key]["transform_M"],
                                  index=self.endog_names)
                summ.add_df(df)
            if show_constant_C:
                summ.add_dict({key: " constant C="})
                df = pd.DataFrame(self.results[key]["constant_C"])
                summ.add_df(df)
        return summ


def _warn_endog_names_default():
    warnings.warn(
        "The default use_endog_names=False of MultivariateLS.fit will change "
        "to True after statsmodels 0.18 is released: the columns of params, "
        "bse, tvalues, pvalues and of DataFrames returned by predict will be "
        "the endog names, model.endog_names, instead of 0, 1, ..., "
        "k_endog - 1. Pass use_endog_names=True to use the future default "
        "now, or use_endog_names=False to keep the current columns and "
        "silence this warning.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


# Results with one column for each endog, labelled by use_endog_names
_ENDOG_COLUMNS = ("params", "bse", "tvalues", "pvalues")


class MultivariateLSResultsWrapper(RegressionResultsWrapper):
    # copied and adapted from Multinomial wrapper
    _attrs = {"resid": "rows", "resid_distance": "rows"}
    _wrap_attrs = wrap.union_dicts(RegressionResultsWrapper._wrap_attrs,
                                   _attrs)
    _methods = {"conf_int": "multivariate_confint"}
    _wrap_methods = wrap.union_dicts(RegressionResultsWrapper._wrap_methods,
                                     _methods)

    def __getattribute__(self, attr):
        value = super().__getattribute__(attr)
        if attr in _ENDOG_COLUMNS and isinstance(value, pd.DataFrame):
            results = object.__getattribute__(self, "_results")
            if results._use_endog_names:
                value = value.set_axis(results.model.endog_names, axis=1)
        return value


wrap.populate_wrapper(MultivariateLSResultsWrapper, MultivariateLSResults)
