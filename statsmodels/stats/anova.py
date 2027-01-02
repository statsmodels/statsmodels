from statsmodels.compat.python import lrange

import warnings

import numpy as np
import pandas as pd
from pandas import DataFrame, Index
from scipy import stats

from statsmodels.formula._manager import FormulaManager
from statsmodels.iolib import summary2
from statsmodels.regression.linear_model import OLS
from statsmodels.tools._validation import array_like, is_bool_like, string_like
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def _get_covariance(model, robust):
    if robust is None:
        return model.cov_params()
    elif robust == "hc0":
        return model.cov_HC0
    elif robust == "hc1":
        return model.cov_HC1
    elif robust == "hc2":
        return model.cov_HC2
    elif robust == "hc3":
        return model.cov_HC3
    else:  # pragma: no cover
        raise ValueError(f"robust options {robust} not understood")


def _fill_term_test(table, row, test, pr_test, f_test, df, scale):
    """
    Fill in the test statistic, p-value and sum of squares of a term

    Parameters
    ----------
    table : DataFrame
        The Anova table, modified in place.
    row : int
        The row label of the term in `table`, whose index is still the
        default RangeIndex.
    test : {"F", "Chisq", None}
        Test statistic to provide. The statistic and p-value are only
        filled in for "F" and "Chisq".
    pr_test : str
        Name of the column holding the p-value for `test`.
    f_test : ContrastResults
        The F test that all coefficients of the term are zero.
    df : int
        The number of restrictions of the test.
    scale : float
        The scale estimate of the model, ``ssr / df_resid``.
    """
    fvalue = float(np.squeeze(f_test.fvalue))
    if test == "F":
        table.loc[row, test] = fvalue
        table.loc[row, pr_test] = f_test.pvalue
    elif test == "Chisq":
        # the Wald chi-square statistic
        table.loc[row, test] = fvalue * df
        table.loc[row, pr_test] = stats.chi2.sf(fvalue * df, df)
    # back out the sum of squares from the F statistic
    table.loc[row, "sum_sq"] = fvalue * df * scale


def _check_test(test, single):
    """
    Validate the test option of anova_lm

    Returns "F", "Chisq", also for its alias "LRT", "Cp" or None. "Cp" is only
    available for model comparisons, so it raises if single is True.
    """
    test = string_like(
        test, "test", optional=True, options=("F", "Chisq", "LRT", "Cp"), lower=False
    )
    if test == "LRT":
        return "Chisq"
    if single and test == "Cp":
        raise ValueError(
            "test='Cp' is only available for model comparisons, not for the "
            "table of a single model."
        )
    return test


def _test_columns(test, pr_test):
    """The names of the columns of the statistic and its p-value, if any"""
    return [] if test is None else [test, pr_test]


def _check_robust(robust, typ):
    """
    Validate the robust option of anova_lm for a table of type typ

    Returns robust in lower case, or None. Type I tables, which include the
    model comparisons, do not use a robust covariance.
    """
    type1 = typ in [1, "I"]
    if type1 and is_bool_like(robust, strict=True) and not robust:
        # Type I tables ignored robust, so robust=False gave the table
        warnings.warn(
            "robust=False is deprecated for Type I tables and model "
            "comparisons, which do not use a robust covariance, and will raise "
            "a TypeError after statsmodels 0.18 is released. Use robust=None, "
            "the default, to keep the current table and silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return None
    if type1 and isinstance(robust, str) and robust.lower() == "nonrobust":
        # the non-robust table is what was asked for
        warnings.warn(
            "robust='nonrobust' is deprecated for Type I tables and model "
            "comparisons and will raise a ValueError in statsmodels 0.18. "
            "Use robust=None, the default, which gives the same table.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return None
    robust = string_like(
        robust, "robust", optional=True, options=("hc0", "hc1", "hc2", "hc3")
    )
    if type1 and robust is not None:
        raise NotImplementedError(
            "robust is not available for Type I tables and model comparisons, "
            "only for Type II and III tables. Use robust=None."
        )
    return robust


def _check_full_rank(model, typ):
    """
    Raise if the design matrix of a fitted linear model is rank deficient

    Parameters
    ----------
    model : fitted linear model results instance
        A fitted linear model
    typ : {"I", "II", "III"}
        The type of Anova table, used in the error message.

    Raises
    ------
    ValueError
        If the rank of the weighted design matrix used to fit `model` is
        smaller than the number of its columns.

    Notes
    -----
    The degrees of freedom and the sums of squares of the terms assume that
    every column of the design matrix is identified. In a rank-deficient
    design a redundant term is assigned arbitrary values, for example a
    duplicate of another column, an empty cell of an interaction or a level
    that only appears in observations with zero weight. The rank is the one
    that the model used to compute the residual degrees of freedom.
    """
    ols_model = model.model
    rank = ols_model.rank
    if rank is None:
        rank = np.linalg.matrix_rank(ols_model.wexog)
    k_vars = ols_model.exog.shape[1]
    if rank < k_vars:
        raise ValueError(
            f"Type {typ} ANOVA requires a full-rank design matrix, but the "
            f"design matrix has {k_vars} columns and rank {rank}. Remove "
            "redundant terms, empty cells and unused factor levels before "
            "fitting the model."
        )


def anova_single(model, **kwargs):
    """
    Anova table for one fitted linear model

    Parameters
    ----------
    model : fitted linear model results instance
        A fitted linear model
    **kwargs
        typ : {1, 2, 3, "I", "II", "III"}, optional
            Type of sum of squares to use.
        test : {"F", "Chisq", "LRT", None}, optional
            Test statistics to provide. Default is "F". None leaves out the
            columns of the statistic and its p-value.
        robust : {None, "hc0", "hc1", "hc2", "hc3"}, optional
            Use heteroscedasticity-corrected coefficient covariance matrix.
            If robust covariance is desired, it is recommended to use `hc3`.
        effect_size : {None, "partial"}, optional
            Effect sizes to add to the table, see anova_lm.

    Notes
    -----
    Use of this function is discouraged. Use anova_lm instead.

    **Type I**: Sequential sums of squares. Each term is tested after the
    terms that precede it in the model. Consequently, the results depend
    on the order of the terms when the design is unbalanced.

    **Type II**: Each term is tested after all other terms except higher-order
    terms that contain it. Thus, main effects are not adjusted for
    interactions involving them. Type II tests respect the principle of
    marginality and are generally most appropriate when interactions are
    absent or are not of primary interest.

    **Type III**: Each term is tested after all other terms in the model,
    including higher-order terms that contain it. This permits testing
    main effects in models containing interactions, but such tests can be
    difficult to interpret and may depend on the contrast coding used for
    categorical factors.
    """
    test = _check_test(kwargs.get("test", "F"), single=True)
    typ = kwargs.get("typ", 1)
    # anova_single is called by anova_lm
    robust = _check_robust(kwargs.get("robust", None), typ)
    effect_size = string_like(
        kwargs.get("effect_size", None),
        "effect_size",
        optional=True,
        options=("partial",),
    )
    if effect_size is not None and robust is not None:
        # the sum_sq column of a robust table is not a sum of squares
        raise NotImplementedError(
            "effect_size is not available with a robust covariance. Use "
            "robust=None."
        )

    # The sums of squares of WLS and GLS models are those of the whitened
    # data, as is the residual sum of squares, ssr
    endog = model.model.wendog
    exog = model.model.wexog
    nobs = exog.shape[0]

    model_spec = model.model.data.model_spec
    # +1 for resids
    mgr = FormulaManager()
    n_rows = len(model_spec.terms) - mgr.has_intercept(model_spec) + 1

    pr_test = f"PR(>{test})"
    names = ["df", "sum_sq", "mean_sq", *_test_columns(test, pr_test)]

    table = DataFrame(np.zeros((n_rows, len(names))), columns=names)

    if typ in [1, "I"]:
        table = anova1_lm_single(
            model, endog, exog, nobs, model_spec, table, n_rows, test, pr_test, robust
        )
    elif typ in [2, "II"]:
        table = anova2_lm_single(model, model_spec, n_rows, test, pr_test, robust)
    elif typ in [3, "III"]:
        table = anova3_lm_single(model, model_spec, n_rows, test, pr_test, robust)
    elif typ in [4, "IV"]:
        raise NotImplementedError("Type IV not yet implemented")
    else:  # pragma: no cover
        raise ValueError(f"Type {typ!s} not understood")
    if effect_size == "partial":
        _add_partial_effect_sizes(table, model)
    return table


def _add_partial_effect_sizes(table, model):
    """
    Add partial eta squared and partial omega squared to an Anova table

    Parameters
    ----------
    table : DataFrame
        The Anova table of a single model, with the columns "sum_sq" and "df"
        and the residual in the last row. Modified in place.
    model : fitted linear model results instance
        The model of the table.

    Notes
    -----
    The columns are NaN in the rows of the intercept and of the residual, in
    the row of a term without degrees of freedom, and in all rows if the model
    has no residual degrees of freedom.
    """
    mgr = FormulaManager()
    df = table["df"].to_numpy(dtype=float)
    sum_sq = table["sum_sq"].to_numpy(dtype=float)
    is_term = table.index != mgr.get_term_name(mgr.intercept_term)
    is_term[-1] = False
    is_term &= df > 0

    eta_sq = np.full(len(table), np.nan)
    omega_sq = np.full(len(table), np.nan)
    if model.df_resid > 0:
        mse = model.ssr / model.df_resid
        df, sum_sq = df[is_term], sum_sq[is_term]
        eta_sq[is_term] = sum_sq / (sum_sq + model.ssr)
        omega = (sum_sq - df * mse) / (sum_sq + (model.nobs - df) * mse)
        omega_sq[is_term] = np.maximum(omega, 0)
    table["eta_sq_partial"] = eta_sq
    table["omega_sq_partial"] = omega_sq


def _anova1_rank_deficient(model, endog, exog, slices, has_intercept):
    """
    Sequential sums of squares and effective df for a singular OLS fit

    Parameters
    ----------
    model : RegressionResults
        The results of the OLS model, whose rank the decomposition must have.
    endog : ndarray
        The dependent variable, ``wendog`` of the model.
    exog : ndarray
        The rank-deficient design matrix, ``wexog`` of the model.
    slices : list of slice
        The columns of `exog` of each term, in the order of the terms.
    has_intercept : bool
        Whether the first term is the intercept.

    Returns
    -------
    df : ndarray
        The number of directions that each term adds to the span of the
        preceding terms.
    sum_sq : ndarray
        The sum of squares of the projection of `endog` on these directions.

    Notes
    -----
    Each block contributes the part of its column space orthogonal to all
    preceding blocks. Nonzero columns are first divided by their largest
    absolute value, so that rescaling an aliased column cannot change which
    term receives its effect. Singular values of residualized blocks use a
    common absolute tolerance, ``max(exog.shape) * eps * norm(scaled_exog, 2)``.
    Reorthogonalization prevents roundoff in an aliased column from being
    counted as a new direction. Squared effects, rather than differences of
    residual sums of squares, avoid cancellation for small effects.

    The rule can count a different number of directions than the rank of the
    fit, which is computed from the columns as given, near singularity. A
    ValueError is then raised, so that the sums of squares of one numerical
    model are not combined with the residual degrees of freedom of another.
    """
    exog = np.asarray(exog, dtype=float)
    eps = np.finfo(exog.dtype).eps
    # The units of a covariate must not change which directions are counted
    scales = np.max(np.abs(exog), axis=0)
    exog = np.divide(exog, scales, out=np.zeros_like(exog), where=scales != 0)
    tol = max(exog.shape) * eps * np.linalg.norm(exog, 2)
    basis = np.empty((exog.shape[0], 0))
    # Center before projecting out the intercept to avoid losing small effects
    # when the response has a large mean. The intercept SS is not reported.
    resid = np.array(endog, dtype=float, copy=True)
    if has_intercept:
        resid -= resid.mean()
    df = np.zeros(len(slices))
    sum_sq = np.zeros(len(slices))
    for i, slice_ in enumerate(slices):
        block = exog[:, slice_].copy()
        for _ in range(2):
            block -= basis @ (basis.T @ block)
        u, singular_values, _ = np.linalg.svd(block, full_matrices=False)
        rank = np.count_nonzero(singular_values > tol)
        if rank:
            new_basis = u[:, :rank]
            for _ in range(2):
                new_basis -= basis @ (basis.T @ new_basis)
            new_basis, _ = np.linalg.qr(new_basis)
            effects = new_basis.T @ resid
            sum_sq[i] = effects @ effects
            df[i] = rank
            resid -= new_basis @ effects
            basis = np.column_stack((basis, new_basis))

    # Do not silently combine one numerical model's numerator with another
    # model's residual degrees of freedom or residual variance. The residuals
    # are not compared: those of the fit are only accurate to its condition
    # number, which is large for a covariate such as a calendar year next to
    # the intercept.
    if df.sum() != model.model.rank:
        raise ValueError(
            "Type I ANOVA decomposition is inconsistent with the fitted "
            "model's numerical rank. Rescale or remove nearly collinear "
            "columns before fitting the model."
        )
    return df, sum_sq


def anova1_lm_single(
    model, endog, exog, nobs, model_spec, table, n_rows, test, pr_test, robust
):
    """
    Anova type I table for one fitted linear model

    Parameters
    ----------
    model : fitted linear model results instance
        A fitted linear model
    endog : ndarray
        The whitened dependent variable array, ``wendog``, from `model`.
    exog : ndarray
        The whitened design (independent variable) array, ``wexog``, from
        `model`.
    nobs : int
        Number of observations in `model`.
    model_spec : ModelSpec
        The model specification describing the terms of `model`.
    table : DataFrame
        Preallocated DataFrame to be filled in with the Anova results.
    n_rows : int
        Number of rows, including the residual row, in `table`.
    test : {"F", "Chisq", None}
        Test statistic to provide.
    pr_test : str
        Name of the column holding the p-value for `test`, e.g., "PR(>F)".
    robust : {None, "hc0", "hc1", "hc2", "hc3"}
        Type of heteroscedasticity-robust covariance estimator; accepted
        for interface consistency but not used for Type I sums of squares.

    Returns
    -------
    table : DataFrame
        The Anova table with sum of squares, degrees of freedom, mean
        squares and, if requested, the test statistic and p-value for
        each term.

    Notes
    -----
    Use of this function is discouraged. Use anova_lm instead.

    Type I: Sequential sums of squares. Each term is tested after the
    terms that precede it in the model. Consequently, the results depend
    on the order of the terms when the design is unbalanced.
    """
    mgr = FormulaManager()
    slices = [
        mgr.get_slice(model_spec, name) for name in mgr.get_term_names(model_spec)
    ]
    # Rank-deficient designs are only decomposed for OLS. The fit of a WLS,
    # GLS or GLSAR model must have full rank, see _check_full_rank.
    if isinstance(model.model, OLS) and model.model.rank < exog.shape[1]:
        df, sum_sq = _anova1_rank_deficient(
            model, endog, exog, slices, mgr.has_intercept(model_spec)
        )
    else:
        _check_full_rank(model, "I")
        effects = getattr(model, "effects", None)
        if effects is None:
            q, r = np.linalg.qr(exog)
            effects = np.dot(q.T, endog)

        arr = np.zeros((len(model_spec.terms), len(model_spec.column_names)))
        for i, slice_ in enumerate(slices):
            arr[i, slice_] = 1
        df = arr.sum(1)
        sum_sq = np.dot(arr, effects**2)
    # NOTE: assumes intercept is first column
    mgr = FormulaManager()
    idx = mgr.intercept_idx(model_spec)
    sum_sq = sum_sq[~idx]
    term_names = np.array(mgr.get_term_names(model_spec))  # want boolean indexing
    term_names = term_names[~idx]

    index = term_names.tolist()
    table.index = Index([*index, "Residual"])
    table.loc[index, ["df", "sum_sq"]] = np.c_[df[~idx], sum_sq]
    # fill in residual
    table.loc["Residual", ["sum_sq", "df"]] = model.ssr, model.df_resid
    if test is not None:
        if model.df_resid > 0:
            scale = model.ssr / model.df_resid
            # A term without degrees of freedom has the sum of squares 0 and
            # no statistic: 0 / 0 is NaN for the F statistic.
            if test == "F":
                table[test] = (table["sum_sq"] / table["df"]) / scale
                table[pr_test] = stats.f.sf(table[test], table["df"], model.df_resid)
            else:
                # sum of squares divided by the scale estimate of the model
                table[test] = (table["sum_sq"] / scale).where(table["df"] > 0)
                table[pr_test] = stats.chi2.sf(table[test], table["df"])
        else:
            # without residual degrees of freedom there is no scale estimate
            table[[test, pr_test]] = np.nan
        table.loc["Residual", [test, pr_test]] = np.nan, np.nan
    table["mean_sq"] = table["sum_sq"] / table["df"]
    return table


# NOTE: the below is not agnostic about formula...


def anova2_lm_single(model, model_spec, n_rows, test, pr_test, robust):
    """
    Anova type II table for one fitted linear model

    Parameters
    ----------
    model : fitted linear model results instance
        A fitted linear model
    model_spec : ModelSpec
        The model specification describing the terms of `model`.
    n_rows : int
        Number of rows, including the residual row, in the returned table.
    test : {"F", "Chisq", None}
        Test statistic to provide.
    pr_test : str
        Name of the column holding the p-value for `test`, e.g., "PR(>F)".
    robust : {None, "hc0", "hc1", "hc2", "hc3"}
        Type of heteroscedasticity-robust covariance estimator to use, if
        any.

    Returns
    -------
    table : DataFrame
        The Anova table with sum of squares, degrees of freedom, and, if
        requested, the test statistic and p-value for each term.

    Notes
    -----
    Use of this function is discouraged. Use anova_lm instead.

    Type II: Each term is tested after all other terms except higher-order
    terms that contain it. Thus, main effects are not adjusted for
    interactions involving them. Type II tests respect the principle of
    marginality and are generally most appropriate when interactions are
    absent or are not of primary interest.

    """
    _check_full_rank(model, "II")

    mgr = FormulaManager()
    terms_info = model_spec.terms[:]  # copy
    terms_info = mgr.remove_intercept(terms_info)

    names = ["sum_sq", "df", *_test_columns(test, pr_test)]

    table = DataFrame(np.zeros((n_rows, len(names))), columns=names)
    robust_cov = _get_covariance(model, robust)
    scale = np.divide(model.ssr, model.df_resid)
    col_order = []
    index = []
    for i, term in enumerate(terms_info):
        # grab all variables except interaction effects that contain term
        # need two hypotheses matrices L1 is most restrictive, ie., term==0
        # L2 is everything except term==0

        cols = mgr.get_slice(model_spec, term)
        L1 = lrange(cols.start, cols.stop)
        L2 = []
        term_set = set(term.factors)
        for t in terms_info:  # for the term you have
            other_set = set(t.factors)
            if term_set.issubset(other_set) and not term_set == other_set:
                col = mgr.get_slice(model_spec, t)
                # on a higher order term containing current `term`

                L1.extend(lrange(col.start, col.stop))
                L2.extend(lrange(col.start, col.stop))
        L1 = np.eye(model.model.exog.shape[1])[L1]
        L2 = np.eye(model.model.exog.shape[1])[L2]

        if L2.size:
            LVL = np.dot(np.dot(L1, robust_cov), L2.T)
            from scipy import linalg

            orth_compl, _ = linalg.qr(LVL)
            r = L1.shape[0] - L2.shape[0]
            # L1|2
            # use the non-unique orthogonal completion since L12 is rank r

            L12 = np.dot(orth_compl[:, -r:].T, L1)
        else:
            L12 = L1
            r = L1.shape[0]
        # from IPython.core.debugger import Pdb; Pdb().set_trace()

        f = model.f_test(L12, cov_p=robust_cov)
        _fill_term_test(table, table.index[i], test, pr_test, f, r, scale)

        table.loc[table.index[i], "df"] = r
        col_order.append(cols.start)
        index.append(mgr.get_term_name(term))
    table.index = Index([*index, "Residual"])
    table = table.iloc[np.argsort([*col_order, model.model.exog.shape[1] + 1])]
    # fill in residual

    table.loc["Residual", ["sum_sq", "df"]] = model.ssr, model.df_resid
    if test is not None:
        table.loc["Residual", [test, pr_test]] = np.nan, np.nan

    return table


def anova3_lm_single(model, model_spec, n_rows, test, pr_test, robust):
    """
    Anova type III table for one fitted linear model

    Parameters
    ----------
    model : fitted linear model results instance
        A fitted linear model
    model_spec : ModelSpec
        The model specification describing the terms of `model`.
    n_rows : int
        Number of rows of the terms other than the intercept, including the
        residual row. A row for the intercept is added if the model has one.
    test : {"F", "Chisq", None}
        Test statistic to provide.
    pr_test : str
        Name of the column holding the p-value for `test`, e.g., "PR(>F)".
    robust : {None, "hc0", "hc1", "hc2", "hc3"}
        Type of heteroscedasticity-robust covariance estimator to use, if
        any.

    Returns
    -------
    table : DataFrame
        The Anova table with sum of squares, degrees of freedom, and, if
        requested, the test statistic and p-value for each term, including
        the intercept.

    Notes
    -----
    Use of this function is discouraged. Use anova_lm instead.

    Type III: Each term is tested after all other terms in the model,
    including higher-order terms that contain it. This permits testing
    main effects in models containing interactions, but such tests can be
    difficult to interpret and may depend on the contrast coding used for
    categorical factors.
    """
    _check_full_rank(model, "III")

    mgr = FormulaManager()
    n_rows += mgr.has_intercept(model_spec)
    terms_info = model_spec.terms

    names = ["sum_sq", "df", *_test_columns(test, pr_test)]

    table = DataFrame(np.zeros((n_rows, len(names))), columns=names)
    cov = _get_covariance(model, robust)
    scale = np.divide(model.ssr, model.df_resid)
    index = []
    for i, term in enumerate(terms_info):
        # grab term, hypothesis is that term == 0

        cols = mgr.get_slice(model_spec, term)
        L1 = np.eye(model.model.exog.shape[1])[cols]
        L12 = L1
        r = L1.shape[0]

        f = model.f_test(L12, cov_p=cov)
        _fill_term_test(table, table.index[i], test, pr_test, f, r, scale)

        table.loc[table.index[i], "df"] = r
        # col_order.append(cols.start)

        index.append(mgr.get_term_name(term))
    table.index = Index([*index, "Residual"])
    # NOTE: Do not need to sort because terms are an ordered dict now
    # table = table.iloc[np.argsort(col_order + [model.model.exog.shape[1]+1])]
    # fill in residual

    table.loc["Residual", ["sum_sq", "df"]] = model.ssr, model.df_resid
    if test is not None:
        table.loc["Residual", [test, pr_test]] = np.nan, np.nan
    return table


def anova_lm(*args, **kwargs):
    """
    Anova table for one or more fitted linear models

    Parameters
    ----------
    *args : fitted linear model results instance
        One or more fitted linear models
    scale : float or None, optional
        Estimate of variance for the tests of model comparisons. If None, it
        is estimated from the largest model. Default is None. Not used for
        the table of a single model, whose tests use the scale of the model.

        .. versionchanged:: 0.16.0

           The p-values of all comparisons use the residual degrees of
           freedom of the largest model. Each row used its own.
    test : {"F", "Chisq", "LRT", "Cp", None}, optional
        Test statistics to provide. Default is "F". The "Chisq" statistic
        is the sum of squares divided by the scale, which is ``df`` times
        the F statistic, and its p-value is computed from the chi-square
        distribution with ``df`` degrees of freedom. "LRT" is an alias of
        "Chisq". "Cp" is only available for model comparisons: it adds the
        column "Cp", Mallows' Cp of each model,
        ``ssr + 2 * scale * (nobs - df_resid)``, where ``nobs`` is the number
        of observations of the largest model, and no p-value. None leaves out
        the columns of the statistic and its p-value.

        .. versionchanged:: 0.16.0

           ``test="Chisq"`` computes the chi-square statistic and its
           p-value. Before, both were 0. The sums of squares of Type II
           and III tables are computed for every ``test``. Before, they
           were 0 unless ``test`` was "F". "LRT" is an alias of "Chisq".
           ``test="Cp"`` computes Mallows' Cp of model comparisons and
           raises ValueError for the table of a single model, and None
           leaves out the columns of the statistic and its p-value. Before,
           both gave a statistic and a p-value of 0, as did any other
           value of ``test``, which now raises ValueError, or TypeError if it
           is not a string.
    typ : {1, 2, 3, "I", "II", "III"}, optional
        The type of Anova test to perform. Default is I, more see notes.
    robust : {None, "hc0", "hc1", "hc2", "hc3"}, optional
        Use heteroscedasticity-corrected coefficient covariance matrix.
        If robust covariance is desired, it is recommended to use `hc3`.
        Only Type II and III tables of a single model use it.

        .. versionchanged:: 0.16.0

           A robust covariance with a Type I table or with a model
           comparison raises NotImplementedError; it was ignored. Strings
           other than those listed raise ValueError and values that are not
           strings raise TypeError. ``robust=False`` with a Type I table or
           with a model comparison is deprecated: it gives a FutureWarning,
           is treated as None and will raise a TypeError after statsmodels
           0.18 is released.

        .. deprecated:: 0.16.0

           ``robust="nonrobust"`` with a Type I table or with a model
           comparison gives a FutureWarning and will raise a ValueError in
           statsmodels 0.18.

    effect_size : {None, "partial"}, optional
        Effect sizes to add to the table of a single model. "partial" adds the
        columns "eta_sq_partial" and "omega_sq_partial", partial eta squared
        and partial omega squared of each term, see Notes. The default None
        adds no column. Not available with `robust` or for model comparisons.

        .. versionadded:: 0.16.0

    Returns
    -------
    anova : DataFrame
        When args is a single model, return is DataFrame with columns:

        df : float64
            Degrees of freedom for model terms.
        sum_sq : float64
            Sum of squares for model terms.
        mean_sq : float64
            Sum of squares divided by the degrees of freedom.
        F : float64
            F statistic value for significance of adding model terms.
        PR(>F) : float64
            P-value for significance of adding model terms.
        eta_sq_partial : float64
            Partial eta squared, only with ``effect_size="partial"``.
        omega_sq_partial : float64
            Partial omega squared, only with ``effect_size="partial"``.

        When args is multiple models, return is DataFrame with columns:

        df_resid : float64
            Degrees of freedom of residuals in models.
        ssr : float64
            Sum of squares of residuals in models.
        df_diff : float64
            Degrees of freedom difference from previous model in args
        ss_diff : float64
            Difference in ssr from previous model in args
        F : float64
            F statistic comparing to previous model in args
        Pr(>F) : float64
            P-value for significance comparing to previous model in args

        The columns of the statistic and of its p-value are named after
        `test`, with "Chisq" for "LRT", and are left out if `test` is None. A
        model comparison with ``test="Cp"`` has the column Cp and no p-value.

    Raises
    ------
    ValueError
        If a single model with a rank-deficient design matrix is passed for
        Type II or III, or for Type I with a model other than OLS. Also raised
        if a singular OLS model's Type I decomposition disagrees with the
        fitted model's numerical rank; rescale or remove nearly collinear
        columns before fitting in this case.
        If `test` is not one of the values listed, or if it is "Cp" for the
        table of a single model.
        If `effect_size` is not "partial" or None.
    TypeError
        If `test` or `effect_size` is not a string or None.
    NotImplementedError
        If `robust` is used for a Type I table or for a model comparison, or
        if `effect_size` is used with `robust` or for a model comparison.

    Notes
    -----
    Model statistics are given in the order of args. Models must have been fit
    using the formula api.

    Type II and III tables require full column rank, as do the Type I tables
    of WLS, GLS and GLSAR models. Type I tables for OLS allow redundant
    columns, including empty interaction cells and unused factor levels.
    Each term's degrees of freedom count the new directions added to the
    span of the preceding terms. A wholly redundant term has zero degrees of
    freedom and sum of squares, and undefined mean square, statistic and
    p-value. This is a sequential test of model subspaces; it does not
    identify coefficients of aliased terms. The statistic and p-value are
    also undefined when there are no residual degrees of freedom.

    For singular OLS designs, nonzero columns are divided by their largest
    absolute value before the sequential decomposition. A new direction is
    retained if its singular value exceeds ``max(nobs, ncols) * eps`` times
    the largest singular value of the scaled full design. Near this
    numerical cutoff, degrees of freedom can depend on the order and
    conditioning of the terms. If they do not add up to the rank of the
    fitted model, ValueError is raised.

    In particular, a factor ``B`` nested within ``A`` can be specified as
    ``A/B`` with labels of ``B`` unique to each level of ``A``, including
    different numbers of nested levels. These are fixed-effects tests using
    the residual mean square as the denominator. Random-effects nested
    designs can require different error terms.

    .. versionchanged:: 0.16.0

       Type I tables of OLS models with a rank-deficient design matrix give
       each term the number of directions it adds to the preceding terms as
       its degrees of freedom. A redundant term has zero degrees of freedom
       and sum of squares. Before, redundant terms were assigned arbitrary
       sums of squares, degrees of freedom and p-values. With no residual
       degrees of freedom, the statistic and p-value are NaN.

    **Type I**: Sequential sums of squares. Each term is tested after the
    terms that precede it in the model. Consequently, the results depend
    on the order of the terms when the design is unbalanced.
    The sums of squares of WLS and GLS models are those of the whitened data,
    ``wendog`` and ``wexog``, as is the residual sum of squares ``ssr``.

    .. versionchanged:: 0.16.0

       The Type I sums of squares of WLS and GLS models are computed from the
       whitened data. Before, they were computed from the unweighted data,
       while the residual sum of squares was weighted, which gave wrong
       sums of squares, F statistics and p-values.

    **Type II**: Each term is tested after all other terms except higher-order
    terms that contain it. Thus, main effects are not adjusted for
    interactions involving them. Type II tests respect the principle of
    marginality and are generally most appropriate when interactions are
    absent or are not of primary interest.

    **Type III**: Each term is tested after all other terms in the model,
    including higher-order terms that contain it. This permits testing
    main effects in models containing interactions, but such tests can be
    difficult to interpret and may depend on the contrast coding used for
    categorical factors.

    With ``effect_size="partial"``, a term with sum of squares ``SS`` and
    ``df`` degrees of freedom has

    * partial eta squared ``SS / (SS + ssr)``,
    * partial omega squared
      ``(SS - df * mse) / (SS + (nobs - df) * mse)``,

    where ``ssr`` is the residual sum of squares, ``mse = ssr / df_resid``
    and ``nobs`` is the number of observations. A negative estimate of
    partial omega squared is reported as 0. Both are NaN in the rows of the
    intercept and of the residual, for a term without degrees of freedom and
    if the model has no residual degrees of freedom.

    See Also
    --------
    statsmodels.regression.linear_model.RegressionResults.compare_f_test
        Nested model comparrison using an F-test
    statsmodels.regression.linear_model.RegressionResults.compare_lm_test
        Nested model comparrison using an LM test

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> from statsmodels.formula.api import ols
    >>> moore = sm.datasets.get_rdataset("Moore", "carData", cache=True) # load
    >>> data = moore.data
    >>> data = data.rename(columns={"partner.status" :
    ...                             "partner_status"}) # make name pythonic
    >>> moore_lm = ols('conformity ~ C(fcategory, Sum)*C(partner_status, Sum)',
    ...                 data=data).fit()
    >>> table = sm.stats.anova_lm(moore_lm, typ=2) # Type 2 Anova DataFrame
    >>> print(table)
                                                   sum_sq    df          F    PR(>F)
    C(fcategory, Sum)                           11.614700   2.0   0.276958  0.759564
    C(partner_status, Sum)                     212.213778   1.0  10.120692  0.002874
    C(fcategory, Sum):C(partner_status, Sum)   175.488928   2.0   4.184623  0.022572
    Residual                                   817.763961  39.0        NaN       NaN

    Add partial eta squared and partial omega squared to the table:

    >>> anes = sm.datasets.anes96.load_pandas().data
    >>> anes_lm = ols("selfLR ~ C(vote, Sum) * C(educ, Sum)", data=anes).fit()
    >>> table = sm.stats.anova_lm(anes_lm, typ=2, effect_size="partial")
    >>> terms = ["C(vote, Sum)", "C(educ, Sum)", "C(vote, Sum):C(educ, Sum)"]
    >>> print(table.loc[terms, ["eta_sq_partial", "omega_sq_partial"]].round(4))
                               eta_sq_partial  omega_sq_partial
    C(vote, Sum)                       0.3638            0.3599
    C(educ, Sum)                       0.0404            0.0340
    C(vote, Sum):C(educ, Sum)          0.0285            0.0220
    """
    typ = kwargs.get("typ", 1)

    # Farm Out Single model Anova Type I, II, III, and IV ###

    if len(args) == 1:
        model = args[0]
        return anova_single(model, **kwargs)

    if typ not in [1, "I"]:
        raise ValueError(
            f"Multiple models only supported for type I. Got type {typ!s}"
        )
    # model comparisons are Type I tables, which do not use robust
    _check_robust(kwargs.get("robust", None), 1)
    if kwargs.get("effect_size", None) is not None:
        raise NotImplementedError(
            "effect_size is only available for the table of a single model, "
            "not for model comparisons. Use effect_size=None."
        )

    test = _check_test(kwargs.get("test", "F"), single=False)
    scale = kwargs.get("scale", None)
    n_models = len(args)
    pr_test = f"Pr(>{test})"
    # Mallows' Cp has no p-value
    test_columns = ["Cp"] if test == "Cp" else _test_columns(test, pr_test)
    names = ["df_resid", "ssr", "df_diff", "ss_diff", *test_columns]
    table = DataFrame(np.zeros((n_models, len(names))), columns=names)

    if not scale:  # assume biggest model is last
        scale = args[-1].scale

    table["ssr"] = [mdl.ssr for mdl in args]
    table["df_resid"] = [mdl.df_resid for mdl in args]
    table.loc[table.index[1:], "df_diff"] = -np.diff(table["df_resid"].values)
    if np.any(table["df_diff"].dropna() < 0):
        raise ValueError(
            "Models must be passed in order of increasing complexity "
            "(decreasing residual degrees of freedom). "
            "Ensure the most restricted model is passed first."
        )
    table["ss_diff"] = -table["ssr"].diff()
    if test == "F":
        table["F"] = table["ss_diff"] / table["df_diff"] / scale
        # The denominator of every F statistic is the scale of the largest
        # model, so its residual degrees of freedom are the denominator
        # degrees of freedom of all rows
        df_denom = table["df_resid"].iloc[-1]
        table[pr_test] = stats.f.sf(table["F"], table["df_diff"], df_denom)
        # for earlier scipy - stats.f.sf(np.nan, 10, 2) -> 0 not nan
        table.loc[table["F"].isna(), pr_test] = np.nan
    elif test == "Chisq":
        # the reduction of the residual sum of squares divided by the scale,
        # chi-square with df_diff degrees of freedom
        table[test] = table["ss_diff"] / scale
        table[pr_test] = stats.chi2.sf(table[test], table["df_diff"])
    elif test == "Cp":
        # Mallows' Cp, the residual sum of squares plus twice the scale
        # times the number of parameters of each model
        nobs = args[-1].nobs
        table[test] = table["ssr"] + 2 * scale * (nobs - table["df_resid"])

    return table


def _not_slice(slices, slices_to_exclude, n):
    ind = np.array([True] * n)
    for term in slices_to_exclude:
        s = slices[term]
        ind[s] = False
    return ind


def _ssr_reduced_model(y, x, term_slices, params, keys):
    """
    Residual sum of squares of OLS model excluding factors in `keys`

    Assumes x matrix is orthogonal

    Parameters
    ----------
    y : array_like
        dependent variable
    x : array_like
        independent variables
    term_slices : a dict of slices
        term_slices[key] is a boolean array specifies the parameters
        associated with the factor `key`
    params : ndarray
        OLS solution of y = x * params
    keys : keys for term_slices
        factors to be excluded

    Returns
    -------
    rss : float
        residual sum of squares
    df : int
        degrees of freedom
    """
    ind = _not_slice(term_slices, keys, x.shape[1])
    params1 = params[ind]
    ssr = np.subtract(y, x[:, ind].dot(params1))
    ssr = ssr.T.dot(ssr)
    df_resid = len(y) - len(params1)
    return ssr, df_resid


class AnovaRM:
    """
    Repeated measures Anova using least squares regression

    The full model regression residual sum of squares is
    used to compare with the reduced model for calculating the
    within-subject effect sum of squares [1]_.

    Currently, only fully balanced within-subject designs are supported.
    Calculation of between-subject effects and corrections for violation of
    sphericity are not yet implemented.

    Parameters
    ----------
    data : DataFrame
        The data for the model.
    depvar : str
        The dependent variable in `data`
    subject : str
        Specify the subject id
    within : list of str
        The within-subject factors
    between : list of str, optional
        The between-subject factors, this is not yet implemented and raises
        NotImplementedError if it is not None.
    aggregate_func : str or callable, optional
        If the data set contains more than a single observation per subject
        and cell of the specified model, this function will be used to
        aggregate the data before running the Anova. `None` (the default) will
        not perform any aggregation; 'mean' is a shortcut to
        `pandas.Series.mean`, and other strings are passed to the ``agg``
        method of the grouped data, for example 'median'.
        An exception will be raised if aggregation is required, but no
        aggregation function was specified.

    Returns
    -------
    results : AnovaResults instance

    Raises
    ------
    ValueError
        If `within` is None or empty, or if the data need to be aggregated,
        but `aggregate_func` was not specified.

    Notes
    -----
    This implementation currently only supports fully balanced designs. If the
    data contain more than one observation per subject and cell of the design,
    these observations need to be aggregated into a single observation
    before the Anova is calculated, either manually or by passing an aggregation
    function via the `aggregate_func` keyword argument.
    Note that if the input data set was not balanced before performing the
    aggregation, the implied heteroscedasticity of the data is ignored.

    .. versionchanged:: 0.16.0

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       The Anova table includes the factors whose name contains the name of the
       ``subject`` column. They were left out before.

    References
    ----------
    .. [1] Rutherford, Andrew. Anova and ANCOVA: a GLM approach. John Wiley & Sons, 2011.
    """

    def __init__(
        self, data, depvar, subject, within=None, between=None, aggregate_func=None
    ):
        data = _check_complex(data, "data")
        self.data = data
        self.depvar = depvar
        self.within = within
        if within is None or len(within) == 0:
            raise ValueError(
                "within must be a list of the within-subject factors, with at "
                "least one factor."
            )
        if "C" in within:
            raise ValueError(
                "Factor name cannot be 'C'! This is in conflict "
                "with patsy's contrast function name."
            )
        self.between = between
        if between is not None:
            raise NotImplementedError("Between subject effect not yet supported!")
        self.subject = subject

        if aggregate_func == "mean":
            self.aggregate_func = pd.Series.mean
        else:
            self.aggregate_func = aggregate_func

        if not data.equals(data.drop_duplicates(subset=[subject, *within])):
            if self.aggregate_func is not None:
                self._aggregate()
            else:
                msg = (
                    "The data set contains more than one observation per "
                    "subject and cell. Either aggregate the data manually, "
                    "or pass the `aggregate_func` parameter."
                )
                raise ValueError(msg)

        self._check_data_balanced()

    def _aggregate(self):
        self.data = self.data.groupby([self.subject, *self.within], as_index=False)[
            self.depvar
        ].agg(self.aggregate_func)

    def _check_data_balanced(self):
        """
        Raise if data is not balanced

        This raises a ValueError if the data is not balanced, and
        returns None if it is balanced.

        Return might change

        Raises
        ------
        ValueError
            If the data is not balanced.
        """
        factor_levels = 1
        for wi in self.within:
            factor_levels *= len(self.data[wi].unique())

        cell_count = {}
        for index in range(self.data.shape[0]):
            key = tuple(self.data[col].iloc[index] for col in self.within)
            if key in cell_count:
                cell_count[key] = cell_count[key] + 1
            else:
                cell_count[key] = 1
        error_message = "Data is unbalanced."
        if len(cell_count) != factor_levels:
            raise ValueError(error_message)
        count = cell_count[key]
        for cell_value in cell_count.values():
            if count != cell_value:
                raise ValueError(error_message)
        if self.data.shape[0] > count * factor_levels:
            raise ValueError(
                "There are more than 1 element in a cell! Missing factors?"
            )

    def fit(self):
        """
        Estimate the model and compute the Anova table

        Returns
        -------
        AnovaResults
            The results of the repeated measures Anova.
        """
        y = array_like(self.data[self.depvar], "depvar", dtype=np.floating)

        # Construct OLS endog and exog from string using patsy
        within = [f"C({i}, Sum)" for i in self.within]
        subject = f"C({self.subject}, Sum)"
        factors = [*within, subject]
        mgr = FormulaManager()
        x = mgr.get_matrices("*".join(factors), data=self.data, pandas=False)
        # formulaic keys the slices by Term objects, which are not found by the
        # name of an interaction such as ":".join(factors). Use the names.
        term_slices = {}
        for key, term_slice in mgr.get_term_name_slices(x).items():
            ind = np.array([False] * x.shape[1])
            ind[term_slice] = True
            term_slices[str(key)] = ind
        term_exclude = [":".join(factors)]
        ind = _not_slice(term_slices, term_exclude, x.shape[1])
        x = x[:, ind]

        # Fit OLS
        model = OLS(y, x)
        results = model.fit()
        if model.rank < x.shape[1]:
            raise ValueError("Independent variables are collinear.")
        for i in term_exclude:
            term_slices.pop(i)
        for key in term_slices:
            term_slices[key] = term_slices[key][ind]
        params = results.params
        df_resid = results.df_resid
        ssr = results.ssr

        columns = ["F Value", "Num DF", "Den DF", "Pr > F"]
        anova_table = pd.DataFrame(np.zeros((0, 4)), columns=columns)

        for key in term_slices:
            if subject not in str(key).split(":") and str(key) not in (
                "Intercept",
                "1",
            ):
                #  Independent variables are orthogonal
                ssr1, df_resid1 = _ssr_reduced_model(y, x, term_slices, params, [key])
                df1 = df_resid1 - df_resid
                msm = (ssr1 - ssr) / df1
                if str(key) == ":".join(factors[:-1]) or (
                    str(key) + ":" + subject not in term_slices
                ):
                    mse = np.divide(ssr, df_resid)
                    df2 = df_resid
                else:
                    ssr1, df_resid1 = _ssr_reduced_model(
                        y, x, term_slices, params, [str(key) + ":" + subject]
                    )
                    df2 = df_resid1 - df_resid
                    mse = (ssr1 - ssr) / df2
                F = msm / mse
                p = stats.f.sf(F, df1, df2)
                term = str(key).replace("C(", "").replace(", Sum)", "")
                anova_table.loc[term, "F Value"] = F
                anova_table.loc[term, "Num DF"] = df1
                anova_table.loc[term, "Den DF"] = df2
                anova_table.loc[term, "Pr > F"] = p

        return AnovaResults(anova_table)


class AnovaResults:
    """
    Anova results class

    Attributes
    ----------
    anova_table : DataFrame
        The Anova table.
    """

    def __init__(self, anova_table):
        self.anova_table = anova_table

    def __str__(self):
        return self.summary().__str__()

    def summary(self):
        """
        Create summary results

        Returns
        -------
        summary2.Summary
            Summary instance containing the Anova table.
        """
        summ = summary2.Summary()
        summ.add_title("Anova")
        summ.add_df(self.anova_table)

        return summ
