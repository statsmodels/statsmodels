from statsmodels.compat.python import lzip

from collections.abc import KeysView, Mapping, ValuesView
import datetime as dt
from functools import reduce
import textwrap
import warnings

import numpy as np
import pandas as pd

from statsmodels.tools._validation import (
    array_like,
    bool_like,
    dict_like,
    float_like,
    string_like,
)
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from .table import SimpleTable
from .tableformatting import fmt_latex, fmt_txt


def _names_from_view(names, name, error):
    """
    The list of the keys or values of a dict, which is deprecated

    0.15.0 used them as names. `error` is the class of the exception that
    is raised for them after statsmodels 0.18. Other input is returned
    unchanged.
    """
    if not isinstance(names, (KeysView, ValuesView)):
        return names
    warnings.warn(
        f"The keys or values of a dict as {name} are deprecated and will raise "
        f"a {error.__name__} in statsmodels 0.18. They are used as a list. "
        f"Pass list({name}).",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return list(names)


def _is_tuple_labels(names):
    """Whether names is a list or tuple of tuples of the same length"""
    return (
        isinstance(names, (list, tuple))
        and len(names) > 0
        and all(isinstance(label, tuple) for label in names)
        and len({len(label) for label in names}) == 1
    )


class Summary:
    """
    Result summary

    Construction does not take any parameters. Tables and text can be added
    with the `add_` methods.

    Attributes
    ----------
    tables : list
        List of tables added with `add_df`, `add_array` or `add_dict`.
    settings : list of dict
        Formatting settings associated with each entry in `tables`.
    extra_txt : list of str
        Extra lines that are added to the text output.
    title : str or None
        Title of the summary table. None until a title is added with
        dd_title.
    """
    def __init__(self):
        self.tables = []
        self.settings = []
        self.extra_txt = []
        self.title = None

    def __str__(self):
        return self.as_text()

    def __repr__(self):
        return str(type(self)) + '\n"""\n' + self.__str__() + '\n"""'

    def _repr_html_(self):
        """Display as HTML in IPython notebook"""
        return self.as_html()

    def _repr_latex_(self):
        """Display as LaTeX when converting IPython notebook to PDF"""
        return self.as_latex()

    def add_df(self, df, index=True, header=True, float_format="%.4f",
               align="r"):
        """
        Add the contents of a DataFrame to summary table

        Parameters
        ----------
        df : DataFrame or array_like
            The DataFrame to add to the summary table. Any other value is
            converted with `pandas.DataFrame`: a 2-D array_like is a table
            and a 1-D array_like is a single column.

            .. versionchanged:: 0.16.0

               An array_like is converted when it is added. Before, it was
               accepted here and failed when the summary was formatted.
        index : bool, optional
            Reproduce the DataFrame row labels in summary table
        header : bool, optional
            Reproduce the DataFrame column labels in summary table
        float_format : str, optional
            Formatting to float data columns

            .. versionchanged:: 0.16.0

               The format is applied to this table only. Before, the format
               of the first table added to the summary was used for every
               table.
        align : str, optional
            Data alignment (l/c/r)
        """

        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(df)

        settings = {"index": index, "header": header,
                    "float_format": float_format, "align": align}
        self.tables.append(df)
        self.settings.append(settings)

    def add_array(self, array, align="r", float_format="%.4f"):
        """
        Add the contents of a Numpy array to summary table

        Parameters
        ----------
        array : array_like
            A 2D array of values. A 1D array is a single column.
        align : str, optional
            Data alignment (l/c/r)
        float_format : str, optional
            Formatting to array if type is float
        """

        table = pd.DataFrame(array)
        self.add_df(table, index=False, header=False,
                    float_format=float_format, align=align)

    def add_dict(self, d, ncols=2, align="l", float_format="%.4f"):
        """
        Add the contents of a Dict to summary table

        Parameters
        ----------
        d : dict
            Keys and values that can be formatted with loat_format are
            formatted as floats, all others are coerced to strings with
            str(). Users are encouraged to format them before using
            add_dict.
        ncols : int, optional
            Number of columns of the output table
        align : str, optional
            Data alignment (l/c/r)
        float_format : str, optional
            Formatting to float data columns
        """

        keys = [_formatter(x, float_format) for x in d.keys()]
        vals = [_formatter(x, float_format) for x in d.values()]
        data = np.array(lzip(keys, vals))

        if data.shape[0] % ncols != 0:
            pad = ncols - (data.shape[0] % ncols)
            data = np.vstack([data, np.array(pad * [["", ""]])])

        data = np.split(data, ncols)
        data = reduce(lambda x, y: np.hstack([x, y]), data)
        self.add_array(data, align=align)

    def add_text(self, string):
        """
        Append a note to the bottom of the summary table

        Parameters
        ----------
        string : str
            The note to append.

        Notes
        -----
        In ASCII tables, the note will be wrapped to table width. Notes are
        not indented.
        """
        self.extra_txt.append(string)

    def add_title(self, title=None, results=None):
        """
        Insert a title on top of the summary table

        Parameters
        ----------
        title : str, optional
            If a string is provided, that string is printed as the title.
        results : Model results instance, optional
            If no title string is provided but a results instance is
            provided, statsmodels attempts to construct a useful title
            automatically.
        """
        if isinstance(title, str):
            self.title = title
        elif results is not None:
            model = results.model.__class__.__name__
            if model in _model_types:
                model = _model_types[model]
            self.title = "Results: " + model
        else:
            self.title = ""

    def add_base(self, results, alpha=0.05, float_format="%.4f", title=None,
                 xname=None, yname=None):
        """
        Try to construct a basic summary instance

        Parameters
        ----------
        results : Model results instance
            The result instance to summarize.
        alpha : float, optional
            Significance level for the confidence intervals.
        float_format : str, optional
            Float formatting for summary of parameters.
        title : str, optional
            Title of the summary table.
        xname : list of str, optional
            Names of the independent variables. Must have length equal to
            the number of parameters.
        yname : str, optional
            Name of the dependent variable.
        """

        param = summary_params(results, alpha=alpha, use_t=results.use_t)
        info = summary_model(results)
        if xname is not None:
            param.index = xname
        if yname is not None:
            info["Dependent Variable:"] = yname
        self.add_dict(info, align="l")
        self.add_df(param, float_format=float_format)
        self.add_title(title=title, results=results)

    def as_text(self):
        """Generate ASCII summary table"""

        tables = self.tables
        settings = self.settings
        title = self.title
        extra_txt = self.extra_txt

        pad_col, pad_index, widest = _measure_tables(tables, settings)

        rule_equal = widest * "="

        simple_tables = _simple_tables(tables, settings, pad_col, pad_index)
        tab = [x.as_text() for x in simple_tables]

        tab = "\n".join(tab)
        tab = tab.split("\n")
        tab[0] = rule_equal
        tab.append(rule_equal)
        tab = "\n".join(tab)

        if title is not None:
            if len(title) < widest:
                title = " " * int(widest / 2 - len(title) / 2) + title
        else:
            title = ""

        txt = [textwrap.wrap(x, widest) for x in extra_txt]
        txt = ["\n".join(x) for x in txt]
        txt = "\n".join(txt)

        out = f"{title}\n{tab}\n{txt}"

        return out

    def as_html(self):
        """Generate HTML summary table"""

        tables = self.tables
        settings = self.settings

        simple_tables = _simple_tables(tables, settings)
        tab = [x.as_html() for x in simple_tables]
        tab = "\n".join(tab)

        temp_txt = [st.replace("\n", "<br/>\n")for st in self.extra_txt]
        txt = "<br/>\n".join(temp_txt)

        out = f"{tab}<br/>\n{txt}"

        return out

    def as_latex(self, label=""):
        """
        Generate LaTeX summary table

        Parameters
        ----------
        label : str, optional
            Label of the summary table that can be referenced
            in a latex document.
        """
        tables = self.tables
        settings = self.settings
        title = self.title

        if title is not None:
            title = "\\caption{" + title + "}"
        else:
            title = "\\caption{}"

        label = "\\label{" + label + "}"

        simple_tables = _simple_tables(tables, settings)
        tab = [x.as_latex_tabular() for x in simple_tables]
        tab = "\n\n".join(tab)

        non_captioned = "\\begin{table}", title, label, tab, "\\end{table}"
        non_captioned = "\n".join(non_captioned)

        txt = " \\newline \n".join(self.extra_txt)
        out = non_captioned + "\n\\bigskip\n" + txt

        return out


def _measure_tables(tables, settings):
    """
    Compare width of ascii tables in a list and calculate padding values

    We add space to each col_sep to get us as close as possible to the
    width of the largest table. Then, we add a few spaces to the first
    column to pad the rest.

    Parameters
    ----------
    tables : list of DataFrame
        The tables that will be rendered.
    settings : list of dict
        Formatting settings associated with each entry in `tables`.

    Returns
    -------
    pad_sep : list of int
        Padding to add to the column separator of each table.
    pad_index : list of int
        Padding to add to the index column of each table.
    max_length : int
        The width, in characters, of the widest table.
    """

    simple_tables = _simple_tables(tables, settings)
    tab = [x.as_text() for x in simple_tables]

    length = [len(x.splitlines()[0]) for x in tab]
    len_max = max(length)
    pad_sep = []
    pad_index = []

    for i in range(len(tab)):
        nsep = max(tables[i].shape[1] - 1, 1)
        pad = int((len_max - length[i]) / nsep)
        pad_sep.append(pad)
        len_new = length[i] + nsep * pad
        pad_index.append(len_max - len_new)

    return pad_sep, pad_index, max(length)


# Useful stuff  # TODO: be more specific
_model_types = {"OLS": "Ordinary least squares",
                "GLS": "Generalized least squares",
                "GLSAR": "Generalized least squares with AR(p)",
                "WLS": "Weighted least squares",
                "RLM": "Robust linear model",
                "NBin": "Negative binomial model",
                "GLM": "Generalized linear model"
                }


def _offset_exposure_items(model):
    """
    Labels and names of the offset and exposure of a model

    Parameters
    ----------
    model : Model
        The model. Only GLM, the discrete models and their subclasses keep the
        names.

    Returns
    -------
    list of tuple
        A tuple (label, name) for each of offset and exposure that was given
        to the model, empty if there was none.
    """
    items = []
    for key in ["offset", "exposure"]:
        if getattr(model, f"_has_{key}", False):
            name = getattr(model, f"{key}_name")
            # None for example in models pickled by statsmodels 0.14
            items.append((f"{key.capitalize()}:", key if name is None else str(name)))
    return items


def summary_model(results):
    """
    Create a dict with information about the model

    Parameters
    ----------
    results : Model results instance
        The result instance to summarize.

    Returns
    -------
    dict
        Dictionary of model information, such as the model class, the
        dependent variable and the number of observations. Keys that
        cannot be constructed for the given results instance (for example
        because the underlying attribute does not exist) are omitted.

    Notes
    -----
    .. versionchanged:: 0.16.0

       "Df Model:" and "Df Residuals:" show degrees of freedom that are not
       integers, such as the effective degrees of freedom of a penalized
       model, with two decimals, as ``summary`` does. Before, they were
       truncated to an integer.
    """
    # summary imports this module
    from statsmodels.iolib.summary import d_or_f

    def time_now(*args, **kwds):
        now = dt.datetime.now()
        return now.strftime("%Y-%m-%d %H:%M")

    info = {}
    info["Model:"] = lambda x: x.model.__class__.__name__
    info["Model Family:"] = lambda x: x.family.__class__.__name__
    info["Link Function:"] = lambda x: x.family.link.__class__.__name__
    info["Dependent Variable:"] = lambda x: x.model.endog_names
    for label, name in _offset_exposure_items(results.model):
        info[label] = lambda x, name=name: name
    info["Date:"] = time_now
    info["No. Observations:"] = lambda x: f"{int(x.nobs):#6d}"
    info["Df Model:"] = lambda x: d_or_f(x.df_model)
    info["Df Residuals:"] = lambda x: d_or_f(x.df_resid)
    info["Converged:"] = lambda x: x.mle_retvals["converged"]
    info["No. Iterations:"] = lambda x: x.mle_retvals["iterations"]
    info["Method:"] = lambda x: x.method
    info["Norm:"] = lambda x: x.fit_options["norm"]
    info["Scale Est.:"] = lambda x: x.fit_options["scale_est"]
    info["Cov. Type:"] = lambda x: x.fit_options["cov"]

    rsquared_type = "" if results.k_constant else " (uncentered)"
    info["R-squared" + rsquared_type + ":"] = lambda x: f"{x.rsquared:#8.3f}"
    info["Adj. R-squared" + rsquared_type + ":"] = lambda x: f"{x.rsquared_adj:#8.3f}"
    info["Pseudo R-squared:"] = lambda x: f"{x.prsquared:#8.3f}"
    info["AIC:"] = lambda x: f"{x.aic:8.4f}"
    info["BIC:"] = lambda x: f"{x.bic:8.4f}"
    info["Log-Likelihood:"] = lambda x: f"{x.llf:#8.5g}"
    info["LL-Null:"] = lambda x: f"{x.llnull:#8.5g}"
    info["LLR p-value:"] = lambda x: f"{x.llr_pvalue:#8.5g}"
    info["Deviance:"] = lambda x: f"{x.deviance:#8.5g}"
    info["Pearson chi2:"] = lambda x: f"{x.pearson_chi2:#6.3g}"
    info["F-statistic:"] = lambda x: f"{x.fvalue:#8.4g}"
    info["Prob (F-statistic):"] = lambda x: f"{x.f_pvalue:#6.3g}"
    info["Scale:"] = lambda x: f"{x.scale:#8.5g}"
    out = {}
    for key, func in info.items():
        try:
            out[key] = func(results)
        except (AttributeError, KeyError, NotImplementedError):
            # NOTE: some models do not have loglike defined (RLM),
            #   so raise NotImplementedError
            pass
    return out


class _Unused:
    """Default of an argument that is deprecated and has no effect"""

    def __repr__(self):
        return "<unused>"


_UNUSED = _Unused()


def summary_params(results, yname=_UNUSED, xname=None, alpha=.05, use_t=True,
                   skip_header=_UNUSED, float_format=_UNUSED):
    """
    Create a summary table of parameters from results instance

    Parameters
    ----------
    results : results instance
        some required information is directly taken from the result
        instance. May also be a tuple of
        (results, params, bse, tvalues, pvalues, conf_int) for
        multivariate endog.
    yname : str, optional
        Not used.

        .. deprecated:: 0.16.0

           yname has no effect and will be removed after statsmodels 0.18
           is released.
    xname : array_like of str, optional
        optional names for the exogenous variables, default is the names
        of the parameters of the model. An empty xname is the same as None.

        .. versionchanged:: 0.16.0

           An ndarray or an Index is accepted, as well as a list.

        .. deprecated:: 0.16.0

           Tuples, and the keys or values of a dict, give a ``FutureWarning``
           and will raise a ``ValueError`` in statsmodels 0.18.
    alpha : float, optional
        significance level for the confidence intervals, in (0, 1)

        .. versionchanged:: 0.16.0

           An alpha outside (0, 1) is deprecated and will raise a
           ValueError after statsmodels 0.18 is released.
    use_t : bool, optional
        indicator whether the p-values are based on the Student-t
        distribution (if True) or on the normal distribution (if False)
    skip_header : bool, optional
        Not used. The returned DataFrame always has the column labels.

        .. deprecated:: 0.16.0

           skip_header has no effect and will be removed after statsmodels
           0.18 is released.
    float_format : str, optional
        Not used. The values in the returned DataFrame are not formatted.

        .. deprecated:: 0.16.0

           float_format has no effect and will be removed after statsmodels
           0.18 is released.

    Returns
    -------
    params_table : DataFrame
        DataFrame with the coefficient, standard error, test statistic,
        p-value and confidence interval columns.
    """

    for name, value in (("yname", yname), ("skip_header", skip_header),
                        ("float_format", float_format)):
        if value is not _UNUSED:
            warnings.warn(
                f"The argument {name} of summary_params has no effect. It is "
                "deprecated and will be removed after statsmodels 0.18 is "
                "released.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
    alpha = float_like(alpha, "alpha")
    use_t = bool_like(use_t, "use_t")
    if not 0 < alpha < 1:
        warnings.warn(
            f"alpha must be in the interval (0, 1), got {alpha}. This will "
            "raise a ValueError after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    xname = _names_from_view(xname, "xname", ValueError)
    if _is_tuple_labels(xname):
        warnings.warn(
            "Tuples as xname are deprecated and will raise a ValueError in "
            "statsmodels 0.18. They are the labels of a MultiIndex. Pass str "
            "names, or set the index of the returned table.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        xname = pd.MultiIndex.from_tuples(xname)
    else:
        xname = array_like(xname, "xname", dtype=None, ndim=1, optional=True)

    if isinstance(results, tuple):
        results, params, bse, tvalues, pvalues, conf_int = results
    else:
        params = results.params
        bse = results.bse
        tvalues = results.tvalues
        pvalues = results.pvalues
        conf_int = results.conf_int(alpha)

    data = np.array([params, bse, tvalues, pvalues]).T
    data = np.hstack([data, conf_int])
    data = pd.DataFrame(data)

    if use_t:
        data.columns = ["Coef.", "Std.Err.", "t", "P>|t|",
                        "[" + str(alpha / 2), str(1 - alpha / 2) + "]"]
    else:
        data.columns = ["Coef.", "Std.Err.", "z", "P>|z|",
                        "[" + str(alpha / 2), str(1 - alpha / 2) + "]"]

    if xname is None or xname.shape[0] == 0:
        try:
            data.index = results.model.data.param_names
        except AttributeError:
            data.index = results.model.exog_names
    else:
        data.index = xname

    return data


def _equation_params(result):
    """
    Parameter table of each equation of a multinomial model

    Parameters
    ----------
    result : MultinomialResults
        The result instance to summarize.

    Returns
    -------
    dict
        The DataFrame of ``summary_params`` for each equation. The keys are
        the names of the equations, as in ``summary2`` of the results.
    """
    result = getattr(result, "_results", result)
    conf_int = result.conf_int()
    _, names = result._get_endog_name(None, None)
    return {
        name: summary_params((result, result.params[:, i], result.bse[:, i],
                              result.tvalues[:, i], result.pvalues[:, i],
                              conf_int[i]))
        for i, name in enumerate(names)
    }


_PAREN_OPTIONS = ("se", "t", "z", "stat", "p")
_FLOAT_FORMAT_KEYS = ("coeff", "parentheses", "r2", "N")


def _resolve_parentheses(parentheses, results=None):
    """
    Resolve parentheses parameter to (stat_col_index, footnote_label).
    """
    parentheses = string_like(
        parentheses,
        "parentheses",
        optional=True,
        options=_PAREN_OPTIONS,
    )
    if parentheses is None:
        return None, None
    if parentheses == "se":
        return 1, "Standard errors in parentheses."
    if parentheses == "p":
        return 3, "p-values in parentheses."

    use_t_vals = (
        {getattr(res, "use_t", None) for res in results}
        if results is not None
        else set()
    )
    if parentheses == "t":
        if False in use_t_vals:
            raise ValueError(
                "parentheses='t' cannot be used with results where use_t is "
                "False; use 'z' or 'stat'."
            )
        return 2, "t-statistics in parentheses."
    if parentheses == "z":
        if True in use_t_vals:
            raise ValueError(
                "parentheses='z' cannot be used with results where use_t is "
                "True; use 't' or 'stat'."
            )
        return 2, "z-statistics in parentheses."
    if use_t_vals == {True}:
        return 2, "t-statistics in parentheses."
    if use_t_vals == {False}:
        return 2, "z-statistics in parentheses."
    return 2, "Test statistics in parentheses."


def _validate_format_string(fmt, name, sample=1.0):
    """Validate a printf-style format string."""
    fmt = string_like(fmt, name, lower=False)
    try:
        fmt % sample
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid format string for {name}: {fmt!r}") from exc
    return fmt


def _parse_float_format(float_format):
    """
    Parse float_format into a dictionary of validated format strings.
    """
    if isinstance(float_format, Mapping):
        float_format = dict_like(float_format, "float_format")
        unknown = set(float_format) - set(_FLOAT_FORMAT_KEYS)
        if unknown:
            unknown_str = ", ".join(repr(k) for k in sorted(unknown, key=str))
            valid_str = ", ".join(repr(k) for k in _FLOAT_FORMAT_KEYS)
            raise ValueError(
                f"Unknown float_format key(s): {unknown_str}. "
                f"Valid keys are: {valid_str}."
            )
        return {
            "coeff": _validate_format_string(
                float_format.get("coeff", "%.4f"), "float_format['coeff']"
            ),
            "parentheses": _validate_format_string(
                float_format.get("parentheses", "%.4f"),
                "float_format['parentheses']",
            ),
            "r2": _validate_format_string(
                float_format.get("r2", "%.4f"), "float_format['r2']"
            ),
            "N": _validate_format_string(
                float_format.get("N", "%d"), "float_format['N']", sample=1
            ),
        }
    fmt = _validate_format_string(float_format, "float_format")
    return {
        "coeff": fmt,
        "parentheses": fmt,
        "r2": fmt,
        "N": "%d",
    }


# Vertical summary instance for multiple models
def _col_params(result, float_format="%.4f", stars=True, include_r2=False,
                include_adj_r2=None, parentheses="se", table=None):
    """
    Stack coefficients and standard errors (or other statistics) in single column

    Parameters
    ----------
    result : Model results instance
        The result instance to summarize.
    float_format : str or dict, optional
        Formatting to apply to coefficients, parentheses, and R-squared.
    stars : bool, optional
        If True, append significance stars to the coefficients.
    include_r2 : bool, optional
        If True, include R-squared in the column.
    include_adj_r2 : bool or None, optional
        If True, include adjusted R-squared. If None, follows include_r2.
    parentheses : {"se", "t", "z", "stat", "p"} or None, optional
        Statistic to display in parentheses beneath coefficients.
    table : DataFrame, optional
        The parameter table, default is that of ``summary_params``.

    Returns
    -------
    DataFrame
        DataFrame with coefficients and statistics stacked into a single
        index. It has one column, or one for each equation of a multinomial
        model.
    """
    fmts = _parse_float_format(float_format)
    stat_idx, _ = _resolve_parentheses(parentheses, results=(result,))
    include_r2 = bool_like(include_r2, "include_r2")
    include_adj_r2 = bool_like(
        include_adj_r2, "include_adj_r2", optional=True, strict=True
    )

    if table is None and hasattr(result.model, "_ynames_map"):
        cols = {
            name: _col_params(
                result,
                float_format,
                stars,
                include_r2=include_r2,
                include_adj_r2=include_adj_r2,
                parentheses=parentheses,
                table=eq,
            ).iloc[:, 0]
            for name, eq in _equation_params(result).items()
        }
        return pd.concat(cols, axis=1)

    # Extract parameters
    res = summary_params(result) if table is None else table

    star_idx_10 = res.iloc[:, 3] < .1
    star_idx_05 = res.iloc[:, 3] < .05
    star_idx_01 = res.iloc[:, 3] < .01

    formatted_coef = res.iloc[:, 0].apply(lambda x: fmts["coeff"] % x)
    if stars:
        formatted_coef.loc[star_idx_10] = formatted_coef.loc[star_idx_10] + "*"
        formatted_coef.loc[star_idx_05] = formatted_coef.loc[star_idx_05] + "*"
        formatted_coef.loc[star_idx_01] = formatted_coef.loc[star_idx_01] + "*"

    if stat_idx is not None:
        formatted_stat = res.iloc[:, stat_idx].apply(lambda x: fmts["parentheses"] % x)
        formatted_stat = "(" + formatted_stat + ")"
        col_data = {
            res.columns[0]: formatted_coef,
            res.columns[stat_idx]: formatted_stat,
        }
    else:
        col_data = {
            res.columns[0]: formatted_coef,
        }

    res_df = pd.DataFrame(col_data, index=res.index)
    res_stacked = res_df.stack(future_stack=True)

    # Add R-squared
    r2_dict = {}
    if include_r2:
        r2_dict[("R-squared", "")] = getattr(result, "rsquared", np.nan)
    add_adj = include_adj_r2 if include_adj_r2 is not None else include_r2
    if add_adj:
        r2_dict[("R-squared Adj.", "")] = getattr(result, "rsquared_adj", np.nan)

    if r2_dict:
        r2 = pd.Series(r2_dict)
        if r2.notna().any():
            r2 = r2.apply(lambda x: fmts["r2"] % x if pd.notna(x) else "")
            res_stacked = pd.concat([res_stacked, r2], axis=0)

    res_out = pd.DataFrame(res_stacked)
    res_out.columns = [str(result.model.endog_names)]
    return res_out


def _col_info(result, info_dict=None):
    """
    Stack model info in a column

    Parameters
    ----------
    result : Model results instance
        The result instance to summarize.
    info_dict : dict, optional
        Dict of functions to be applied to `result` to retrieve model
        info, keyed by the label to use for each row. If None, an empty
        dict is used and no rows are added.

    Returns
    -------
    DataFrame
        Single-column DataFrame with the computed model info.
    """

    if info_dict is None:
        info_dict = {}
    out = []
    index = []
    for i in info_dict:
        if isinstance(info_dict[i], dict):
            # this is a specific model info_dict, but not for this result...
            continue
        try:
            out.append(info_dict[i](result))
        except AttributeError:
            out.append("")
        index.append(i)
    out = pd.DataFrame({str(result.model.endog_names): out}, index=index)
    return out


def _make_unique(list_of_names):
    """
    Ensure a list of names contains no duplicates

    Parameters
    ----------
    list_of_names : list of str
        The candidate names.

    Returns
    -------
    list of str
        `list_of_names` unchanged if all entries are already unique.
        Otherwise, a list of the same length where repeated names have
        had roman-numeral-like "I" suffixes appended to disambiguate them
        (pandas does not allow duplicate column names when merging).
    """
    if len(set(list_of_names)) == len(list_of_names):
        return list_of_names
    # pandas does not like it if multiple columns have the same names
    from collections import defaultdict
    name_counter = defaultdict(str)
    header = []
    for _name in list_of_names:
        name_counter[_name] += "I"
        header.append(_name + " " + name_counter[_name])
    return header


def _name_list(names, name):
    """Convert a name, a sequence of names or None to a list"""
    if names is None:
        return []
    if np.ndim(names) == 0 and not names:
        # 0, False, "" and {} were treated as no names
        warnings.warn(
            f"{name}={names!r} is not a sequence of names. It is treated as "
            f"no names for now and this will raise a TypeError after "
            f"statsmodels 0.18 is released. Use None or an empty list.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return []
    # a str is one name: array_like makes it a 1-element array
    return array_like(names, name, dtype=object, ndim=1).tolist()


def summary_col(results, float_format="%.4f", model_names=(), stars=False,
                info_dict=None, regressor_order=(), drop_omitted=False,
                include_r2=True, fixed_effects=None, fe_present="Yes",
                fe_absent="", include_adj_r2=None, include_n=False,
                parentheses="se"):
    """
    Summarize multiple results instances side-by-side.

    Display coefficients, parenthetical statistics, goodness-of-fit measures,
    and optional model information for one or more fitted models in a single
    table.

    Parameters
    ----------
    results : statsmodels results instance or sequence of result instances
        The results to summarize side-by-side. Must not be empty.

        .. versionchanged:: 0.16.0

           A tuple, an array or any other sequence of results is accepted,
           as well as a list.

        .. versionchanged:: 0.16.0

           Results of MNLogit and ConditionalMNLogit are supported. They have
           one column for each category of endog except the reference
           category, for example "y=1" and "y=2".
    float_format : str or dict, optional
        Float format for coefficients, statistics, and model metrics. If a
        str, it is used for all floating-point values (default is ``'%.4f'``).
        If a dict, individual formats may be provided with keys ``'coeff'``,
        ``'parentheses'``, ``'r2'``, and ``'N'`` (defaulting to ``'%.4f'`` for
        floating-point keys and ``'%d'`` for ``'N'``).

        .. versionchanged:: 0.16.0

           Accepts a dict mapping metric keys to format strings.
    model_names : sequence of str, optional
        Must have same length as the number of results. If the names are not
        unique, a roman number will be appended to all model names. The
        category is appended to the name of a multinomial model.

        .. deprecated:: 0.16.0

           Unique tuples of the same length, for models with 1-d `params`,
           give a ``FutureWarning`` and will raise a ``ValueError`` in
           statsmodels 0.18.
    stars : bool, optional
        Print significance stars.
    info_dict : dict, optional
        Dict of functions to be applied to results instances to retrieve
        model info. To use specific information for different models, add a
        (nested) info_dict with model name as the key.
        Example: ``info_dict = {"N": lambda x: x.nobs, "R2": ...,
        "OLS": {"R2": ...}}`` would only show ``R2`` for OLS regression models,
        but additionally ``N`` for all other results.
        Default is None (use the info_dict specified in
        ``result.default_model_infos``, if this property exists).
    regressor_order : sequence of str, optional
        List of names of the regressors in the desired order. All regressors
        not specified will be appended to the end of the list.
    drop_omitted : bool, optional
        Drops regressors that are not specified in ``regressor_order``. If
        False, regressors not specified will be appended to end of the list.
        If True, only regressors in ``regressor_order`` will be included.
    include_r2 : bool, optional
        Includes R2 in the summary table. When ``include_adj_r2`` is None,
        adjusted R2 is also included. Default is True.
    fixed_effects : str or sequence of str, optional
        List of categorical variables for which to indicate presence of
        fixed effects. A str is one variable, not a sequence of characters.
    fe_present : str, optional
        String to indicate the presence of fixed effects. Default is "Yes".
    fe_absent : str, optional
        String to indicate the absence of fixed effects. Default is empty
        string.
    include_adj_r2 : bool or None, optional
        Includes adjusted R2 in the summary table. If None (default),
        follows ``include_r2``.

        .. versionadded:: 0.16.0
    include_n : bool, optional
        Includes the number of observations (N) in the summary table.
        Default is False.

        .. versionadded:: 0.16.0
    parentheses : {"se", "t", "z", "stat", "p"} or None, optional
        Statistic to display in parentheses beneath coefficients.

        - ``'se'`` : standard errors (default).
        - ``'t'`` : t-statistics (requires ``use_t=True`` on all results).
        - ``'z'`` : z-statistics (requires ``use_t=False`` on all results).
        - ``'stat'`` : test statistics (label inferred from
          ``result.use_t``).
        - ``'p'`` : p-values.
        - ``None`` : omit the parenthetical row and footnote.

        .. versionadded:: 0.16.0

    Returns
    -------
    Summary
        Summary instance containing a single table with the coefficients
        and statistics of all results, side-by-side.

    Raises
    ------
    TypeError
        If ``float_format`` is not a str or dict, if ``parentheses`` is not
        a str or None, or if boolean flags are not bool-like.
    ValueError
        If ``results`` is empty, ``model_names`` has fewer names than
        ``results``, ``float_format`` contains unknown keys or invalid format
        strings, or ``parentheses`` is not a supported option or conflicts
        with ``result.use_t``.

    Examples
    --------
    >>> from statsmodels.datasets.longley import load_pandas
    >>> from statsmodels.iolib.summary2 import summary_col
    >>> from statsmodels.regression.linear_model import OLS
    >>> from statsmodels.tools.tools import add_constant
    >>> data = load_pandas()
    >>> mod1 = OLS(data.endog, add_constant(data.exog[["GNP"]])).fit()
    >>> mod2 = OLS(data.endog, add_constant(data.exog[["GNP", "POP"]])).fit()
    >>> table = summary_col(
    ...     [mod1, mod2],
    ...     stars=True,
    ...     parentheses="t",
    ...     float_format={
    ...         "coeff": "%.2f",
    ...         "parentheses": "%.2f",
    ...         "r2": "%.3f",
    ...         "N": "%d",
    ...     },
    ...     include_n=True,
    ... )
    >>> print(table)  # doctest: +NORMALIZE_WHITESPACE
    ======================================
                     TOTEMP I   TOTEMP II
    --------------------------------------
    const          51843.59*** 88938.80***
                   (76.09)     (6.45)
    GNP            0.03***     0.06***
                   (20.37)     (5.93)
    POP                        -0.41**
                               (-2.69)
    R-squared      0.967       0.979
    R-squared Adj. 0.965       0.976
    N              16          16
    ======================================
    t-statistics in parentheses.
    * p<.1, ** p<.05, ***p<.01
    """

    if hasattr(results, "params") or not hasattr(results, "__iter__"):
        results = [results]
    else:
        results = list(results)
    if not results:
        raise ValueError("results must contain at least one results instance")
    fmts = _parse_float_format(float_format)
    stars = bool_like(stars, "stars")
    drop_omitted = bool_like(drop_omitted, "drop_omitted")
    include_r2 = bool_like(include_r2, "include_r2")
    include_adj_r2 = bool_like(
        include_adj_r2, "include_adj_r2", optional=True, strict=True
    )
    include_n = bool_like(include_n, "include_n", strict=True)
    if info_dict is not None and not isinstance(info_dict, Mapping):
        if (np.ndim(info_dict) == 0 and not info_dict) or not np.size(info_dict):
            # 0, False, "", [] and () were treated as no info_dict
            warnings.warn(
                f"info_dict={info_dict!r} is not a dict. It is treated as "
                "None for now and this will raise a TypeError after "
                "statsmodels 0.18 is released. Use None or an empty dict.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            info_dict = None
    info_dict = dict_like(info_dict, "info_dict", optional=True)
    regressor_order = _name_list(regressor_order, "regressor_order")
    fixed_effects = [
        string_like(fe, "fixed_effects", lower=False)
        for fe in _name_list(fixed_effects, "fixed_effects")
    ]
    # Unique tuples were column labels, if each model has one column
    if (
        _is_tuple_labels(model_names)
        and len(set(model_names)) == len(model_names)
        and all(np.ndim(result.params) == 1 for result in results)
    ):
        warnings.warn(
            "Tuples as model_names are deprecated and will raise a ValueError "
            "in statsmodels 0.18. They are the labels of MultiIndex columns. "
            "Pass str names, or set the columns of the returned table.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        model_names = list(model_names)
    else:
        model_names = _name_list(model_names, "model_names")
    if model_names and len(model_names) < len(results):
        raise ValueError(
            f"model_names has {len(model_names)} names for "
            f"{len(results)} results"
        )
    if len(model_names) > len(results):
        warnings.warn(
            "model_names has more names than there are results. The extra "
            "names are ignored for now and this will raise a ValueError "
            "after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    stat_idx, paren_label = _resolve_parentheses(parentheses, results=results)

    cols = [_col_params(x, stars=stars, float_format=float_format,
                        include_r2=include_r2, include_adj_r2=include_adj_r2,
                        parentheses=parentheses) for x in results]

    # multinomial models have one column for each equation
    n_cols = [x.shape[1] for x in cols]

    # Unique column names (pandas has problems merging otherwise)
    if model_names:
        colnames = []
        for name, x in zip(model_names, cols, strict=False):
            colnames += ([name] if x.shape[1] == 1
                         else [f"{name} {eq}" for eq in x.columns])
        # extra names count when the names are made unique
        colnames = _make_unique(colnames + model_names[len(cols):])
    else:
        colnames = _make_unique([name for x in cols for name in x.columns])
    names = iter(colnames)
    for x in cols:
        x.columns = [next(names) for _ in x.columns]

    def merg(x, y):
        return x.merge(y, how="outer", right_index=True, left_index=True)

    # Changes due to how pandas 2.2.0 handles merge
    index = list(cols[0].index)
    for col in cols[1:]:
        for key in col.index:
            if key not in index:
                index.append(key)
    for special in (("R-squared", ""), ("R-squared Adj.", "")):
        if special in index:
            index.remove(special)
            index.insert(len(index), special)

    summ = reduce(merg, cols)
    summ = summ.reindex(index)

    if regressor_order:
        is_param = summ.index.get_level_values(1) != ""
        varnames = summ.index.get_level_values(0)[is_param].tolist()
        vc = pd.Series(varnames).value_counts()
        expected_count = 2 if stat_idx is not None else 1
        varnames = vc.loc[vc == expected_count].index.tolist()
        ordered = [x for x in regressor_order if x in varnames]
        unordered = [x for x in varnames if x not in regressor_order]
        new_order = ordered + unordered
        other = [x for x in summ.index.get_level_values(0)
                 if x not in new_order]
        new_order += other
        if drop_omitted:
            for uo in unordered:
                new_order.remove(uo)
        summ = summ.reindex(new_order, level=0)

    if stat_idx is not None:
        idx = []
        index = summ.index.get_level_values(0)
        for i in range(0, index.shape[0], 2):
            idx.append(index[i])
            if (i + 1) < index.shape[0]:
                if index[i] == index[i + 1]:
                    idx.append("")
                else:
                    idx.append(index[i + 1])
        summ.index = idx
    else:
        summ.index = summ.index.get_level_values(0)

    # add fixed effects info.  The fixed-effects indicator rows belong
    # with the parameters and are placed before the other model info
    # rows (gh-9282), so they are built separately from info_dict.
    fe_dict = {}
    if fixed_effects:
        for fe in fixed_effects:
            fe_dict[fe + " FE"] = (
                lambda x, fe=fe, fe_present=fe_present, fe_absent=fe_absent:
                    fe_present
                    if any((f"C({fe})" in param) for param in x.params.index)
                    else fe_absent
                )

    # the model info is the same for all equations of a model
    repeats = np.repeat(np.arange(len(results)), n_cols)

    def _build_info_table(row_dict):
        info_cols = [_col_info(x, row_dict) for x in results]
        for df, name in zip(
            info_cols,
            _make_unique([df.columns[0] for df in info_cols]),
            strict=True,
        ):
            df.columns = [name]
        return reduce(merg, info_cols).iloc[:, repeats]

    # add infos about the models.
    if info_dict:
        cols = [_col_info(x, info_dict.get(x.model.__class__.__name__,
                                           info_dict)) for x in results]
    elif not fixed_effects:
        cols = [_col_info(x, getattr(x, "default_model_infos", None)) for x in
                results]
    else:
        # fixed_effects without info_dict: no user info rows are added,
        # matching the historical output of this combination
        cols = [_col_info(x, {}) for x in results]
    # use unique column names, otherwise the merge will not succeed
    for df, name in zip(cols, _make_unique([df.columns[0] for df in cols]), strict=True):
        df.columns = [name]

    info = reduce(merg, cols).iloc[:, repeats]

    if include_n:
        n_fmt = fmts["N"]

        def _get_n(res):
            nobs = getattr(res, "nobs", None)
            if nobs is None:
                return ""
            try:
                nobs_int = int(nobs)
            except (ValueError, TypeError):
                return str(nobs)
            return n_fmt % nobs_int

        n_info = _build_info_table({"N": _get_n})
        if "N" in info.index:
            row = info.loc["N"].to_numpy()
            n_row = n_info.loc["N"].to_numpy()
            info.loc["N"] = np.where(pd.isna(row), n_row, row)
        else:
            info = pd.DataFrame(
                np.vstack([n_info, info]),
                index=n_info.index.tolist() + info.index.tolist(),
                columns=info.columns,
            )

    if fe_dict:
        fe_info = _build_info_table(fe_dict)

        # the R-squared rows end the params block; place them after the
        # fixed-effects indicators and before the other model info rows
        r_squared_rows = [ix for ix in summ.index if "R-squared" in str(ix)]
        r_squared_section = summ.loc[r_squared_rows]
        summ = summ.drop(index=r_squared_rows)

        dat = pd.DataFrame(np.vstack([summ, fe_info, r_squared_section, info]))
        dat.index = pd.Index(summ.index.tolist() + fe_info.index.tolist()
                             + r_squared_section.index.tolist()
                             + info.index.tolist())
    else:
        dat = pd.DataFrame(np.vstack([summ, info]))  # pd.concat better, but error
        dat.index = pd.Index(summ.index.tolist() + info.index.tolist())
    dat.columns = summ.columns
    summ = dat

    summ = summ.fillna("")

    # fixed effects processing: drop the C(fe) coefficient rows, the
    # fixed-effects indicator rows convey their presence
    if fixed_effects:
        index_series = pd.Series(summ.index, index=summ.index)
        skip_flag = index_series.apply(
            lambda x: any((f"C({fe})" in str(x)) for fe in fixed_effects)
            )
        if stat_idx is not None:
            skip_next_flag = skip_flag.shift(fill_value=False)
            final_skip = skip_flag | skip_next_flag
        else:
            final_skip = skip_flag
        summ = summ[~final_skip]

    smry = Summary()
    smry.add_df(summ, header=True, align="l")
    if paren_label:
        smry.add_text(paren_label)
    if stars:
        smry.add_text("* p<.1, ** p<.05, ***p<.01")

    return smry


def _formatter(element, float_format="%.4f"):
    """
    Format a single element as a string

    Parameters
    ----------
    element : object
        The value to format. Formatted as a float if possible, otherwise
        converted to a string. Booleans and integers are never formatted as
        floats.
    float_format : str, optional
        The format string to apply if `element` can be formatted as a
        float.

    Returns
    -------
    str
        The formatted, whitespace-stripped value.
    """
    if isinstance(element, (bool, np.bool_)):
        # a float format would show True as 1.0000
        return str(element)
    if isinstance(element, (int, np.integer)):
        # a float format would show 5 as 5.0000
        return str(int(element))
    try:
        out = float_format % element
    except (ValueError, TypeError):
        out = str(element)
    return out.strip()


def _df_to_simpletable(df, align="r", float_format="%.4f", header=True,
                       index=True, table_dec_above="-", table_dec_below=None,
                       header_dec_below="-", pad_col=0, pad_index=0):
    """
    Convert a DataFrame to a SimpleTable

    Parameters
    ----------
    df : DataFrame
        The DataFrame to convert.
    align : str, optional
        Data alignment (l/c/r).
    float_format : str, optional
        Formatting to apply to float data columns.
    header : bool, optional
        If True, use the DataFrame column labels as the table header.
    index : bool, optional
        If True, use the DataFrame row labels as the table stubs.
    table_dec_above : str, optional
        Character used for the decoration line above the table.
    table_dec_below : str, optional
        Character used for the decoration line below the table.
    header_dec_below : str, optional
        Character used for the decoration line below the header.
    pad_col : int, optional
        Extra spaces to add to the column separator.
    pad_index : int, optional
        Extra spaces to add after each stub.

    Returns
    -------
    SimpleTable
        The formatted table.
    """
    dat = df.copy().map(lambda x: _formatter(x, float_format))
    if header:
        headers = [str(x) for x in dat.columns.tolist()]
    else:
        headers = None
    if index:
        stubs = [str(x) + int(pad_index) * " " for x in dat.index.tolist()]
    else:
        dat.iloc[:, 0] = [str(x) + int(pad_index) * " "
                          for x in dat.iloc[:, 0]]
        stubs = None
    st = SimpleTable(np.array(dat), headers=headers, stubs=stubs,
                     ltx_fmt=fmt_latex, txt_fmt=fmt_txt)
    st.output_formats["latex"]["data_aligns"] = align
    st.output_formats["latex"]["header_align"] = align
    st.output_formats["txt"]["data_aligns"] = align
    st.output_formats["txt"]["table_dec_above"] = table_dec_above
    st.output_formats["txt"]["table_dec_below"] = table_dec_below
    st.output_formats["txt"]["header_dec_below"] = header_dec_below
    st.output_formats["txt"]["colsep"] = " " * int(pad_col + 1)
    return st


def _simple_tables(tables, settings, pad_col=None, pad_index=None):
    """
    Convert a list of DataFrames to a list of SimpleTable instances

    Parameters
    ----------
    tables : list of DataFrame
        The tables to convert.
    settings : list of dict
        Formatting settings associated with each entry in `tables`, as
        used by `add_df`.
    pad_col : list of int, optional
        Extra spaces to add to the column separator of each table. If
        None, no extra padding is added.
    pad_index : list of int, optional
        Extra spaces to add after each stub of each table. If None, no
        extra padding is added.

    Returns
    -------
    list of SimpleTable
        The formatted tables.
    """
    simple_tables = []
    if pad_col is None:
        pad_col = [0] * len(tables)
    if pad_index is None:
        pad_index = [0] * len(tables)
    for i, v in enumerate(tables):
        index = settings[i]["index"]
        header = settings[i]["header"]
        align = settings[i]["align"]
        float_format = settings[i]["float_format"]
        simple_tables.append(_df_to_simpletable(v, align=align,
                                                float_format=float_format,
                                                header=header, index=index,
                                                pad_col=pad_col[i],
                                                pad_index=pad_index[i]))
    return simple_tables
