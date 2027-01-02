from statsmodels.compat.python import lmap, lrange, lzip

import copy
from itertools import zip_longest
import time
import warnings

import numpy as np

from statsmodels.iolib.table import SimpleTable
from statsmodels.iolib.tableformatting import (
    fmt_2,
    fmt_2cols,
    fmt_params,
    gen_fmt,
)
from statsmodels.tools._validation import array_like, bool_like, float_like, string_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from .summary2 import _model_types, _names_from_view


def _deprecate_false_title(title):
    """
    Replace a number that is false, such as False, by ""

    0.15.0 made a table without a title for it.
    """
    if not (isinstance(title, (int, float, np.bool_, np.number)) and not title):
        return title
    warnings.warn(
        f"title={title!r} is deprecated and will raise a TypeError in "
        'statsmodels 0.18. The table has no title. Pass title="".',
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return ""


def forg(x, prec=3):
    """
    Format a number as a string with a fixed number of decimals

    Parameters
    ----------
    x : array_like
        The value to format. Must be a scalar or an array that squeezes
        to a scalar.
    prec : int, optional
        The precision to use, either 3 or 4.

    Returns
    -------
    str
        The formatted number.
    """
    x = np.squeeze(x)
    if prec == 3:
        # for 3 decimals
        if (abs(x) >= 1e4) or (abs(x) < 1e-4):
            return f"{x:9.3g}"
        else:
            return f"{x:9.3f}"
    elif prec == 4:
        if (abs(x) >= 1e4) or (abs(x) < 1e-4):
            return f"{x:10.4g}"
        else:
            return f"{x:10.4f}"
    else:
        raise ValueError(f"`prec` argument must be either 3 or 4, not {prec}"
                         )


def d_or_f(x, width=6):
    """
    Convert number to string with either integer or float formatting

    This is used internally for nobs and degrees of freedom which are usually
    integers but can be float in some cases.

    Parameters
    ----------
    x : int or float
        The value to format.
    width : int, optional
        Only used if x is nan.

    Returns
    -------
    str
        Number as formatted string.
    """
    if np.isnan(x):
        return (width - 3) * " " + "NaN"

    if x // 1 == x:
        return f"{int(x):#6d}"
    else:
        return f"{x:#8.2f}"


def summary(self, yname=None, xname=None, title=0, alpha=.05,
            returns="text", model_info=None):
    """
    Create a summary table for a results instance

    .. deprecated:: 0.16.0

       This function is deprecated and will be removed after statsmodels
       0.18 is released. It needs a ``t`` method that no results class of
       statsmodels has, and it only returns a summary for
       ``returns="print"``. Use the ``summary`` method of the results
       instance, or :class:`~statsmodels.iolib.summary.Summary`.

    Parameters
    ----------
    self : results instance
        Some required information is directly taken from the result
        instance.
    yname : str, optional
        Default is `Y`.
    xname : list of str, optional
        Default is `X.#` for # in p the number of regressors.
    title : str or int, optional
        Title for the summary. If 0 (the default), the title is derived
        from the model class, e.g., 'Generalized linear model' for a GLM
        model.
    alpha : float, optional
        The confidence interval, currently not implemented.
    returns : str, optional
        One of 'print', 'text', 'table', 'csv', 'latex', 'html'.
    model_info : dict, optional
        Unused, retained for backward compatibility.

    Returns
    -------
    str or SimpleTable
        The summary, formatted according to `returns`.

        - returns='print' or returns='text' : the summarized results as
          a string.
        - returns='table' : a SimpleTable instance summarizing the fit
          of a linear model.
        - returns='csv' : a string of csv of the results, to import into
          a spreadsheet.
        - returns='latex' : not implemented yet.
        - returns='html' : not implemented yet.

    Notes
    -----
    conf_int calculated from normal dist.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.longley.load()
    >>> data.exog = sm.add_constant(data.exog)
    >>> ols_results = sm.OLS(data.endog, data.exog).fit()
    >>> print(ols_results.summary())
                                OLS Regression Results
    ...
    """
    warnings.warn(
        "statsmodels.iolib.summary.summary is deprecated. It cannot be used "
        "with the results of statsmodels, which have no t method, and it only "
        "returns a summary if returns is 'print'. It will be removed after "
        "statsmodels 0.18 is released. Use the summary method of the results "
        "instance, or statsmodels.iolib.summary.Summary, instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    if title == 0:
        title = _model_types[self.model.__class__.__name__]

    if xname is not None and len(xname) != len(self.params):
        # GH 2298
        raise ValueError("User supplied xnames must have the same number of "
                         "entries as the number of model parameters "
                         f"({len(self.params)})")

    yname, xname = _getnames(self, yname, xname)

    time_now = time.localtime()
    time_of_day = [time.strftime("%H:%M:%S", time_now)]
    date = time.strftime("%a, %d %b %Y", time_now)
    modeltype = self.model.__class__.__name__
    nobs = self.nobs
    df_model = self.df_model
    df_resid = self.df_resid

    # General part of the summary table, Applicable to all? models
    #
    # TODO: define this generically, overwrite in model classes
    # replace definition of stubs data by single list
    # e.g.
    gen_left = [("Model type:", [modeltype]),
                ("Date:", [date]),
                ("Dependent Variable:", yname),  # TODO: What happens with multiple names?
                ("df model", [df_model])
                ]
    gen_stubs_left, gen_data_left = zip_longest(*gen_left)  # transpose row col

    gen_title = title
    gen_header = None
    gen_table_left = SimpleTable(gen_data_left,
                                 gen_header,
                                 gen_stubs_left,
                                 title=gen_title,
                                 txt_fmt=gen_fmt
                                 )

    gen_stubs_right = ("Method:",
                       "Time:",
                       "Number of Obs:",
                       "df resid")
    gen_data_right = ([modeltype],  # was dist family need to look at more
                      time_of_day,
                      [nobs],
                      [df_resid]
                      )
    gen_table_right = SimpleTable(gen_data_right,
                                  gen_header,
                                  gen_stubs_right,
                                  title=gen_title,
                                  txt_fmt=gen_fmt
                                  )
    gen_table_left.extend_right(gen_table_right)
    general_table = gen_table_left

    # Parameters part of the summary table
    # ------------------------------------
    # Note: this is not necessary since we standardized names,
    #  only t versus normal
    tstats = {"OLS": self.t(),
              "GLS": self.t(),
              "GLSAR": self.t(),
              "WLS": self.t(),
              "RLM": self.t(),
              "GLM": self.t()}
    prob_stats = {"OLS": self.pvalues,
                  "GLS": self.pvalues,
                  "GLSAR": self.pvalues,
                  "WLS": self.pvalues,
                  "RLM": self.pvalues,
                  "GLM": self.pvalues
                  }
    # Dictionary to store the header names for the parameter part of the
    # summary table. look up by modeltype
    alp = str((1-alpha)*100)+"%"
    param_header = {
         "OLS"   : ["coef", "std err", "t", "P>|t|", alp + " Conf. Interval"],
         "GLS"   : ["coef", "std err", "t", "P>|t|", alp + " Conf. Interval"],
         "GLSAR" : ["coef", "std err", "t", "P>|t|", alp + " Conf. Interval"],
         "WLS"   : ["coef", "std err", "t", "P>|t|", alp + " Conf. Interval"],
         "GLM"   : ["coef", "std err", "t", "P>|t|", alp + " Conf. Interval"],  # glm uses t-distribution
         "RLM"   : ["coef", "std err", "z", "P>|z|", alp + " Conf. Interval"]   # checke z
                   }
    params_stubs = xname
    params = self.params
    conf_int = self.conf_int(alpha)
    std_err = self.bse
    exog_len = lrange(len(xname))
    tstat = tstats[modeltype]
    prob_stat = prob_stats[modeltype]

    # Simpletable should be able to handle the formating
    params_data = lzip([f"{params[i]:#6.4g}" for i in exog_len],
                       [f"{std_err[i]:#6.4f}" for i in exog_len],
                       [f"{tstat[i]:#6.4f}" for i in exog_len],
                       [f"{prob_stat[i]:#6.4f}" for i in exog_len],
                       ["({:#5g}, {:#5g})".format(*tuple(conf_int[i])) for i in exog_len])
    parameter_table = SimpleTable(params_data,
                                  param_header[modeltype],
                                  params_stubs,
                                  title=None,
                                  txt_fmt=fmt_2
                                  )

    # special table
    # -------------
    # TODO: exists in linear_model, what about other models
    # residual diagnostics

    # output options
    #  --------------
    # TODO: JP the rest needs to be fixed, similar to summary in linear_model

    def ols_printer():
        """
        print summary table for ols models
        """
        table = str(general_table)+"\n"+str(parameter_table)
        return table

    def glm_printer():
        table = str(general_table)+"\n"+str(parameter_table)
        return table

    printers = {"OLS": ols_printer, "GLM": glm_printer}

    if returns == "print":
        try:
            return printers[modeltype]()
        except KeyError:
            return printers["OLS"]()


class _Unused:
    """Default of an argument that is deprecated and has no effect"""

    def __repr__(self):
        return "<unused>"


_UNUSED = _Unused()


def _warn_unused(name, func):
    warnings.warn(
        f"The argument {name} of {func} has no effect. It is deprecated and "
        "will be removed after statsmodels 0.18 is released.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


def _get_yname(results, yname):
    """Name of the endogenous variable: yname, the model's or "y" """
    if yname is None:
        if getattr(results.model, "endog_names", None) is not None:
            yname = results.model.endog_names
        else:
            yname = "y"
    return yname


def _get_xname(results, xname):
    """Names of the parameters: xname, the model's or "var_#" """
    if xname is None:
        if getattr(results.model, "exog_names", None) is not None:
            xname = results.model.exog_names
        else:
            xname = [f"var_{i:d}" for i in range(len(results.params))]
    return xname


def _getnames(self, yname=None, xname=None):
    """
    Extract names from model or construct names

    Parameters
    ----------
    self : results instance
        Some required information is directly taken from the result
        instance.
    yname : str, optional
        Name for the endogenous variable. If None, taken from the model
        or defaults to "y".
    xname : list of str, optional
        Names for the exogenous variables. If None, taken from the model
        or defaults to "var_%d".

    Returns
    -------
    yname : str
        Name for the endogenous variable.
    xname : list of str
        Names for the exogenous variables.
    """
    return _get_yname(self, yname), _get_xname(self, xname)


def _check_items(items, name, strict):
    """
    Check a list of (label, value) pairs of summary_top

    Parameters
    ----------
    items : sequence of tuple or None
        The pairs to check.
    name : str
        The name of the argument, for the messages.
    strict : bool
        If True, a label that is not a str raises a TypeError. If False, it
        is deprecated.

    Returns
    -------
    list of tuple or None
        The pairs as a list, None if `items` is None.
    """
    if items is None:
        return None
    try:
        items = list(items)
    except TypeError:
        raise TypeError(f"{name} must be a sequence of (label, value) pairs") from None
    checked = []
    for item in items:
        try:
            label, value = item
        except (TypeError, ValueError):
            raise ValueError(
                f"each element of {name} must be a (label, value) pair"
            ) from None
        try:
            label = string_like(label, f"a label of {name}", lower=False)
        except TypeError:
            if strict:
                raise
            warnings.warn(
                f"A label of {name} that is not a str is deprecated and will "
                "raise a TypeError after statsmodels 0.18 is released.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        checked.append((label, value))
    return checked


def summary_top(results, title=None, gleft=None, gright=None, yname=None,
                xname=_UNUSED):
    """
    Generate the top table(s) of a model summary

    Parameters
    ----------
    results : results instance
        Some required information is directly taken from the result
        instance.
    title : str, optional
        Title for the table(s). If None, a default title is constructed
        from the model class name.

        .. deprecated:: 0.16.0

           False and other numbers that are false give a ``FutureWarning``
           and a table without a title. They will raise a ``TypeError`` in
           statsmodels 0.18.
    gleft : list of tuple, optional
        Elements for the left table, tuples are (name, value) pairs. If
        None, a default table is created.
    gright : list of tuple, optional
        Elements for the right table, tuples are (name, value) pairs. If None
        or empty, there is no right table.
        The labels must be str.

        .. versionchanged:: 0.16.0

           The elements of `gleft` and `gright` are checked. A label of
           `gleft` that is not a str is deprecated and will raise a
           TypeError after statsmodels 0.18 is released. Previously a label
           of `gright` that is not a str raised a TypeError when the table
           was built.
    yname : str, optional
        Name for the endogenous variable, default is "y".
    xname : list of str, optional
        Not used.

        .. deprecated:: 0.16.0

           xname has no effect and will be removed after statsmodels 0.18
           is released.

    Returns
    -------
    SimpleTable
        The top table(s) of the summary.

    Notes
    -----
    This still uses predefined model_methods.
    """
    title = _deprecate_false_title(title)
    title = string_like(title, "title", optional=True, lower=False)
    gleft = _check_items(gleft, "gleft", strict=False)
    gright = _check_items(gright, "gright", strict=True)
    # change of names ?
    gen_left, gen_right = gleft, gright
    if gen_right is None:
        gen_right = []

    # time and names are always included
    time_now = time.localtime()
    time_of_day = [time.strftime("%H:%M:%S", time_now)]
    date = time.strftime("%a, %d %b %Y", time_now)

    if xname is not _UNUSED:
        _warn_unused("xname", "summary_top")
    yname = _get_yname(results, yname)

    # create dictionary with default
    # use lambdas because some values raise exception if they are not available
    default_items = {
          "Dependent Variable:": lambda: [yname],
          "Dep. Variable:": lambda: [yname],
          "Model:": lambda: [results.model.__class__.__name__],
          "Date:": lambda: [date],
          "Time:": lambda: time_of_day,
          "Number of Obs:": lambda: [results.nobs],
          "No. Observations:": lambda: [d_or_f(results.nobs)],
          "Df Model:": lambda: [d_or_f(results.df_model)],
          "Df Residuals:": lambda: [d_or_f(results.df_resid)],
          "Log-Likelihood:": lambda: [f"{results.llf:#8.5g}"]  # does not exist for RLM - exception
    }

    if title is None:
        title = results.model.__class__.__name__ + " Regression Results"

    if gen_left is None:
        # default: General part of the summary table, Applicable to all? models
        gen_left = [("Dep. Variable:", None),
                    ("Model:", None),
                    ("Date:", None),
                    ("No. Observations:", None),
                    ("Df Model:", None),
                    ("Df Residuals:", None)]

        try:
            llf = results.llf  # noqa: F841
            gen_left.append(("Log-Likelihood:", None))
        except (AttributeError, NotImplementedError):
            # Might not have a log-likelihood
            pass

        gen_right = []

    gen_title = title
    gen_header = None

    # replace missing (None) values with default values
    gen_left_ = []
    for item, value in gen_left:
        if value is None:
            value = default_items[item]()  # let KeyErrors raise exception
        gen_left_.append((item, value))
    gen_left = gen_left_

    if gen_right:
        gen_right_ = []
        for item, value in gen_right:
            if value is None:
                value = default_items[item]()  # let KeyErrors raise exception
            gen_right_.append((item, value))
        gen_right = gen_right_

    # pad both tables to equal number of rows
    if gen_right:
        if len(gen_right) < len(gen_left):
            # fill up with blank lines to same length
            gen_right += [(" ", " ")] * (len(gen_left) - len(gen_right))
        elif len(gen_right) > len(gen_left):
            # fill up with blank lines to same length, just to keep it symmetric
            gen_left += [(" ", " ")] * (len(gen_right) - len(gen_left))

        # padding in SimpleTable does not work like I want
        # force extra spacing and exact string length in right table
        gen_right = [("{:<21}".format(str("  "+k)), v) for k, v in gen_right]
        gen_stubs_right, gen_data_right = zip_longest(*gen_right)  # transpose row col
        gen_table_right = SimpleTable(gen_data_right,
                                      gen_header,
                                      gen_stubs_right,
                                      title=gen_title,
                                      txt_fmt=fmt_2cols
                                      )
    else:
        gen_table_right = []  # because .extend_right seems works with []

    # moved below so that we can pad if needed to match length of gen_right
    # transpose rows and columns, `unzip`
    gen_stubs_left, gen_data_left = zip_longest(*gen_left)  # transpose row col

    gen_table_left = SimpleTable(gen_data_left,
                                 gen_header,
                                 gen_stubs_left,
                                 title=gen_title,
                                 txt_fmt=fmt_2cols
                                 )
    if gen_table_right:
        gen_table_left.extend_right(gen_table_right)
    general_table = gen_table_left

    return general_table


def summary_params(results, yname=_UNUSED, xname=None, alpha=.05, use_t=True,
                   skip_header=False, title=None):
    """
    Create a summary table for the parameters

    Parameters
    ----------
    results : results instance
        Some required information is directly taken from the result
        instance. May also be a tuple of
        (results, params, std_err, tvalues, pvalues, conf_int) for
        multivariate endog.
    yname : str, optional
        Not used.

        .. deprecated:: 0.16.0

           yname has no effect and will be removed after statsmodels 0.18
           is released.
    xname : list of str, optional
        Names for the exogenous variables, default is "var_xx". Must have
        one name for each parameter.
    alpha : float, optional
        Significance level for the confidence intervals.
    use_t : bool, optional
        Indicator whether the p-values are based on the Student-t
        distribution (if True) or on the normal distribution (if False).
    skip_header : bool, optional
        If false (default), then the header row is added. If true, then no
        header row is added.
    title : str, optional
        Title for the table.

    Returns
    -------
    params_table : SimpleTable instance
        The table of the parameters. If there are no parameters, a table
        with the text "No Model Parameters".
    """

    # Parameters part of the summary table
    # ------------------------------------
    # Note: this is not necessary since we standardized names,
    #   only t versus normal

    if yname is not _UNUSED:
        _warn_unused("yname", "summary_params")
    if isinstance(results, tuple):
        # for multivariate endog
        # TODO: check whether I do not want to refactor this
        # we need to give parameter alpha to conf_int
        results, params, std_err, tvalues, pvalues, conf_int = results
    else:
        params = np.asarray(results.params)
        std_err = np.asarray(results.bse)
        tvalues = np.asarray(results.tvalues)  # is this sometimes called zvalues
        pvalues = np.asarray(results.pvalues)
        conf_int = np.asarray(results.conf_int(alpha))
    if params.size == 0:
        return SimpleTable([["No Model Parameters"]])
    # Dictionary to store the header names for the parameter part of the
    # summary table. look up by modeltype
    if use_t:
        param_header = ["coef", "std err", "t", "P>|t|",
                        "[" + str(alpha/2), str(1-alpha/2) + "]"]
    else:
        param_header = ["coef", "std err", "z", "P>|z|",
                        "[" + str(alpha/2), str(1-alpha/2) + "]"]

    if skip_header:
        param_header = None

    xname = _get_xname(results, xname)

    if len(xname) != len(params):
        raise ValueError("xnames and params do not have the same length")

    params_stubs = xname

    exog_idx = lrange(len(xname))
    params = np.asarray(params)
    std_err = np.asarray(std_err)
    tvalues = np.asarray(tvalues)
    pvalues = np.asarray(pvalues)
    conf_int = np.asarray(conf_int)
    params_data = lzip([forg(params[i], prec=4) for i in exog_idx],
                       [forg(std_err[i]) for i in exog_idx],
                       [forg(tvalues[i]) for i in exog_idx],
                       [f"{pvalues[i]:#6.3f}" for i in exog_idx],
                       [forg(conf_int[i, 0]) for i in exog_idx],
                       [forg(conf_int[i, 1]) for i in exog_idx])
    parameter_table = SimpleTable(params_data,
                                  param_header,
                                  params_stubs,
                                  title=title,
                                  txt_fmt=fmt_params
                                  )

    return parameter_table


def summary_params_frame(results, yname=_UNUSED, xname=None, alpha=.05,
                         use_t=True):
    """
    Create a summary table for the parameters

    Parameters
    ----------
    results : results instance
        Some required information is directly taken from the result
        instance. May also be a tuple of
        (results, params, std_err, tvalues, pvalues, conf_int) for
        multivariate endog.
    yname : str, optional
        Not used.

        .. deprecated:: 0.16.0

           yname has no effect and will be removed after statsmodels 0.18
           is released.
    xname : array_like of str, optional
        Names for the exogenous variables, used as the index. The default
        is the names of the exogenous variables of the model, or "var_xx".
    alpha : float, optional
        Significance level for the confidence intervals.
    use_t : bool, optional
        Indicator whether the p-values are based on the Student-t
        distribution (if True) or on the normal distribution (if False).

    Returns
    -------
    frame : DataFrame
        DataFrame with the coefficient, standard error, test statistic,
        p-value and confidence interval columns, indexed by parameter
        name.
    """

    # Parameters part of the summary table
    # ------------------------------------
    # Note: this is not necessary since we standardized names,
    #   only t versus normal

    if isinstance(results, tuple):
        # for multivariate endog
        # TODO: check whether I do not want to refactor this
        # we need to give parameter alpha to conf_int
        results, params, std_err, tvalues, pvalues, conf_int = results
    else:
        params = results.params
        std_err = results.bse
        tvalues = results.tvalues  # is this sometimes called zvalues
        pvalues = results.pvalues
        conf_int = results.conf_int(alpha)

    # Dictionary to store the header names for the parameter part of the
    # summary table. look up by modeltype
    if use_t:
        param_header = ["coef", "std err", "t", "P>|t|",
                        "Conf. Int. Low", "Conf. Int. Upp."]
    else:
        param_header = ["coef", "std err", "z", "P>|z|",
                        "Conf. Int. Low", "Conf. Int. Upp."]

    if yname is not _UNUSED:
        _warn_unused("yname", "summary_params_frame")
    xname = _get_xname(results, xname)

    from pandas import DataFrame
    table = np.column_stack((params, std_err, tvalues, pvalues, conf_int))
    return DataFrame(table, columns=param_header, index=xname)


def summary_params_2d(result, extras=None, endog_names=None, exog_names=None,
                      title=None):
    """
    Create summary table of regression parameters with several equations

    This allows interleaving of parameters with bse and/or tvalues

    .. deprecated:: 0.16.0

       This function is deprecated and will be removed after statsmodels
       0.18 is released. No function or method of statsmodels uses it, and
       the params of the results of statsmodels with several equations have
       the equations in the columns, not in the rows that it expects. Use
       :func:`~statsmodels.iolib.summary.summary_params_2dflat`, or
       :class:`~statsmodels.iolib.summary.Summary`, instead.

    Parameters
    ----------
    result : result instance
        the result instance with params and attributes in extras
    extras : str or list of str, optional
        Additional attributes to add below a parameter row, e.g., bse or
        tvalues.
    endog_names : array_like of str, optional
        Names for rows of the parameter array (multivariate endog).
    exog_names : array_like of str, optional
        Names for columns of the parameter array (exog).
    title : str, optional
        Title for the table.

        .. deprecated:: 0.16.0

           False, and the keys or values of a dict as `endog_names` or
           `exog_names`, give a ``FutureWarning`` and will raise in
           statsmodels 0.18.

    Returns
    -------
    SimpleTable
        the parameter table, with any extra attribute rows interleaved
        below each parameter row
    """
    warnings.warn(
        "statsmodels.iolib.summary.summary_params_2d is deprecated. No "
        "function or method of statsmodels uses it, and it expects the "
        "equations in the rows of params, but the results of statsmodels "
        "have them in the columns. It will be removed after statsmodels 0.18 "
        "is released. Use summary_params_2dflat, or "
        "statsmodels.iolib.summary.Summary, instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    if isinstance(extras, str):
        extras = [extras]
    if extras is not None:
        extras = [string_like(what, "extras", lower=False) for what in extras]
    title = _deprecate_false_title(title)
    title = string_like(title, "title", optional=True, lower=False)
    endog_names = _names_from_view(endog_names, "endog_names", ValueError)
    exog_names = _names_from_view(exog_names, "exog_names", AttributeError)
    if endog_names is None:
        # TODO: note the [1:] is specific to current MNLogit
        endog_names = [f"endog_{i:d}" for i in
                       np.unique(result.model.endog)[1:]]
    else:
        endog_names = array_like(
            endog_names, "endog_names", dtype=None, ndim=1
        ).tolist()
    if exog_names is None:
        exog_names = [f"var{i:d}" for i in range(result.params.shape[1])]
    else:
        exog_names = array_like(exog_names, "exog_names", dtype=None, ndim=1).tolist()

    # TODO: check formatting options with different values
    res_params = [[forg(item, prec=4) for item in row] for row in result.params]
    if extras:
        extras_list = [[["{:>10}".format(str("(" + forg(v, prec=3).strip() + ")"))
                         for v in col]
                        for col in getattr(result, what)]
                       for what in extras
                       ]
        data = lzip(res_params, *extras_list)
        data = [i for j in data for i in j]  # flatten
        stubs = lzip(endog_names, *[[""]*len(endog_names)]*len(extras))
        stubs = [i for j in stubs for i in j]  # flatten
    else:
        data = res_params
        stubs = endog_names

    txt_fmt = copy.deepcopy(fmt_params)
    txt_fmt["data_fmts"] = ["%s"]*result.params.shape[1]

    return SimpleTable(
        data, headers=exog_names, stubs=stubs, title=title, txt_fmt=txt_fmt
    )


def summary_params_2dflat(result, endog_names=None, exog_names=None, alpha=0.05,
                          use_t=True, keep_headers=True, endog_cols=None):
    """
    Summary table for parameters that are 2d, e.g., multi-equation models

    Parameters
    ----------
    result : result instance
        the result instance with params, bse, tvalues and conf_int
    endog_names : array_like of str, optional
        Names for the equations, one for each column of the parameter array
        (multivariate endog). The default is "endog_1", "endog_2", ....

        .. versionchanged:: 0.16.0

           Any sequence of names is accepted, and None gives the default
           names. Previously only a list was used as given, any other
           sequence was replaced by names taken from the model, and None
           raised a TypeError.
    exog_names : array_like of str, optional
        Names for columns of the parameter array (exog). The default is the
        names of the exogenous variables of the model.

        .. deprecated:: 0.16.0

           The keys or values of a dict give a ``FutureWarning`` and will
           raise a ``ValueError`` in statsmodels 0.18.
    alpha : float, optional
        Level for confidence intervals, default 0.05.
    use_t : bool, optional
        Indicator whether the p-values are based on the Student-t
        distribution (if True) or on the normal distribution (if False).
    keep_headers : bool, optional
        If true (default), then sub-tables keep their headers. If false, then
        only the first headers are kept, the other headers are blanked out.
    endog_cols : bool, optional
        Not used. The parameters always have the equations in the columns.

        .. deprecated:: 0.16.0

           This argument is not used and will be removed after statsmodels
           0.18 is released.

    Returns
    -------
    tables : list of SimpleTable
        this contains a list of all separate subtables
    table_all : SimpleTable
        the merged table with results concatenated for each row of the parameter
        array
    """

    if endog_cols is not None:
        warnings.warn(
            "endog_cols of summary_params_2dflat is not used and is deprecated. "
            "It will be removed after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    res = result
    params = res.params
    if params.ndim != 2:
        raise ValueError("params has to be 2d, one column for each equation")
    n_equ = params.shape[1]
    if endog_names is None:
        endog_names = [f"endog_{i:d}" for i in range(1, n_equ + 1)]
    else:
        endog_names = array_like(
            endog_names, "endog_names", dtype=None, ndim=1
        ).tolist()
    exog_names = _names_from_view(exog_names, "exog_names", ValueError)
    if exog_names is not None:
        exog_names = array_like(exog_names, "exog_names", dtype=None, ndim=1).tolist()
    alpha = float_like(alpha, "alpha")
    use_t = bool_like(use_t, "use_t")
    keep_headers = bool_like(keep_headers, "keep_headers")
    if len(endog_names) != n_equ:
        raise ValueError("endog_names has wrong length")

    # VAR does not have conf_int
    # params = res.params.T # this is a convention for multi-eq models

    tables = []
    for eq in range(n_equ):
        restup = (res, res.params[:, eq], res.bse[:, eq], res.tvalues[:, eq],
                  res.pvalues[:, eq], res.conf_int(alpha)[eq])

        skiph = False
        tble = summary_params(restup,
                              xname=exog_names, alpha=alpha, use_t=use_t,
                              skip_header=skiph)

        tables.append(tble)

    # add titles, they will be moved to header lines in table_extend
    for i in range(len(endog_names)):
        tables[i].title = endog_names[i]

    table_all = table_extend(tables, keep_headers=keep_headers)

    return tables, table_all


def table_extend(tables, keep_headers=True):
    """
    Extend a list of SimpleTables, adding titles to header of subtables

    This function returns the merged table as a deepcopy, in contrast to the
    SimpleTable extend method.

    Parameters
    ----------
    tables : list of SimpleTable instances
        The tables to merge.
    keep_headers : bool, optional
        If true, then all headers are kept. If false, then the headers of
        subtables are blanked out.

    Returns
    -------
    table_all : SimpleTable
        merged tables as a single SimpleTable instance

    Raises
    ------
    ValueError
        If `tables` is empty.

        .. versionchanged:: 0.16.0

           An empty `tables` raises a ValueError. It raised an
           UnboundLocalError.
    """
    from copy import deepcopy
    if len(tables) == 0:
        raise ValueError("tables must contain at least one table")
    for ii, t in enumerate(tables[:]):  # [1:]:
        t = deepcopy(t)

        # move title to first cell of header
        # TODO: check if we have multiline headers
        if t[0].datatype == "header":
            t[0][0].data = t.title
            t[0][0]._datatype = None
            t[0][0].row = t[0][1].row
            if not keep_headers and (ii > 0):
                for c in t[0][1:]:
                    c.data = ""

        # add separating line and extend tables
        if ii == 0:
            table_all = t
        else:
            r1 = table_all[-1]
            r1.add_format("txt", row_dec_below="-")
            table_all.extend(t)

    table_all.title = None
    return table_all


def summary_return(tables, return_fmt="text"):
    """
    Join a list of tables into a single formatted summary

    Parameters
    ----------
    tables : list of SimpleTable
        The tables to join.
    return_fmt : str, optional
        One of "text", "tables", "csv", "latex" or "html".

    Returns
    -------
    str or list of SimpleTable
        The joined tables formatted according to `return_fmt`. If
        return_fmt is "tables", the input `tables` is returned unchanged.
        The text of no tables is the empty string.

        .. versionchanged:: 0.16.0

           The "text" and "latex" formats of an empty list are the empty
           string, as the "csv" and "html" formats were. They raised an
           IndexError.
    """
    # join table parts then print
    if return_fmt == "text":

        def strdrop(x):
            return str(x).rsplit("\n", 1)[0]

        if len(tables) == 0:
            return ""
        # convert to string drop last line
        return "\n".join(lmap(strdrop, tables[:-1]) + [str(tables[-1])])
    elif return_fmt == "tables":
        return tables
    elif return_fmt == "csv":
        return "\n".join(x.as_csv() for x in tables)
    elif return_fmt == "latex":
        if len(tables) == 0:
            return ""
        # TODO: insert \hline after updating SimpleTable
        table = copy.deepcopy(tables[0])
        for part in tables[1:]:
            table.extend(part)
        return table.as_latex_tabular()
    elif return_fmt == "html":
        return "\n".join(table.as_html() for table in tables)
    else:
        raise ValueError("available output formats are text, csv, latex, html")


class Summary:
    """
    Result summary

    Construction does not take any parameters. Tables and text can be added
    with the `add_` methods.

    Attributes
    ----------
    tables : list of SimpleTable
        Contains the list of SimpleTable instances, horizontally concatenated
        tables are not saved separately.
    extra_txt : str or None
        extra lines that are added to the text output, used for warnings
        and explanations. None if there is no extra text.
    """
    def __init__(self):
        self.tables = []
        self.extra_txt = None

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

    def add_table_2cols(self, res,  title=None, gleft=None, gright=None,
                        yname=None, xname=_UNUSED):
        """
        Add a double table, 2 tables with one column merged horizontally

        Parameters
        ----------
        res : results instance
            some required information is directly taken from the result
            instance
        title : str, optional
            if None, then a default title is used.
        gleft : list of tuple, optional
            elements for the left table, tuples are (name, value) pairs
            If gleft is None, then a default table is created
        gright : list of tuple, optional
            elements for the right table, tuples are (name, value) pairs
        yname : str, optional
            optional name for the endogenous variable, default is "y"
        xname : list of str, optional
            Not used.

            .. deprecated:: 0.16.0

               xname has no effect and will be removed after statsmodels
               0.18 is released.
        """

        if xname is not _UNUSED:
            _warn_unused("xname", "Summary.add_table_2cols")
        table = summary_top(res, title=title, gleft=gleft, gright=gright,
                            yname=yname)
        self.tables.append(table)

    def add_table_params(self, res, yname=None, xname=None, alpha=.05,
                         use_t=True):
        """
        Create and add a table for the parameter estimates

        Parameters
        ----------
        res : results instance
            some required information is directly taken from the result
            instance
        yname : str or list of str, optional
            Not used if the parameters are 1-dimensional. For 2-dimensional
            parameters, the names of the equations, one for each column of
            the parameters.
        xname : list of str, optional
            optional names for the exogenous variables, default is "var_xx"
        alpha : float, optional
            significance level for the confidence intervals
        use_t : bool, optional
            indicator whether the p-values are based on the Student-t
            distribution (if True) or on the normal distribution (if False)

        Returns
        -------
        None
            The table is appended to the ``tables`` attribute.
        """
        if res.params.ndim == 1:
            table = summary_params(res, xname=xname, alpha=alpha,
                                   use_t=use_t)
        elif res.params.ndim == 2:
            _, table = summary_params_2dflat(res, endog_names=yname,
                                             exog_names=xname,
                                             alpha=alpha, use_t=use_t)
        else:
            raise ValueError("params has to be 1d or 2d")
        self.tables.append(table)

    def add_extra_txt(self, etext):
        """
        Add additional text that will be added at the end in text format

        Parameters
        ----------
        etext : str or list of str
            The lines that are added to the text output. A str is one line.

            .. versionchanged:: 0.16.0

               A str is one line. Previously each of its characters was
               written on a line of its own.
        """
        if isinstance(etext, str):
            etext = [etext]
        etext = [string_like(line, "etext", lower=False) for line in etext]
        self.extra_txt = "\n".join(etext)

    def as_text(self):
        """
        Return tables as string

        Returns
        -------
        txt : str
            summary tables and extra text as one string
        """
        txt = summary_return(self.tables, return_fmt="text")
        if self.extra_txt is not None:
            txt = txt + "\n\n" + self.extra_txt
        return txt

    def as_latex(self):
        """
        Return tables as string

        Returns
        -------
        latex : str
            summary tables and extra text as string of Latex

        Notes
        -----
        This currently merges tables with different number of columns.
        It is recommended to use `as_latex_tabular` directly on the individual
        tables.
        """
        latex = summary_return(self.tables, return_fmt="latex")
        if self.extra_txt is not None:
            latex = latex + "\n\n" + self.extra_txt.replace("\n", " \\newline\n ")
        return latex

    def as_csv(self):
        """
        Return tables as string

        Returns
        -------
        csv : str
            concatenated summary tables in comma delimited format
        """
        csv = summary_return(self.tables, return_fmt="csv")
        if self.extra_txt is not None:
            csv = csv + "\n\n" + self.extra_txt
        return csv

    def as_html(self):
        """
        Return tables as string

        Returns
        -------
        html : str
            concatenated summary tables in HTML format
        """
        html = summary_return(self.tables, return_fmt="html")
        if self.extra_txt is not None:
            html = html + "<br/><br/>" + self.extra_txt.replace("\n", "<br/>")
        return html
