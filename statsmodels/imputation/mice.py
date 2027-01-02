"""
Multiple Imputation through Chained Equations (MICE)

This module implements the Multiple Imputation through Chained
Equations (MICE) approach to handling missing data in statistical data
analyses. The approach has the following steps:

0. Impute each missing value with the mean of the observed values of
the same variable.

1. For each variable in the data set with missing values (termed the
'focus variable'), do the following:

1a. Fit an 'imputation model', which is a regression model for the
focus variable, regressed on the observed and (current) imputed values
of some or all of the other variables.

1b. Impute the missing values for the focus variable.  Currently this
imputation must use the 'predictive mean matching' (pmm) procedure.

2. Once all variables have been imputed, fit the 'analysis model' to
the data set.

3. Repeat steps 1-2 multiple times and combine the results using a
'combining rule' to produce point estimates of all parameters in the
analysis model and standard errors for them.

The imputations for each variable are based on an imputation model
that is specified via a model class and a formula for the regression
relationship.  The default model is OLS, with a formula specifying
main effects for all other variables.

The MICE procedure can be used in one of two ways:

* If the goal is only to produce imputed data sets, the MICEData class
can be used to wrap a data frame, providing facilities for doing the
imputation.  Summary plots are available for assessing the performance
of the imputation.

* If the imputed data sets are to be used to fit an additional
'analysis model', a MICE instance can be used.  After specifying the
MICE instance and running it, the results are combined using the
`combine` method.  Results and various summary plots are then
available.

Notes
-----
**Terminology**

The primary goal of the analysis is usually to fit and perform
inference using an 'analysis model'. If an analysis model is not
specified, then imputed datasets are produced for later use.

The MICE procedure involves a family of imputation models.  There is
one imputation model for each variable with missing values.  An
imputation model may be conditioned on all or a subset of the
remaining variables, using main effects, transformations,
interactions, etc. as desired.

A 'perturbation method' is a method for setting the parameter estimate
in an imputation model.  The 'gaussian' perturbation method first fits
the model (usually using maximum likelihood, but it could use any
statsmodels fit procedure), then sets the parameter vector equal to a
draw from the Gaussian approximation to the sampling distribution for
the fit.  The 'bootstrap' perturbation method sets the parameter
vector equal to a fitted parameter vector obtained when fitting the
conditional model to a bootstrapped version of the data set.

**Class structure**

There are two main classes in the module:

* 'MICEData' wraps a Pandas dataframe, incorporating information about
  the imputation model for each variable with missing values. It can
  be used to produce multiply imputed data sets that are to be further
  processed or distributed to other researchers.  A number of plotting
  procedures are provided to visualize the imputation results and
  missing data patterns.  The `history_callback` hook allows any features
  of interest of the imputed data sets to be saved for further
  analysis.

* 'MICE' takes both a 'MICEData' object and an analysis model
  specification.  It runs the multiple imputation, fits the analysis
  models, and combines the results to produce a `MICEResults` object.
  The summary method of this results object can be used to see the key
  estimands and inferential quantities.

By default, to conserve memory 'MICEData' saves very little
information from one iteration to the next.  The data set passed by
the user is copied on entry, but then is over-written each time new
imputations are produced.  If using 'MICE', the fitted
analysis models and results are saved.  MICEData includes a
`history_callback` hook that allows arbitrary information from the
intermediate datasets to be saved for future use.

References
----------

JL Schafer: 'Multiple Imputation: A Primer', Stat Methods Med Res,
1999.

TE Raghunathan et al.: 'A Multivariate Technique for Multiply
Imputing Missing Values Using a Sequence of Regression Models', Survey
Methodology, 2001.

SAS Institute: 'Predictive Mean Matching Method for Monotone Missing
Data', SAS 9.2 User's Guide, 2014.

A Gelman et al.: 'Multiple Imputation with Diagnostics (mi) in R:
Opening Windows into the Black Box', Journal of Statistical Software,
2009.
"""

from statsmodels.compat.pandas import PD_LT_3

from collections import defaultdict
from collections.abc import Mapping
import warnings

import numpy as np
import pandas as pd

from statsmodels.base.model import LikelihoodModelResults
from statsmodels.formula._manager import FormulaManager, _match_constraint_labels
from statsmodels.graphics import utils as gutils
from statsmodels.regression.linear_model import OLS
from statsmodels.stats.contrast import ContrastResults, _apply_future_shape
from statsmodels.tools._validation import (
    bool_like,
    dict_like,
    int_like,
    is_int_like,
    string_like,
)
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    ValueWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import maybe_unwrap_results

_mice_data_example_1 = """
    >>> import numpy as np
    >>> import pandas as pd
    >>> from statsmodels.imputation import mice
    >>> rng = np.random.default_rng(12345)
    >>> data = pd.DataFrame(rng.standard_normal((1000, 4)),
    ...                     columns=['x1', 'x2', 'x3', 'x4'])
    >>> data['y'] = data['x1'] - data['x3'] + rng.standard_normal(1000)
    >>> data.loc[::20, "x1"] = np.nan  # some values are missing
    >>> data.loc[3::25, "x2"] = np.nan
    >>> imp = mice.MICEData(data, rng=rng)
    >>> imp.set_imputer('x1', formula='x2 + np.square(x2) + x3')
    >>> for j in range(20):
    ...     imp.update_all()
    ...     imp.data.to_csv('data%02d.csv' % j)"""


class PatsyFormula:
    """
    A simple wrapper for a string to be interpreted as a formula

    Values of this type in the `init_kwds`, `fit_kwds` or `predict_kwds`
    of `MICEData.set_imputer` are replaced by the design matrix of the
    formula, evaluated on the current imputed data and subset to the rows
    used by the imputation model.  A design matrix with one column is
    passed as a 1-d array.

    Parameters
    ----------
    formula : str
        The right-hand side of a formula, for example ``"x1"`` or
        ``"x1 + x2"``.  No intercept is added.
    """

    def __init__(self, formula):
        self.formula = "0 + " + formula


# The largest number of terms that the default formulas of MICEData join
# with "+" without parentheses
_MAX_FLAT_TERMS = 100


def _sum_terms(terms):
    """
    Join terms with "+", grouping long sums in nested parentheses

    The patsy formula parser recurses once per "+", so a sum of a few
    hundred terms exceeded the recursion limit (gh-4369).  The groups keep
    the terms and their order, and the depth of the nesting grows with the
    logarithm of the number of terms.
    """
    if len(terms) <= _MAX_FLAT_TERMS:
        return " + ".join(terms)
    mid = len(terms) // 2
    return f"({_sum_terms(terms[:mid])}) + ({_sum_terms(terms[mid:])})"


class MICEData:

    __doc__ = f"""\
    Wrap a data set to allow missing data handling with MICE

    Parameters
    ----------
    data : DataFrame
        The data set, which is copied internally.
    perturbation_method : {"gaussian", "boot"}, optional
        The default perturbation method for all variables.  See Notes.

        .. versionchanged:: 0.16.0

           Any other value raises a ValueError.  Before, the error was
           raised at the first update.
    k_pmm : int, optional
        The number of nearest neighbors to use during predictive mean
        matching, for the variables without their own value from
        `set_imputer`.
    history_callback : callable, optional
        A function that is called after each complete imputation
        cycle.  The return value is appended to `history`.  The
        MICEData object is passed as the sole argument to
        `history_callback`.
    rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        If `rng` is None, a new ``Generator`` is created using fresh
        entropy from the operating system. If `rng` is an int or array
        of ints, a new ``Generator`` is created, seeded with `rng`. If
        `rng` is already a ``Generator`` or ``RandomState`` instance,
        that instance is used.

    Notes
    -----
    Allowed perturbation methods are 'gaussian' (the model parameters
    are set to a draw from the Gaussian approximation to the posterior
    distribution), and 'boot' (the model parameters are set to the
    estimated values obtained when fitting a bootstrapped version of
    the data set).

    `history_callback` can be implemented to have side effects such as
    saving the current imputed data set to disk.

    The index of `data` is kept: the imputed data set in the attribute
    `data`, which is also what `next_sample`, iteration and
    `history_callback` provide, is a copy of the input with the missing
    values filled in and has the same index and column order, so imputed
    values can be matched to the rows of the input by label.  The index can
    be of any type and can contain duplicate labels.  The only change to the
    rows is that rows in which all variables are missing are dropped before
    imputation, with a ``ValueWarning``.  `MICEData.data` then has fewer rows
    than the input, and their labels are missing from its index.  The input is
    not modified.
    `MICE` fits its analysis model to `MICEData.data`, so the data of the
    analysis model have this index.

    .. versionchanged:: 0.16.0

       A ``ValueWarning`` is issued if rows in which all variables are
       missing are dropped.  They were dropped without a warning before.

    Examples
    --------
    Draw 20 imputations from a data set called `data` and save them in
    separate files with filename pattern `dataXX.csv`.  The variables
    other than `x1` are imputed using linear models fit with OLS, with
    mean structures containing main effects of all other variables in
    `data`.  The variable named `x1` has a conditional mean structure
    that includes an additional term for x2^2.
    {_mice_data_example_1}
    """

    def __init__(
        self,
        data,
        perturbation_method="gaussian",
        k_pmm=20,
        history_callback=None,
        rng=None,
    ):

        def _is_string_dtype(dtype):
            """Check if dtype is a string dtype"""
            is_string_dt = dtype == np.dtype("O")
            if not PD_LT_3:
                is_string_dt = is_string_dt or isinstance(dtype, pd.StringDtype)
            return is_string_dt

        if not _is_string_dtype(data.columns.dtype):
            msg = "MICEData data column names should be string type"
            raise ValueError(msg)
        perturbation_method = string_like(
            perturbation_method,
            "perturbation_method",
            options=("gaussian", "boot"),
            lower=False,
        )

        self.rng = check_random_state(rng)
        self.regularized = {}
        # A NumPy integer such as uint8 keeps its dtype in the donor
        # arithmetic and wraps around there
        if is_int_like(k_pmm, strict=True):
            k_pmm = int(k_pmm)
        # The default number of PMM donors, and the numbers set for single
        # variables with set_imputer
        self.k_pmm = k_pmm
        self._k_pmm = {}

        # Drop observations where all variables are missing.  ``copy()``
        # ensures we never modify the user's frame in place (see the
        # ``self.data.iloc[...] = ...`` writes below).  The original index
        # is preserved so imputed values can be related back to the input
        # (#6532).
        self.data = data.dropna(how="all").copy()
        n_dropped = data.shape[0] - self.data.shape[0]
        if n_dropped > 0:
            one = n_dropped == 1
            warnings.warn(
                f"{n_dropped} of the {data.shape[0]} rows "
                f"{'has' if one else 'have'} missing values in all "
                f"variables and {'is' if one else 'are'} dropped. "
                f"{'It is' if one else 'They are'} not in MICEData.data.",
                ValueWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        self.history_callback = history_callback
        self.history = []
        self.predict_kwds = {}

        # Assign the same perturbation method for all variables.
        # Can be overridden when calling 'set_imputer'.
        self.perturbation_method = defaultdict(lambda: perturbation_method)

        # Map from variable name to indices of observed/missing
        # values.
        self.ix_obs = {}
        self.ix_miss = {}
        for col in self.data.columns:
            ix_obs, ix_miss = self._split_indices(self.data[col])
            self.ix_obs[col] = ix_obs
            self.ix_miss[col] = ix_miss

        # Most recent model instance and results instance for each variable.
        self.models = {}
        self.results = {}

        # Map from variable names to the conditional formula.
        self.conditional_formula = {}

        # Map from variable names to init/fit args of the conditional
        # models.
        self.init_kwds = defaultdict(dict)
        self.fit_kwds = defaultdict(dict)

        # Map from variable names to the model class.
        self.model_class = {}

        # Map from variable names to most recent params update.
        self.params = {}

        # Set default imputers.
        for vname in data.columns:
            self.set_imputer(vname)

        # The order in which variables are imputed in each cycle.
        # Impute variables with the fewest missing values first.
        vnames = list(data.columns)
        nmiss = [len(self.ix_miss[v]) for v in vnames]
        nmiss = np.asarray(nmiss)
        ii = np.argsort(nmiss)
        ii = ii[sum(nmiss == 0) :]
        self._cycle_order = [vnames[i] for i in ii]

        self._initial_imputation()

    def next_sample(self):
        """
        Return the next imputed dataset in the imputation process

        Returns
        -------
        data : DataFrame
            An imputed dataset from the MICE chain.

        Notes
        -----
        `MICEData` does not have a `skip` parameter.  Consecutive
        values returned by `next_sample` are immediately consecutive
        in the imputation chain.

        The returned value is a reference to the data attribute of
        the class and should be copied before making any changes.
        """

        self.update_all(1)
        return self.data

    def __iter__(self):
        """
        Return the iterator object; iterating yields imputed datasets

        Each step of the iteration performs one full MICE update cycle
        (equivalent to calling ``update_all(1)``) and yields the current
        imputed dataset. Iteration is infinite; use ``itertools.islice``
        or break in the caller to stop.

        Notes
        -----
        As with ``next_sample``, each yielded value is a reference to the
        ``data`` attribute and should be copied before making any changes.
        """
        return self

    def __next__(self):
        return self.next_sample()

    def _initial_imputation(self):
        """
        Use a PMM-like procedure for initial imputed values

        For each variable, missing values are imputed as the observed
        value that is closest to the mean over all observed values.
        """
        # Changed for pandas 2.0 copy-on-write behavior to use a single
        # in-place fill
        imp_values = {}
        for col in self.data.columns:
            di = self.data[col] - self.data[col].mean()
            di = np.abs(di)
            # Positional selection: the original index is preserved and
            # may contain duplicate labels, which idxmin/loc would trip
            # over.  nanargmin returns the first occurrence of the
            # minimum, exactly like idxmin would on a unique index.
            ix = int(np.nanargmin(di.to_numpy()))
            imp_values[col] = self.data[col].iloc[ix]
        self.data = self.data.fillna(imp_values)

    def _split_indices(self, vec):
        null = pd.isna(vec)
        ix_obs = np.flatnonzero(~null)
        ix_miss = np.flatnonzero(null)
        if len(ix_obs) == 0:
            raise ValueError("variable to be imputed has no observed values")
        return ix_obs, ix_miss

    def set_imputer(
        self,
        endog_name,
        formula=None,
        model_class=None,
        init_kwds=None,
        fit_kwds=None,
        predict_kwds=None,
        k_pmm=None,
        perturbation_method=None,
        regularized=False,
    ):
        """
        Specify the imputation process for a single variable

        `k_pmm` sets the number of donors in predictive mean matching for
        `endog_name` only.  If it is None, the variable keeps its number of
        donors, which is initially the `k_pmm` of `MICEData`.

        .. versionchanged:: 0.16.0

           `k_pmm` sets the number of donors of `endog_name` only.  Before,
           it set the number for all variables, and its default of 20
           replaced the `k_pmm` of `MICEData` for all variables whenever
           `set_imputer` was called.

        Parameters
        ----------
        endog_name : str
            Name of the variable to be imputed.
        formula : str, optional
            Conditional formula for imputation. Defaults to a formula
            with main effects for all other variables in dataset.  The
            formula should only include an expression for the mean
            structure, e.g., use 'x1 + x2' not 'x4 ~ x1 + x2'.  If there are
            more than 100 other variables, the main effects of the default
            formula are grouped in nested parentheses, which gives the same
            model.
        model_class : statsmodels model, optional
            Conditional model for imputation. Defaults to OLS.  See below
            for more information.
        init_kwds : dict-like, optional
            Keyword arguments passed to the model init method.
        fit_kwds : dict-like, optional
            Keyword arguments passed to the model fit method.
        predict_kwds : dict-like, optional
            Keyword arguments passed to the model predict method.
        k_pmm : int, optional
            Determines number of neighboring observations from which
            to randomly sample when using predictive mean matching.
        perturbation_method : {"gaussian", "boot"}, optional
            Determines the method for perturbing parameters in the
            imputation model.  If None, uses the default specified at
            class initialization.

            .. versionchanged:: 0.16.0

               Any other value raises a ValueError.  Before, the error was
               raised at the first update of the variable.

            .. deprecated:: 0.16.0

               For a variable without missing values, whose method is never
               used, another str gives a ``FutureWarning`` and is ignored.
               It will raise a ``ValueError`` in statsmodels 0.18.
        regularized : bool, optional
            If True, `fit_regularized` rather than `fit` is called
            when fitting the imputation model for this variable.  If
            True, the perturbation method of the variable must be "boot".

            .. versionchanged:: 0.16.0

               A ValueError is raised if `regularized` is True and the
               perturbation method is not "boot".  Before, the "gaussian"
               method ignored `regularized` and fit the imputation model
               without regularization.

        Notes
        -----
        The model class must meet the following conditions:
            * A model must have a 'fit' method that returns an object.
            * The object returned from `fit` must have a `params` attribute
              that is an array-like object.
            * The object returned from `fit` must have a cov_params method
              that returns a square array-like object.
            * The model must have a `predict` method that returns an
              ndarray, a Series or an object with a `predicted_values`
              attribute.
        """
        # The method of a variable without missing values is never used
        ix_miss = self.ix_miss.get(endog_name)
        if (
            isinstance(perturbation_method, str)
            and perturbation_method not in ("gaussian", "boot")
            and ix_miss is not None
            and len(ix_miss) == 0
        ):
            warnings.warn(
                "An unknown perturbation_method is deprecated and will raise a "
                f"ValueError in statsmodels 0.18. It is ignored, since {endog_name} "
                "has no missing values. Pass 'gaussian', 'boot' or None.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            perturbation_method = None
        perturbation_method = string_like(
            perturbation_method,
            "perturbation_method",
            optional=True,
            options=("gaussian", "boot"),
            lower=False,
        )
        regularized = bool_like(regularized, "regularized")
        if regularized:
            method = perturbation_method or self.perturbation_method[endog_name]
            if method != "boot":
                raise ValueError(
                    "regularized=True requires the 'boot' perturbation method, "
                    f"but the perturbation method of {endog_name} is '{method}'"
                )

        if formula is None:
            main_effects = [x for x in self.data.columns if x != endog_name]
            fml = endog_name + " ~ " + _sum_terms(main_effects)
            self.conditional_formula[endog_name] = fml
        else:
            fml = endog_name + " ~ " + formula
            self.conditional_formula[endog_name] = fml

        if model_class is None:
            self.model_class[endog_name] = OLS
        else:
            self.model_class[endog_name] = model_class

        if init_kwds is not None:
            self.init_kwds[endog_name] = init_kwds

        if fit_kwds is not None:
            self.fit_kwds[endog_name] = fit_kwds

        if predict_kwds is not None:
            self.predict_kwds[endog_name] = predict_kwds

        if perturbation_method is not None:
            self.perturbation_method[endog_name] = perturbation_method

        k_pmm = int_like(k_pmm, "k_pmm", optional=True, bool_deprecated=True)
        if k_pmm is not None:
            self._k_pmm[endog_name] = k_pmm
        self.regularized[endog_name] = regularized

    def _store_changes(self, col, vals):
        """
        Fill in dataset with imputed values

        Parameters
        ----------
        col : str
            Name of variable to be filled in.
        vals : ndarray
            Array of imputed values to use for filling-in missing values.
        """

        ix = self.ix_miss[col]
        if len(ix) > 0:
            self.data.iloc[ix, self.data.columns.get_loc(col)] = np.atleast_1d(vals)

    def update_all(self, n_iter=1):
        """
        Perform a specified number of MICE iterations

        Parameters
        ----------
        n_iter : int, optional
            The number of updates to perform.  Only the result of the
            final update will be available.

        Notes
        -----
        The imputed values are stored in the class attribute `self.data`.
        """

        for _ in range(n_iter):
            for vname in self._cycle_order:
                self.update(vname)

        if self.history_callback is not None:
            hv = self.history_callback(self)
            self.history.append(hv)

    def get_split_data(self, vname):
        """
        Return endog and exog for imputation of a given variable

        Parameters
        ----------
        vname : str
           The variable for which the split data is returned.

        Returns
        -------
        endog_obs : ndarray
            Observed values of the variable to be imputed, as a 2-d array
            with one column.
        exog_obs : ndarray
            Current values of the predictors where the variable to be
            imputed is observed.
        exog_miss : ndarray
            Current values of the predictors where the variable to be
            imputed is missing.
        predict_obs_kwds : dict-like
            The predict keyword arguments for `vname` associated with
            the observed cases, processed through Patsy as required.
        predict_miss_kwds : dict-like
            The predict keyword arguments for `vname` associated with
            the missing cases, processed through Patsy as required.
        """

        formula = self.conditional_formula[vname]
        mgr = FormulaManager()
        endog, exog = mgr.get_matrices(formula, self.data, pandas=True)

        # Rows with observed endog
        ixo = self.ix_obs[vname]
        endog_obs = np.require(endog.iloc[ixo], requirements="W")
        exog_obs = np.require(exog.iloc[ixo, :], requirements="W")

        # Rows with missing endog
        ixm = self.ix_miss[vname]
        exog_miss = np.require(exog.iloc[ixm, :], requirements="W")

        predict_obs_kwds = {}
        if vname in self.predict_kwds:
            kwds = self.predict_kwds[vname]
            predict_obs_kwds = self._process_kwds(kwds, ixo)

        predict_miss_kwds = {}
        if vname in self.predict_kwds:
            kwds = self.predict_kwds[vname]
            predict_miss_kwds = self._process_kwds(kwds, ixm)

        return (endog_obs, exog_obs, exog_miss, predict_obs_kwds, predict_miss_kwds)

    def _process_kwds(self, kwds, ix):
        kwds = kwds.copy()
        for k in kwds:
            v = kwds[k]
            if isinstance(v, PatsyFormula):
                mgr = FormulaManager()
                mat = mgr.get_matrices(v.formula, self.data, pandas=True)
                mat = np.require(mat, requirements="W")[ix, :]
                if mat.shape[1] == 1:
                    mat = mat[:, 0]
                kwds[k] = mat
        return kwds

    def get_fitting_data(self, vname):
        """
        Return the data needed to fit a model for imputation

        The data is used to impute variable `vname`, and therefore
        only includes cases for which `vname` is observed.

        Values of type `PatsyFormula` in `init_kwds` or `fit_kwds` are
        processed through Patsy and subset to align with the model's
        endog and exog.

        Parameters
        ----------
        vname : str
           The variable for which the fitting data is returned.

        Returns
        -------
        endog : ndarray
            Observed values of `vname`.
        exog : ndarray
            Regression design matrix for imputing `vname`.
        init_kwds : dict-like
            The init keyword arguments for `vname`, processed through Patsy
            as required.
        fit_kwds : dict-like
            The fit keyword arguments for `vname`, processed through Patsy
            as required.
        """

        # Rows with observed endog
        ix = self.ix_obs[vname]

        formula = self.conditional_formula[vname]
        mgr = FormulaManager()
        endog, exog = mgr.get_matrices(formula, self.data, pandas=True)

        endog = np.require(endog.iloc[ix, 0], requirements="W")
        exog = np.require(exog.iloc[ix, :], requirements="W")

        init_kwds = self._process_kwds(self.init_kwds[vname], ix)
        fit_kwds = self._process_kwds(self.fit_kwds[vname], ix)

        return endog, exog, init_kwds, fit_kwds

    def plot_missing_pattern(
        self,
        ax=None,
        row_order="pattern",
        column_order="pattern",
        hide_complete_rows=False,
        hide_complete_columns=False,
        color_row_patterns=True,
    ):
        """
        Generate an image showing the missing data pattern

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes on which to draw the plot. Created if not provided.
        row_order : {"pattern", "proportion", "raw"}, optional
            The method for ordering the rows: by their pattern of missing
            values, by their proportion of missing values, or in the order
            of the data.
        column_order : {"pattern", "proportion", "raw"}, optional
            The method for ordering the columns: by the covariance of their
            missing value indicators with the indicators of the first
            column, by their proportion of missing values, or in the order
            of the data.
        hide_complete_rows : bool, optional
            If True, rows with no missing values are not drawn.
        hide_complete_columns : bool, optional
            If True, columns with no missing values are not drawn.
        color_row_patterns : bool, optional
            If True, color the unique row patterns, otherwise use grey
            and white as colors.

        Returns
        -------
        Figure
            A figure containing a plot of the missing data pattern.
            In a Jupyter notebook, end the line with ``;`` or assign the result
            to avoid showing the figure twice.
        """

        # Create an indicator matrix for missing values.
        miss = np.zeros(self.data.shape)
        cols = self.data.columns
        for j, col in enumerate(cols):
            ix = self.ix_miss[col]
            miss[ix, j] = 1

        # Order the columns as requested
        if column_order == "proportion":
            ix = np.argsort(miss.mean(0))
        elif column_order == "pattern":
            cv = np.cov(miss.T)
            ix = np.argsort(cv[:, 0])
        elif column_order == "raw":
            ix = np.arange(len(cols))
        else:
            raise ValueError(
                column_order + " is not an allowed value for `column_order`."
            )
        miss = miss[:, ix]
        cols = [cols[i] for i in ix]

        # Order the rows as requested
        if row_order == "proportion":
            ix = np.argsort(miss.mean(1))
        elif row_order == "pattern":
            x = 2 ** np.arange(miss.shape[1])
            rky = np.dot(miss, x)
            ix = np.argsort(rky)
        elif row_order == "raw":
            ix = np.arange(miss.shape[0])
        else:
            raise ValueError(row_order + " is not an allowed value for `row_order`.")
        miss = miss[ix, :]

        if hide_complete_rows:
            ix = np.flatnonzero((miss == 1).any(1))
            miss = miss[ix, :]

        if hide_complete_columns:
            ix = np.flatnonzero((miss == 1).any(0))
            miss = miss[:, ix]
            cols = [cols[i] for i in ix]

        if ax is None:
            fig, ax = gutils.create_mpl_ax(ax)
        else:
            fig = ax.get_figure()

        from matplotlib.colors import LinearSegmentedColormap

        if color_row_patterns:
            x = 2 ** np.arange(miss.shape[1])
            rky = np.dot(miss, x)
            _, rcol = np.unique(rky, return_inverse=True)
            miss *= 1 + rcol[:, None]
            ax.imshow(miss, aspect="auto", interpolation="nearest", cmap="gist_ncar_r")
        else:
            cmap = LinearSegmentedColormap.from_list("_", ["white", "darkgrey"])
            ax.imshow(miss, aspect="auto", interpolation="nearest", cmap=cmap)

        ax.set_ylabel("Cases")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, rotation=90)

        return fig

    def plot_bivariate(
        self,
        col1_name,
        col2_name,
        lowess_args=None,
        lowess_min_n=40,
        jitter=None,
        plot_points=True,
        ax=None,
    ):
        """
        Plot observed and imputed values for two variables

        Displays a scatterplot of one variable against another.  The
        points are colored according to whether the values are
        observed or imputed.

        Parameters
        ----------
        col1_name : str
            The variable to be plotted on the horizontal axis.
        col2_name : str
            The variable to be plotted on the vertical axis.
        lowess_args : dict of dict, optional
            A dictionary of dictionaries, keys are 'ii', 'io', 'oi'
            and 'oo', where 'o' denotes 'observed' and 'i' denotes
            imputed.  See Notes for details.
        lowess_min_n : int, optional
            Minimum sample size to plot a lowess fit
        jitter : float or tuple of float, optional
            Standard deviation for jittering points in the plot.
            Either a single scalar applied to both axes, or a tuple
            containing x-axis jitter and y-axis jitter, respectively.
        plot_points : bool, optional
            If True, the data points are plotted.
        ax : matplotlib.axes.Axes, optional
            Axes on which to plot, created if not provided.

        Returns
        -------
        Figure
            The matplotlib figure on which the plot is drawn.
            In a Jupyter notebook, end the line with ``;`` or assign the result
            to avoid showing the figure twice.
        """

        from statsmodels.graphics import utils as gutils
        from statsmodels.nonparametric.smoothers_lowess import lowess

        if lowess_args is None:
            lowess_args = {}

        if ax is None:
            fig, ax = gutils.create_mpl_ax(ax)
        else:
            fig = ax.get_figure()

        ax.set_position([0.1, 0.1, 0.7, 0.8])

        ix1i = self.ix_miss[col1_name]
        ix1o = self.ix_obs[col1_name]
        ix2i = self.ix_miss[col2_name]
        ix2o = self.ix_obs[col2_name]

        ix_ii = np.intersect1d(ix1i, ix2i)
        ix_io = np.intersect1d(ix1i, ix2o)
        ix_oi = np.intersect1d(ix1o, ix2i)
        ix_oo = np.intersect1d(ix1o, ix2o)

        # Copies, so that the jitter does not change the data
        vec1 = np.array(self.data[col1_name], dtype=float)
        vec2 = np.array(self.data[col2_name], dtype=float)

        if jitter is not None:
            if np.isscalar(jitter):
                jitter = (jitter, jitter)
            vec1 += jitter[0] * self.rng.normal(size=len(vec1))
            vec2 += jitter[1] * self.rng.normal(size=len(vec2))

        # Plot the points
        keys = ["oo", "io", "oi", "ii"]
        lak = {"i": "imp", "o": "obs"}
        ixs = {"ii": ix_ii, "io": ix_io, "oi": ix_oi, "oo": ix_oo}
        color = {"oo": "grey", "ii": "red", "io": "orange", "oi": "lime"}
        if plot_points:
            for ky in keys:
                ix = ixs[ky]
                lab = lak[ky[0]] + "/" + lak[ky[1]]
                ax.plot(vec1[ix], vec2[ix], "o", color=color[ky], label=lab, alpha=0.6)

        # Plot the lowess fits
        for ky in keys:
            ix = ixs[ky]
            if len(ix) < lowess_min_n:
                continue
            if ky in lowess_args:
                la = lowess_args[ky]
            else:
                la = {}
            ix = ixs[ky]
            lfit = lowess(vec2[ix], vec1[ix], **la)
            if plot_points:
                ax.plot(lfit[:, 0], lfit[:, 1], "-", color=color[ky], alpha=0.6, lw=4)
            else:
                lab = lak[ky[0]] + "/" + lak[ky[1]]
                ax.plot(
                    lfit[:, 0],
                    lfit[:, 1],
                    "-",
                    color=color[ky],
                    alpha=0.6,
                    lw=4,
                    label=lab,
                )

        ha, la = ax.get_legend_handles_labels()
        pad = 0.0001 if plot_points else 0.5
        leg = fig.legend(ha, la, loc="center right", numpoints=1, handletextpad=pad)
        leg.draw_frame(False)

        ax.set_xlabel(col1_name)
        ax.set_ylabel(col2_name)

        return fig

    def plot_fit_obs(
        self,
        col_name,
        lowess_args=None,
        lowess_min_n=40,
        jitter=None,
        plot_points=True,
        ax=None,
    ):
        """
        Plot fitted versus imputed or observed values as a scatterplot

        Parameters
        ----------
        col_name : str
            The variable to be plotted on the horizontal axis.
        lowess_args : dict of dict, optional
            Keyword arguments passed to lowess fit.  A dictionary of
            dictionaries, keys are 'o' and 'i' denoting 'observed' and
            'imputed', respectively.
        lowess_min_n : int, optional
            Minimum sample size to plot a lowess fit
        jitter : float or tuple of float, optional
            Standard deviation for jittering points in the plot.
            Either a single scalar applied to both axes, or a tuple
            containing x-axis jitter and y-axis jitter, respectively.
        plot_points : bool, optional
            If True, the data points are plotted.
        ax : matplotlib.axes.Axes, optional
            Axes on which to plot, created if not provided.

        Returns
        -------
        Figure
            The matplotlib figure on which the plot is drawn.
            In a Jupyter notebook, end the line with ``;`` or assign the result
            to avoid showing the figure twice.
        """

        from statsmodels.graphics import utils as gutils
        from statsmodels.nonparametric.smoothers_lowess import lowess

        if lowess_args is None:
            lowess_args = {}

        if ax is None:
            fig, ax = gutils.create_mpl_ax(ax)
        else:
            fig = ax.get_figure()

        ax.set_position([0.1, 0.1, 0.7, 0.8])

        ixi = self.ix_miss[col_name]
        ixo = self.ix_obs[col_name]

        # A copy, so that the jitter does not change the data
        vec1 = np.array(self.data[col_name], dtype=float)

        # Fitted values
        formula = self.conditional_formula[col_name]
        mgr = FormulaManager()
        endog, exog = mgr.get_matrices(formula, self.data, pandas=True)
        results = self.results[col_name]
        vec2 = results.predict(exog=exog)
        vec2 = np.array(self._get_predicted(vec2), dtype=float)

        if jitter is not None:
            if np.isscalar(jitter):
                jitter = (jitter, jitter)
            vec1 += jitter[0] * self.rng.normal(size=len(vec1))
            vec2 += jitter[1] * self.rng.normal(size=len(vec2))

        # Plot the points
        keys = ["o", "i"]
        ixs = {"o": ixo, "i": ixi}
        lak = {"o": "obs", "i": "imp"}
        color = {"o": "orange", "i": "lime"}
        if plot_points:
            for ky in keys:
                ix = ixs[ky]
                ax.plot(
                    vec1[ix], vec2[ix], "o", color=color[ky], label=lak[ky], alpha=0.6
                )

        # Plot the lowess fits
        for ky in keys:
            ix = ixs[ky]
            if len(ix) < lowess_min_n:
                continue
            if ky in lowess_args:
                la = lowess_args[ky]
            else:
                la = {}
            ix = ixs[ky]
            lfit = lowess(vec2[ix], vec1[ix], **la)
            ax.plot(
                lfit[:, 0],
                lfit[:, 1],
                "-",
                color=color[ky],
                alpha=0.6,
                lw=4,
                label=lak[ky],
            )

        ha, la = ax.get_legend_handles_labels()
        leg = fig.legend(ha, la, loc="center right", numpoints=1)
        leg.draw_frame(False)

        ax.set_xlabel(col_name + " observed or imputed")
        ax.set_ylabel(col_name + " fitted")

        return fig

    def plot_imputed_hist(
        self,
        col_name,
        ax=None,
        imp_hist_args=None,
        obs_hist_args=None,
        all_hist_args=None,
    ):
        """
        Display imputed values for one variable as a histogram

        Parameters
        ----------
        col_name : str
            The name of the variable to be plotted.
        ax : matplotlib.axes.Axes, optional
            An axes on which to draw the histograms.  If not provided,
            one is created.
        imp_hist_args : dict, optional
            Keyword arguments to be passed to pyplot.hist when
            creating the histogram for imputed values.
        obs_hist_args : dict, optional
            Keyword arguments to be passed to pyplot.hist when
            creating the histogram for observed values.
        all_hist_args : dict, optional
            Keyword arguments to be passed to pyplot.hist when
            creating the histogram for all values.

        Returns
        -------
        Figure
            The matplotlib figure on which the histograms were drawn.
            In a Jupyter notebook, end the line with ``;`` or assign the result
            to avoid showing the figure twice.

        Notes
        -----
        The histograms are drawn with ``histtype="step"`` unless the
        keyword arguments give another ``histtype``.

        .. versionchanged:: 0.16.0

           The dictionaries of keyword arguments are not modified.  Before,
           ``histtype="step"`` was added to them.

        .. deprecated:: 0.16.0

           A Mapping that is not a dict as one of the keyword argument
           dictionaries gives a ``FutureWarning`` and will raise a
           ``TypeError`` in statsmodels 0.18.
        """

        from statsmodels.graphics import utils as gutils

        hist_args = []
        for name, args in (
            ("imp_hist_args", imp_hist_args),
            ("obs_hist_args", obs_hist_args),
            ("all_hist_args", all_hist_args),
        ):
            if isinstance(args, Mapping) and not isinstance(args, dict):
                warnings.warn(
                    f"A {name} that is a Mapping and not a dict is deprecated and "
                    "will raise a TypeError in statsmodels 0.18. It is used as a "
                    "dict. Pass a dict.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                args = dict(args)
            args = dict_like(args, name, optional=True)
            # A copy, so that the caller's dict does not get the histtype
            hist_args.append({"histtype": "step", **(args or {})})
        imp_hist_args, obs_hist_args, all_hist_args = hist_args

        if ax is None:
            fig, ax = gutils.create_mpl_ax(ax)
        else:
            fig = ax.get_figure()

        ax.set_position([0.1, 0.1, 0.7, 0.8])

        ixm = self.ix_miss[col_name]
        ixo = self.ix_obs[col_name]

        imp = self.data[col_name].iloc[ixm]
        obs = self.data[col_name].iloc[ixo]

        ha, la = [], []
        if len(imp) > 0:
            h = ax.hist(np.asarray(imp), **imp_hist_args)
            ha.append(h[-1][0])
            la.append("Imp")
        h1 = ax.hist(np.asarray(obs), **obs_hist_args)
        h2 = ax.hist(np.asarray(self.data[col_name]), **all_hist_args)
        ha.extend([h1[-1][0], h2[-1][0]])
        la.extend(["Obs", "All"])

        leg = fig.legend(ha, la, loc="center right", numpoints=1)
        leg.draw_frame(False)

        ax.set_xlabel(col_name)
        ax.set_ylabel("Frequency")

        return fig

    # Try to identify any auxiliary arrays (e.g., status vector in
    # PHReg) that need to be bootstrapped along with exog and endog.
    def _boot_kwds(self, kwds, rix):

        for k in kwds:
            v = kwds[k]

            # This is only relevant for ndarrays
            if not isinstance(v, np.ndarray):
                continue

            # Handle 1d vectors
            if (v.ndim == 1) and (v.shape[0] == len(rix)):
                kwds[k] = v[rix]

            # Handle 2d arrays
            if (v.ndim == 2) and (v.shape[0] == len(rix)):
                kwds[k] = v[rix, :]

        return kwds

    def _perturb_bootstrap(self, vname):
        """Perturb the model's parameters using a bootstrap"""

        endog, exog, init_kwds, fit_kwds = self.get_fitting_data(vname)

        m = len(endog)
        if isinstance(self.rng, np.random.RandomState):
            rix = self.rng.randint(0, m, m)
        else:
            rix = self.rng.integers(0, m, size=m)
        endog = endog[rix]
        exog = exog[rix, :]

        init_kwds = self._boot_kwds(init_kwds, rix)
        fit_kwds = self._boot_kwds(fit_kwds, rix)

        klass = self.model_class[vname]
        self.models[vname] = klass(endog, exog, **init_kwds)

        if self.regularized.get(vname):
            self.results[vname] = self.models[vname].fit_regularized(**fit_kwds)
        else:
            self.results[vname] = self.models[vname].fit(**fit_kwds)

        self.params[vname] = self.results[vname].params

    def _perturb_gaussian(self, vname):
        """
        Gaussian perturbation of model parameters

        The normal approximation to the sampling distribution of the
        parameter estimates is used to define the mean and covariance
        structure of the perturbation distribution.
        """

        endog, exog, init_kwds, fit_kwds = self.get_fitting_data(vname)

        klass = self.model_class[vname]
        self.models[vname] = klass(endog, exog, **init_kwds)
        self.results[vname] = self.models[vname].fit(**fit_kwds)

        cov = self.results[vname].cov_params()
        mu = self.results[vname].params
        self.params[vname] = self.rng.multivariate_normal(mean=mu, cov=cov)

    def perturb_params(self, vname):
        """
        Perturb the parameters of the imputation model for one variable

        The parameters are set using the perturbation method (either
        'gaussian' or 'boot') assigned to `vname`.

        Parameters
        ----------
        vname : str
            The name of the variable whose imputation model
            parameters are to be perturbed.
        """

        if self.perturbation_method[vname] == "gaussian":
            self._perturb_gaussian(vname)
        elif self.perturbation_method[vname] == "boot":
            self._perturb_bootstrap(vname)
        else:
            raise ValueError("unknown perturbation method")

    def impute(self, vname):
        """
        Impute missing values for a single variable

        Parameters
        ----------
        vname : str
            The name of the variable to be imputed.
        """
        # Wrap this in case we later add additional imputation
        # methods.
        self.impute_pmm(vname)

    def update(self, vname):
        """
        Impute missing values for a single variable

        This is a two-step process in which first the parameters are
        perturbed, then the missing values are re-imputed.

        Parameters
        ----------
        vname : str
            The name of the variable to be updated.
        """

        self.perturb_params(vname)
        self.impute(vname)

    # work-around for inconsistent predict return values
    def _get_predicted(self, obj):

        if isinstance(obj, np.ndarray):
            return obj
        elif isinstance(obj, pd.Series):
            return obj.values
        elif hasattr(obj, "predicted_values"):
            return obj.predicted_values
        else:
            raise ValueError(f"cannot obtain predicted values from {obj.__class__}")

    def impute_pmm(self, vname):
        """
        Use predictive mean matching to impute missing values

        Parameters
        ----------
        vname : str
            The name of the variable to be imputed.

        Notes
        -----
        The `perturb_params` method must be called first to define the
        model.

        Each missing value is replaced by the observed value of a donor,
        drawn with equal probability from the `k_pmm` observed cases whose
        predictions are closest to the prediction for the missing case.  If
        there are at most `k_pmm` observed cases, all of them are donors.

        .. versionchanged:: 0.16.0

           If there are fewer than `k_pmm` observed cases, all of them are
           donors with equal probability.  Before, the observed cases with
           the smallest and largest predictions were drawn too often.
        """

        k_pmm = self._k_pmm.get(vname, self.k_pmm)

        endog_obs, exog_obs, exog_miss, predict_obs_kwds, predict_miss_kwds = (
            self.get_split_data(vname)
        )
        # Every observed value is a donor if there are at most k_pmm of them
        k_pmm = min(k_pmm, len(endog_obs))

        # Predict imputed variable for both missing and non-missing
        # observations
        model = self.models[vname]
        pendog_obs = model.predict(self.params[vname], exog_obs, **predict_obs_kwds)
        pendog_miss = model.predict(self.params[vname], exog_miss, **predict_miss_kwds)

        pendog_obs = self._get_predicted(pendog_obs)
        pendog_miss = self._get_predicted(pendog_miss)

        # Jointly sort the observed and predicted endog values for the
        # cases with observed values.
        ii = np.argsort(pendog_obs)
        endog_obs = endog_obs[ii]
        pendog_obs = pendog_obs[ii]

        # Find the closest match to the predicted endog values for
        # cases with missing endog values.
        ix = np.searchsorted(pendog_obs, pendog_miss)

        # Get the indices for the closest k_pmm values on
        # either side of the closest index.
        ixm = ix[:, None] + np.arange(-k_pmm, k_pmm)[None, :]

        # Account for boundary effects
        msk = np.nonzero((ixm < 0) | (ixm > len(endog_obs) - 1))
        ixm = np.clip(ixm, 0, len(endog_obs) - 1)

        # Get the distances
        dx = pendog_miss[:, None] - pendog_obs[ixm]
        dx = np.abs(dx)
        dx[msk] = np.inf

        # Closest positions in ix, row-wise.
        dxi = np.argsort(dx, 1)[:, 0:k_pmm]

        # Choose a column for each row.
        if isinstance(self.rng, np.random.RandomState):
            ir = self.rng.randint(0, k_pmm, len(pendog_miss))
        else:
            ir = self.rng.integers(0, k_pmm, len(pendog_miss))

        # Unwind the indices
        jj = np.arange(dxi.shape[0])
        ix = dxi[(jj, ir)]
        iz = ixm[(jj, ix)]

        imputed_miss = np.array(endog_obs[iz]).squeeze()
        self._store_changes(vname, imputed_miss)


_mice_example_1 = """
    >>> import numpy as np
    >>> import pandas as pd
    >>> import statsmodels.api as sm
    >>> from statsmodels.imputation import mice
    >>> rng = np.random.default_rng(12345)
    >>> data = pd.DataFrame(rng.standard_normal((1000, 4)),
    ...                     columns=['x1', 'x2', 'x3', 'x4'])
    >>> data['y'] = data['x1'] - data['x3'] + rng.standard_normal(1000)
    >>> data.loc[::20, "x1"] = np.nan  # some values are missing
    >>> data.loc[3::25, "x2"] = np.nan
    >>> imp = mice.MICEData(data, rng=rng)
    >>> fml = 'y ~ x1 + x2 + x3 + x4'
    >>> mice_model = mice.MICE(fml, sm.OLS, imp)
    >>> results = mice_model.fit(10, 10, use_t=False)
    >>> summary = results.summary()

    ``print(summary)`` shows a table like this one:

    .. literalinclude:: ../plots/mice_example_1.txt
    """

_mice_example_2 = """
    >>> imp = mice.MICEData(data, rng=rng)
    >>> fml = 'y ~ x1 + x2 + x3 + x4'
    >>> mice_model = mice.MICE(fml, sm.OLS, imp)
    >>> results = []
    >>> for k in range(10):
    ...     x = mice_model.next_sample()
    ...     results.append(x)
    """


def _check_use_t(use_t, method):
    # Validate the use_t option of MICE.fit, MICE.combine and MI.fit; None
    # warns that the default changes, and keeps the normal distribution
    use_t = bool_like(use_t, "use_t", optional=True, strict=True)
    if use_t is None:
        warnings.warn(
            f"{method} uses the normal distribution for p-values and "
            "confidence intervals. After statsmodels 0.18 is released, the "
            "default will change to the t distribution with Barnard-Rubin "
            "degrees of freedom. Pass use_t=True to use the t distribution "
            "now, or use_t=False to keep the normal distribution and silence "
            "this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        use_t = False
    return use_t


def _barnard_rubin(lam, m, df_com):
    """
    Degrees of freedom and fraction of missing information for MI inference

    Parameters
    ----------
    lam : ndarray
        The proportion of the variance of each parameter estimate that is
        due to the missing data, (1 + 1/m) B / T.
    m : int
        The number of imputed data sets.
    df_com : float
        The degrees of freedom of the analysis model with complete data,
        inf for large-sample inference.

    Returns
    -------
    df : ndarray
        The degrees of freedom of Barnard and Rubin (1999), or the
        large-sample degrees of freedom of Rubin (1987) if `df_com` is inf.
    fmi : ndarray
        The fraction of missing information of Rubin (1987), which
        includes a term for the degrees of freedom.
    """
    # 1 / df = 1 / df_old + 1 / df_obs, with Rubin's df_old = (m - 1) / lam**2
    inv_df = lam**2 / (m - 1)
    if np.isfinite(df_com):
        df_obs = (df_com + 1) / (df_com + 3) * df_com * (1 - lam)
        inv_df = inv_df + 1 / df_obs
    df = 1 / inv_df
    fmi = lam + (1 - lam) * 2 / (df + 3)
    return df, fmi


def _restriction_inverse(cov, k):
    # Inverse of the covariance of k restrictions, and their number, reduced
    # to the rank of the covariance if it is singular (as in wald_test)
    rank = int(np.linalg.matrix_rank(cov))
    if rank < k:
        warnings.warn(
            "covariance of constraints does not have full rank. The number "
            f"of constraints is {k:d}, but rank is {rank:d}",
            ValueWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        k = rank
    return np.linalg.pinv(cov), k


class _MIInferenceMixin:
    # t_test, f_test and wald_test of the pooled results of the fits to m
    # imputed data sets.  The results hold the estimates of the fits,
    # _mi_params (m, k_params), their covariance matrices, _mi_cov
    # (m, k_params, k_params), the degrees of freedom of the analysis model
    # with complete data, _df_com, and the parameter names, _mi_names().

    def _mi_constraints(self, r_matrix, method):
        lc = FormulaManager().get_linear_constraints(
            r_matrix, self._mi_names(), func=f"{type(self).__name__}.{method}"
        )
        return lc.constraint_matrix, lc.constraint_values.ravel()

    def _mi_rubin(self, r_matrix):
        # Rubin's rules for each restriction on its own: the variance of the
        # pooled estimate and the Barnard-Rubin degrees of freedom
        m = self._mi_params.shape[0]
        total = np.diag(self.cov_params(r_matrix=r_matrix))
        between = np.var(self._mi_params @ r_matrix.T, axis=0, ddof=1)
        lam = (1 + 1 / m) * between / total
        df, _ = _barnard_rubin(lam, m, self._df_com)
        return total, df

    def _mi_d1(self, r_matrix, rbq):
        # The D1 statistic of Li, Raghunathan and Rubin (1991) and its
        # denominator degrees of freedom
        m = self._mi_params.shape[0]
        ubar = np.mean(r_matrix @ self._mi_cov @ r_matrix.T, axis=0)
        between = np.cov(self._mi_params @ r_matrix.T, rowvar=False)
        ubar_inv, k = _restriction_inverse(ubar, r_matrix.shape[0])
        riv = (1 + 1 / m) * np.trace(between @ ubar_inv) / k
        stat = rbq @ ubar_inv @ rbq / (k * (1 + riv))
        t = k * (m - 1)
        if t <= 4:
            # Li, Raghunathan and Rubin (1991) for few imputations, where the
            # formula of Reiter (2007) is not defined.  They can be larger
            # than the degrees of freedom with complete data, which cap them.
            df = t * (1 + 1 / k) * (1 + 1 / riv) ** 2 / 2
            df = min(df, self._df_com)
        elif np.isinf(self._df_com):
            df = 4 + (t - 4) * (1 + (1 - 2 / t) / riv) ** 2
        else:
            # Reiter (2007), which tends to the above as df_com grows
            a = riv * t / (t - 2)
            df_star = (self._df_com + 1) / (self._df_com + 3) * self._df_com
            c1 = df_star - 2 * (1 + a)
            c2 = df_star - 4 * (1 + a)
            z = 1 / c2 + (
                a**2 * c1 / ((1 + a) ** 2 * c2)
                + 8 * a**2 * c1 / ((1 + a) * c2**2)
                + 4 * a**2 / ((1 + a) * c2)
                + 4 * a**2 / (c2 * c1)
                + 16 * a**2 * c1 / c2**3
                + 8 * a**2 / c2**2
            ) / (t - 4)
            df = 4 + 1 / z
        return stat, k, df

    def t_test(self, r_matrix, cov_p=None, use_t=None, *, future_shape=None):
        r"""
        Compute a t-test for each linear hypothesis of the form Rb = q

        Parameters
        ----------
        r_matrix : array_like, str, or tuple
            One of:

            - array : If an array is given, a p x k 2d array or length k 1d
              array specifying the linear restrictions. It is assumed
              that the linear combination is equal to zero.
            - str : The full hypotheses to test can be given as a string.
              For example, ``"x1 = 0, x2 = 0"``.
            - tuple : A tuple of arrays in the form (R, q). If q is given,
              can be either a scalar or a length p row vector.

        cov_p : array_like, optional
            An alternative estimate for the parameter covariance matrix.
            If None is given, the pooled covariance matrix is used.  Only
            used with the normal distribution.
        use_t : bool, optional
            If True, the p-values use the t distribution with the
            Barnard-Rubin degrees of freedom of each hypothesis.  If False,
            they use the normal distribution.  The default is the `use_t`
            of the results.
        future_shape : bool, optional
            The shapes of ``sd``, ``tvalue``, ``statistic`` and ``pvalue`` for
            a single restriction. If True, they are 1-d arrays of shape (1,),
            as ``effect``. If False, ``sd``, ``tvalue`` and ``statistic`` have
            shape (1, 1) and ``pvalue`` is a 0-d array. None, the default,
            gives the same shapes as False with a ``FutureWarning``. With
            several restrictions, `future_shape` has no effect.

            .. versionadded:: 0.16.0

        Returns
        -------
        ContrastResults
            The results for the test are attributes of this results instance.
            The available results have the same elements as the parameter table
            in `summary()`.

        See Also
        --------
        f_test : Perform an F test of a joint hypothesis.
        wald_test : Perform a Wald test of a joint hypothesis.

        Notes
        -----
        The estimate of each restriction is the restriction of the pooled
        parameter estimates, and its variance is the restriction of the
        pooled covariance matrix :math:`T = W + (1 + 1/m) B`, which is the
        variance that Rubin's rules give for the estimates of the
        restriction in the fits to the :math:`m` imputed data sets.  With
        the t distribution, each restriction has the Barnard-Rubin degrees
        of freedom of these estimates, see the Notes of the results class.
        For a restriction that selects one parameter, they are its
        ``df_resid_inference``.

        .. versionchanged:: 0.16.0

           t_test pools the fits to the imputed data sets.  Before, it
           raised an exception.

        .. deprecated:: 0.16.0

           With a single restriction, the shapes (1, 1) of ``sd``, ``tvalue``
           and ``statistic`` and the 0-d ``pvalue`` are deprecated. In
           statsmodels 0.18 these will be 1-d arrays of shape (1,), which
           ``future_shape=True`` returns now.
        """
        use_t = bool_like(use_t, "use_t", strict=True, optional=True)
        future_shape = bool_like(
            future_shape, "future_shape", strict=True, optional=True
        )
        if use_t is None:
            use_t = self.use_t
        r_matrix, q_matrix = self._mi_constraints(r_matrix, "t_test")
        effect = r_matrix @ np.asarray(self.params)
        if use_t:
            if cov_p is not None:
                raise ValueError(
                    "cov_p cannot be used with the t distribution, whose degrees "
                    "of freedom use the fits to the imputed data sets"
                )
            var, df = self._mi_rubin(r_matrix)
        else:
            var = np.diag(self.cov_params(r_matrix=r_matrix, cov_p=cov_p))
        sd = np.sqrt(var)
        tvalue = (effect - q_matrix) / sd
        if use_t:
            res = ContrastResults(effect=effect, t=tvalue, sd=sd, df_denom=df)
        else:
            res = ContrastResults(
                effect=effect, statistic=tvalue, sd=sd, distribution="norm"
            )
        if r_matrix.shape[0] == 1:
            res = _apply_future_shape(res, future_shape, "t_test")
        return res

    def f_test(self, r_matrix, cov_p=None, invcov=None):
        """
        Compute the F-test for a joint linear hypothesis

        This is `wald_test` with the F distribution.

        Parameters
        ----------
        r_matrix : array_like, str, or tuple
            One of:

            - array : An r x k array where r is the number of restrictions to
              test and k is the number of regressors. It is assumed
              that the linear combination is equal to zero.
            - str : The full hypotheses to test can be given as a string.
              For example, ``"x1 = 0, x2 = 0"``.
            - tuple : A tuple of arrays in the form (R, q), ``q`` can be
              either a scalar or a length k row vector.

        cov_p : array_like, optional
            Not supported: the F test uses the covariance matrices of the
            fits to the imputed data sets, and a ValueError is raised if
            `cov_p` is given.
        invcov : array_like, optional
            Not supported: the F test uses the covariance matrices of the
            fits to the imputed data sets, and a ValueError is raised if
            `invcov` is given.

        Returns
        -------
        ContrastResults
            The results for the test are attributes of this results instance.

        See Also
        --------
        t_test : Perform a single hypothesis test.
        wald_test : Perform a Wald-test using a quadratic form.

        Notes
        -----
        The F test does not depend on the `use_t` of the results.  See
        `wald_test` for the statistic and its degrees of freedom.

        .. versionchanged:: 0.16.0

           f_test pools the fits to the imputed data sets.  Before, it
           raised an exception.
        """
        # matched here, so that the messages name f_test
        r_matrix = _match_constraint_labels(
            r_matrix, self._mi_names(), f"{type(self).__name__}.f_test"
        )
        return self.wald_test(
            r_matrix, cov_p=cov_p, invcov=invcov, use_f=True, scalar=True
        )

    def wald_test(
        self,
        r_matrix,
        cov_p=None,
        invcov=None,
        use_f=None,
        df_constraints=None,
        scalar=True,
        *,
        future_shape=None,
    ):
        r"""
        Compute a Wald-test for a joint linear hypothesis

        Parameters
        ----------
        r_matrix : array_like, str, or tuple
            One of:

            - array : An r x k array where r is the number of restrictions to
              test and k is the number of regressors. It is assumed that the
              linear combination is equal to zero.
            - str : The full hypotheses to test can be given as a string.
              For example, ``"x1 = 0, x2 = 0"``.
            - tuple : A tuple of arrays in the form (R, q), ``q`` can be
              either a scalar or a length p row vector.

        cov_p : array_like, optional
            An alternative estimate for the parameter covariance matrix.
            If None is given, the pooled covariance matrix is used.  Only
            used with the chi-square distribution.
        invcov : array_like, optional
            A q x q array to specify an inverse covariance matrix based on a
            restrictions matrix.  Only used with the chi-square distribution.
        use_f : bool, optional
            If True, the test uses the F distribution, see Notes.  If False,
            it uses the chi-square distribution.  The default is the
            `use_t` of the results.
        df_constraints : int, optional
            The number of constraints. If not provided the number of
            constraints is determined from r_matrix.  Only used with the
            chi-square distribution.
        scalar : bool, optional
            Flag indicating whether the Wald test statistic and its p-value
            should be returned as floats (the default) or as arrays, see
            `future_shape`.
        future_shape : bool, optional
            The shapes of the statistic and the p-value with ``scalar=False``.
            If True, they are 1-d arrays of shape (1,). If False, the
            statistic has shape (1, 1) and the p-value is a 0-d array. None,
            the default, gives the same shapes as False with a
            ``FutureWarning``. With ``scalar=True``, `future_shape` has no
            effect.

            .. versionadded:: 0.16.0

        Returns
        -------
        ContrastResults
            The results for the test are attributes of this results instance.

        See Also
        --------
        f_test : Perform an F test of a joint hypothesis.
        t_test : Perform a single hypothesis test.

        Notes
        -----
        With the chi-square distribution, the test is the Wald test of the
        pooled parameter estimates with the pooled covariance matrix.

        With the F distribution, a single restriction is tested with the
        t test of `t_test`: the statistic is the square of its t statistic,
        with its Barnard-Rubin degrees of freedom.  Two or more restrictions
        :math:`R b = q` are tested with the D1 statistic of Li, Raghunathan
        and Rubin (1991),

        .. math::

           D_1 = \frac{(R \bar{b} - q)' \bar{U}^{-1} (R \bar{b} - q)}
           {k (1 + r)}, \quad r = \left(1 + \frac{1}{m}\right)
           \frac{\mathrm{tr}(B \bar{U}^{-1})}{k},

        where :math:`k` is the number of restrictions, :math:`\bar{U}` the
        average covariance matrix of the restrictions in the fits to the
        :math:`m` imputed data sets and :math:`B` the sample covariance
        matrix of their estimates.  The denominator degrees of freedom are
        those of Reiter (2007), which use the degrees of freedom of the
        analysis model with complete data, or those of Li, Raghunathan and
        Rubin (1991) if these are infinite.  Reiter's formula needs
        :math:`k (m - 1) > 4`.  With fewer imputations, the degrees of
        freedom are those of Li, Raghunathan and Rubin (1991) for few
        imputations, but at most the degrees of freedom with complete data.

        .. versionchanged:: 0.16.0

           wald_test pools the fits to the imputed data sets.  Before, it
           raised an exception, except for the chi-square test of
           `MIResults`.

        .. deprecated:: 0.16.0

           With ``scalar=False``, the shape (1, 1) of the statistic and the
           0-d p-value are deprecated. In statsmodels 0.18 both will be 1-d
           arrays of shape (1,), which ``future_shape=True`` returns now.

        References
        ----------
        .. [1] Li, K. H., Raghunathan, T. E. and Rubin, D. B. (1991).
           Large-sample significance levels from multiply imputed data
           using moment-based statistics and an F reference distribution.
           Journal of the American Statistical Association, 86(416),
           1065-1073.
        .. [2] Reiter, J. P. (2007). Small-sample degrees of freedom for
           multi-component significance tests with multiple imputation for
           missing data. Biometrika, 94(2), 502-508.
        """
        use_f = bool_like(use_f, "use_f", strict=True, optional=True)
        scalar = bool_like(scalar, "scalar", strict=True)
        future_shape = bool_like(
            future_shape, "future_shape", strict=True, optional=True
        )
        if use_f is None:
            use_f = self.use_t
        r_matrix, q_matrix = self._mi_constraints(r_matrix, "wald_test")
        rbq = r_matrix @ np.asarray(self.params) - q_matrix
        k = r_matrix.shape[0]
        if use_f:
            if cov_p is not None or invcov is not None or df_constraints is not None:
                raise ValueError(
                    "cov_p, invcov and df_constraints cannot be used with the F "
                    "distribution, which uses the fits to the imputed data sets"
                )
            if k == 1:
                var, df = self._mi_rubin(r_matrix)
                stat, df = rbq**2 / var, df[0]
            else:
                stat, k, df = self._mi_d1(r_matrix, rbq)
        else:
            if invcov is None:
                cov = self.cov_params(r_matrix=r_matrix, cov_p=cov_p)
                invcov, k = _restriction_inverse(cov, k)
            if df_constraints is not None:
                k = df_constraints
            stat = rbq @ invcov @ rbq
        stat = float(np.squeeze(stat)) if scalar else np.reshape(stat, 1)
        if use_f:
            res = ContrastResults(F=stat, df_denom=float(df), df_num=k)
        else:
            res = ContrastResults(
                chi2=stat,
                df_denom=k,
                statistic=stat,
                distribution="chi2",
                dist_args=(k,),
            )
        if not scalar:
            res = _apply_future_shape(res, future_shape, "wald_test")
        return res


class MICE:

    __doc__ = f"""\
    Multiple Imputation with Chained Equations

    This class can be used to fit most statsmodels models to data sets
    with missing values using the 'multiple imputation with chained
    equations' (MICE) approach.

    Parameters
    ----------
    model_formula : str
        The model formula to be fit to the imputed data sets.  This
        formula is for the 'analysis model'.
    model_class : statsmodels model
        The model to be fit to the imputed data sets.  This model
        class is for the 'analysis model'.  The results returned by its
        ``fit`` method, wrapped or not, must provide ``params``,
        ``cov_params()`` and ``scale``.

        .. versionchanged:: 0.16.0

           Results without a ``_results`` attribute, for example those of
           ``PHReg``, are accepted.
    data : MICEData
        MICEData object containing the data set for which
        missing values will be imputed
    n_skip : int, optional
        The number of imputed datasets to skip between consecutive
        imputed datasets that are used for analysis.
    init_kwds : dict-like, optional
        Dictionary of keyword arguments passed to the init method
        of the analysis model.
    fit_kwds : dict-like, optional
        Dictionary of keyword arguments passed to the fit method
        of the analysis model.

    Examples
    --------
    Run all MICE steps and obtain results:
    {_mice_example_1}

    Obtain a sequence of fitted analysis models without combining
    to obtain summary:
    {_mice_example_2}
    """

    def __init__(
        self, model_formula, model_class, data, n_skip=3, init_kwds=None, fit_kwds=None
    ):

        self.model_formula = model_formula
        self.model_class = model_class
        self.n_skip = n_skip
        self.data = data
        self.results_list = []

        self.init_kwds = init_kwds if init_kwds is not None else {}
        self.fit_kwds = fit_kwds if fit_kwds is not None else {}

    def next_sample(self):
        """
        Perform one complete MICE iteration

        A single MICE iteration updates all missing values using their
        respective imputation models, then fits the analysis model to
        the imputed data.

        Returns
        -------
        result : Results
            The results instance for the analysis model, obtained by
            fitting the analysis model to one imputed data set.

        Notes
        -----
        This function fits the analysis model and returns the
        results instance obtained from the fit.  The result is not
        stored by the class and is not used in any subsequent calls to
        `combine`.  Use `fit` to run all MICE steps together and
        obtain summary results.

        The complete cycle of missing value imputation followed by
        fitting the analysis model is repeated `n_skip + 1` times and
        the results from the final fit are returned.
        """

        # Impute missing values
        self.data.update_all(self.n_skip + 1)
        fit_kwds = dict(self.fit_kwds)
        if len(self.results_list) > 0:
            fit_kwds["start_params"] = self.results_list[-1].params

        # Fit the analysis model.
        model = self.model_class.from_formula(
            self.model_formula, self.data.data, **self.init_kwds
        )
        result = model.fit(**fit_kwds)

        return result

    def fit(self, n_burnin=10, n_imputations=10, *, use_t=None):
        """
        Fit a model using MICE

        Parameters
        ----------
        n_burnin : int, optional
            The number of burn-in cycles to skip.
        n_imputations : int, optional
            The number of data sets to impute
        use_t : bool, optional
            If True, the p-values and confidence intervals use the t
            distribution with the Barnard-Rubin degrees of freedom of each
            parameter, and the fraction of missing information includes a
            term for the degrees of freedom. If False, they use the normal
            distribution. The default uses the normal distribution and
            issues a ``FutureWarning``. See `combine` and `MICEResults`.

            .. versionadded:: 0.16.0

            .. deprecated:: 0.16.0

               After statsmodels 0.18 is released, the default will change
               to the t distribution. Pass ``use_t=True`` to use it now, or
               ``use_t=False`` to keep the normal distribution and silence
               the warning.

        Returns
        -------
        MICEResults
            The results of the MICE analysis, obtained by pooling the
            results of the analysis model fit to each imputed data
            set.
        """
        use_t = _check_use_t(use_t, "MICE.fit")

        # Run without fitting the analysis model
        self.data.update_all(n_burnin)

        # Reset so that repeated calls to fit do not pool results across
        # calls (results_list would otherwise keep growing).
        self.results_list = []

        for _ in range(n_imputations):
            result = self.next_sample()
            self.results_list.append(result)

        self.endog_names = result.model.endog_names
        self.exog_names = result.model.exog_names

        return self.combine(use_t=use_t)

    def combine(self, *, use_t=None):
        """
        Pool MICE imputation results

        This method can only be used after the `fit` method has been
        called.  Returns estimates and standard errors of the analysis
        model parameters.

        Parameters
        ----------
        use_t : bool, optional
            If True, the p-values and confidence intervals use the t
            distribution with the Barnard-Rubin degrees of freedom of each
            parameter, and the fraction of missing information includes a
            term for the degrees of freedom. The degrees of freedom of the
            analysis model with complete data are the ``df_resid`` of its
            last fit, or infinite if its results have no ``df_resid``
            (Rubin's large-sample degrees of freedom). If False, they use
            the normal distribution. The default uses the normal
            distribution and issues a ``FutureWarning``. See
            `MICEResults`.

            .. versionadded:: 0.16.0

            .. deprecated:: 0.16.0

               After statsmodels 0.18 is released, the default will change
               to the t distribution. Pass ``use_t=True`` to use it now, or
               ``use_t=False`` to keep the normal distribution and silence
               the warning.

        Returns
        -------
        MICEResults
            The pooled parameter estimates and covariance matrix,
            along with the fraction of missing information for each
            parameter.
        """
        use_t = _check_use_t(use_t, "MICE.combine")

        # Extract a few things from the models that were fit to
        # imputed data sets.
        params_list = []
        cov_list = []
        cov_within = 0.0
        scale_list = []
        for results in self.results_list:
            results_uw = maybe_unwrap_results(results)
            params_list.append(results_uw.params)
            cov_list.append(results_uw.cov_params())
            cov_within += cov_list[-1]
            scale_list.append(results.scale)
        params_list = np.asarray(params_list)
        scale_list = np.asarray(scale_list)

        # The estimated parameters for the MICE analysis
        params = params_list.mean(0)

        # The average of the within-imputation covariances
        cov_within /= len(self.results_list)

        # The between-imputation covariance
        cov_between = np.cov(params_list.T)

        # The estimated covariance matrix for the MICE analysis
        f = 1 + 1 / float(len(self.results_list))
        cov_params = cov_within + f * cov_between

        # Fraction of missing information
        fmi = f * np.diag(cov_between) / np.diag(cov_params)

        # Set up a results instance
        scale = float(np.mean(scale_list))
        results = MICEResults(self, params, cov_params / scale)
        results.scale = scale
        results.frac_miss_info = fmi
        results.lambda_ = fmi
        # The fits, for t_test, f_test and wald_test
        df_com = getattr(self.results_list[-1], "df_resid", np.inf)
        results._mi_params = params_list
        results._mi_cov = np.asarray(cov_list)
        results._df_com = df_com
        if use_t:
            df, results.frac_miss_info = _barnard_rubin(
                fmi, len(self.results_list), df_com
            )
            results.use_t = True
            results.df_resid = df_com
            results.df_resid_inference = df
        results.exog_names = self.exog_names
        results.endog_names = self.endog_names
        results.model_class = self.model_class

        return results


class MICEResults(_MIInferenceMixin, LikelihoodModelResults):
    r"""
    Results of a MICE analysis

    Holds the parameter estimates and covariance matrix obtained by
    pooling the results of an analysis model fit to each of a
    sequence of multiply imputed data sets, along with the fraction
    of missing information for each parameter.  Instances are
    returned by `MICE.fit` and `MICE.combine`.

    Parameters
    ----------
    model : MICE
        The MICE instance whose analysis model results are pooled.
    params : ndarray
        The pooled parameter estimates.
    normalized_cov_params : ndarray
        The pooled covariance matrix of the parameter estimates divided
        by the scale.

    Attributes
    ----------
    params : ndarray
        The pooled parameter estimates, averaged across the analysis
        models fit to the imputed data sets.
    normalized_cov_params : ndarray
        The pooled covariance matrix of the parameter estimates,
        normalized by `scale`.
    scale : float
        The average scale parameter across the analysis models fit
        to the imputed data sets.
    frac_miss_info : ndarray
        The fraction of missing information for each parameter.  See
        Notes.
    lambda_ : ndarray
        The proportion of the variance of each parameter estimate that is
        due to the missing data.  See Notes.

        .. versionadded:: 0.16.0
    use_t : bool
        Whether the p-values and confidence intervals use the t
        distribution.
    df_resid : float
        The degrees of freedom of the analysis model with complete data:
        the ``df_resid`` of its last fit, or inf if its results have no
        ``df_resid``.  Only set if `use_t` is True.

        .. versionadded:: 0.16.0
    df_resid_inference : ndarray
        The Barnard-Rubin degrees of freedom of each parameter, which the
        p-values and confidence intervals use.  Only set if `use_t` is
        True.

        .. versionadded:: 0.16.0
    exog_names : list of str
        The names of the explanatory variables in the analysis
        model.
    endog_names : str
        The name of the dependent variable in the analysis model.
    model_class : statsmodels model
        The model class used to fit the analysis model to each
        imputed data set.

    See Also
    --------
    MICE.fit
    MICE.combine

    Notes
    -----
    The results of the :math:`m` imputed data sets are pooled with
    Rubin's rules.  The covariance matrix of the pooled estimates is
    :math:`T = W + (1 + 1/m) B`, where :math:`W` is the average of the
    covariance matrices of the analysis models and :math:`B` is the sample
    covariance matrix of their parameter estimates.  The proportion of the
    variance of a parameter estimate that is due to the missing data is
    :math:`\lambda = (1 + 1/m) B_{jj} / T_{jj}` (``lambda_``).

    If `use_t` is False, the p-values and confidence intervals use the
    normal distribution, and the fraction of missing information is
    :math:`\lambda`, which does not include a small-sample adjustment for
    the degrees of freedom.

    If `use_t` is True, they use the t distribution with the degrees of
    freedom of Barnard and Rubin (1999)

    .. math::

       \nu = \left(\frac{1}{\nu_{old}} + \frac{1}{\nu_{obs}}\right)^{-1},
       \quad \nu_{old} = \frac{m - 1}{\lambda^2},
       \quad \nu_{obs} = \frac{\nu_{com} + 1}{\nu_{com} + 3} \nu_{com}
       (1 - \lambda),

    where :math:`\nu_{com}` is the degrees of freedom of the analysis model
    with complete data (``df_resid``).  If it is infinite,
    :math:`\nu = \nu_{old}` is the large-sample degrees of freedom of
    Rubin (1987).  The fraction of missing information is then
    :math:`\lambda + 2 (1 - \lambda) / (\nu + 3)` (Rubin, 1987).

    By default, `t_test` and `wald_test` follow `use_t`: with the t and F
    distributions, they use degrees of freedom for multiple imputation, and
    with the normal and chi-square distributions, the pooled covariance
    matrix.  `f_test` always uses the F distribution.

    References
    ----------
    .. [1] Barnard, J. and Rubin, D. B. (1999). Small-sample degrees of
       freedom with multiple imputation. Biometrika, 86(4), 948-955.
    .. [2] Rubin, D. B. (1987). Multiple Imputation for Nonresponse in
       Surveys. New York: Wiley.
    """

    def __init__(self, model, params, normalized_cov_params):

        super().__init__(model, params, normalized_cov_params)

    def _mi_names(self):
        return self.exog_names

    def summary(self, title=None, alpha=0.05):
        """
        Summarize the results of running MICE

        Parameters
        ----------
        title : str, optional
            Title for the top table. If not None, then this replaces
            the default title
        alpha : float, optional
            Significance level for the confidence intervals

        Returns
        -------
        Summary
            This holds the summary tables and text, which can be
            printed or converted to various output formats.
        """

        from statsmodels.iolib import summary2

        smry = summary2.Summary()
        float_format = "%8.3f"

        info = {}
        info["Method:"] = "MICE"
        info["Model:"] = self.model_class.__name__
        info["Dependent variable:"] = self.endog_names
        info["Sample size:"] = f"{self.model.data.data.shape[0]:d}"
        info["Scale"] = f"{self.scale:.2f}"
        info["Num. imputations"] = f"{len(self.model.results_list):d}"

        smry.add_dict(info, align="l", float_format=float_format)

        param = summary2.summary_params(self, alpha=alpha)
        param["FMI"] = self.frac_miss_info

        smry.add_df(param, float_format=float_format)
        smry.add_title(title=title, results=self)

        return smry
