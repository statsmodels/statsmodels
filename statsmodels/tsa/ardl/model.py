from __future__ import annotations

from statsmodels.compat.pandas import call_cached_func, deprecate_kwarg

from collections import defaultdict
from collections.abc import Hashable, Mapping, Sequence
from itertools import combinations, product
import textwrap
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.base.data import PandasData
import statsmodels.base.wrapper as wrap
from statsmodels.formula.formulatools import advance_eval_env
from statsmodels.iolib.summary import Summary, summary_params
from statsmodels.regression.linear_model import OLS
from statsmodels.tools._decorators import _returns_python_scalars, cache_readonly
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    float_like,
    int_like,
    is_bool_like,
    is_int_like,
    string_like,
)
from statsmodels.tools.docstring import Docstring, Parameter, remove_parameters
from statsmodels.tools.docstring_helpers import Appender, Substitution
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    SpecificationWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tsa._lagselect import nested_lag_ols
from statsmodels.tsa.ar_model import (
    AROrderSelectionResults,
    AutoReg,
    AutoRegResults,
    InformationCriteria,
    sumofsq,
)
from statsmodels.tsa.base import tsa_model
from statsmodels.tsa.deterministic import TimeTrend
from statsmodels.tsa.tsatools import lagmat

if TYPE_CHECKING:
    import datetime as dt

    import matplotlib.figure

    from statsmodels.tools.typing import (
        ArrayLike1D,
        ArrayLike2D,
        Float64Array,
        NDArray,
    )
    from statsmodels.tsa.deterministic import DeterministicProcess

__all__ = [
    "ARDL",
    "UECM",
    "ARDLOrderSelectionResults",
    "ARDLResults",
    "BoundsTestResult",
    "UECMResults",
    "ardl_select_order",
]


class BoundsTestResult(NamedTuple):
    """
    Result of :meth:`UECMResults.bounds_test`, the PSS cointegration
    bounds test.

    Parameters
    ----------
    statistic : float
        The F-type test statistic favored in PSS.
    critical_values : DataFrame
        The critical values for the test statistic, with columns "lower"
        and "upper" indexed by percentile.
    pvalue : Series
        The p-values corresponding to the "lower" and "upper" bounds of
        the test statistic.
    null : str
        The null hypothesis, "No Cointegration".
    alternative : str
        The alternative hypothesis, "Possible Cointegration".
    """

    statistic: float
    critical_values: pd.DataFrame
    pvalue: pd.Series
    null: str
    alternative: str

    def __repr__(self):
        return f"""\
{self.__class__.__name__}
Stat: {self.statistic:0.5f}
Upper P-value: {self.pvalue["upper"]:0.3g}
Lower P-value: {self.pvalue["lower"]:0.3g}
Null: {self.null}
Alternative: {self.alternative}
"""


_UECMOrder = int | dict[Hashable, int | None] | None

_ARDLOrder = (
    int | _UECMOrder | Sequence[int] | dict[Hashable, int | Sequence[int] | None] | None
)


def _order_fixed_columns(fixed, orig_fixed):
    """
    Put the columns of a DataFrame of fixed variables in the order of the model

    The columns are only reordered if both are DataFrames with the same names.
    """
    if (
        isinstance(fixed, pd.DataFrame)
        and isinstance(orig_fixed, pd.DataFrame)
        and orig_fixed.columns.is_unique
        and fixed.shape[1] == orig_fixed.shape[1]
        and set(fixed.columns) == set(orig_fixed.columns)
    ):
        return fixed[orig_fixed.columns]
    return fixed


def _check_order(order: int | Sequence[int] | None, causal: bool) -> bool:
    if order is None:
        return True
    if is_int_like(order):
        if int(order) < int(causal):
            raise ValueError(
                f"integer orders must be at least {int(causal)} when causal "
                f"is {causal}."
            )
        return True
    for v in order:
        if not is_int_like(v):
            raise TypeError("sequence orders must contain non-negative integer values")
    order = [int(v) for v in order]
    if len(set(order)) != len(order) or min(order) < 0:
        raise ValueError("sequence orders must contain distinct non-negative values")
    if int(causal) and min(order) < 1:
        raise ValueError(
            "sequence orders must be strictly positive when causal is True"
        )
    return True


def _int_from_bool_order(order: _ARDLOrder) -> _ARDLOrder:
    """
    Replace the bools of an order with 0 and 1, which is deprecated

    Only Python bools are replaced, since np.bool_ has always raised.
    """
    found = []

    def convert(value):
        if isinstance(value, bool):
            found.append(value)
            return int(value)
        if isinstance(value, (list, tuple)):
            return type(value)(convert(v) for v in value)
        return value

    if isinstance(order, Mapping):
        converted = {key: convert(value) for key, value in order.items()}
    else:
        converted = convert(order)
    if not found:
        return order
    warnings.warn(
        "A bool in order is deprecated and will raise a TypeError in "
        "statsmodels 0.18. True is used as 1 and False as 0. Pass an int.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return converted


def _format_order(
    exog: ArrayLike2D, order: _ARDLOrder, causal: bool
) -> dict[Hashable, list[int]]:
    keys: list[Hashable]
    exog_order: dict[Hashable, int | Sequence[int] | None]
    if exog is None and (order in (0, None) or not order):
        # order is `{}`, the resolved (already-formatted) empty order that
        # a no-exog model's own _order attribute holds -- ARDLResults.apply
        # and .append round-trip _order back through this function when
        # cloning a fitted model onto new data, so `order in (0, None)`
        # alone isn't enough: an empty dict is truthy-equal to neither `0`
        # nor `None`, so without this it falls through to the array_like
        # call below and raises on the None exog that's completely
        # legitimate for a model that never had exog to begin with.
        return {}
    if not isinstance(exog, pd.DataFrame):
        exog = array_like(exog, "exog", ndim=2, maxdim=2)
        keys = list(range(exog.shape[1]))
    else:
        if not exog.columns.is_unique:
            # The columns are selected by name, so that a duplicated name
            # selects several columns
            duplicated = exog.columns[exog.columns.duplicated()].unique()
            names = ", ".join(str(name) for name in duplicated)
            if order is not None:
                raise ValueError(
                    "The column names of exog must be unique. Duplicated names: "
                    f"{names}."
                )
            # No column is selected, so that the model does not use exog
            warnings.warn(
                "An exog with duplicated column names is deprecated and will "
                "raise a ValueError in statsmodels 0.18, also when order is "
                f"None and exog is not used. Duplicated names: {names}. Pass "
                "unique column names or no exog.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        keys = list(exog.columns)
    if order is None:
        exog_order = dict.fromkeys(keys)
    elif isinstance(order, Mapping):
        # Column indices can be numpy integers
        order = {
            int(key) if is_int_like(key, strict=True) else key: value
            for key, value in order.items()
        }
        exog_order = order
        missing = set(keys).difference(order.keys())
        extra = set(order.keys()).difference(keys)
        if extra:
            msg = (
                "order dictionary contains keys for exogenous "
                "variable(s) that are not contained in exog"
            )
            msg += " Extra keys: "
            msg += ", ".join(sorted([str(v) for v in extra])) + "."
            raise ValueError(msg)
        if not isinstance(exog, pd.DataFrame):
            # A float or bool key equal to a column index passes the check
            # above, but cannot select the column
            non_int = [key for key in order if not is_int_like(key, strict=True)]
            if non_int:
                raise TypeError(
                    "order dictionary keys must be integer column indices when "
                    "exog is not a DataFrame. Keys that are not integers: "
                    + ", ".join(str(key) for key in non_int)
                    + "."
                )
        if missing:
            msg = (
                "exog contains variables that are missing from the order "
                "dictionary.  Missing keys: "
            )
            msg += ", ".join([str(k) for k in missing]) + "."
            warnings.warn(
                msg, SpecificationWarning, stacklevel=_stacklevel_outside_statsmodels()
            )

        for key in exog_order:
            _check_order(exog_order[key], causal)
    elif is_int_like(order):
        _check_order(order, causal)
        exog_order = {k: int(order) for k in keys}
    else:
        _check_order(order, causal)
        exog_order = {k: list(order) for k in keys}
    final_order: dict[Hashable, list[int]] = {}
    for key in exog_order:
        value = exog_order[key]
        if value is None:
            continue
        assert value is not None
        if is_int_like(value):
            final_order[key] = list(range(int(causal), int(value) + 1))
        else:
            final_order[key] = [int(lag) for lag in value]

    return final_order


class ARDL(AutoReg):
    r"""
    Autoregressive Distributed Lag (ARDL) Model

    Parameters
    ----------
    endog : array_like
        A 1-d endogenous response variable. The dependent variable.
    lags : int, sequence of int, or None
        The number of lags to include in the model if an integer or the
        list of lag indices to include.  For example, [1, 4] will only
        include lags 1 and 4 while lags=4 will include lags 1, 2, 3, and 4.
        None excludes all AR lags, and behaves identically to 0.

        .. versionchanged:: 0.16.0

           A 0-d array that holds an integer is a number of lags, as an int
           is. It raised a TypeError.
    exog : array_like, optional
        Exogenous variables to include in the model. Either a DataFrame or
        an 2-d array-like structure that can be converted to a NumPy array.
        The column names of a DataFrame must be unique.

        .. versionchanged:: 0.16.0

            A DataFrame with duplicated column names raises a ValueError.
            The regressors of such a DataFrame and their names were wrong.

        .. deprecated:: 0.16.0

            With `order` None, so that exog is not used, duplicated column
            names are accepted with a FutureWarning. They will raise a
            ValueError in statsmodels 0.18.
    order : int, sequence of int, or dict, optional
        If int, uses lags 0, 1, ..., order for all exog variables. If
        sequence of int, uses the ``order`` for all variables. If a dict,
        applies the lags series by series. If ``exog`` is anything other
        than a DataFrame, the keys are the column index of exog (e.g., 0,
        1, ...). If a DataFrame, keys are column names.

        .. versionchanged:: 0.16.0

            The int values of a dict can be numpy integers. They raised a
            TypeError. If ``exog`` is not a DataFrame, the keys can be numpy
            integers too. They raised an AssertionError. A float with an
            integral value, such as 2.0, is an order as an int is, also in a
            sequence or as a value of a dict. They raised a TypeError.

        .. deprecated:: 0.16.0

            A bool, also in a sequence or as a value of a dict, is deprecated.
            True is used as 1 and False as 0 with a FutureWarning. A bool
            will raise a TypeError in statsmodels 0.18.
    fixed : array_like, optional
        Additional fixed regressors that are not lagged.
    causal : bool, optional
        Whether to include lag 0 of exog variables.  If True, only includes
        lags 1, 2, ...
    trend : {'n', 'c', 't', 'ct', 'ctt'}, optional
        The trend to include in the model:

        * 'n' - No trend.
        * 'c' - Constant only.
        * 't' - Time trend only.
        * 'ct' - Constant and time trend.
        * 'ctt' - Constant, time trend, and quadratic time trend.

        The default is 'c'.

    seasonal : bool, optional
        Flag indicating whether to include seasonal dummies in the model. If
        seasonal is True and trend includes 'c', then the first period
        is excluded from the seasonal terms.
    deterministic : DeterministicProcess, optional
        A deterministic process.  If provided, trend and seasonal are ignored.
        A warning is raised if trend is not "n" and seasonal is not False.
    hold_back : int, optional
        Initial observations to exclude from the estimation sample.  If None,
        then hold_back is equal to the maximum lag in the model.  Set to a
        non-zero value to produce comparable models with different lag
        length.  For example, to compare the fit of a model with lags=3 and
        lags=1, set hold_back=3 which ensures that both models are estimated
        using observations 3,...,nobs. hold_back must be >= the maximum lag in
        the model.

        .. versionchanged:: 0.16.0

            With hold_back None and a largest exog lag above the largest
            endog lag, ``nobs`` of the model and its results is the number of
            observations used in estimation. It counted the observations
            excluded by the extra exog lags, so ``llf``, the information
            criteria, ``sigma2``, ``df_resid`` and the p-values were wrong.
    period : int, optional
        The period of the data. Only used if seasonal is True. This parameter
        can be omitted if using a pandas object for endog that contains a
        recognized frequency.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no NaN
        checking is done. If 'drop', any observations with NaNs are dropped.
        If 'raise', an error is raised. Default is 'none'.

    See Also
    --------
    statsmodels.tsa.ar_model.AutoReg
        Autoregressive model estimation with optional exogenous regressors
    statsmodels.tsa.ardl.UECM
        Unconstrained Error Correction Model estimation
    statsmodels.tsa.statespace.sarimax.SARIMAX
        Seasonal ARIMA model estimation with optional exogenous regressors
    statsmodels.tsa.arima.model.ARIMA
        ARIMA model estimation

    Notes
    -----
    The full specification of an ARDL is

    .. math ::

       Y_t = \delta_0 + \delta_1 t + \delta_2 t^2
             + \sum_{i=1}^{s-1} \gamma_i I_{[(\mod(t,s) + 1) = i]}
             + \sum_{j=1}^p \phi_j Y_{t-j}
             + \sum_{l=1}^k \sum_{m=0}^{o_l} \beta_{l,m} X_{l, t-m}
             + Z_t \lambda
             + \epsilon_t

    where :math:`\delta_\bullet` capture trends, :math:`\gamma_\bullet`
    capture seasonal shifts, s is the period of the seasonality, p is the
    lag length of the endogenous variable, k is the number of exogenous
    variables :math:`X_{l}`, :math:`o_l` is included the lag length of
    :math:`X_{l}`, :math:`Z_t` are ``r`` included fixed regressors and
    :math:`\epsilon_t` is a white noise shock. If ``causal`` is ``True``,
    then the 0-th lag of the exogenous variables is not included and the
    sum starts at ``m=1``.

    See the notebook `Autoregressive Distributed Lag Models
    <../examples/notebooks/generated/autoregressive_distributed_lag.html>`__
    for an overview.

    Examples
    --------
    >>> from statsmodels.tsa.api import ARDL
    >>> from statsmodels.datasets import danish_data
    >>> data = danish_data.load_pandas().data
    >>> lrm = data.lrm
    >>> exog = data[["lry", "ibo", "ide"]]

    A basic model where all variables have 3 lags included

    >>> mod = ARDL(data.lrm, 3, data[["lry", "ibo", "ide"]], 3)
    >>> mod.ardl_order
    (3, 3, 3, 3)

    A dictionary can be used to pass custom lag orders

    >>> mod = ARDL(data.lrm, [1, 3], exog, {"lry": 1, "ibo": 3, "ide": 2})
    >>> mod.dl_lags
    {'lry': [0, 1], 'ibo': [0, 1, 2, 3], 'ide': [0, 1, 2]}

    Setting causal removes the 0-th lag from the exogenous variables

    >>> exog_lags = {"lry": 1, "ibo": 3, "ide": 2}
    >>> mod = ARDL(data.lrm, [1, 3], exog, exog_lags, causal=True)
    >>> mod.dl_lags
    {'lry': [1], 'ibo': [1, 2, 3], 'ide': [1, 2]}

    A dictionary can also be used to pass specific lags to include.
    Sequences hold the specific lags to include, while integers are expanded
    to include [0, 1, ..., lag]. If causal is True, then the 0-th lag is
    excluded.

    >>> mod = ARDL(lrm, [1, 3], exog, {"lry": [0, 1], "ibo": [0, 1, 3], "ide": 2})
    >>> mod.dl_lags
    {'lry': [0, 1], 'ibo': [0, 1, 3], 'ide': [0, 1, 2]}

    When using NumPy arrays, the dictionary keys are the column index.

    >>> import numpy as np
    >>> lrma = np.asarray(lrm)
    >>> exoga = np.asarray(exog)
    >>> mod = ARDL(lrma, 3, exoga, {0: [0, 1], 1: [0, 1, 3], 2: 2})
    >>> mod.dl_lags
    {0: [0, 1], 1: [0, 1, 3], 2: [0, 1, 2]}
    """

    def __init__(
        self,
        endog: Sequence[float] | pd.Series | ArrayLike2D,
        lags: int | Sequence[int] | None,
        exog: ArrayLike2D | None = None,
        order: _ARDLOrder = 0,
        trend: Literal["n", "c", "ct", "ctt"] = "c",
        *,
        fixed: ArrayLike2D | None = None,
        causal: bool = False,
        seasonal: bool = False,
        deterministic: DeterministicProcess | None = None,
        hold_back: int | None = None,
        period: int | None = None,
        missing: Literal["none", "drop", "raise"] = "none",
    ) -> None:
        self._x = np.empty((0, 0))
        self._y = np.empty((0,))

        super().__init__(
            endog,
            lags,
            trend=trend,
            seasonal=seasonal,
            exog=exog,
            hold_back=hold_back,
            period=period,
            missing=missing,
            deterministic=deterministic,
        )
        # Reset hold back which was set in AutoReg.__init__
        self._causal = bool_like(causal, "causal", strict=True)
        self.data.orig_fixed = fixed
        if fixed is not None:
            fixed_arr = array_like(fixed, "fixed", ndim=2, maxdim=2)
            dropped = self.data.missing_row_idx if missing == "drop" else []
            nobs_orig = self.data.endog.shape[0] + len(dropped)
            if dropped and fixed_arr.shape[0] == nobs_orig:
                # Drop the rows of fixed that were dropped from endog and exog
                keep = np.ones(fixed_arr.shape[0], dtype=bool)
                keep[dropped] = False
                fixed_arr = fixed_arr[keep]
                if isinstance(fixed, (pd.Series, pd.DataFrame)):
                    self.data.orig_fixed = fixed.iloc[keep]
                else:
                    self.data.orig_fixed = fixed_arr
            if fixed_arr.shape[0] != self.data.endog.shape[0] or not np.all(
                np.isfinite(fixed_arr)
            ):
                raise ValueError(
                    "fixed must be an (nobs, m) array where nobs matches the "
                    "number of observations in the endog variable, and all "
                    "values must be finite"
                )
            if isinstance(fixed, pd.DataFrame):
                self._fixed_names = list(fixed.columns)
            else:
                self._fixed_names = [f"z.{i}" for i in range(fixed_arr.shape[1])]
            self._fixed = fixed_arr
        else:
            self._fixed = np.empty((self.data.endog.shape[0], 0))
            self._fixed_names = []

        self._blocks: dict[str, np.ndarray] = {}
        self._names: dict[str, Sequence[str]] = {}

        # 1. Check and update order
        if self.data.orig_exog is not None:
            order = _int_from_bool_order(order)
        self._order = self._check_order(order)
        # 2. Construct Regressors
        self._y, self._x = self._construct_regressors(hold_back)
        # hold_back can increase to the largest exog lag
        self.nobs = self._y.shape[0]
        self._set_k_constant()
        # 3. Construct variable names
        self._endog_name, self._exog_names = self._construct_variable_names()
        self.data.param_names = self.data.xnames = self._exog_names
        self.data.ynames = self._endog_name

        self._causal = True
        if self._order:
            min_lags = [min(val) for val in self._order.values()]
            self._causal = min(min_lags) > 0
        self._results_class = ARDLResults
        self._results_wrapper = ARDLResultsWrapper

    @property
    def fixed(self) -> NDArray | pd.DataFrame | None:
        """The fixed data used to construct the model"""
        return self.data.orig_fixed

    @property
    def causal(self) -> bool:
        """Flag indicating that the ARDL is causal"""
        return self._causal

    @property
    def ar_lags(self) -> list[int] | None:
        """The autoregressive lags included in the model"""
        return None if not self._lags else self._lags

    @property
    def dl_lags(self) -> dict[Hashable, list[int]]:
        """The lags of exogenous variables included in the model"""
        return self._order

    @property
    def ardl_order(self) -> tuple[int, ...]:
        """The order of the ARDL(p,q)"""
        ar_order = 0 if not self._lags else int(max(self._lags))
        ardl_order = [ar_order]
        ardl_order.extend(
            int(max(lags)) for lags in self._order.values() if lags is not None
        )
        return tuple(ardl_order)

    def _setup_regressors(self) -> None:
        """Place holder to let AutoReg init complete"""
        self._y = np.empty((self.endog.shape[0] - self._hold_back, 0))

    @staticmethod
    def _format_exog(
        exog: ArrayLike2D, order: dict[Hashable, list[int]]
    ) -> dict[Hashable, np.ndarray]:
        """Transform exogenous variables and orders to regressors"""
        if not order:
            return {}
        max_order = 0
        for val in order.values():
            if val is not None:
                max_order = max(max(val), max_order)  # noqa: PLW3301
        if not isinstance(exog, pd.DataFrame):
            exog = array_like(exog, "exog", ndim=2, maxdim=2)
        exog_lags = {}
        for key, order_val in order.items():
            if order_val is None:
                continue
            if isinstance(exog, np.ndarray):
                assert isinstance(key, int)
                col = exog[:, key]
            else:
                col = exog[key]
            lagged_col = lagmat(col, max_order, original="in")
            lags = order_val
            exog_lags[key] = lagged_col[:, lags]
        return exog_lags

    def _check_order(self, order: _ARDLOrder) -> dict[Hashable, list[int]]:
        """Validate and standardize the model order"""
        return _format_order(self.data.orig_exog, order, self._causal)

    def _fit(
        self,
        cov_type: str = "nonrobust",
        cov_kwds: dict[str, Any] | None = None,
        use_t: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._x.shape[1] == 0:
            return np.empty((0,)), np.empty((0, 0)), np.empty((0, 0))
        ols_mod = OLS(self._y, self._x)
        ols_res = ols_mod.fit(cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t)
        cov_params = ols_res.cov_params()
        use_t = ols_res.use_t
        if cov_type == "nonrobust" and not use_t:
            nobs = self._y.shape[0]
            k = self._x.shape[1]
            scale = nobs / (nobs - k)
            cov_params /= scale

        return ols_res.params, cov_params, ols_res.normalized_cov_params

    def fit(
        self,
        *,
        cov_type: str = "nonrobust",
        cov_kwds: dict[str, Any] | None = None,
        use_t: bool = True,
    ) -> ARDLResults:
        """
        Estimate the model parameters.

        Parameters
        ----------
        cov_type : str, optional
            The covariance estimator to use. The most common choices are listed
            below.  Supports all covariance estimators that are available
            in ``OLS.fit``.

            * 'nonrobust' - The class OLS covariance estimator that assumes
              homoskedasticity.
            * 'HC0', 'HC1', 'HC2', 'HC3' - Variants of White's
              (or Eiker-Huber-White) covariance estimator. `HC0` is the
              standard implementation.  The other make corrections to improve
              the finite sample performance of the heteroskedasticity robust
              covariance estimator.
            * 'HAC' - Heteroskedasticity-autocorrelation robust covariance
              estimation. Supports cov_kwds.

              - `maxlags` integer (required) : number of lags to use.
              - `kernel` callable or str (optional) :
                  Available kernels are 'bartlett' (default), 'uniform',
                  and 'quadratic_spectral'.
              - `use_correction` bool (optional) : If true, use small sample
                  correction.
        cov_kwds : dict, optional
            A dictionary of keyword arguments to pass to the covariance
            estimator. `nonrobust` and `HC#` do not support cov_kwds.
        use_t : bool, optional
            A flag indicating that inference should use the Student's t
            distribution that accounts for model degree of freedom.  If False,
            uses the normal distribution. If None, defers the choice to
            the cov_type. It also removes degree of freedom corrections from
            the covariance estimator when cov_type is 'nonrobust'.

        Returns
        -------
        ARDLResults
            Estimation results.

        See Also
        --------
        statsmodels.tsa.ar_model.AutoReg
            Ordinary Least Squares estimation.
        statsmodels.regression.linear_model.OLS
            Ordinary Least Squares estimation.
        statsmodels.regression.linear_model.RegressionResults
            See ``get_robustcov_results`` for a detailed list of available
            covariance estimators and options.

        Notes
        -----
        Use ``OLS`` to estimate model parameters and to estimate parameter
        covariance.
        """
        params, cov_params, norm_cov_params = self._fit(
            cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t
        )
        res = ARDLResults(self, params, cov_params, norm_cov_params, use_t=use_t)
        return ARDLResultsWrapper(res)

    def _construct_regressors(
        self, hold_back: int | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct and format model regressors"""
        # TODO: Missing adjustment
        self._maxlag = max(self._lags) if self._lags else 0
        _lagmat_result = lagmat(self.data.endog, self._maxlag, original="sep")
        _endog_reg, _endog = _lagmat_result.lags, _lagmat_result.leads
        assert isinstance(_endog, np.ndarray)
        assert isinstance(_endog_reg, np.ndarray)
        self._endog_reg, self._endog = _endog_reg, _endog
        if self._endog_reg.shape[1] != len(self._lags):
            lag_locs = [lag - 1 for lag in self._lags]
            self._endog_reg = self._endog_reg[:, lag_locs]

        orig_exog = self.data.orig_exog
        self._exog = self._format_exog(orig_exog, self._order)

        exog_maxlag = 0
        for val in self._order.values():
            exog_maxlag = max(exog_maxlag, max(val) if val is not None else 0)
        self._maxlag = max(self._maxlag, exog_maxlag)

        self._deterministic_reg = self._deterministics.in_sample()
        self._blocks = {
            "endog": self._endog_reg,
            "exog": self._exog,
            "deterministic": self._deterministic_reg,
            "fixed": self._fixed,
        }
        x = [self._deterministic_reg, self._endog_reg]
        x += list(self._exog.values()) + [self._fixed]
        reg = np.column_stack(x)
        if hold_back is None:
            self._hold_back = int(self._maxlag)
        if self._hold_back < self._maxlag:
            raise ValueError(
                "hold_back must be >= the maximum lag of the endog and exog "
                "variables"
            )
        reg = reg[self._hold_back :]
        if reg.shape[1] > reg.shape[0]:
            raise ValueError(
                f"The number of regressors ({reg.shape[1]}) including "
                "deterministics, lags of the endog, lags of the exogenous, "
                "and fixed regressors is larger than the sample available "
                f"for estimation ({reg.shape[0]})."
            )
        return self.data.endog[self._hold_back :], reg

    def _construct_variable_names(self):
        """Construct model variables names"""
        y_name = self.data.ynames
        endog_lag_names = [f"{y_name}.L{i}" for i in self._lags]

        exog = self.data.orig_exog
        exog_names = {}
        for key in self._order:
            if isinstance(exog, np.ndarray):
                base = f"x{key}"
            else:
                base = str(key)
            lags = self._order[key]
            exog_names[key] = [f"{base}.L{lag}" for lag in lags]

        self._names = {
            "endog": endog_lag_names,
            "exog": exog_names,
            "deterministic": self._deterministic_reg.columns,
            "fixed": self._fixed_names,
        }
        x_names = list(self._deterministic_reg.columns)
        x_names += endog_lag_names
        for exog_name_value in exog_names.values():
            x_names += exog_name_value
        x_names += self._fixed_names
        return y_name, x_names

    def _forecasting_x(
        self,
        start: int,
        end: int,
        num_oos: int,
        exog: ArrayLike2D | None,
        exog_oos: ArrayLike2D | None,
        fixed: ArrayLike2D | None,
        fixed_oos: ArrayLike2D | None,
    ) -> np.ndarray:
        """Construct exog matrix for forecasts"""

        def pad_x(x: np.ndarray, pad: int) -> np.ndarray:
            if pad == 0:
                # Copy: dynamic forecasts are written into the returned array
                # and x is a view of self._x
                return x.copy()
            k = x.shape[1]
            return np.vstack([np.full((pad, k), np.nan), x])

        pad = 0 if start >= self._hold_back else self._hold_back - start
        # Shortcut if all in-sample and no new data

        if (end + 1) < self.endog.shape[0] and exog is None and fixed is None:
            adjusted_start = max(start - self._hold_back, 0)
            return pad_x(self._x[adjusted_start : end + 1 - self._hold_back], pad)

        # If anything changed, rebuild x array
        exog = self.data.exog if exog is None else np.asarray(exog)
        if exog_oos is not None:
            exog = np.vstack([exog, np.asarray(exog_oos)[:num_oos]])
        fixed = self._fixed if fixed is None else np.asarray(fixed)
        if fixed_oos is not None:
            fixed = np.vstack([fixed, np.asarray(fixed_oos)[:num_oos]])
        det = self._deterministics.in_sample()
        if num_oos:
            oos_det = self._deterministics.out_of_sample(num_oos)
            det = pd.concat([det, oos_det], axis=0)
        endog = self.data.endog
        if num_oos:
            endog = np.hstack([endog, np.full(num_oos, np.nan)])
        x = [det]
        if self._lags:
            endog_reg = lagmat(endog, max(self._lags), original="ex")
            x.append(endog_reg[:, [lag - 1 for lag in self._lags]])
        if self.ardl_order[1:]:
            if isinstance(self.data.orig_exog, pd.DataFrame):
                exog = pd.DataFrame(exog, columns=self.data.orig_exog.columns)
            exog = self._format_exog(exog, self._order)
            x.extend([np.asarray(arr) for arr in exog.values()])
        if fixed.shape[1] > 0:
            x.append(fixed)
        _x = np.column_stack(x)
        _x[: self._hold_back] = np.nan
        return _x[start:]

    def predict(
        self,
        params: ArrayLike1D,
        start: int | str | dt.datetime | pd.Timestamp | None = None,
        end: int | str | dt.datetime | pd.Timestamp | None = None,
        dynamic: bool = False,
        exog: NDArray | pd.DataFrame | None = None,
        exog_oos: NDArray | pd.DataFrame | None = None,
        fixed: NDArray | pd.DataFrame | None = None,
        fixed_oos: NDArray | pd.DataFrame | None = None,
    ):
        """
        In-sample prediction and out-of-sample forecasting.

        Parameters
        ----------
        params : array_like
            The fitted model parameters.
        start : int, str, or datetime, optional
            Zero-indexed observation number at which to start forecasting,
            i.e., the first forecast is start. Can also be a date string to
            parse or a datetime type. Default is the zeroth observation.
            If `start` is after the first out-of-sample observation, the
            forecasts in between are computed, since the later forecasts
            depend on them, but they are not returned.
        end : int, str, or datetime, optional
            Zero-indexed observation number at which to end forecasting, i.e.,
            the last forecast is end. Can also be a date string to
            parse or a datetime type. However, if the dates index does not
            have a fixed frequency, end must be an integer index if you
            want out-of-sample prediction. Default is the last observation in
            the sample. Unlike standard python slices, end is inclusive so
            that all the predictions [start, start+1, ..., end-1, end] are
            returned.

            .. versionchanged:: 0.16.0

               With a RangeIndex that does not start at 0 or has a step
               other than 1, the default is the last observation. It was
               the last label of the index used as a location.
               Out-of-sample predictions extend the RangeIndex with its
               start and step. They were labelled as if it started at 0
               with a step of 1.
        dynamic : bool, int, str, datetime, or Timestamp, optional
            Integer offset relative to `start` at which to begin dynamic
            prediction. Prior to this observation, true endogenous values
            will be used for prediction; starting with this observation and
            continuing through the end of prediction, forecasted endogenous
            values will be used instead. Datetime-like objects are not
            interpreted as offsets. They are instead used to find the index
            location of `dynamic` which is then used to compute the offset.
            Values after the end of the sample are never observed, so an
            offset beyond the end of the sample is the same as an offset at
            the first out-of-sample observation.
        exog : array_like, optional
            A replacement exogenous array.  Must have the same shape as the
            exogenous data array used when the model was created. If that
            exog was a DataFrame, a DataFrame with the same columns, which
            are selected by name. If it was a 1-d array or a Series, a 1-d
            array, a Series or an array with one column.

            .. versionchanged:: 0.16.0

               The columns of a replacement DataFrame are selected by name.
               They were used by position, so that a DataFrame with the
               columns in another order gave wrong predictions. A
               replacement for a 1-d array or Series exog raised an
               IndexError. Column names of different types, such as 0 and
               "b", raised a TypeError.
        exog_oos : array_like, optional
            An array containing out-of-sample values of the exogenous
            variables. Must have the same number of columns as the exog
            used when the model was created, and at least as many rows as
            the number of out-of-sample forecasts. If that exog was a
            DataFrame, a DataFrame with the same columns, which are selected
            by name. If it was a 1-d array or a Series, a 1-d array, a Series
            or an array with one column.

            .. versionchanged:: 0.16.0

               The columns of a DataFrame are selected by name. They were
               used by position, so that a DataFrame with the columns in
               another order gave wrong forecasts. Values for a 1-d array
               or Series exog raised an IndexError. Column names of
               different types, such as 0 and "b", raised a TypeError.

            .. deprecated:: 0.16.0

               The rows of a Series or DataFrame are paired with the periods
               after the sample by position, with a ``LabelMatchingWarning``
               where matching by label would change the forecasts. After
               statsmodels 0.18 is released, its index is matched to the
               index of these periods (if the model has a date or range
               index), as it is now with the option ``future.match_labels``
               (see :ref:`labelled_inputs`).
        fixed : array_like, optional
            A replacement fixed array.  Must have the same shape as the
            fixed data array used when the model was created.
        fixed_oos : array_like, optional
            An array containing out-of-sample values of the fixed variables.
            Must have the same number of columns as the fixed used when the
            model was created, and at least as many rows as the number of
            out-of-sample forecasts.

            .. versionchanged:: 0.16.0

               The columns of a DataFrame ``fixed`` or ``fixed_oos`` with the
               names of the fixed of the model are selected by name. They were
               used by position, so that a DataFrame with the columns in
               another order gave wrong predictions.

        Returns
        -------
        predictions : ndarray or Series
            Array of out of in-sample predictions and / or out-of-sample
            forecasts.
        """
        exog_oos_in = exog_oos
        params, exog, exog_oos, start, end, num_oos = self._prepare_prediction(
            params, exog, exog_oos, start, end
        )
        requested_start = start
        # Compute intervening forecasts needed by the autoregressive lags.
        start = min(start, self.data.endog.shape[0])

        def check_exog(arr, name, orig, exact):
            if orig is None:
                raise ValueError(
                    f"{name} cannot be used since the model has no exog variables"
                )
            if isinstance(orig, pd.DataFrame):
                if not isinstance(arr, pd.DataFrame):
                    raise TypeError(
                        f"{name} must be a DataFrame when the original exog "
                        "was a DataFrame"
                    )
                # Compared as sets, since names of different types, such as 0
                # and "b", cannot be sorted
                if len(arr.columns) != len(orig.columns) or (
                    set(arr.columns) != set(orig.columns)
                ):
                    raise ValueError(
                        f"{name} must have the same columns as the original exog"
                    )
                # The values are used by position from here on
                arr = arr[orig.columns]
            else:
                arr = array_like(arr, name, ndim=2, optional=False)
            # A 1-d exog (an array or a Series) is a single column, as when
            # the model was created
            ncol = orig.shape[1] if orig.ndim == 2 else 1
            if arr.ndim != 2 or arr.shape[1] != ncol:
                raise ValueError(
                    f"{name} must have the same number of columns as the "
                    f"original data, {ncol}"
                )
            if exact and arr.shape[0] != orig.shape[0]:
                raise ValueError(
                    f"{name} must have the same number of rows as the "
                    f"original data ({n})."
                )
            return arr

        n = self.data.endog.shape[0]
        if exog is not None:
            exog = check_exog(exog, "exog", self.data.orig_exog, True)
        if exog_oos is not None:
            exog_oos = check_exog(exog_oos, "exog_oos", self.data.orig_exog, False)
        if fixed is not None:
            fixed = _order_fixed_columns(fixed, self.data.orig_fixed)
            fixed = check_exog(fixed, "fixed", self._fixed, True)
        if fixed_oos is not None:
            fixed_oos = _order_fixed_columns(fixed_oos, self.data.orig_fixed)
            fixed_oos = check_exog(fixed_oos, "fixed_oos", self._fixed, False)
        # The maximum number of 1-step predictions that can be made,
        # which depends on the model and lags
        if self._fixed.shape[1] or not self._causal:
            max_1step = 0
        else:
            max_1step = np.inf if not self._lags else min(self._lags)
            if self._order:
                min_exog = min([min(v) for v in self._order.values()])
                max_1step = min(max_1step, min_exog)
        if num_oos > max_1step:
            if self._order and exog_oos is None:
                raise ValueError(
                    "exog_oos must be provided when out-of-sample "
                    "observations require values of the exog not in the "
                    "original sample"
                )
            elif self._order and (exog_oos.shape[0] + max_1step) < num_oos:
                raise ValueError(
                    f"exog_oos must have at least {num_oos - max_1step} "
                    f"observations to produce {num_oos} forecasts based on "
                    "the model specification."
                )

            if self._fixed.shape[1] and fixed_oos is None:
                raise ValueError(
                    "fixed_oos must be provided when predicting "
                    "out-of-sample observations"
                )
            elif self._fixed.shape[1] and fixed_oos.shape[0] < num_oos:
                raise ValueError(
                    f"fixed_oos must have at least {num_oos} observations "
                    f"to produce {num_oos} forecasts."
                )
        if exog_oos is not None:
            # check_exog selected the columns of a DataFrame by name
            matched = self._match_exog_oos(exog_oos_in, exog_oos, num_oos)
            if matched is not exog_oos:
                exog_oos = check_exog(matched, "exog_oos", self.data.orig_exog, False)
        # Extend exog_oos if fcast is valid for horizon but no exog_oos given
        if self.exog is not None and exog_oos is None and num_oos:
            exog_oos = np.full((num_oos, self.exog.shape[1]), np.nan)
            if isinstance(self.data.orig_exog, pd.DataFrame):
                exog_oos = pd.DataFrame(exog_oos, columns=self.data.orig_exog.columns)
        x = self._forecasting_x(start, end, num_oos, exog, exog_oos, fixed, fixed_oos)
        if is_bool_like(dynamic, strict=True):
            dynamic = bool(dynamic)
        if dynamic is False:
            dynamic_start = end + 1 - start
        else:
            dynamic_step = self._parse_dynamic(dynamic, requested_start)
            dynamic_start = min(dynamic_step, end + 1 - start)
            if start < self._hold_back:
                dynamic_start = max(dynamic_start, self._hold_back - start)

        fcasts = np.full(x.shape[0], np.nan)
        fcasts[:dynamic_start] = x[:dynamic_start] @ params
        offset = self._deterministic_reg.shape[1]
        for i in range(dynamic_start, fcasts.shape[0]):
            for j, lag in enumerate(self._lags):
                loc = i - lag
                if loc >= dynamic_start:
                    val = fcasts[loc]
                else:
                    # Actual data
                    val = self.endog[start + loc]
                x[i, offset + j] = val
            fcasts[i] = x[i] @ params
        return self._wrap_prediction(fcasts, requested_start, end + 1 + num_oos, 0)

    @classmethod
    def from_formula(
        cls,
        formula: str,
        data: pd.DataFrame,
        lags: int | Sequence[int] | None = 0,
        order: _ARDLOrder = 0,
        trend: Literal["n", "c", "ct", "ctt"] = "n",
        *,
        causal: bool = False,
        seasonal: bool = False,
        deterministic: DeterministicProcess | None = None,
        hold_back: int | None = None,
        period: int | None = None,
        missing: Literal["none", "raise"] = "none",
        eval_env: int | dict | None = None,
    ) -> ARDL | UECM:
        """
        Construct an ARDL from a formula

        Parameters
        ----------
        formula : str
            Formula with form dependent ~ independent | fixed. See Examples
            below.
        data : DataFrame
            DataFrame containing the variables in the formula.
        lags : int, sequence of int, or None, optional
            The number of lags to include in the model if an integer or the
            list of lag indices to include.  For example, [1, 4] will only
            include lags 1 and 4 while lags=4 will include lags 1, 2, 3,
            and 4. None excludes all AR lags, and behaves identically to 0.
        order : int, sequence of int, or dict, optional
            If int, uses lags 0, 1, ..., order for all exog variables. If
            sequence of int, uses the ``order`` for all variables. If a dict,
            applies the lags series by series. If ``exog`` is anything other
            than a DataFrame, the keys are the column index of exog (e.g., 0,
            1, ...). If a DataFrame, keys are column names.
        causal : bool, optional
            Whether to include lag 0 of exog variables.  If True, only
            includes lags 1, 2, ...
        trend : {'n', 'c', 't', 'ct', 'ctt'}, optional
            The trend to include in the model:

            * 'n' - No trend.
            * 'c' - Constant only.
            * 't' - Time trend only.
            * 'ct' - Constant and time trend.
            * 'ctt' - Constant, time trend, and quadratic time trend.

            The default is 'n'.

        seasonal : bool, optional
            Flag indicating whether to include seasonal dummies in the model.
            If seasonal is True and trend includes 'c', then the first period
            is excluded from the seasonal terms.
        deterministic : DeterministicProcess, optional
            A deterministic process.  If provided, trend and seasonal are
            ignored. A warning is raised if trend is not "n" and seasonal
            is not False.
        hold_back : int, optional
            Initial observations to exclude from the estimation sample.  If
            None, then hold_back is equal to the maximum lag in the model.
            Set to a non-zero value to produce comparable models with
            different lag length.  For example, to compare the fit of a model
            with lags=3 and lags=1, set hold_back=3 which ensures that both
            models are estimated using observations 3,...,nobs. hold_back
            must be >= the maximum lag in the model.
        period : int, optional
            The period of the data. Only used if seasonal is True. This
            parameter can be omitted if using a pandas object for endog
            that contains a recognized frequency.
        missing : str, optional
            Available options are 'none', 'drop', and 'raise'. If 'none', no
            NaN checking is done. If 'drop', any observations with NaNs are
            dropped. If 'raise', an error is raised. Default is 'none'.
        eval_env : int or dict, optional
            The namespace in which variables of the formula that are not in
            ``data`` are looked up. None (the default) or 1 is the namespace
            that calls ``from_formula``, an integer k the namespace k stack
            frames above it, -1 an empty namespace, and a dict maps names to
            values.

            .. versionadded:: 0.16.0

        Returns
        -------
        ARDL
            The ARDL model instance

        Examples
        --------
        A simple ARDL using the Danish data

        >>> from statsmodels.datasets.danish_data import load
        >>> from statsmodels.tsa.api import ARDL
        >>> data = load().data
        >>> mod = ARDL.from_formula("lrm ~ ibo", data, 2, 2)

        Fixed regressors can be specified using a |

        >>> mod = ARDL.from_formula("lrm ~ ibo | ide", data, 2, 2)
        """
        index = data.index
        fixed_formula = None
        if "|" in formula:
            formula, fixed_formula = formula.split("|")
            fixed_formula = fixed_formula.strip()
        # The formulas are evaluated by OLS.from_formula, one stack frame down
        ols_kwargs = {"eval_env": eval_env}
        advance_eval_env(ols_kwargs)
        mod = OLS.from_formula(formula + " -1", data, **ols_kwargs)
        exog = mod.data.orig_exog
        exog.index = index
        endog = mod.data.orig_endog
        endog.index = index
        if fixed_formula is not None:
            endog_name = formula.split("~")[0].strip()
            fixed_formula = f"{endog_name} ~ {fixed_formula} - 1"
            mod = OLS.from_formula(fixed_formula, data, **ols_kwargs)
            fixed: pd.DataFrame | None = mod.data.orig_exog
            fixed.index = index
        else:
            fixed = None
        return cls(
            endog,
            lags,
            exog,
            order,
            trend=trend,
            fixed=fixed,
            causal=causal,
            seasonal=seasonal,
            deterministic=deterministic,
            hold_back=hold_back,
            period=period,
            missing=missing,
        )


doc = Docstring(ARDL.predict.__doc__)
_predict_params = doc.extract_parameters(
    ["start", "end", "dynamic", "exog", "exog_oos", "fixed", "fixed_oos"], 8
)


class ARDLResults(AutoRegResults):
    """
    Class to hold results from fitting an ARDL model.

    Parameters
    ----------
    model : ARDL
        Reference to the model that is fit.
    params : ndarray
        The fitted parameters from the AR Model.
    cov_params : ndarray
        The estimated covariance matrix of the model parameters.
    normalized_cov_params : ndarray, optional
        The array inv(dot(x.T,x)) where x contains the regressors in the
        model.
    scale : float, optional
        An estimate of the scale of the model.
    use_t : bool, optional
        Whether use_t was set in fit
    """

    _cache = {}  # for scale setter

    def __init__(
        self,
        model: ARDL,
        params: np.ndarray,
        cov_params: np.ndarray,
        normalized_cov_params: Float64Array | None = None,
        scale: float = 1.0,
        use_t: bool = False,
    ):
        super().__init__(
            model, params, cov_params, normalized_cov_params, scale, use_t=use_t
        )
        self._cache = {}
        self._params = params
        self._nobs = model.nobs
        self._n_totobs = model.endog.shape[0]
        self._df_model = model.df_model
        self._ar_lags = model.ar_lags
        self._max_lag = 0
        if self._ar_lags:
            self._max_lag = max(self._ar_lags)
        self._hold_back = self.model.hold_back

    @Appender(remove_parameters(ARDL.predict.__doc__, "params"))
    def predict(
        self,
        start: int | str | dt.datetime | pd.Timestamp | None = None,
        end: int | str | dt.datetime | pd.Timestamp | None = None,
        dynamic: bool = False,
        exog: NDArray | pd.DataFrame | None = None,
        exog_oos: NDArray | pd.DataFrame | None = None,
        fixed: NDArray | pd.DataFrame | None = None,
        fixed_oos: NDArray | pd.DataFrame | None = None,
    ):
        return self.model.predict(
            self._params,
            start=start,
            end=end,
            dynamic=dynamic,
            exog=exog,
            exog_oos=exog_oos,
            fixed=fixed,
            fixed_oos=fixed_oos,
        )

    def forecast(
        self,
        steps: int = 1,
        exog: NDArray | pd.DataFrame | None = None,
        fixed: NDArray | pd.DataFrame | None = None,
    ) -> np.ndarray | pd.Series:
        """
        Out-of-sample forecasts

        Parameters
        ----------
        steps : int, str, or datetime, optional
            If an integer, the number of steps to forecast from the end of the
            sample. Can also be a date string to parse or a datetime type.
            However, if the dates index does not have a fixed frequency,
            steps must be an integer. The default is 1.

            .. versionchanged:: 0.16.0

               A float with an integral value, such as 3.0, and a 0-d integer
               array are a number of steps, as an int is. Before, they were
               used as the index of the last forecast, which raised or gave
               the wrong number of forecasts. A bool is not a number of
               steps: True was one step.
        exog : array_like, optional
            Exogenous values to use out-of-sample. Must have same number of
            columns as original exog data and at least `steps` rows. If the
            original exog was a DataFrame, a DataFrame with the same columns,
            which are selected by name. If it was a 1-d array or a Series, a
            1-d array, a Series or an array with one column.

            .. versionchanged:: 0.16.0

               The columns of a DataFrame are selected by name. They were
               used by position, so that a DataFrame with the columns in
               another order gave wrong forecasts. Values for a 1-d array
               or Series exog raised an IndexError. Column names of
               different types, such as 0 and "b", raised a TypeError.

            .. deprecated:: 0.16.0

               The rows of a Series or DataFrame are paired with the periods
               after the sample by position, with a ``LabelMatchingWarning``
               where matching by label would change the forecasts. After
               statsmodels 0.18 is released, its index is matched to the
               index of these periods (if the model has a date or range
               index), as it is now with the option ``future.match_labels``
               (see :ref:`labelled_inputs`).
        fixed : array_like, optional
            Fixed values to use out-of-sample. Must have same number of
            columns as original fixed data and at least `steps` rows

        Returns
        -------
        ndarray or Series
            Array of out of in-sample predictions and / or out-of-sample
            forecasts.

        See Also
        --------
        ARDLResults.predict
            In- and out-of-sample predictions
        ARDLResults.get_prediction
            In- and out-of-sample predictions and confidence intervals
        """
        start = self.model.data.orig_endog.shape[0]
        if is_int_like(steps):
            end = start + int(steps) - 1
        else:
            end = steps
        return self.predict(
            start=start, end=end, dynamic=False, exog_oos=exog, fixed_oos=fixed
        )

    def append(
        self, endog, exog=None, refit=False, fit_kwargs=None, *, fixed=None
    ):
        """
        Append observations to the ones used to fit the model

        Creates a new result object using the current fitted parameters
        where additional observations are appended to the data used
        to fit the model. The new results can then be used for
        analysis or forecasting.

        Parameters
        ----------
        endog : array_like
            New observations from the modeled time-series process.
        exog : array_like, optional
            New observations of exogenous regressors, if applicable.
        refit : bool, optional
            Whether to re-fit the parameters, using the new dataset.
            Default is False (so parameters from the current results object
            are used to create the new results object).
        fit_kwargs : dict, optional
            Keyword arguments to pass to `fit` (if `refit=True`).
        fixed : array_like, optional
            New observations of the fixed regressors, in the same format as
            the fixed of the model. Required if the model has fixed
            regressors.

            .. versionadded:: 0.16.0

        Returns
        -------
        ARDLResults
            Updated results object containing results for the new dataset.

        See Also
        --------
        ARDLResults.apply
        statsmodels.tsa.ar_model.AutoRegResults.append

        Notes
        -----
        The endog, exog and fixed arguments to this method must be formatted
        in the same way (e.g., Pandas Series versus Numpy array) as were the
        arrays passed to the original model. They should consist of new
        observations that occurred directly after the last observation of the
        model. For any other kind of dataset, see the apply method.
        """
        model = self.model
        endog, exog = self._append_data(endog, exog)
        # apply raises if fixed does not match the model
        if fixed is not None and model._fixed.shape[1]:
            orig_fixed = model.data.orig_fixed
            if isinstance(orig_fixed, pd.DataFrame):
                fixed = _order_fixed_columns(fixed, orig_fixed)
                fixed = self._concat_new(orig_fixed, fixed, "fixed")
            else:
                new = array_like(fixed, "fixed", ndim=2, maxdim=2)
                fixed = np.concatenate([model._fixed, new])
        return self.apply(
            endog, exog, fixed=fixed, refit=refit, fit_kwargs=fit_kwargs
        )

    def apply(
        self,
        endog,
        exog=None,
        fixed=None,
        refit=None,
        fit_kwargs=None,
    ):
        """
        Apply the fitted parameters to new data unrelated to original data.
        It creates a new result object by using the current fitted parameters.
        Applied to a completely new dataset, assumed to be unrelated to the model's original data.

        The new results can then be used for analysis or forecasting.

        Parameters
        ----------
        endog : array_like
            New observations from the modeled time-series process.
        exog : array_like, optional
            New observations of exogenous regressors, if applicable. It must supply the same
            un-lagged columns as the original ``exog``. The lag structure fitting the original data
            is re-applied automatically.
        fixed : array_like, optional
            New observations of the fixed regressors. Required if the model
            has fixed regressors. The columns of a DataFrame with the names of
            the fixed of the model are selected by name.

            .. versionchanged:: 0.16.0

               A ``fixed`` that is missing or does not match that of the model
               raises a ValueError. With ``refit=True``, a model without the
               fixed regressors was fit if ``fixed`` was missing.
        refit : bool, optional
            Whether to re-fit the parameters, using the new dataset. Default is False
            (so, the parameters from the current results object are used to create the new results
            object.)
        fit_kwargs : dict, optional
            Keyword arguments to pass to `fit` (if `refit=True`)

        Returns
        -------
        ARDLResults
            Updated results object containing results for the new dataset.

        See Also
        --------
        ARDLResults.append
        statsmodels.tsa.ar_model.AutoRegResults.apply

        Notes
        -----
        The `endog` argument given to this method should consist of new observations that are
        not necessarily related to the original model's `endog` dataset.

        One should be careful when using deterministic processes with cyclical components
        such as seasonal dummies or Fourier series. These deterministic components will align to
        the first observation in the data and so it is necessary that any new data should have the
        same initial period.
        """

        existing = self.model

        # These two checks must run before the ARDL(...) reconstruction
        # below, not after it: existing._order is a dict keyed by the
        # original exog's column names (DataFrame) or positions (ndarray),
        # so almost any exog mismatch -- missing entirely, wrong number of
        # columns, different column names -- makes _format_order raise its
        # own "extra keys"/"array_like" error first, while trying to apply
        # that stale order to the new exog. That error gets caught by the
        # try/except below and wrapped into a generic message, so the
        # specific, actionable errors here were previously unreachable for
        # most of the mismatches they exist to describe.
        if (exog is None) != (existing.exog is None):
            if existing.exog is not None:
                raise ValueError(
                    "exog must be provided when the original model contained "
                    "exog variables"
                )
            raise ValueError(
                "exog must be None when the original model did not contain "
                "exog variables"
            )
        if existing.exog is not None:
            # Mirrors _format_order's own type check: a DataFrame's column
            # count is read directly, anything else goes through the same
            # array_like coercion _format_order itself uses.
            if isinstance(exog, pd.DataFrame):
                n_exog = exog.shape[1]
            else:
                n_exog = array_like(exog, "exog", ndim=2, maxdim=2).shape[1]
            if existing.exog.shape[1] != n_exog:
                raise ValueError(
                    "The number of exog variables passed must match the "
                    f"original Number of exog values ({existing.exog.shape[1]})"
                )

        n_fixed = existing._fixed.shape[1]
        if fixed is None and n_fixed:
            raise ValueError(
                "fixed must be provided when the original model contained "
                "fixed variables"
            )
        if fixed is not None:
            if not n_fixed:
                raise ValueError(
                    "fixed must be None when the original model did not contain "
                    "fixed variables"
                )
            fixed = _order_fixed_columns(fixed, existing.data.orig_fixed)
            if array_like(fixed, "fixed", ndim=2, maxdim=2).shape[1] != n_fixed:
                raise ValueError(
                    "The number of fixed variables passed must match the "
                    f"original number of fixed variables ({n_fixed})"
                )

        try:
            deterministic = existing.deterministic
            if deterministic is not None:
                if isinstance(endog, (pd.Series, pd.DataFrame)):
                    index = endog.index
                else:
                    index = np.arange(endog.shape[0])
                deterministic = deterministic.apply(index)
            mod = ARDL(
                endog,
                lags=existing.ar_lags,
                exog=exog,
                order=existing._order,
                trend=existing.trend,
                fixed=fixed,
                causal=existing.causal,
                seasonal=existing.seasonal,
                deterministic=deterministic,
                hold_back=existing.hold_back,
                period=existing.period,
                missing="none",
            )
            if isinstance(existing, UECM):
                mod = UECM.from_ardl(mod)
        except Exception as exc:
            error = (
                "An exception occurred during the creation of the cloned "
                "ARDL instance when applying the existing model "
                "specification to the new data. The original traceback appears below"
            )

            exc.args = (error, ) + exc.args
            raise exc.with_traceback(exc.__traceback__) from exc

        if refit:
            fit_kwargs = {} if fit_kwargs is None else fit_kwargs
            return mod.fit(**fit_kwargs)
        summary_text = (
            "Parameters and standard errors were estimated using a different "
            "dataset and then applied to this dataset"
        )
        res = mod._results_class(
            mod,
            self.params,
            self.cov_params_default,
            self.normalized_cov_params,
            use_t=self.use_t,
        )
        res._summary_text = summary_text

        return mod._results_wrapper(res)

    def _lag_repr(self) -> np.ndarray:
        """Returns poly repr of an AR, (1 -phi1 L -phi2 L^2-...)"""
        ar_lags = self._ar_lags if self._ar_lags is not None else []
        k_ar = len(ar_lags)
        ar_params = np.zeros(self._max_lag + 1)
        ar_params[0] = 1
        offset = self.model._deterministic_reg.shape[1]
        params = self._params[offset : offset + k_ar]
        for i, lag in enumerate(ar_lags):
            ar_params[lag] = -params[i]
        return ar_params

    def get_prediction(
        self,
        start: int | str | dt.datetime | pd.Timestamp | None = None,
        end: int | str | dt.datetime | pd.Timestamp | None = None,
        dynamic: bool = False,
        exog: NDArray | pd.DataFrame | None = None,
        exog_oos: NDArray | pd.DataFrame | None = None,
        fixed: NDArray | pd.DataFrame | None = None,
        fixed_oos: NDArray | pd.DataFrame | None = None,
    ) -> np.ndarray | pd.Series:
        """
        Predictions and prediction intervals

        Parameters
        ----------
        start : int, str, or datetime, optional
            Zero-indexed observation number at which to start forecasting,
            i.e., the first forecast is start. Can also be a date string to
            parse or a datetime type. Default is the zeroth observation.
            If `start` is after the first out-of-sample observation, the
            forecasts in between are computed, since the later forecasts
            depend on them, but they are not returned.
        end : int, str, or datetime, optional
            Zero-indexed observation number at which to end forecasting, i.e.,
            the last forecast is end. Can also be a date string to
            parse or a datetime type. However, if the dates index does not
            have a fixed frequency, end must be an integer index if you
            want out-of-sample prediction. Default is the last observation in
            the sample. Unlike standard python slices, end is inclusive so
            that all the predictions [start, start+1, ..., end-1, end] are
            returned.

            .. versionchanged:: 0.16.0

               With a RangeIndex that does not start at 0 or has a step
               other than 1, the default is the last observation. It was
               the last label of the index used as a location.
        dynamic : bool, int, str, datetime, or Timestamp, optional
            Integer offset relative to `start` at which to begin dynamic
            prediction. Prior to this observation, true endogenous values
            will be used for prediction; starting with this observation and
            continuing through the end of prediction, forecasted endogenous
            values will be used instead. Datetime-like objects are not
            interpreted as offsets. They are instead used to find the index
            location of `dynamic` which is then used to compute the offset.
            Values after the end of the sample are never observed, so an
            offset beyond the end of the sample is the same as an offset at
            the first out-of-sample observation.

            .. versionchanged:: 0.16.0

               Prediction intervals accumulate forecast uncertainty from the
               start of dynamic prediction, including in-sample steps.
        exog : array_like, optional
            A replacement exogenous array.  Must have the same shape as the
            exogenous data array used when the model was created. If that
            exog was a DataFrame, a DataFrame with the same columns, which
            are selected by name. If it was a 1-d array or a Series, a 1-d
            array, a Series or an array with one column.

            .. versionchanged:: 0.16.0

               The columns of a replacement DataFrame are selected by name.
               They were used by position, so that a DataFrame with the
               columns in another order gave wrong predictions. A
               replacement for a 1-d array or Series exog raised an
               IndexError. Column names of different types, such as 0 and
               "b", raised a TypeError.
        exog_oos : array_like, optional
            An array containing out-of-sample values of the exogenous variable.
            Must have the same number of columns as the exog used when the
            model was created, and at least as many rows as the number of
            out-of-sample forecasts. If that exog was a DataFrame, a
            DataFrame with the same columns, which are selected by name. If
            it was a 1-d array or a Series, a 1-d array, a Series or an array
            with one column.

            .. versionchanged:: 0.16.0

               The columns of a DataFrame are selected by name. They were
               used by position, so that a DataFrame with the columns in
               another order gave wrong forecasts. Values for a 1-d array
               or Series exog raised an IndexError. Column names of
               different types, such as 0 and "b", raised a TypeError.

            .. deprecated:: 0.16.0

               The rows of a Series or DataFrame are paired with the periods
               after the sample by position, with a ``LabelMatchingWarning``
               where matching by label would change the forecasts. After
               statsmodels 0.18 is released, its index is matched to the
               index of these periods (if the model has a date or range
               index), as it is now with the option ``future.match_labels``
               (see :ref:`labelled_inputs`).
        fixed : array_like, optional
            A replacement fixed array.  Must have the same shape as the
            fixed data array used when the model was created.
        fixed_oos : array_like, optional
            An array containing out-of-sample values of the fixed variables.
            Must have the same number of columns as the fixed used when the
            model was created, and at least as many rows as the number of
            out-of-sample forecasts.

        Returns
        -------
        PredictionResults
            Prediction results with mean and prediction intervals
        """
        mean = self.predict(
            start=start,
            end=end,
            dynamic=dynamic,
            exog=exog,
            exog_oos=exog_oos,
            fixed=fixed,
            fixed_oos=fixed_oos,
        )
        return self._prediction_results(mean, start, end, dynamic)

    @Substitution(predict_params=_predict_params)
    def plot_predict(
        self,
        start: int | str | dt.datetime | pd.Timestamp | None = None,
        end: int | str | dt.datetime | pd.Timestamp | None = None,
        dynamic: bool = False,
        exog: NDArray | pd.DataFrame | None = None,
        exog_oos: NDArray | pd.DataFrame | None = None,
        fixed: NDArray | pd.DataFrame | None = None,
        fixed_oos: NDArray | pd.DataFrame | None = None,
        alpha: float = 0.05,
        in_sample: bool = True,
        fig: matplotlib.figure.Figure = None,
        figsize: tuple[int, int] | None = None,
    ) -> matplotlib.figure.Figure:
        """
        Plot in- and out-of-sample predictions

        Parameters
        ----------\n%(predict_params)s
        alpha : float or None, optional
            The tail probability not covered by the confidence interval. Must
            be in (0, 1). Confidence interval is constructed assuming normally
            distributed shocks. If None, figure will not show the confidence
            interval.
        in_sample : bool, optional
            Flag indicating whether to include the in-sample period in the
            plot.
        fig : Figure, optional
            An existing figure handle. If not provided, a new figure is
            created.
        figsize : tuple of int, optional
            Tuple containing the figure size values.

        Returns
        -------
        Figure
            Figure handle containing the plot.
        """
        predictions = self.get_prediction(
            start=start,
            end=end,
            dynamic=dynamic,
            exog=exog,
            exog_oos=exog_oos,
            fixed=fixed,
            fixed_oos=fixed_oos,
        )
        return self._plot_predictions(
            predictions, start, end, alpha, in_sample, fig, figsize
        )

    def summary(self, alpha: float = 0.05) -> Summary:
        """
        Summarize the Model

        Parameters
        ----------
        alpha : float, optional
            Significance level for the confidence intervals.

        Returns
        -------
        Summary
            This holds the summary table and text, which can be printed or
            converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary
        """
        model = self.model

        title = model.__class__.__name__ + " Model Results"
        method = "Conditional MLE"
        # get sample
        start = self._hold_back
        if self.data.dates is not None:
            dates = self.data.dates
            sample = [dates[start].strftime("%m-%d-%Y")]
            sample += ["- " + dates[-1].strftime("%m-%d-%Y")]
        else:
            sample = [str(start), str(self._n_totobs)]
        model = self.model.__class__.__name__ + str(self.model.ardl_order)
        if self.model.seasonal:
            model = "Seas. " + model

        dep_name = str(self.model.endog_names)
        top_left = [
            ("Dep. Variable:", [dep_name]),
            ("Model:", [model]),
            ("Method:", [method]),
            ("Date:", None),
            ("Time:", None),
            ("Sample:", [sample[0]]),
            ("", [sample[1]]),
        ]

        top_right = [
            ("No. Observations:", [str(self._nobs)]),
            ("Log Likelihood", [f"{self.llf:#5.3f}"]),
            ("S.D. of innovations", ["%#5.3f" % self.sigma2**0.5]),
            ("AIC", [f"{self.aic:#5.3f}"]),
            ("BIC", [f"{self.bic:#5.3f}"]),
            ("HQIC", [f"{self.hqic:#5.3f}"]),
        ]

        smry = Summary()
        smry.add_table_2cols(self, gleft=top_left, gright=top_right, title=title)
        smry.add_table_params(self, alpha=alpha, use_t=False)

        return smry


class ARDLResultsWrapper(wrap.ResultsWrapper):
    _attrs = {}
    _wrap_attrs = wrap.union_dicts(
        tsa_model.TimeSeriesResultsWrapper._wrap_attrs, _attrs
    )
    _methods = {}
    _wrap_methods = wrap.union_dicts(
        tsa_model.TimeSeriesResultsWrapper._wrap_methods, _methods
    )


wrap.populate_wrapper(ARDLResultsWrapper, ARDLResults)


class ARDLOrderSelectionResults(AROrderSelectionResults):
    """
    Results from an ARDL order selection

    Contains the information criteria for all fitted model orders.

    Parameters
    ----------
    model : ARDL
        The model selected using the chosen information criterion.
    ics : dict
        The information criteria of each model fit, an
        ``InformationCriteria``, keyed by its lags. A key is a tuple whose
        first element is the lags of the endogenous variable, and whose other
        elements are pairs of an exog variable and its lags.
    trend : {"n", "c", "t", "ct", "ctt"}
        The trend included in the model selection.
    seasonal : bool
        Flag indicating if a seasonal component is included.
    period : int or None
        The period of the seasonal component.

    Notes
    -----
    Unlike ``AROrderSelectionResults``, ``aic``, ``bic`` and ``hqic`` are
    Series indexed by the value of the criterion, sorted from the lowest
    value. Each value is a tuple of the lags of the endogenous variable and a
    dict of the lags of the exog variables.
    """

    def __init__(self, model, ics, trend, seasonal, period):
        _ics = (((0,), InformationCriteria(0, 0, 0)),)
        super().__init__(model, _ics, trend, seasonal, period)

        def _to_dict(d):
            return d[0], dict(d[1:])

        self._aic = pd.Series(
            {v.aic: _to_dict(k) for k, v in ics.items()}, dtype=object
        )
        self._aic.index.name = self._aic.name = "AIC"
        self._aic = self._aic.sort_index()

        self._bic = pd.Series(
            {v.bic: _to_dict(k) for k, v in ics.items()}, dtype=object
        )
        self._bic.index.name = self._bic.name = "BIC"
        self._bic = self._bic.sort_index()

        self._hqic = pd.Series(
            {v.hqic: _to_dict(k) for k, v in ics.items()}, dtype=object
        )
        self._hqic.index.name = self._hqic.name = "HQIC"
        self._hqic = self._hqic.sort_index()

    @property
    def dl_lags(self) -> dict[Hashable, list[int]]:
        """The lags of exogenous variables in the selected model"""
        return self._model.dl_lags


def _ardl_select_ssr(y, always, select, glob):
    """
    Sum of squared residuals of all candidate ARDL models from one QR

    Parameters
    ----------
    y : ndarray
        The dependent variable, (nobs,).
    always : ndarray
        The regressors included in every model, (nobs, k_always).
    select : list of ndarray
        The blocks of lags of the endogenous and exogenous variables. A
        model includes the first columns of each block, or any subset of
        all columns if glob is True.
    glob : bool
        Whether all subsets of the columns of the blocks are considered.

    Returns
    -------
    tuple of ndarray or None
        The sums of squared residuals of the models and their numbers of
        regressors from the blocks. If glob is False, the model that
        includes the first ``i_j`` columns of block ``j`` is at
        ``[i_0, i_1, ...]``. If glob is True, the models are in the order of
        ``combinations(range(ncols), i) for i in range(ncols + 1)``. None if
        the regressors are close to singular, the largest model fits
        (almost) perfectly, or the data are not finite.

    Notes
    -----
    If ``[always, X, y] = QR`` with ``X`` the columns of all blocks, then
    the regression of ``y`` on ``always`` and any subset of the columns of
    ``X`` has the same residual sum of squares as the regression of the
    last column of ``B = R[k_always:, k_always:]`` on the same columns of
    ``B``. So one QR of the data reduces every model to a problem with
    ``ncols + 1`` rows. If glob is False, the models that differ only in
    the number of columns of the last block form a nested sequence, which
    ``nested_lag_ols`` solves from a single QR of these rows.
    """
    nobs = y.shape[0]
    widths = [block.shape[1] for block in select]
    x = np.column_stack(select) if sum(widths) else np.empty((nobs, 0))
    # lstsq treats singular values below max(nrows, ncols) * eps times the
    # largest one as zero, and nobs >= ncols
    res = nested_lag_ols(y, x, always, rcond=nobs * np.finfo(float).eps)
    if res is None:
        return None
    # The regressors of every model are a subset of the columns that passed
    # the rank check above, so the rows of the factor need no further checks
    k_always = always.shape[1]
    b = res.r[k_always:, k_always:]
    rhs = b[:, -1]
    if glob:
        ssr = []
        nreg = []
        ncols = x.shape[1]
        for i in range(ncols + 1):
            perms = list(combinations(range(ncols), i))
            perms = np.array(perms, dtype=int).reshape(len(perms), i)
            # Batches of models with i regressors each
            for start in range(0, perms.shape[0], 1024):
                cols = perms[start : start + 1024]
                design = np.empty((cols.shape[0], b.shape[0], i + 1))
                design[:, :, :i] = np.moveaxis(b[:, cols], 1, 0)
                design[:, :, i] = rhs
                r = np.linalg.qr(design, mode="r")
                ssr.append(r[:, i, i] ** 2)
            nreg.append(np.full(perms.shape[0], i))
        return np.concatenate(ssr), np.concatenate(nreg)

    offsets = np.cumsum([0] + widths)
    last = b[:, offsets[-2] : offsets[-1]]
    ssr = np.empty([w + 1 for w in widths])
    for prefix in product(*[range(w + 1) for w in widths[:-1]]):
        cols = [offsets[j] + np.arange(i) for j, i in enumerate(prefix)]
        cols = np.concatenate([np.empty(0, dtype=int)] + cols)
        nested = nested_lag_ols(rhs, last, b[:, cols], rcond=None, check_fit=False)
        ssr[prefix] = nested.ssr
    return ssr, np.indices(ssr.shape).sum(0)


def ardl_select_order(
    endog: ArrayLike1D | ArrayLike2D,
    maxlag: int,
    exog: ArrayLike2D,
    maxorder: int | dict[Hashable, int],
    trend: Literal["n", "c", "ct", "ctt"] = "c",
    *,
    fixed: ArrayLike2D | None = None,
    causal: bool = False,
    ic: Literal["aic", "bic", "hqic"] = "bic",
    glob: bool = False,
    seasonal: bool = False,
    deterministic: DeterministicProcess | None = None,
    hold_back: int | None = None,
    period: int | None = None,
    missing: Literal["none", "raise"] = "none",
) -> ARDLOrderSelectionResults:
    r"""
    ARDL order selection

    Parameters
    ----------
    endog : array_like
        A 1-d endogenous response variable. The dependent variable.
    maxlag : int
        The maximum lag to consider for the endogenous variable.
    exog : array_like
        Exogenous variables to include in the model. Either a DataFrame or
        an 2-d array-like structure that can be converted to a NumPy array.
        The column names of a DataFrame must be unique.

        .. versionchanged:: 0.16.0

            A DataFrame with duplicated column names raises a ValueError.
            The models of such a DataFrame were selected from wrong
            regressors.
    maxorder : int or dict
        If int, sets a common max lag length for all exog variables. If
        a dict, then sets individual lag length. They keys are column names
        if exog is a DataFrame or column indices otherwise.

        .. versionchanged:: 0.16.0

            Column indices can be numpy integers. They raised an
            AssertionError.
    trend : {'n', 'c', 't', 'ct', 'ctt'}, optional
        The trend to include in the model:

        * 'n' - No trend.
        * 'c' - Constant only.
        * 't' - Time trend only.
        * 'ct' - Constant and time trend.
        * 'ctt' - Constant, time trend, and quadratic time trend.

        The default is 'c'.
    fixed : array_like, optional
        Additional fixed regressors that are not lagged.
    causal : bool, optional
        Whether to include lag 0 of exog variables.  If True, only includes
        lags 1, 2, ...
    ic : {"aic", "bic", "hqic"}, optional
        The information criterion to use in model selection.
    glob : bool, optional
        Whether to consider all possible submodels of the largest model
        or only if smaller order lags must be included if larger order
        lags are.  If ``True``, the number of model considered is of the
        order 2**(maxlag + k * maxorder) assuming maxorder is an int. This
        can be very large unless k and maxorder are both relatively small.
        If False, the number of model considered is of the order
        maxlag*maxorder**k which may also be substantial when k and maxorder
        are large.

        .. versionchanged:: 0.16.0

            If True, the model that includes all candidate lags is
            considered. It was left out, so a different model could be
            selected, and an UnboundLocalError was raised when there were
            no candidate lags.

            If True, the model without any of the candidate lags is listed
            with no lags of the exog variables (None) and, if it has the
            smallest criterion, selected without them. It was listed with
            order 0, so the selected model included lag 0 of every exog
            variable (and a ValueError was raised if causal is True).
    seasonal : bool, optional
        Flag indicating whether to include seasonal dummies in the model. If
        seasonal is True and trend includes 'c', then the first period
        is excluded from the seasonal terms.
    deterministic : DeterministicProcess, optional
        A deterministic process.  If provided, trend and seasonal are ignored.
        A warning is raised if trend is not "n" and seasonal is not False.
    hold_back : int, optional
        Initial observations to exclude from the estimation sample.  If None,
        then hold_back is equal to the maximum lag in the model.  Set to a
        non-zero value to produce comparable models with different lag
        length.  For example, to compare the fit of a model with lags=3 and
        lags=1, set hold_back=3 which ensures that both models are estimated
        using observations 3,...,nobs. hold_back must be >= the maximum lag in
        the model.
    period : int, optional
        The period of the data. Only used if seasonal is True. This parameter
        can be omitted if using a pandas object for endog that contains a
        recognized frequency.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no NaN
        checking is done. If 'drop', any observations with NaNs are dropped.
        If 'raise', an error is raised. Default is 'none'.

    Returns
    -------
    ARDLOrderSelectionResults
        A results holder containing the selected model and the complete set
        of information criteria for all models fit.
    """
    orig_hold_back = int_like(
        hold_back, "hold_back", optional=True, bool_deprecated="numpy"
    )
    ic = string_like(ic, "ic", options=("aic", "bic", "hqic"))

    def ics_from_ssr(ssr, nobs, df_model):
        sigma2 = 1.0 / nobs * ssr
        llf = -nobs * (np.log(2 * np.pi * sigma2) + 1) / 2
        res = SimpleNamespace(nobs=nobs, df_model=df_model, sigma2=sigma2, llf=llf)

        aic = call_cached_func(ARDLResults.aic, res)
        bic = call_cached_func(ARDLResults.bic, res)
        hqic = call_cached_func(ARDLResults.hqic, res)

        return aic, bic, hqic

    def compute_ics(y, x, df):
        if x.shape[1]:
            resid = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        else:
            resid = y
        nobs = resid.shape[0]
        ics = ics_from_ssr(sumofsq(resid), nobs, df + x.shape[1])
        return InformationCriteria(*ics)

    base = ARDL(
        endog,
        maxlag,
        exog,
        maxorder,
        trend,
        fixed=fixed,
        causal=causal,
        seasonal=seasonal,
        deterministic=deterministic,
        hold_back=hold_back,
        period=period,
        missing=missing,
    )
    hold_back = base.hold_back
    blocks = base._blocks
    always = np.column_stack([blocks["deterministic"], blocks["fixed"]])
    always = always[hold_back:]
    select = []
    iter_orders = []
    select.append(blocks["endog"][hold_back:])
    iter_orders.append(list(range(blocks["endog"].shape[1] + 1)))
    var_names = []
    for var in blocks["exog"]:
        block = blocks["exog"][var][hold_back:]
        select.append(block)
        iter_orders.append(list(range(block.shape[1] + 1)))
        var_names.append(var)
    y = base._y
    always_df = always.shape[1]
    # All models from one QR decomposition, see _ardl_select_ssr
    fast_ics = None
    fast = _ardl_select_ssr(y, always, select, glob)
    if fast is not None:
        ssr, nreg = fast
        fast_ics = ics_from_ssr(ssr, y.shape[0], always_df + nreg)
    elif always.shape[1]:
        pinv_always = np.linalg.pinv(always)
        for i in range(len(select)):
            x = select[i]
            select[i] = x - always @ (pinv_always @ x)
        y = y - always @ (pinv_always @ y)

    def perm_to_tuple(keys, perm):
        d = defaultdict(list)
        y_lags = []
        for v in perm:
            key = keys[v]
            if key[0] is None:
                y_lags.append(key[1])
            else:
                d[key[0]].append(key[1])
        d = dict(d)
        if not y_lags or y_lags == [0]:
            y_lags = 0
        else:
            y_lags = tuple(y_lags)
        for key in keys:
            if key[0] not in d and key[0] is not None:
                d[key[0]] = None
        for key in d:
            if d[key] is not None:
                d[key] = tuple(d[key])
        return (y_lags,) + tuple((k, v) for k, v in d.items())

    ics = {}
    if glob:
        ar_lags = base.ar_lags if base.ar_lags is not None else []
        keys = [(None, i) for i in ar_lags]
        for k, v in base._order.items():
            keys += [(k, i) for i in v]
        x = np.column_stack(list(select))
        all_columns = list(range(x.shape[1]))
        loc = 0
        for i in range(x.shape[1] + 1):
            for perm in combinations(all_columns, i):
                key = perm_to_tuple(keys, perm)
                if fast_ics is not None:
                    ics[key] = InformationCriteria(*(v[loc] for v in fast_ics))
                    loc += 1
                else:
                    ics[key] = compute_ics(y, x[:, perm], always_df)
    else:
        for io in product(*iter_orders):
            key = [io[0] or None]
            for j, val in enumerate(io[1:]):
                var = var_names[j]
                if causal:
                    key.append((var, None if val == 0 else val))
                else:
                    key.append((var, val - 1 if val - 1 >= 0 else None))
            key = tuple(key)
            if fast_ics is not None:
                ics[key] = InformationCriteria(*(v[io] for v in fast_ics))
            else:
                x = np.column_stack([a[:, : io[i]] for i, a in enumerate(select)])
                ics[key] = compute_ics(y, x, always_df)
    lowest = np.inf
    for key, value in ics.items():
        val = getattr(value, ic)
        if val < lowest:
            lowest = val
            selected_order = key
    exog_order = dict(selected_order[1:])
    if isinstance(maxorder, Mapping):
        # The variables that maxorder excludes (None) are not in the selected
        # order: exclude them explicitly, so that ARDL does not warn that
        # they are missing
        for key in maxorder:
            exog_order.setdefault(key, None)
    model = ARDL(
        endog,
        selected_order[0],
        exog,
        exog_order,
        trend,
        fixed=fixed,
        causal=causal,
        seasonal=seasonal,
        deterministic=deterministic,
        hold_back=orig_hold_back,
        period=period,
        missing=missing,
    )

    return ARDLOrderSelectionResults(model, ics, trend, seasonal, period)


lags_descr = textwrap.wrap(
    "The number of lags of the endogenous variable to include in the model. "
    "Must be at least 1.",
    71,
)
lags_param = Parameter(name="lags", type="int, optional", desc=lags_descr)
order_descr = textwrap.wrap(
    "If int, uses lags 0, 1, ..., order for all exog variables. If a dict, "
    "applies the lags series by series. If ``exog`` is anything other than a "
    "DataFrame, the keys are the column index of exog (e.g., 0, 1, ...). If "
    "a DataFrame, keys are column names.",
    71,
)
order_param = Parameter(name="order", type="int or dict, optional", desc=order_descr)

from_formula_doc = Docstring(ARDL.from_formula.__doc__)
from_formula_doc.replace_block("Summary", "Construct an UECM from a formula")
from_formula_doc.remove_parameters("lags")
from_formula_doc.remove_parameters("order")
from_formula_doc.insert_parameters("data", lags_param)
from_formula_doc.insert_parameters("lags", order_param)


fit_doc = Docstring(ARDL.fit.__doc__)
fit_doc.replace_block(
    "Returns", [Parameter("", "UECMResults", ["Estimation results."])]
)

if fit_doc._ds is not None:
    see_also = fit_doc._ds["See Also"]
    see_also.insert(
        0,
        (
            [("statsmodels.tsa.ardl.ARDL", None)],
            ["Autoregressive distributed lag model estimation"],
        ),
    )
    fit_doc.replace_block("See Also", see_also)


class UECM(ARDL):
    r"""
    Unconstrained Error Correction Model (UECM)

    Parameters
    ----------
    endog : array_like
        A 1-d endogenous response variable. The dependent variable.

        .. versionchanged:: 0.16.0

            The regressors are floating point when endog is an integer array.
            The lagged levels of exog were truncated to integers (and rounded
            to single precision for a float32 endog).
    lags : int or None
        The number of lags p of the endogenous variable in the equivalent
        ARDL, so that the model contains p - 1 lagged differences of the
        endogenous variable. The lagged level of the endogenous variable is
        always included, so that ``None`` and 0 are equivalent to 1, and do
        not include any lagged differences.

        .. versionchanged:: 0.16.0

            A float with an integral value, such as 2.0, and a 0-d array that
            holds an integer are accepted as an int is. They raised a
            TypeError.
    exog : array_like, optional
        Exogenous variables to include in the model. Either a DataFrame or
        an 2-d array-like structure that can be converted to a NumPy array.

        .. versionchanged:: 0.16.0

            Bool variables are differenced as 0 and 1. The differences were
            their absolute values, so a change from True to False was 1
            instead of -1. Integer variables are differenced as float. The
            differences of unsigned integer variables, and of integer arrays
            whose differences do not fit in their type (int8 values -100 and
            100, for example), wrapped around, so that a change from 3 to 1
            of a uint8 variable was 254 instead of -2. A 1-d array or a
            Series is a single variable with the key 0, as in ARDL. They
            raised a ValueError. A DataFrame with duplicated column names
            raises a ValueError that names them, as in ARDL.
    order : int or dict, optional
        If int, uses lags 0, 1, ..., order for all exog variables. If a
        dict, applies the lags series by series. If ``exog`` is anything
        other than a DataFrame, the keys are the column index of exog
        (e.g., 0, 1, ...). If a DataFrame, keys are column names. The values
        of the dict are int, or None to exclude the variable. Each included
        variable must have an order of at least 1, and at least one variable
        must be included.

        .. versionchanged:: 0.16.0

            If ``exog`` is not a DataFrame, the keys of a dict can be numpy
            integers. They raised an AssertionError. A float with an
            integral value, such as 2.0, is an order as an int is, also as a
            value of a dict. It raised a TypeError.

        .. deprecated:: 0.16.0

            A bool, also as a value of a dict, is deprecated. True is used as
            1 with a FutureWarning. A bool will raise a TypeError in
            statsmodels 0.18.
    fixed : array_like, optional
        Additional fixed regressors that are not lagged.
    causal : bool, optional
        Whether to include lag 0 of exog variables.  If True, only includes
        lags 1, 2, ...
    trend : {'n', 'c', 't', 'ct', 'ctt'}, optional
        The trend to include in the model:

        * 'n' - No trend.
        * 'c' - Constant only.
        * 't' - Time trend only.
        * 'ct' - Constant and time trend.
        * 'ctt' - Constant, time trend, and quadratic time trend.

        The default is 'c'.

    seasonal : bool, optional
        Flag indicating whether to include seasonal dummies in the model. If
        seasonal is True and trend includes 'c', then the first period
        is excluded from the seasonal terms.
    deterministic : DeterministicProcess, optional
        A deterministic process.  If provided, trend and seasonal are ignored.
        A warning is raised if trend is not "n" and seasonal is not False.
    hold_back : int, optional
        Initial observations to exclude from the estimation sample.  If None,
        then hold_back is equal to the maximum lag in the model.  Set to a
        non-zero value to produce comparable models with different lag
        length.  For example, to compare the fit of a model with lags=3 and
        lags=1, set hold_back=3 which ensures that both models are estimated
        using observations 3,...,nobs. hold_back must be >= the maximum lag in
        the model.

        .. versionchanged:: 0.16.0

            With hold_back None and a largest exog lag above the largest
            endog lag, ``nobs`` of the model and its results is the number of
            observations used in estimation. It counted the observations
            excluded by the extra exog lags, so ``llf``, the information
            criteria, ``sigma2``, ``df_resid`` and the p-values were wrong.
    period : int, optional
        The period of the data. Only used if seasonal is True. This parameter
        can be omitted if using a pandas object for endog that contains a
        recognized frequency.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no NaN
        checking is done. If 'drop', any observations with NaNs are dropped.
        If 'raise', an error is raised. Default is 'none'.

    See Also
    --------
    statsmodels.tsa.ardl.ARDL
        Autoregressive distributed lag model estimation
    statsmodels.tsa.ar_model.AutoReg
        Autoregressive model estimation with optional exogenous regressors
    statsmodels.tsa.statespace.sarimax.SARIMAX
        Seasonal ARIMA model estimation with optional exogenous regressors
    statsmodels.tsa.arima.model.ARIMA
        ARIMA model estimation

    Notes
    -----
    The full specification of a UECM is

    .. math ::

       \Delta Y_t = \delta_0 + \delta_1 t + \delta_2 t^2
             + \sum_{i=1}^{s-1} \gamma_i I_{[(\mod(t,s) + 1) = i]}
             + \lambda_0 Y_{t-1} + \lambda_1 X_{1,t-1} + \ldots
             + \lambda_{k} X_{k,t-1}
             + \sum_{j=1}^{p-1} \phi_j \Delta Y_{t-j}
             + \sum_{l=1}^k \sum_{m=0}^{o_l-1} \beta_{l,m} \Delta X_{l, t-m}
             + Z_t \lambda
             + \epsilon_t

    where :math:`\delta_\bullet` capture trends, :math:`\gamma_\bullet`
    capture seasonal shifts, s is the period of the seasonality, p is the
    lag length of the endogenous variable, k is the number of exogenous
    variables :math:`X_{l}`, :math:`o_l` is included the lag length of
    :math:`X_{l}`, :math:`Z_t` are ``r`` included fixed regressors and
    :math:`\epsilon_t` is a white noise shock. If ``causal`` is ``True``,
    then the 0-th lag of the exogenous variables is not included and the
    sum starts at ``m=1``.

    The coefficient names used in the summary follow the lag-operator
    notation

    * ``<name>.L<k>`` : the level of variable ``<name>`` lagged by ``k``
      periods, i.e. ``name[t-k]``. In a UECM, these are the long-run
      (error-correction) terms.
    * ``D.<name>`` : the first difference of ``<name>``, i.e.
      ``name[t] - name[t-1]``
    * ``D.<name>.L<k>`` : the first difference lagged by ``k`` periods,
      i.e. ``name[t-k] - name[t-k-1]``, so that ``D.lry.L1`` is
      ``lry[t-1] - lry[t-2]``

    Examples
    --------
    >>> from statsmodels.tsa.api import UECM
    >>> from statsmodels.datasets import danish_data
    >>> data = danish_data.load_pandas().data
    >>> lrm = data.lrm
    >>> exog = data[["lry", "ibo", "ide"]]

    A basic model where all variables have 3 lags included

    >>> UECM(data.lrm, 3, data[["lry", "ibo", "ide"]], 3)  # doctest: +SKIP

    A dictionary can be used to pass custom lag orders

    >>> UECM(data.lrm, 3, exog, {"lry": 1, "ibo": 3, "ide": 2})  # doctest: +SKIP

    Setting causal removes the 0-th lag from the exogenous variables

    >>> exog_lags = {"lry": 1, "ibo": 3, "ide": 2}
    >>> UECM(data.lrm, 3, exog, exog_lags, causal=True)  # doctest: +SKIP

    When using NumPy arrays, the dictionary keys are the column index.

    >>> import numpy as np
    >>> lrma = np.asarray(lrm)
    >>> exoga = np.asarray(exog)
    >>> UECM(lrma, 3, exoga, {0: 1, 1: 3, 2: 2})  # doctest: +SKIP

    The estimated coefficient names use the ``D.`` and ``.Lk`` notation
    described in the Notes section

    >>> res = UECM(data.lrm, 2, data[["lry"]], 2).fit()
    >>> res.params.index.tolist()
    ['const', 'lrm.L1', 'lry.L1', 'D.lrm.L1', 'D.lry.L0', 'D.lry.L1']
    """

    def __init__(
        self,
        endog: ArrayLike1D | ArrayLike2D,
        lags: int | None,
        exog: ArrayLike2D | None = None,
        order: _UECMOrder = 0,
        trend: Literal["n", "c", "ct", "ctt"] = "c",
        *,
        fixed: ArrayLike2D | None = None,
        causal: bool = False,
        seasonal: bool = False,
        deterministic: DeterministicProcess | None = None,
        hold_back: int | None = None,
        period: int | None = None,
        missing: Literal["none", "drop", "raise"] = "none",
    ) -> None:
        super().__init__(
            endog,
            lags,
            exog,
            order,
            trend=trend,
            fixed=fixed,
            seasonal=seasonal,
            causal=causal,
            hold_back=hold_back,
            period=period,
            missing=missing,
            deterministic=deterministic,
        )
        self._results_class = UECMResults
        self._results_wrapper = UECMResultsWrapper

    def _check_lags(
        self, lags: int | Sequence[int] | None, hold_back: int | None
    ) -> tuple[list[int], int]:
        """Check lags value conforms to requirement"""
        if not (is_int_like(lags) or lags is None):
            raise TypeError("lags must be an integer or None")
        return super()._check_lags(lags, hold_back)

    def _check_order(self, order: _ARDLOrder):
        """Check order conforms to requirement"""
        if isinstance(order, Mapping):
            for v in order.values():
                if not is_int_like(v) and v is not None:
                    raise TypeError("order values must be positive integers or None")
        elif not (is_int_like(order) or order is None):
            raise TypeError(
                "order must be None, a positive integer, or a dict "
                "containing positive integers or None"
            )
        order = super()._check_order(order)
        if not order:
            raise ValueError("Model must contain at least one exogenous variable")
        for val in order.values():
            if val == [0]:
                raise ValueError(
                    "All included exog variables must have a lag length >= 1"
                )
        return order

    def _construct_variable_names(self):
        """Construct model variables names"""
        endog = self.data.orig_endog
        if isinstance(endog, pd.Series):
            y_base = endog.name or "y"
        elif isinstance(endog, pd.DataFrame):
            y_base = endog.squeeze().name or "y"
        else:
            y_base = "y"
        y_name = f"D.{y_base}"
        # 1. Deterministics
        x_names = list(self._deterministic_reg.columns)
        # 2. Levels
        x_names.append(f"{y_base}.L1")
        orig_exog = self.data.orig_exog
        # A Series is the variable 0, named as in ARDL
        exog_pandas = isinstance(orig_exog, (pd.DataFrame, pd.Series))
        dexog_names = []
        # _order only holds the included exog, whose lags are lists
        for key, val in self._order.items():
            if exog_pandas:
                x_name = f"{key}.L1"
            else:
                x_name = f"x{key}.L1"
            x_names.append(x_name)
            lag_base = x_name[:-1]
            dexog_names.extend(f"D.{lag_base}{lag}" for lag in val[:-1])
        # 3. Lagged endog
        y_lags = max(self._lags) if self._lags else 0
        dendog_names = [f"{y_name}.L{lag}" for lag in range(1, y_lags)]
        x_names.extend(dendog_names)
        x_names.extend(dexog_names)
        x_names.extend(self._fixed_names)
        return y_name, x_names

    def _construct_regressors(
        self, hold_back: int | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct and format model regressors"""
        # 1. Endogenous and endogenous lags
        self._maxlag = max(self._lags) if self._lags else 0
        dendog = np.full(self.data.endog.shape, np.nan)
        dendog[1:] = np.diff(self.data.endog, axis=0)
        dlag = max(0, self._maxlag - 1)
        _lagmat_result = lagmat(dendog, dlag, original="sep")
        self._endog_reg, self._endog = _lagmat_result.lags, _lagmat_result.leads
        # 2. Deterministics
        self._deterministic_reg = self._deterministics.in_sample()
        # 3. Levels and 4. exog Lags
        lvl = np.full(self.data.endog.shape, np.nan)
        lvl[1:] = self.data.endog[:-1]
        exog_lvls, self._exog = self._exog_regressors(
            self.data.orig_exog, self.data.exog
        )
        self._levels = np.column_stack([lvl] + exog_lvls)

        self._blocks = {
            "deterministic": self._deterministic_reg,
            "levels": self._levels,
            "endog": self._endog_reg,
            "exog": self._exog,
            "fixed": self._fixed,
        }
        blocks = [self._endog]
        for key, val in self._blocks.items():
            if key != "exog":
                blocks.append(np.asarray(val))
            else:
                blocks.extend(np.asarray(subval) for subval in val.values())
        y = blocks[0]
        reg = np.column_stack(blocks[1:])
        exog_maxlag = 0
        for val in self._order.values():
            exog_maxlag = max(exog_maxlag, max(val) if val is not None else 0)
        self._maxlag = max(self._maxlag, exog_maxlag)
        # Must be at least 1 since the endog is differenced
        self._maxlag = max(self._maxlag, 1)
        if hold_back is None:
            self._hold_back = int(self._maxlag)
        if self._hold_back < self._maxlag:
            raise ValueError(
                "hold_back must be >= the maximum lag of the endog and exog "
                "variables"
            )
        reg = reg[self._hold_back :]
        if reg.shape[1] > reg.shape[0]:
            raise ValueError(
                f"The number of regressors ({reg.shape[1]}) including "
                "deterministics, lags of the endog, lags of the exogenous, "
                "and fixed regressors is larger than the sample available "
                f"for estimation ({reg.shape[0]})."
            )
        return np.squeeze(y)[self._hold_back :], reg

    def _exog_regressors(
        self, orig_exog: ArrayLike2D | pd.Series, exog: np.ndarray
    ) -> tuple[list[np.ndarray], dict[Hashable, np.ndarray]]:
        """
        Lagged levels and lagged differences of the exogenous variables

        orig_exog has the form of the exog used to create the model and exog
        holds its values in a 2-d array.
        """
        if isinstance(orig_exog, pd.Series):
            # A Series is the variable 0, as in ARDL
            orig_exog = orig_exog.to_frame(0)
        exog_pandas = isinstance(orig_exog, pd.DataFrame)
        lvls = []
        for key in self._order:
            if exog_pandas:
                loc = orig_exog.columns.get_loc(key)
            else:
                loc = key
            lvl = np.full(exog.shape[0], np.nan)
            lvl[1:] = exog[:-1, loc]
            lvls.append(lvl)

        # np.diff and DataFrame.diff take the xor of bool values and wrap
        # around for unsigned integers (np.diff also when the difference of
        # signed integers does not fit in their type), so bool and integer
        # variables are differenced as float
        if exog_pandas:
            # Also the nullable "boolean" dtype, whose diff is not numeric,
            # the nullable integer dtypes, and categorical columns, which have
            # no diff (their values, as float, are the levels, as in ARDL)
            bool_cols = [
                c
                for c, dt in orig_exog.dtypes.items()
                if pd.api.types.is_bool_dtype(dt)
                or pd.api.types.is_integer_dtype(dt)
                or isinstance(dt, pd.CategoricalDtype)
            ]
            dexog = orig_exog.astype(dict.fromkeys(bool_cols, float)).diff()
        else:
            if orig_exog.dtype.kind in "biu":
                orig_exog = orig_exog.astype(float)
            if orig_exog.ndim == 1:
                # A 1-d array is the variable 0, as in ARDL
                orig_exog = orig_exog[:, None]
            dexog = np.full(exog.shape, np.nan)
            dexog[1:] = np.diff(orig_exog, axis=0)
        adj_order = {}
        for key, val in self._order.items():
            adj_val = None if (val is None or val == [1]) else val[:-1]
            adj_order[key] = adj_val
        return lvls, self._format_exog(dexog, adj_order)

    @Appender(str(fit_doc))
    def fit(
        self,
        *,
        cov_type: str = "nonrobust",
        cov_kwds: dict[str, Any] | None = None,
        use_t: bool = True,
    ) -> UECMResults:
        params, cov_params, norm_cov_params = self._fit(
            cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t
        )
        res = UECMResults(self, params, cov_params, norm_cov_params, use_t=use_t)
        return UECMResultsWrapper(res)

    @classmethod
    def from_ardl(cls, ardl: ARDL, missing: Literal["none", "drop", "raise"] = "none"):
        """
        Construct a UECM from an ARDL model

        Parameters
        ----------
        ardl : ARDL
            The ARDL model instance
        missing : str, optional
            How to treat missing observations. Available options are 'none',
            'drop', and 'raise'. If 'none', no NaN checking is done. If
            'drop', any observations with NaNs are dropped. If 'raise', an
            error is raised. The default is 'none'.

        Returns
        -------
        UECM
            The UECM model instance

        Notes
        -----
        The lag requirements for a UECM are stricter than for an ARDL.
        Any variable that is included in the UECM must have a lag length
        of at least 1. Additionally, the included lags must be contiguous
        starting at 0 if non-causal or 1 if causal.
        """
        err = (
            "UECM can only be created from ARDL models that include all "
            "{var_typ} lags up to the maximum lag in the model."
        )
        uecm_lags = {}
        dl_lags = ardl.dl_lags
        for key, dl_lags_val in dl_lags.items():
            max_val = max(dl_lags_val)
            if len(dl_lags_val) < (max_val + int(not ardl.causal)):
                raise ValueError(err.format(var_typ="exogenous"))
            uecm_lags[key] = max_val
        if ardl.ar_lags is None:
            ar_lags = None
        else:
            max_val = max(ardl.ar_lags)
            if len(ardl.ar_lags) != max_val:
                raise ValueError(err.format(var_typ="endogenous"))
            ar_lags = max_val

        return cls(
            ardl.data.orig_endog,
            ar_lags,
            ardl.data.orig_exog,
            uecm_lags,
            trend=ardl.trend,
            fixed=ardl.fixed,
            seasonal=ardl.seasonal,
            hold_back=ardl.hold_back,
            period=ardl.period,
            causal=ardl.causal,
            missing=missing,
            deterministic=ardl.deterministic,
        )

    def predict(
        self,
        params: ArrayLike1D,
        start: int | str | dt.datetime | pd.Timestamp | None = None,
        end: int | str | dt.datetime | pd.Timestamp | None = None,
        dynamic: bool = False,
        exog: NDArray | pd.DataFrame | None = None,
        exog_oos: NDArray | pd.DataFrame | None = None,
        fixed: NDArray | pd.DataFrame | None = None,
        fixed_oos: NDArray | pd.DataFrame | None = None,
    ) -> np.ndarray | pd.Series:
        """
        In-sample prediction and out-of-sample forecasting.

        Parameters
        ----------
        params : array_like
            The fitted model parameters.
        start : int, str, or datetime, optional
            Zero-indexed observation number at which to start forecasting,
            i.e., the first forecast is start. Can also be a date string to
            parse or a datetime type. Default is the zeroth observation.
        end : int, str, or datetime, optional
            Zero-indexed observation number at which to end forecasting, i.e.,
            the last forecast is end. Can also be a date string to
            parse or a datetime type. However, if the dates index does not
            have a fixed frequency, end must be an integer index if you
            want out-of-sample prediction. Default is the last observation in
            the sample. Unlike standard python slices, end is inclusive so
            that all the predictions [start, start+1, ..., end-1, end] are
            returned.

            .. versionchanged:: 0.16.0

               With a RangeIndex that does not start at 0 or has a step
               other than 1, the default is the last observation. It was
               the last label of the index used as a location.
        dynamic : bool, int, str, datetime, or Timestamp, optional
            Integer offset relative to `start` at which to begin dynamic
            prediction. Prior to this observation, true endogenous values
            will be used for prediction; starting with this observation and
            continuing through the end of prediction, forecasted endogenous
            values will be used instead. Datetime-like objects are not
            interpreted as offsets. They are instead used to find the index
            location of `dynamic` which is then used to compute the offset.
        exog : array_like, optional
            A replacement exogenous array.  Must have the same shape as the
            exogenous data array used when the model was created. If that
            exog was a DataFrame, a DataFrame with the same columns, which
            are selected by name.

            .. versionchanged:: 0.16.0

               The lagged levels and the differences of the replacement exog
               are used. It was ignored, so that the predictions were those
               of the exog used when the model was created.

            .. deprecated:: 0.16.0

               If the exog of the model is a DataFrame, an array with its
               shape, whose columns are used by position, and a DataFrame
               with additional columns, which are ignored, are accepted with
               a FutureWarning. They will raise a TypeError and a ValueError
               in statsmodels 0.18.
        exog_oos : array_like, optional
            An array containing out-of-sample values of the exogenous
            variables. Must have the same number of columns as the exog
            used when the model was created, and at least as many rows as
            the number of out-of-sample forecasts.
        fixed : array_like, optional
            A replacement fixed array.  Must have the same shape as the
            fixed data array used when the model was created.

            .. versionchanged:: 0.16.0

               The replacement fixed is used. It was ignored, so that the
               predictions were those of the fixed used when the model was
               created.
        fixed_oos : array_like, optional
            An array containing out-of-sample values of the fixed variables.
            Must have the same number of columns as the fixed used when the
            model was created, and at least as many rows as the number of
            out-of-sample forecasts.

        Returns
        -------
        predictions : ndarray or Series
            Array of out of in-sample predictions and / or out-of-sample
            forecasts. A Series with the index of the data if the endog is
            a pandas Series or DataFrame.

            .. versionchanged:: 0.16.0

               The predictions are a Series for pandas data, as those of
               ``ARDL.predict``. They were an ndarray, so that
               ``UECMResults.get_prediction`` returned arrays and its
               ``summary_frame`` had the index 0, 1, ..., instead of the
               index of the data.
        """
        if is_bool_like(dynamic, strict=True):
            dynamic = bool(dynamic)
        if dynamic is not False:
            raise NotImplementedError("dynamic forecasts are not supported")
        params, exog, exog_oos, start, end, num_oos = self._prepare_prediction(
            params, exog, exog_oos, start, end
        )
        if num_oos != 0:
            raise NotImplementedError("Out-of-sample forecasts are not supported")
        x = self._x
        if exog is not None or fixed is not None:
            x = self._prediction_x(exog, fixed)
        pred = np.full(self.endog.shape[0], np.nan)
        pred[-x.shape[0] :] = x @ params
        return self._wrap_prediction(pred[start : end + 1], start, end + 1, 0)

    def _prediction_x(
        self,
        exog: NDArray | pd.DataFrame | None,
        fixed: ArrayLike2D | None,
    ) -> np.ndarray:
        """Regressors with a replacement exog or fixed"""
        blocks = dict(self._blocks)
        if exog is not None:
            orig_exog = self.data.orig_exog
            if isinstance(orig_exog, pd.DataFrame):
                if not isinstance(exog, pd.DataFrame):
                    if np.shape(exog) != self.data.exog.shape:
                        raise TypeError(
                            "exog must be a DataFrame when the original exog was "
                            "a DataFrame"
                        )
                    warnings.warn(
                        "Passing an array as exog to a model created with a "
                        "DataFrame is deprecated and will raise a TypeError in "
                        "statsmodels 0.18. Its columns are used in the order of "
                        "the columns of the original exog. Pass a DataFrame.",
                        FutureWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
                    exog = pd.DataFrame(
                        array_like(exog, "exog", ndim=2), columns=orig_exog.columns
                    )
                # Compared as sets, since names of different types, such as 0
                # and "b", cannot be sorted
                if len(exog.columns) != len(orig_exog.columns) or (
                    set(exog.columns) != set(orig_exog.columns)
                ):
                    if not (
                        exog.columns.is_unique
                        and set(orig_exog.columns) < set(exog.columns)
                    ):
                        raise ValueError(
                            "exog must have the same columns as the original exog"
                        )
                    warnings.warn(
                        "Passing an exog with columns that are not in the "
                        "original exog is deprecated and will raise a ValueError "
                        "in statsmodels 0.18. These columns are ignored. Pass "
                        "only the columns of the original exog.",
                        FutureWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
                    exog = exog[orig_exog.columns]
                # _exog_regressors selects the columns by name
                exog_values = np.asarray(exog)
            else:
                exog = exog_values = array_like(exog, "exog", ndim=2)
            if exog_values.shape != self.data.exog.shape:
                raise ValueError(
                    "exog must have the same shape as the original exog, "
                    f"{self.data.exog.shape}"
                )
            exog_lvls, blocks["exog"] = self._exog_regressors(exog, exog_values)
            blocks["levels"] = np.column_stack([self._levels[:, 0]] + exog_lvls)
        if fixed is not None:
            fixed = _order_fixed_columns(fixed, self.data.orig_fixed)
            fixed = array_like(fixed, "fixed", ndim=2)
            if fixed.shape != self._fixed.shape:
                raise ValueError(
                    "fixed must have the same shape as the original fixed, "
                    f"{self._fixed.shape}"
                )
            blocks["fixed"] = fixed
        x = []
        for key, val in blocks.items():
            if key != "exog":
                x.append(np.asarray(val))
            else:
                x.extend(np.asarray(subval) for subval in val.values())
        return np.column_stack(x)[self._hold_back :]

    @classmethod
    @Appender(from_formula_doc.__str__().replace("ARDL", "UECM"))
    def from_formula(
        cls,
        formula: str,
        data: pd.DataFrame,
        lags: int | Sequence[int] | None = 0,
        order: _ARDLOrder = 0,
        trend: Literal["n", "c", "ct", "ctt"] = "n",
        *,
        causal: bool = False,
        seasonal: bool = False,
        deterministic: DeterministicProcess | None = None,
        hold_back: int | None = None,
        period: int | None = None,
        missing: Literal["none", "raise"] = "none",
        eval_env: int | dict | None = None,
    ) -> UECM:
        # ARDL.from_formula is one stack frame further down
        kwargs = {"eval_env": eval_env}
        advance_eval_env(kwargs)
        return super().from_formula(
            formula,
            data,
            lags,
            order,
            trend,
            causal=causal,
            seasonal=seasonal,
            deterministic=deterministic,
            hold_back=hold_back,
            period=period,
            missing=missing,
            **kwargs,
        )


class UECMResults(ARDLResults):
    """
    Class to hold results from fitting an UECM model.

    Parameters
    ----------
    model : UECM
        Reference to the model that is fit.
    params : ndarray
        The fitted parameters from the AR Model.
    cov_params : ndarray
        The estimated covariance matrix of the model parameters.
    normalized_cov_params : ndarray, optional
        The array inv(dot(x.T,x)) where x contains the regressors in the
        model.
    scale : float, optional
        An estimate of the scale of the model.
    use_t : bool, optional
        Whether use_t was set in fit
    """

    _cache: dict[str, Any] = {}  # for scale setter

    def _ci_wrap(
        self, val: np.ndarray, name: str = ""
    ) -> NDArray | pd.Series | pd.DataFrame:
        if not isinstance(self.model.data, PandasData):
            return val
        ndet = self.model._blocks["deterministic"].shape[1]
        nlvl = self.model._blocks["levels"].shape[1]
        lbls = self.model.exog_names[: (ndet + nlvl)]
        # The names of the levels all end with ".L1"
        for i in range(ndet, ndet + nlvl):
            lbls[i] = lbls[i][:-3]
        if val.ndim == 2:
            return pd.DataFrame(val, columns=lbls, index=lbls)
        return pd.Series(val, index=lbls, name=name)

    @property
    def resid(self):
        """The residuals of the model"""
        model = self.model
        return model._y - self.fittedvalues

    @cache_readonly
    def ci_params(self) -> np.ndarray | pd.Series:
        """Parameters of normalized cointegrating relationship"""
        ndet = self.model._blocks["deterministic"].shape[1]
        nlvl = self.model._blocks["levels"].shape[1]
        base = np.asarray(self.params)[ndet]
        return self._ci_wrap(self.params[: ndet + nlvl] / base, "ci_params")

    @cache_readonly
    def ci_bse(self) -> np.ndarray | pd.Series:
        """Standard Errors of normalized cointegrating relationship"""
        bse = np.sqrt(np.diag(self.ci_cov_params()))
        return self._ci_wrap(bse, "ci_bse")

    @cache_readonly
    def ci_tvalues(self) -> np.ndarray | pd.Series:
        """T-values of normalized cointegrating relationship"""
        ndet = self.model._blocks["deterministic"].shape[1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tvalues = np.asarray(self.ci_params) / np.asarray(self.ci_bse)
            tvalues[ndet] = np.nan
        return self._ci_wrap(tvalues, "ci_tvalues")

    @cache_readonly
    def ci_pvalues(self) -> np.ndarray | pd.Series:
        """
        P-values of normalized cointegrating relationship

        They use the Student t distribution with ``df_resid`` degrees of
        freedom if ``use_t`` is True, and the normal distribution otherwise.

        .. versionchanged:: 0.16.0

           The normal distribution was used also if ``use_t`` is True.
        """
        dist = stats.t(self.df_resid) if self.use_t else stats.norm()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # 2 * (1 - cdf(|t|)) loses the upper tail
            pvalues = 2 * dist.sf(np.abs(self.ci_tvalues))
        return self._ci_wrap(pvalues, "ci_pvalues")

    def ci_conf_int(self, alpha: float = 0.05) -> Float64Array | pd.DataFrame:
        """
        Confidence intervals of the normalized cointegrating relationship

        Parameters
        ----------
        alpha : float, optional
            The intervals have coverage 1 - alpha. The default is 0.05.

        Returns
        -------
        ndarray or DataFrame
            The lower and upper bounds, one row for each term of the
            relationship. A DataFrame with columns "lower" and "upper" if the
            model was constructed with pandas data.
        """
        alpha = float_like(alpha, "alpha")

        if self.use_t:
            q = stats.t(self.df_resid).ppf(1 - alpha / 2)
        else:
            q = stats.norm().ppf(1 - alpha / 2)
        p = self.ci_params
        se = self.ci_bse
        out = [p - q * se, p + q * se]
        if not isinstance(p, pd.Series):
            return np.column_stack(out)

        df = pd.concat(out, axis=1)
        df.columns = ["lower", "upper"]

        return df

    def ci_summary(self, alpha: float = 0.05) -> Summary:
        """
        Summarize the normalized cointegrating relationship

        Parameters
        ----------
        alpha : float, optional
            Significance level of the confidence intervals. The default is
            0.05.

        Returns
        -------
        Summary
            A table of the parameters of the relationship with their
            standard errors, t-values, p-values and confidence intervals.

            .. versionchanged:: 0.16.0

               The intervals use ``alpha``. They were always 95% intervals.
        """

        def _ci(alpha):
            return np.asarray(self.ci_conf_int(alpha))

        smry = Summary()
        ndet = self.model._blocks["deterministic"].shape[1]
        nlvl = self.model._blocks["levels"].shape[1]
        exog_names = list(self.model.exog_names)[: (ndet + nlvl)]

        model = SimpleNamespace(
            endog_names=self.model.endog_names, exog_names=exog_names
        )
        data = SimpleNamespace(
            params=self.ci_params,
            bse=self.ci_bse,
            tvalues=self.ci_tvalues,
            pvalues=self.ci_pvalues,
            conf_int=_ci,
            model=model,
        )
        tab = summary_params(data, alpha=alpha, use_t=self.use_t)
        tab.title = "Cointegrating Vector"
        smry.tables.append(tab)

        return smry

    @cache_readonly
    def ci_resids(self) -> np.ndarray | pd.Series:
        """
        Residuals of the normalized cointegrating relationship

        The deterministic terms, the endogenous variable and the levels of
        the included exog variables, for all observations, times
        ``ci_params``. A Series with the index of endog if the model was
        constructed with pandas data, an ndarray otherwise.
        """
        d = self.model._blocks["deterministic"]
        exog = self.model.data.orig_exog
        is_pandas = isinstance(exog, pd.DataFrame)
        exog = exog if is_pandas else self.model.exog
        cols = [np.asarray(d), self.model.endog]
        # dl_lags only holds the included exog
        for key in self.model.dl_lags:
            if is_pandas:
                cols.append(np.asarray(exog[key]))
            else:
                cols.append(exog[:, key])
        ci_x = np.column_stack(cols)
        resids = ci_x @ self.ci_params
        if not isinstance(self.model.data, PandasData):
            return resids
        index = self.model.data.orig_endog.index
        return pd.Series(resids, index=index, name="ci_resids")

    def ci_cov_params(self) -> Float64Array | pd.DataFrame:
        """Covariance of normalized of cointegrating relationship"""
        ndet = self.model._blocks["deterministic"].shape[1]
        nlvl = self.model._blocks["levels"].shape[1]
        loc = list(range(ndet + nlvl))
        cov = self.cov_params()
        cov_a = np.asarray(cov)
        ci_cov = cov_a[np.ix_(loc, loc)]
        m = ci_cov.shape[0]
        params = np.asarray(self.params)[: ndet + nlvl]
        base = params[ndet]
        d = np.zeros((m, m))
        for i in range(m):
            if i == ndet:
                continue
            d[i, i] = 1 / base
            d[i, ndet] = -params[i] / (base**2)
        ci_cov = d @ ci_cov @ d.T
        return self._ci_wrap(ci_cov)

    def _lag_repr(self):
        """Returns poly repr of an AR, (1  -phi1 L -phi2 L^2-...)"""
        ndet = self.model._blocks["deterministic"].shape[1]
        nlvl = self.model._blocks["levels"].shape[1]
        params = np.asarray(self._params)
        # the level of endog is the first of the levels, and the coefficients
        # of its lagged differences follow the levels
        level = params[ndet]
        start = ndet + nlvl
        diff = params[start : start + max(self._max_lag - 1, 0)]
        # (1 - L) (1 - diff[0] L - ...) y[t] - level y[t-1] in levels
        lag_repr = np.convolve([1.0, -1.0], np.r_[1.0, -diff])
        lag_repr[1] -= level
        return lag_repr

    @deprecate_kwarg("seed", "rng")
    @_returns_python_scalars
    def bounds_test(
        self,
        case: Literal[1, 2, 3, 4, 5],
        cov_type: str = "nonrobust",
        cov_kwds: dict[str, Any] | None = None,
        use_t: bool = True,
        asymptotic: bool = True,
        nsim: int = 100_000,
        rng: (
            int | Sequence[int] | np.random.RandomState | np.random.Generator | None
        ) = None,
    ):
        r"""
        Cointegration bounds test of Pesaran, Shin, and Smith

        Parameters
        ----------
        case : {1, 2, 3, 4, 5}
            One of the cases covered in the PSS test.

            .. versionchanged:: 0.16.0

                Any other value raises a ValueError. It raised an
                UnboundLocalError.
        cov_type : str, optional
            The covariance estimator to use. The asymptotic distribution of
            the PSS test has only been established in the homoskedastic case,
            which is the default.

            The most common choices are listed below.  Supports all covariance
            estimators that are available in ``OLS.fit``.

            * 'nonrobust' - The class OLS covariance estimator that assumes
              homoskedasticity.
            * 'HC0', 'HC1', 'HC2', 'HC3' - Variants of White's
              (or Eiker-Huber-White) covariance estimator. `HC0` is the
              standard implementation.  The other make corrections to improve
              the finite sample performance of the heteroskedasticity robust
              covariance estimator.
            * 'HAC' - Heteroskedasticity-autocorrelation robust covariance
              estimation. Supports cov_kwds.

              - `maxlags` integer (required) : number of lags to use.
              - `kernel` callable or str (optional) :
                  Available kernels are 'bartlett' (default), 'uniform',
                  and 'quadratic_spectral'.
              - `use_correction` bool (optional) : If true, use small sample
                  correction.
        cov_kwds : dict, optional
            A dictionary of keyword arguments to pass to the covariance
            estimator. `nonrobust` and `HC#` do not support cov_kwds.
        use_t : bool, optional
            A flag indicating that small-sample corrections should be applied
            to the covariance estimator.
        asymptotic : bool, optional
            Flag indicating whether to use asymptotic critical values which
            were computed by simulation (True, default) or to simulate a
            sample-size specific set of critical values. Tables are only
            available for up to 10 regressors, excluding the dependent
            variable, so if more regressors are included then simulation
            is always used. The simulation computes the test statistic under
            an assumption that the residuals are homoskedastic.
        nsim : int, optional
            Number of simulations to run when computing exact critical values.
            Only used if ``asymptotic`` is ``False``.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            Random number generator or seed to use when simulating critical
            values. Must be provided if reproducible critical value and
            p-values are required when ``asymptotic`` is ``False``. If
            `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or
            array of ints, a new ``Generator`` is created, seeded with
            `rng`. If `rng` is already a ``Generator`` or ``RandomState``
            instance, that instance is used.
        seed : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            .. deprecated:: 0.15

               seed has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.

        Returns
        -------
        BoundsTestResult
            Named tuple containing ``statistic``, ``critical_values``,
            ``pvalue``, ``null`` and ``alternative``. The statistic is the
            F-type test statistic favored in PSS.

        Notes
        -----
        The PSS bounds test has 5 cases which test the coefficients on the
        level terms in the model

        .. math::

           \Delta Y_{t}=\delta_{0} + \delta_{1}t + Z_{t-1}\beta
                        + \sum_{j=0}^{P}\Delta X_{t-j}\Gamma + \epsilon_{t}

        where :math:`Z_{t-1}` contains both :math:`Y_{t-1}` and
        :math:`X_{t-1}`.

        The cases determine which deterministic terms are included in the
        model and which are tested as part of the test.

        Cases:

        1. No deterministic terms
        2. Constant included in both the model and the test
        3. Constant included in the model but not in the test
        4. Constant and trend included in the model, only trend included in
           the test
        5. Constant and trend included in the model, neither included in the
           test

        The test statistic is a Wald-type quadratic form test that all of the
        coefficients in :math:`\beta` are 0 along with any included
        deterministic terms, which depends on the case. The statistic returned
        is an F-type test statistic which is the standard quadratic form test
        statistic divided by the number of restrictions.

        The asymptotic critical values and p-values are those of Pesaran, Shin
        and Smith (2001) for :math:`k` long-run regressors. :math:`k` is the
        number of variables in ``exog`` that are included in the model, and
        does not count the dependent variable, fixed regressors or deterministic
        terms. A variable in ``exog`` that is excluded from the model by
        setting its order to ``None`` is not counted.

        .. versionchanged:: 0.16.0

           The asymptotic critical values and p-values were previously looked
           up with :math:`k` one too large, which made the p-values too small.

        The fixed regressors and the seasonal terms of the model are included
        in the regression as additional controls. They are not part of the
        tested restriction, and the critical values do not depend on them. The
        constant and trend are always those implied by ``case``, and the
        ``trend`` of the model is ignored. A model constructed using
        ``deterministic`` is not supported since the process cannot be
        combined with the deterministic terms of ``case`` without ambiguity,
        and a ``NotImplementedError`` is raised. Use ``trend``, ``seasonal`` and
        ``fixed`` to specify the deterministic terms instead.

        .. versionchanged:: 0.16.0

           The fixed regressors and the seasonal terms of the model are
           included in the test. They were previously omitted. A model
           constructed using ``deterministic`` raises a ``NotImplementedError``
           rather than ignoring the process.

        .. deprecated:: 0.16.0

           A model whose ``deterministic`` process holds only a constant and
           a time trend is accepted with a FutureWarning. Those of ``case``
           are used, as for a model created with ``trend``. It will raise a
           ``NotImplementedError`` in statsmodels 0.18.

        References
        ----------
        .. [1] Pesaran, M. H., Shin, Y., & Smith, R. J. (2001). Bounds testing
           approaches to the analysis of level relationships. Journal of
           applied econometrics, 16(3), 289-326.
        """
        # deferred import: pss_critical_values holds large tables that are
        # only needed when a bounds test is actually run
        from statsmodels.tsa.ardl import pss_critical_values

        model = self.model
        if model.deterministic is not None:
            terms = model.deterministic.terms
            if not all(isinstance(term, TimeTrend) for term in terms):
                raise NotImplementedError(
                    "bounds_test is not available if the model was constructed "
                    "using deterministic. The deterministic terms of the test are "
                    "set by case and cannot be combined with a user-supplied "
                    "DeterministicProcess without ambiguity. Use trend, seasonal "
                    "and fixed to specify the deterministic terms."
                )
            warnings.warn(
                "bounds_test of a model constructed using deterministic is "
                "deprecated and will raise a NotImplementedError in statsmodels "
                "0.18. The constant and trend of the test are those of case. "
                "Create the model with trend instead of deterministic.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        if case not in (1, 2, 3, 4, 5):
            raise ValueError(f"case must be one of 1, 2, 3, 4 or 5, got {case!r}")
        trend: Literal["n", "c", "ct"]
        if case == 1:
            trend = "n"
        elif case in (2, 3):
            trend = "c"
        else:
            trend = "ct"
        order = {key: max(val) for key, val in model._order.items()}
        # ar_lags is None when the model has no lagged differences of endog
        ar_lags = model.ar_lags
        uecm = UECM(
            model.data.endog,
            0 if ar_lags is None else max(ar_lags),
            model.data.orig_exog,
            order=order,
            causal=model.causal,
            trend=trend,
            fixed=model.fixed,
            # a model constructed using deterministic ignores seasonal
            seasonal=model.seasonal and model.deterministic is None,
            period=model.period,
        )
        res = uecm.fit(cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t)
        cov = res.cov_params()
        nvar = len(res.model.ardl_order)
        # The constant and trend, when included, are the first deterministic
        # columns. They are followed by the seasonal terms and then by the levels
        ndet = res.model._blocks["deterministic"].shape[1]
        levels = np.arange(ndet, ndet + nvar)
        if case in (1, 3, 5):
            rest = levels
        elif case == 2:
            rest = np.r_[0, levels]
        else:
            rest = np.r_[1, levels]
        r = np.zeros((rest.shape[0], cov.shape[1]))
        for i, loc in enumerate(rest):
            r[i, loc] = 1
        vcv = r @ cov @ r.T
        coef = r @ res.params
        stat = coef.T @ np.linalg.inv(vcv) @ coef / r.shape[0]
        # The tables are indexed by the number of regressors, excluding y
        k = nvar - 1
        if asymptotic and k <= 10:
            cv = pss_critical_values.crit_vals
            key = (k, case)
            upper = cv[key + (True,)]
            lower = cv[key + (False,)]
            crit_vals = pd.DataFrame(
                {"lower": lower, "upper": upper},
                index=pss_critical_values.crit_percentiles,
            )
            crit_vals.index.name = "percentile"
            p_values = pd.Series(
                {
                    "lower": _pss_pvalue(stat, k, case, False),
                    "upper": _pss_pvalue(stat, k, case, True),
                }
            )
        else:
            nobs = res.resid.shape[0]
            crit_vals, p_values = _pss_simulate(
                stat, nvar, case, nobs=nobs, nsim=nsim, rng=rng
            )

        return BoundsTestResult(
            stat,
            crit_vals,
            p_values,
            "No Cointegration",
            "Possible Cointegration",
        )


def _pss_pvalue(stat: float, k: int, case: int, i1: bool) -> float:
    # deferred import: pss_critical_values holds large tables that are
    # only needed when a bounds test is actually run
    from statsmodels.tsa.ardl import pss_critical_values

    key = (k, case, i1)
    large_p = pss_critical_values.large_p[key]
    small_p = pss_critical_values.small_p[key]
    threshold = pss_critical_values.stat_star[key]
    log_stat = np.log(stat)
    p = small_p if stat > threshold else large_p
    x = [log_stat**i for i in range(len(p))]
    # 1 - stats.norm.cdf(...) loses the upper tail to cancellation
    return stats.norm.sf(x @ np.array(p))


def _pss_simulate(
    stat: float,
    nvar: int,
    case: Literal[1, 2, 3, 4, 5],
    nobs: int,
    nsim: int,
    rng: int | Sequence[int] | np.random.RandomState | np.random.Generator | None,
) -> tuple[pd.DataFrame, pd.Series]:
    # deferred import: pss_critical_values holds large tables that are
    # only needed when a bounds test is actually run
    from statsmodels.tsa.ardl import pss_critical_values

    # nvar counts all variables, y and the nvar - 1 regressors, unlike the
    # k of the PSS tables, which counts only the regressors
    rs: np.random.RandomState | np.random.Generator = check_random_state(rng)

    def _vectorized_ols_resid(rhs, lhs):
        rhs_t = np.transpose(rhs, [0, 2, 1])
        xpx = np.matmul(rhs_t, rhs)
        xpy = np.matmul(rhs_t, lhs)
        b = np.linalg.solve(xpx, xpy)
        return np.squeeze(lhs - np.matmul(rhs, b))

    block_size = 100_000_000 // (8 * nobs * nvar)
    remaining = nsim
    loc = 0
    f_upper = np.empty(nsim)
    f_lower = np.empty(nsim)
    while remaining > 0:
        to_do = min(remaining, block_size)
        e = rs.standard_normal((to_do, nobs + 1, nvar))

        y = np.cumsum(e[:, :, :1], axis=1)
        x_upper = np.cumsum(e[:, :, 1:], axis=1)
        x_lower = e[:, :, 1:]
        lhs = np.diff(y, axis=1)
        if case in (2, 3):
            rhs = np.empty((to_do, nobs, nvar + 1))
            rhs[:, :, -1] = 1
        elif case in (4, 5):
            rhs = np.empty((to_do, nobs, nvar + 2))
            rhs[:, :, -2] = np.arange(nobs, dtype=float)
            rhs[:, :, -1] = 1
        else:
            rhs = np.empty((to_do, nobs, nvar))
        rhs[:, :, :1] = y[:, :-1]
        rhs[:, :, 1:nvar] = x_upper[:, :-1]

        u = _vectorized_ols_resid(rhs, lhs)
        df = rhs.shape[1] - rhs.shape[2]
        s2 = (u**2).sum(1) / df

        if case in (3, 4):
            rhs_r = rhs[:, :, -1:]
        elif case == 5:  # case 5
            rhs_r = rhs[:, :, -2:]
        if case in (3, 4, 5):
            ur = _vectorized_ols_resid(rhs_r, lhs)
            nrest = rhs.shape[-1] - rhs_r.shape[-1]
        else:
            ur = np.squeeze(lhs)
            nrest = rhs.shape[-1]

        f = ((ur**2).sum(1) - (u**2).sum(1)) / nrest
        f /= s2
        f_upper[loc : loc + to_do] = f

        # Lower
        rhs[:, :, 1:nvar] = x_lower[:, :-1]
        u = _vectorized_ols_resid(rhs, lhs)
        s2 = (u**2).sum(1) / df

        if case in (3, 4):
            rhs_r = rhs[:, :, -1:]
        elif case == 5:  # case 5
            rhs_r = rhs[:, :, -2:]
        if case in (3, 4, 5):
            ur = _vectorized_ols_resid(rhs_r, lhs)
            nrest = rhs.shape[-1] - rhs_r.shape[-1]
        else:
            ur = np.squeeze(lhs)
            nrest = rhs.shape[-1]

        f = ((ur**2).sum(1) - (u**2).sum(1)) / nrest
        f /= s2
        f_lower[loc : loc + to_do] = f

        loc += to_do
        remaining -= to_do

    crit_percentiles = pss_critical_values.crit_percentiles
    crit_vals = pd.DataFrame(
        {
            "lower": np.percentile(f_lower, crit_percentiles),
            "upper": np.percentile(f_upper, crit_percentiles),
        },
        index=crit_percentiles,
    )
    crit_vals.index.name = "percentile"
    p_values = pd.Series(
        {"lower": (stat < f_lower).mean(), "upper": (stat < f_upper).mean()}
    )
    return crit_vals, p_values


class UECMResultsWrapper(wrap.ResultsWrapper):
    _attrs = {}
    _wrap_attrs = wrap.union_dicts(
        tsa_model.TimeSeriesResultsWrapper._wrap_attrs, _attrs
    )
    _methods = {}
    _wrap_methods = wrap.union_dicts(
        tsa_model.TimeSeriesResultsWrapper._wrap_methods, _methods
    )


wrap.populate_wrapper(UECMResultsWrapper, UECMResults)


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "PredictionResults": "statsmodels.tsa.base.prediction:PredictionResults",
        "arma2ma": "statsmodels.tsa.arima_process:arma2ma",
    },
)
