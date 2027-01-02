"""
Implementation of proportional hazards regression models for duration
data that may be censored ("Cox models").

References
----------
T Therneau (1996).  Extending the Cox model.  Technical report.
http://www.mayo.edu/research/documents/biostat-58pdf/DOC-10027288

G Rodriguez (2005).  Non-parametric estimation in survival models.
http://data.princeton.edu/pop509/NonParametricSurvival.pdf

B Gillespie (2006).  Checking the assumptions in the Cox proportional
hazards model.
http://www.mwsug.org/proceedings/2006/stats/MWSUG-2006-SD08.pdf
"""

from statsmodels.compat.numpy import np_matrix_rank
from statsmodels.compat.pandas import deprecate_kwarg

import warnings

import numpy as np

from statsmodels._options import get_option
from statsmodels.base import model
from statsmodels.base.covtype import _drop_missing_rows_cov_kwds
from statsmodels.base.data import PandasData
import statsmodels.base.model as base
import statsmodels.base.wrapper as wrap
from statsmodels.formula.formulatools import advance_eval_env
from statsmodels.regression.linear_model import _validate_use_t
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    float_like,
    int_like,
    string_like,
)
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    SpecificationWarning,
    _stacklevel_outside_statsmodels,
)

_predict_docstring = """
    Returns predicted values from the proportional hazards
    regression model

    Parameters
    ----------%(params_doc)s
    exog : array_like, optional
        Data to use as `exog` in forming predictions.  If not
        provided, the `exog` values from the model used to fit the
        data are used.%(cov_params_doc)s
    endog : array_like, optional
        Duration (time) values at which the predictions are made.
        Only used if pred_type is either 'cumhaz' or 'surv'.  If
        using model `exog`, defaults to model `endog` (time), but
        may be provided explicitly to make predictions at
        alternative times.
    strata : array_like, optional
        A vector of stratum values used to form the predictions.
        Not used (may be 'None') if pred_type is 'lhr' or 'hr'.
        If `exog` is None, the model stratum values are used.  If
        `exog` is not None and pred_type is 'surv' or 'cumhaz',
        stratum values must be provided (unless there is only one
        stratum).
    offset : array_like, optional
        Offset values used to create the predicted values.
    pred_type : {'lhr', 'hr', 'surv', 'cumhaz'}, optional
        If 'lhr', returns log hazard ratios, if 'hr' returns
        hazard ratios, if 'surv' returns the survival function, if
        'cumhaz' returns the cumulative hazard function.%(extra_params_doc)s

    Returns
    -------
    Bunch or ndarray
        An object with two attributes, `predicted_values` and
        `standard_errors`, or an ndarray of the predicted values if
        `pred_only` is True.

    Notes
    -----
    In a stratum of the model without failures, the estimated baseline
    cumulative hazard is 0, so that the predicted cumulative hazard is 0
    and the predicted survival function is 1.

    .. versionchanged:: 0.16.0

       Predictions in a stratum of the model without failures. Before,
       they raised a ``KeyError``.

    Standard errors are only returned when predicting the log
    hazard ratio (pred_type is 'lhr').

    Types `surv` and `cumhaz` require estimation of the cumulative
    hazard function.
%(results_notes_doc)s
    .. deprecated:: 0.16.0

       The following give a ``FutureWarning`` and will raise a ``ValueError``
       in statsmodels 0.18: a 2-d `params` with one parameter vector in each
       column, for pred_type 'lhr' or 'hr' without an offset; a `cov_params`
       with more than 2 dimensions, which is not used unless pred_type is
       'lhr'; an `endog` or `strata` with more than one column for pred_type
       'lhr' or 'hr', which does not use them; and a `strata` with one row
       and one column for each observation.

    .. versionchanged:: 0.16.0

       `endog`, `strata` and `offset` are used by position. Before, with
       pred_type 'surv' or 'cumhaz', a list of `endog` values or a pandas
       Series `endog` or `offset` with an index other than 0, ..., n - 1
       raised an error, and a list of `strata` values gave NaN.

    .. versionchanged:: 0.16.0

       A DataFrame `exog` is used as an ndarray. Before, ``PHReg.predict``
       returned its `standard_errors` as a Series, with 0 instead of NaN in
       the rows of `exog` that hold NaN.
"""

_predict_params_doc = """
    params : array_like
        The proportional hazards model parameters."""

_predict_cov_params_docstring = """
    cov_params : array_like, optional
        The covariance matrix of the estimated `params` vector,
        used to obtain prediction errors if pred_type='lhr',
        otherwise optional."""

_predict_pred_only_docstring = """
    pred_only : bool, optional
        If True, returns only an array of predicted values.  Otherwise
        returns a bunch containing the predicted values and standard
        errors."""

_predict_labels_docstring = """
    .. versionchanged:: 0.16.0

       The option ``future.pandas_predict`` was added. With it, and in
       statsmodels 0.18, `predicted_values` and `standard_errors` are Series
       with the row labels of the data if the model has pandas data and no
       `exog` is given. Without it they are arrays, as before, with a
       ``FutureWarning``.
"""

_predict_transform_docstring = """
    transform : bool, optional
        If the model was fit via a formula, whether to pass `exog`
        through the formula before forming the prediction."""


def _warn_predict_form(what, used, instead):
    """
    Warn for a form of an argument of PHReg.predict that is deprecated

    Parameters
    ----------
    what : str
        The deprecated form.
    used : str
        What is done with it for now.
    instead : str
        What to pass instead.
    """
    warnings.warn(
        f"{what} is deprecated and will raise a ValueError in statsmodels "
        f"0.18. {used}. {instead}.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


def _tie_terms(xp0, xp1, xp0d, xp1d, ndeath, wdeath, efron):
    """
    Terms of the Breslow or Efron approximation at one failure time

    With ties the Efron approximation uses ``ndeath`` steps j = 0, ..., ndeath
    - 1 in which the subjects that fail at the time have the weight 1 - f_j
    in the risk set, with f_j = j / ndeath. The increment of the cumulative
    hazard in step j is ``(wdeath / ndeath) / denom_j``, the mean case weight
    of the failing subjects over ``denom_j``, and the average of the
    covariates is ``xbar_j``. The Breslow approximation has one step with
    f = 0 and the hazard ``wdeath / denom``.

    Parameters
    ----------
    xp0 : float
        Sum of the hazard multipliers times the case weights of the subjects
        in the risk set.
    xp1 : ndarray
        Sum of the hazard multipliers times the case weights times the
        covariates of the subjects in the risk set.
    xp0d : float
        Sum of the hazard multipliers times the case weights of the subjects
        that fail at the time.
    xp1d : ndarray
        Sum of the hazard multipliers times the case weights times the
        covariates of the subjects that fail at the time.
    ndeath : int
        The number of subjects that fail at the time.
    wdeath : float
        The sum of the case weights of the subjects that fail at the time,
        ``ndeath`` without case weights.
    efron : bool
        If True, the Efron approximation is used, otherwise the Breslow
        approximation.

    Returns
    -------
    h : float
        The increment of the cumulative hazard, summed over the steps.
    hx : ndarray
        The increment of the cumulative hazard times the average of the
        covariates in the step, summed over the steps.
    hf : float
        The increment of the cumulative hazard times f, summed over the
        steps. This is 0 for the Breslow approximation.
    hxf : ndarray
        The increment of the cumulative hazard times f and times the average
        of the covariates in the step, summed over the steps. This is 0 for
        the Breslow approximation.
    xbar : ndarray
        The average of the covariates, averaged over the steps.
    """
    if not efron:
        xbar = xp1 / xp0
        h = wdeath / xp0
        return h, h * xbar, 0.0, np.zeros_like(xbar), xbar

    f = np.arange(ndeath, dtype=np.float64) / ndeath
    denom = xp0 - f * xp0d
    xbar_j = (xp1[None, :] - np.outer(f, xp1d)) / denom[:, None]
    haz = (wdeath / ndeath) / denom
    return haz.sum(), haz @ xbar_j, (f * haz).sum(), (f * haz) @ xbar_j, xbar_j.mean(0)


def _sum_risk_sets(values, first, last, nperiods):
    """
    Sum the values of the subjects at risk at each failure time

    Parameters
    ----------
    values : ndarray
        The values of the subjects, one row for each subject.
    first : ndarray
        The index of the first failure time at which each subject is at risk.
    last : ndarray
        The index of the last failure time at which each subject is at risk.
        A subject with ``first > last`` is never at risk.
    nperiods : int
        The number of failure times.

    Returns
    -------
    ndarray
        The sums of `values` over the risk sets, one row for each failure
        time.

    Notes
    -----
    The interval of failure times of a subject is added to its disjoint
    nodes of a dyadic tree over the failure times. Propagating each node to
    its children then gives the total at every failure time. Values are only
    added, so a subject leaving the risk set with a much larger value than
    the others cannot erase their contribution to a later risk set, as
    subtracting it from a running sum would.
    """
    size = 1 << (nperiods - 1).bit_length()
    totals = np.zeros((2 * size, values.shape[1]), dtype=values.dtype)
    # An empty interval, left >= right, stays empty when both are halved
    left = first + size
    right = last + size + 1
    while np.any(left < right):
        take = (left < right) & (left % 2 != 0)
        np.add.at(totals, left[take], values[take])
        left[take] += 1

        take = (left < right) & (right % 2 != 0)
        right[take] -= 1
        np.add.at(totals, right[take], values[take])

        left //= 2
        right //= 2

    width = 1
    while width < size:
        totals[2 * width:4 * width:2] += totals[width:2 * width]
        totals[2 * width + 1:4 * width:2] += totals[width:2 * width]
        width *= 2
    return totals[size:size + nperiods].copy()


def _sum_risk_intervals(values, first, last):
    """
    Sum the values of the failure times at which each subject is at risk

    Parameters
    ----------
    values : ndarray
        The values of the failure times, one row for each failure time.
    first : ndarray
        The index of the first failure time at which each subject is at risk.
    last : ndarray
        The index of the last failure time at which each subject is at risk.
        A subject with ``first > last`` is never at risk and its sum is 0.

    Returns
    -------
    ndarray
        The sums of the rows ``first`` to ``last`` of `values`, one row for
        each subject.

    Notes
    -----
    All subjects are processed together at each level of a pairwise
    reduction of `values`. This avoids a matrix of failure times by
    subjects, and the loss of small sums when two large cumulative sums are
    subtracted.
    """
    # An empty interval, left >= right, stays empty when both are halved
    left = first.copy()
    right = last + 1
    result = np.zeros((len(first),) + values.shape[1:], dtype=values.dtype)
    while np.any(left < right):
        take = (left < right) & (left % 2 != 0)
        result[take] += values[left[take]]
        left[take] += 1

        take = (left < right) & (right % 2 != 0)
        right[take] -= 1
        result[take] += values[right[take]]

        left //= 2
        right //= 2
        if np.any(left < right):
            # The last of an odd number of values is not needed at the next
            # level: the intervals that end with it have taken it at this one
            npaired = 2 * (len(values) // 2)
            values = values[:npaired:2] + values[1:npaired:2]

    return result


# With one failure at a time, the exact partial likelihood uses the sums of
# the Breslow method, unless the sum of the hazard multipliers is so small that
# terms may have underflowed. The recursion of _exact_terms is then used, which
# is on the log scale.
_EXACT_MIN_SUM = np.sqrt(np.finfo(np.float64).tiny)


def _exact_terms(linpred, exog, ndeath, order):
    """
    Terms of the exact partial likelihood at one failure time

    The denominator of the exact partial likelihood at a failure time with
    ``ndeath`` failures is the sum, over all subsets S of the risk set with
    ``ndeath`` subjects, of ``exp(linpred_S)``, where ``linpred_S`` is the sum
    of the linear predictors of the subjects in S. With B(k, m) the sum over
    the subsets of size k of the first m subjects, it is B(ndeath, n), which
    is computed with the recursion

        B(k, m) = B(k, m - 1) + exp(linpred_m) * B(k - 1, m - 1)

    of Gail, Lubin and Rubinstein (1981), one cumulative sum over m for each
    k. Instead of the sums of the first and second derivatives, the
    recursion carries their ratios to B(k, m), the mean and the second moment
    of ``x_S``, the sum of the covariates of the subjects in S, when S has
    probability proportional to ``exp(linpred_S)``. B is kept on the log
    scale and the subjects are sorted by decreasing linear predictor, so that
    large linear predictors and many ties do not overflow or underflow.

    Parameters
    ----------
    linpred : ndarray
        The linear predictors of the subjects in the risk set.
    exog : ndarray
        The covariates of the subjects in the risk set.
    ndeath : int
        The number of subjects that fail at the time.
    order : int
        The mean is returned if order is at least 1, the covariance if order
        is 2.

    Returns
    -------
    logden : float
        The log of the denominator.
    mean : ndarray or None
        The derivative of `logden` with respect to the parameters, the mean
        of ``x_S``.
    cov : ndarray or None
        The second derivative of `logden`, the covariance matrix of ``x_S``.

    References
    ----------
    M Gail, J Lubin, L Rubinstein (1981). Likelihood calculations for matched
    case-control studies and survival studies with tied death times.
    Biometrika 68(3), 703-707.
    """
    n, p = exog.shape
    # Each level is scaled by its largest term, and terms that underflow are
    # lost. In the order of decreasing linear predictor, the first term of
    # level k is the subset of the k largest linear predictors, so leading
    # terms can underflow only through the number of subsets, as with many
    # ties. In the order of the data, a term that underflowed can be multiplied
    # by a much larger exp(linpred_m) at the next level, and the most likely
    # subsets are lost.
    ii = np.argsort(-linpred, kind="stable")
    linpred = linpred[ii]
    # Centering the covariates reduces the rounding error of the covariance.
    xc = exog.mean(0)
    x = exog[ii, :] - xc

    # Only B(k, m) with k <= m <= n - ndeath + k is needed. Entry j of the
    # arrays of level k is m = k + j. Level 0 has the empty subset.
    nb = n - ndeath + 1
    logb = np.zeros(nb)
    mean = np.zeros((nb, p))
    mom2 = np.zeros((nb, p, p))
    for k in range(ndeath - 1):
        # The terms exp(linpred_m) * B(k, m - 1) of level k + 1, scaled by
        # exp(-c). Adding subject m to a subset adds x_m to x_S.
        lp, xk = linpred[k : k + nb], x[k : k + nb, :]
        logt = lp + logb
        c = logt.max()
        t = np.exp(logt - c)

        # Leading terms can underflow to 0 in very large risk sets. All
        # cumulative sums are then 0 there, and the moments are not divided
        # by them.
        cs = np.cumsum(t)
        ok = cs > 0
        with np.errstate(divide="ignore"):
            logb = c + np.log(cs)
        if order == 2:
            xmom = xk[:, :, None] * mean[:, None, :]
            xmom += xmom.transpose(0, 2, 1) + xk[:, :, None] * xk[:, None, :]
            xmom += mom2
            mom2 = np.cumsum(t[:, None, None] * xmom, 0)
            mom2[ok] /= cs[ok, None, None]
        if order >= 1:
            mean = np.cumsum(t[:, None] * (mean + xk), 0)
            mean[ok] /= cs[ok, None]

    # The last level: B(ndeath, n) is the sum of all terms.
    k = ndeath - 1
    lp, xk = linpred[k : k + nb], x[k : k + nb, :]
    logt = lp + logb
    c = logt.max()
    t = np.exp(logt - c)
    tsum = t.sum()
    logden = c + np.log(tsum)
    if order == 0:
        return logden, None, None
    tx = t[:, None] * xk
    m = (t @ mean + tx.sum(0)) / tsum
    cov = None
    if order == 2:
        a = tx.T @ mean
        cov = (np.tensordot(t, mom2, 1) + a + a.T + tx.T @ xk) / tsum
        cov -= np.outer(m, m)
    return logden, m + ndeath * xc, cov


class PHSurvivalTime:

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "weights_s" not in state:
            # pickled by statsmodels 0.15, which had no case weights
            self.weights_s = [np.ones(len(time)) for time in self.time_s]

    def __init__(
        self, time, status, exog, strata=None, entry=None, offset=None, weights=None
    ):
        """
        Represent a collection of survival times with possible
        stratification and left truncation

        Parameters
        ----------
        time : ndarray
            The times at which either the event (failure) occurs or
            the observation is censored.
        status : ndarray
            Indicates whether the event (failure) occurs at `time`
            (`status` is 1), or if `time` is a censoring time (`status`
            is 0).
        exog : 2D ndarray
            The exogeneous (covariate) data matrix, cases are rows and
            variables are columns.
        strata : array_like, optional
            Grouping variable defining the strata.  If None, all
            observations are in a single stratum.
        entry : ndarray, optional
            Entry (left truncation) times.  The observation is not
            part of the risk set for times before the entry time, but
            is included at the entry time itself.  If
            None, the entry time is treated as being zero, which
            gives no left truncation.  The entry time must be less
            than or equal to `time`.
        offset : ndarray, optional
            An optional array of offsets
        weights : ndarray, optional
            Non-negative case weights. Observations with weight zero are
            not used. If None, all observations have weight one.
        """

        # Default strata
        if strata is None:
            strata = np.zeros(len(time), dtype=np.int32)

        # Default entry times
        if entry is None:
            entry = np.zeros(len(time))

        # Parameter validity checks.
        self._check(time, status, strata, entry)

        # Get the row indices for the cases in each stratum
        stu = np.unique(strata)
        sth = {x: [] for x in stu}
        for i, k in enumerate(strata):
            sth[k].append(i)
        stratum_rows = [np.asarray(sth[k], dtype=np.int32) for k in stu]
        stratum_names = stu

        # Observations with zero weight do not contribute to the fit.
        if weights is not None:
            stratum_rows = [ix[weights[ix] > 0] for ix in stratum_rows]
            if not any(status[ix].sum() > 0 for ix in stratum_rows):
                raise ValueError(
                    "weights must be positive for at least one observation "
                    "with an event"
                )
        else:
            weights = np.ones(len(time))

        # Remove strata with no events
        ix = [i for i, ix in enumerate(stratum_rows) if status[ix].sum() > 0]
        self.nstrat_orig = len(stratum_rows)
        stratum_rows = [stratum_rows[i] for i in ix]
        stratum_names = [stratum_names[i] for i in ix]

        # The number of strata
        nstrat = len(stratum_rows)
        self.nstrat = nstrat

        # Remove subjects whose entry time occurs after the last event
        # in their stratum.
        for stx, ix in enumerate(stratum_rows):
            last_failure = max(time[ix][status[ix] == 1])

            # Stata uses < here, R uses <=
            ii = [i for i, t in enumerate(entry[ix]) if t <= last_failure]
            stratum_rows[stx] = stratum_rows[stx][ii]

        # Remove subjects who are censored before the first event in
        # their stratum.
        for stx, ix in enumerate(stratum_rows):
            first_failure = min(time[ix][status[ix] == 1])

            ii = [i for i, t in enumerate(time[ix]) if t >= first_failure]
            stratum_rows[stx] = stratum_rows[stx][ii]

        # Order by time within each stratum
        for stx, ix in enumerate(stratum_rows):
            ii = np.argsort(time[ix])
            stratum_rows[stx] = stratum_rows[stx][ii]

        if offset is not None:
            self.offset_s = []
            for stx in range(nstrat):
                self.offset_s.append(offset[stratum_rows[stx]])
        else:
            self.offset_s = None

        # Number of informative subjects
        self.n_obs = sum([len(ix) for ix in stratum_rows])

        self.stratum_rows = stratum_rows
        self.stratum_names = stratum_names

        # Split everything by stratum
        self.time_s = self._split(time)
        self.exog_s = self._split(exog)
        self.status_s = self._split(status)
        self.entry_s = self._split(entry)
        self.weights_s = self._split(weights)

        # Precalculate some indices needed to fit Cox models.
        # Distinct failure times within a stratum are always taken to
        # be sorted in ascending order.
        #
        # ufailt_ix[stx][k] is a list of indices for subjects who fail
        # at the k^th sorted unique failure time in stratum stx
        #
        # risk_enter[stx][k] is a list of indices for subjects who
        # enter the risk set at the k^th sorted unique failure time in
        # stratum stx
        #
        # risk_exit[stx][k] is a list of indices for subjects who exit
        # the risk set at the k^th sorted unique failure time in
        # stratum stx
        self.ufailt_ix, self.risk_enter, self.risk_exit, self.ufailt = [], [], [], []

        for stx in range(self.nstrat):

            # All failure times
            ift = np.flatnonzero(self.status_s[stx] == 1)
            ft = self.time_s[stx][ift]

            # Unique failure times
            uft = np.unique(ft)
            nuft = len(uft)

            # Indices of cases that fail at each unique failure time
            # uft_map = {x:i for i,x in enumerate(uft)} # requires >=2.7
            uft_map = {x: i for i, x in enumerate(uft)}  # 2.6
            uft_ix = [[] for k in range(nuft)]
            for ix, ti in zip(ift, ft, strict=True):
                uft_ix[uft_map[ti]].append(ix)

            # Indices of cases (failed or censored) that enter the
            # risk set at each unique failure time.
            risk_enter1 = [[] for k in range(nuft)]
            for i, t in enumerate(self.time_s[stx]):
                ix = np.searchsorted(uft, t, "right") - 1
                if ix >= 0:
                    risk_enter1[ix].append(i)

            # Indices of cases (failed or censored) that exit the
            # risk set at each unique failure time.
            risk_exit1 = [[] for k in range(nuft)]
            for i, t in enumerate(self.entry_s[stx]):
                ix = np.searchsorted(uft, t)
                risk_exit1[ix].append(i)

            self.ufailt.append(uft)
            self.ufailt_ix.append([np.asarray(x, dtype=np.int32) for x in uft_ix])
            self.risk_enter.append([np.asarray(x, dtype=np.int32) for x in risk_enter1])
            self.risk_exit.append([np.asarray(x, dtype=np.int32) for x in risk_exit1])

    def _split(self, x):
        v = []
        if x.ndim == 1:
            for ix in self.stratum_rows:
                v.append(x[ix])
        else:
            for ix in self.stratum_rows:
                v.append(x[ix, :])
        return v

    def _check(self, time, status, strata, entry):
        n1, n2, n3, n4 = len(time), len(status), len(strata), len(entry)
        nv = [n1, n2, n3, n4]
        if max(nv) != min(nv):
            raise ValueError(
                "endog, status, strata, and " + "entry must all have the same length"
            )
        if min(time) < 0:
            raise ValueError("endog must be non-negative")
        if min(entry) < 0:
            raise ValueError("entry time must be non-negative")

        # In Stata, this is entry >= time, in R it is >.
        if np.any(entry > time):
            raise ValueError(
                "entry times may not occur " + "after event or censoring times"
            )


class PHReg(model.LikelihoodModel):
    """
    Cox Proportional Hazards Regression Model

    The Cox PH Model is for right censored data.

    Parameters
    ----------
    endog : array_like
        The observed times (event or censoring)
    exog : 2D array_like
        The covariates or exogeneous variables
    status : array_like, optional
        The censoring status values; status=1 indicates that an
        event occurred (e.g., failure or death), status=0 indicates
        that the observation was right censored. If None, defaults
        to status=1 for all cases.
    entry : array_like, optional
        The entry times, if left truncation occurs. An observation is in
        the risk set at its entry time, including when that time equals a
        failure time. The at-risk interval is ``[entry, endog]``.
    strata : array_like, optional
        Stratum labels.  If None, all observations are taken to be
        in a single stratum.
    ties : {'breslow', 'efron', 'exact'}, optional
        The method used to handle tied times. 'breslow' and 'efron' are
        approximations of the partial likelihood, 'exact' is the exact
        partial likelihood for discrete times, see Notes.

        .. versionadded:: 0.16.0

           ``ties="exact"``.
    offset : array_like, optional
        Array of offset values
    missing : str, optional
        The method used to handle missing data
    weights : array_like, optional
        Non-negative case weights, for example inverse probability of
        treatment weights or survey weights. In the partial log-likelihood
        and its score and Hessian, the term of each failure is multiplied by
        its weight and the sums over the risk sets are weighted sums. The
        robust covariance multiplies the score residuals by the weights.
        Observations with weight zero are not used, see Notes. If None, all
        observations have weight one.

        .. versionadded:: 0.16.0
    **kwargs
        Extra arguments that are used to set model properties when using the
        formula interface, for example ``hasconst``. Any other keyword
        argument is not used by the model and raises a ``ValueWarning``.
        A common mistake is ``event``, which is called ``status`` here.

    Notes
    -----
    Proportional hazards regression models should not include an
    explicit or implicit intercept.  The effect of an intercept is
    not identified using the partial likelihood approach.

    `endog`, `status`, `strata`, `entry`, `weights`, and the first
    dimension of `exog` all must have the same length.

    .. versionchanged:: 0.16.0

       `status`, `entry`, `strata` and `offset` can be lists. Before, a
       list raised an ``AttributeError``.

    With case weights, the Efron approximation for tied failure times uses
    the mean weight of the subjects that fail at a time. The model based
    covariance is the inverse of the weighted information matrix. It is not
    adjusted for the weights, so with weights that are not frequency weights,
    for example inverse probability weights, the robust covariance of
    ``fit(groups=...)`` is usually more appropriate. With one group for each
    observation, it is the sandwich covariance built from the score residual
    of each observation times its weight. The score, martingale and
    Schoenfeld residuals use the weighted risk sets, but are not multiplied
    by the case weight of the observation.

    Observations with weight zero are dropped from the risk sets and do not
    contribute to the fit. They are still counted in ``nobs``, which
    ``fit_regularized`` uses to scale the log-likelihood in its objective.

    With ``ties="exact"``, the term of a failure time with d failures in the
    partial likelihood is the probability that the d subjects that fail at
    the time are the ones that fail, given that d subjects of the risk set
    fail. This is the likelihood of a conditional logit model with a group
    for each risk set. With one failure it is the term of the Breslow
    method. With d > 1 failures and n subjects at risk, it is computed with
    the recursion of Gail, Lubin and Rubinstein (1981), whose cost is
    proportional to d * (n - d + 1). Case weights other than one, the score
    and Schoenfeld residuals, and the robust covariance of
    ``fit(groups=...)`` are not available with ``ties="exact"``, and neither
    is ``fit_regularized``. The baseline cumulative hazard, the predicted
    survival and cumulative hazard functions, and the martingale residuals use
    the Breslow estimate of the baseline hazard.

    The inclusive entry boundary differs from the ``(start, stop]``
    convention of the counting-process formulation, in which an observation
    is not at risk at its entry time. Results can differ when an entry time
    coincides with a failure time. To use the ``(start, stop]`` convention in
    that case, add to the affected `entry` values an amount that is smaller
    than the smallest gap between distinct observed times.

    .. versionchanged:: 0.16.0

       Complex ``entry`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """

    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("status", "entry", "strata", "offset", "weights")
    # the value for models pickled by statsmodels 0.15, which lack it
    weights = None

    def __init__(
        self,
        endog,
        exog,
        status=None,
        entry=None,
        strata=None,
        offset=None,
        ties="breslow",
        missing="drop",
        weights=None,
        **kwargs,
    ):

        # Unknown keywords would otherwise be swallowed silently, e.g.
        # ``event`` (a typo for ``status``), see GH 7741
        self._check_kwargs(kwargs)
        from statsmodels.base.data import _match_extra_rows

        extras = _match_extra_rows(
            type(self).__name__,
            endog,
            {
                "status": status,
                "entry": entry,
                "strata": strata,
                "offset": offset,
                "weights": weights,
            },
            kwargs,
        )
        status, entry, strata = extras["status"], extras["entry"], extras["strata"]
        offset, weights = extras["offset"], extras["weights"]

        # With a formula, endog has already lost the rows with missing values
        # and missing_idx has one entry per original row.
        missing_idx = kwargs.get("missing_idx")
        nrows = len(endog) if missing_idx is None else len(missing_idx)

        # Default is no censoring
        if status is None:
            status = np.ones(nrows)
        # The missing data handling needs arrays, not lists
        status = array_like(status, "status", dtype=None)
        entry = array_like(
            entry, "entry", dtype=None, optional=True, allow_complex=False
        )
        strata = array_like(strata, "strata", dtype=None, optional=True)
        offset = array_like(offset, "offset", dtype=None, optional=True)

        # Convert and check the weights before the missing data handling,
        # which would otherwise drop rows before the lengths are compared.
        # The base class then drops the same rows from weights.
        if weights is not None:
            weights = array_like(weights, "weights", ndim=1, dtype=np.float64)
            if weights.shape[0] != nrows:
                raise ValueError("weights and endog must have the same length")

        super().__init__(
            endog,
            exog,
            status=status,
            entry=entry,
            strata=strata,
            offset=offset,
            weights=weights,
            missing=missing,
            **kwargs,
        )

        # endog and exog are automatically converted, but these are
        # not
        if self.status is not None:
            self.status = np.asarray(self.status)
        if self.entry is not None:
            self.entry = np.asarray(self.entry)
        if self.strata is not None:
            self.strata = np.asarray(self.strata)
        if self.offset is not None:
            self.offset = np.asarray(self.offset)
        if self.weights is not None:
            self.weights = np.asarray(self.weights, dtype=np.float64)
            if not np.all(np.isfinite(self.weights)) or np.any(self.weights < 0):
                raise ValueError("weights must be finite and non-negative")

        self.surv = PHSurvivalTime(
            self.endog,
            self.status,
            self.exog,
            self.strata,
            self.entry,
            self.offset,
            self.weights,
        )
        self.nobs = len(self.endog)
        self.groups = None

        # TODO: not used?
        self.missing = missing

        self.df_resid = float(self.exog.shape[0] - np_matrix_rank(self.exog))
        self.df_model = float(np_matrix_rank(self.exog))

        ties = string_like(ties, "ties", options=("efron", "breslow", "exact"))
        if ties == "exact" and self.weights is not None and np.any(self.weights != 1):
            raise NotImplementedError(
                "case weights are not supported with ties='exact'"
            )

        self.ties = ties
        # so that copies of the model, e.g. in fit_regularized, use it
        self._init_keys.append("ties")

    @classmethod
    def from_formula(
        cls,
        formula,
        data,
        status=None,
        entry=None,
        strata=None,
        offset=None,
        subset=None,
        ties="breslow",
        missing="drop",
        *args,
        weights=None,
        **kwargs,
    ):
        """
        Create a proportional hazards regression model from a formula
        and dataframe

        Parameters
        ----------
        formula : str or generic Formula object
            The formula specifying the model
        data : array_like
            The data for the model. See Notes.
        status : array_like, optional
            The censoring status values; status=1 indicates that an
            event occurred (e.g., failure or death), status=0 indicates
            that the observation was right censored. If None, defaults
            to status=1 for all cases.
        entry : array_like, optional
            The entry times, if left truncation occurs. An observation is in
            the risk set at its entry time, including when that time equals a
            failure time. The at-risk interval is ``[entry, endog]``.
        strata : array_like, optional
            Stratum labels.  If None, all observations are taken to be
            in a single stratum.
        offset : array_like, optional
            Array of offset values
        subset : array_like, optional
            An array-like object of booleans, integers, or index
            values that indicate the subset of df to use in the
            model. Assumes df is a `pandas.DataFrame`
        ties : {'breslow', 'efron', 'exact'}, optional
            The method used to handle tied times, see `PHReg`.

            .. versionadded:: 0.16.0

               ``ties="exact"``.
        missing : str, optional
            The method used to handle missing data
        args : extra arguments
            These are passed to the model
        weights : array_like or str, optional
            Non-negative case weights, or the name of the column of `data`
            that contains them. See `PHReg`.

            .. versionadded:: 0.16.0
        kwargs : extra keyword arguments
            These are passed to the model with one exception: ``eval_env``,
            the namespace in which variables of the formula that are not in
            ``data`` are looked up. None (the default) or 1 is the namespace
            that calls ``from_formula``, and an integer k is the namespace k
            stack frames above ``from_formula``. -1 is an empty namespace,
            and a dict maps names to values.

            .. versionchanged:: 0.16.0

               An integer counts stack frames as in other models. Before, it
               referred to one frame lower: 2 was the calling namespace.

        Returns
        -------
        model : PHReg model instance

        Notes
        -----
        data must define __getitem__ with the keys in the formula terms
        args and kwargs are passed on to the model instantiation. E.g.,
        a numpy structured or rec array, a dictionary, or a pandas DataFrame.
        """

        # Allow array arguments to be passed by column name.
        if isinstance(status, str):
            status = data[status]
        if isinstance(entry, str):
            entry = data[entry]
        if isinstance(strata, str):
            strata = data[strata]
        if isinstance(offset, str):
            offset = data[offset]
        if isinstance(weights, str):
            weights = data[weights]

        import re

        terms = re.split(r"[+\-~]", formula)
        for term in terms:
            term = term.strip()
            if term in ("0", "1"):
                import warnings

                warnings.warn(
                    "PHReg formulas should not include any '0' or '1' terms",
                    SpecificationWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        advance_eval_env(kwargs)
        mod = super().from_formula(
            formula,
            data,
            *args,
            status=status,
            entry=entry,
            strata=strata,
            offset=offset,
            weights=weights,
            subset=subset,
            ties=ties,
            missing=missing,
            drop_cols=["Intercept"],
            **kwargs,
        )

        return mod

    def fit(self, groups=None, use_t=None, **args):
        """
        Fit a proportional hazards regression model

        Parameters
        ----------
        groups : array_like, optional
            Labels indicating groups of observations that may be
            dependent.  If present, the standard errors account for
            this dependence. Does not affect fitted values. If the model
            dropped rows with missing values (``missing="drop"``), `groups`
            can have one value for each row of the data or one for each
            observation that is used.

            .. versionchanged:: 0.16.0

               The dropped rows are removed from `groups`. Before, `groups`
               with one value for each row of the data raised a
               ``ValueError``.
        use_t : bool, optional
            If False, the default, the p-values, confidence intervals and
            tests of the results use the normal distribution. If True, they
            use the t distribution, see Notes. The standard errors are the
            same.

            .. versionchanged:: 0.16.0

               `use_t` was ignored, the normal distribution was always used.

        **args
            Keyword arguments passed to the optimizer of
            `LikelihoodModel.fit`, for example `method`, `maxiter` and
            `disp`, which is False by default.

        Returns
        -------
        PHRegResults
            Returns a results instance. With pandas data it is wrapped, so
            that its results have the labels of the data.

        Notes
        -----
        With ``use_t=True`` the t distribution has ``df_resid`` degrees of
        freedom, the number of observations minus the number of parameters.
        With `groups`, it has the number of groups minus the number of
        parameters. A Cox model has no exact t distribution, the choice comes
        from a simulation of the tests of one coefficient. Without `groups`
        the normal distribution, the default, was closer to the nominal size
        than any t distribution. With `groups` and few groups, the tests
        reject too often, also with ``use_t=True``.
        """

        use_t = _validate_use_t(use_t)
        if groups is not None:
            groups = _drop_missing_rows_cov_kwds(self, {"groups": groups})["groups"]
            if len(groups) != len(self.endog):
                msg = f"len(groups) = {len(groups):d} and len(endog) = {len(self.endog):d} differ"
                raise ValueError(msg)
            self.groups = np.asarray(groups)
        else:
            self.groups = None

        if "disp" not in args:
            args["disp"] = False

        fit_rslts = super().fit(**args)

        if self.groups is None:
            cov_params = fit_rslts.cov_params()
        else:
            cov_params = self.robust_covariance(fit_rslts.params)

        results = PHRegResults(self, fit_rslts.params, cov_params)
        if use_t:
            results.use_t = True
            if self.groups is not None:
                n_groups = len(np.unique(self.groups))
                results.df_resid_inference = n_groups - self.df_model

        return _wrap_pandas(results)

    def fit_regularized(
        self, method="elastic_net", alpha=0.0, start_params=None, refit=False, **kwargs
    ):
        r"""
        Return a regularized fit to a proportional hazards regression model

        Parameters
        ----------
        method : {'elastic_net'}, optional
            Only the `elastic_net` approach is currently implemented.
        alpha : scalar or array_like, optional
            The penalty weight.  If a scalar, the same penalty weight
            applies to all variables in the model.  If a vector, it
            must have the same length as `params`, and contains a
            penalty weight for each coefficient.
        start_params : array_like, optional
            Starting values for `params`.
        refit : bool, optional
            If True, the model is refit using only the variables that
            have non-zero coefficients in the regularized fit.  The
            refitted model is not regularized.
        **kwargs
            Additional keyword arguments used to fit the model.

        Returns
        -------
        PHRegResults or RegularizedResultsWrapper
            A PHRegResults instance if `refit` is True, otherwise the
            regularized parameters in a RegularizedResultsWrapper.

        Notes
        -----
        The penalty is the ``elastic net`` penalty, which is a
        combination of L1 and L2 penalties.

        The function that is minimized is:

        .. math::

            -loglike/n + alpha*((1-L1\_wt)*|params|_2^2/2 + L1\_wt*|params|_1)

        where :math:`|*|_1` and :math:`|*|_2` are the L1 and L2 norms.
        With case weights, loglike is the weighted log partial likelihood,
        and n is the number of observations, not the sum of the weights.

        Post-estimation results are based on the same data used to
        select variables, hence may be subject to overfitting biases.

        The elastic_net method uses the following keyword arguments:

        maxiter : int
            Maximum number of iterations
        L1_wt  : float
            Must be in [0, 1].  The L1 penalty has weight L1_wt and the
            L2 penalty has weight 1 - L1_wt.
        cnvrg_tol : float
            Convergence threshold for line searches
        zero_tol : float
            Coefficients below this threshold are treated as zero.

        .. versionchanged:: 0.16.0

           ``ties="efron"`` is used, both for the regularized fit and for
           the refit. Before, the Breslow likelihood was maximized.
        """

        from statsmodels.base.elastic_net import fit_elasticnet

        if self.ties == "exact":
            raise NotImplementedError(
                "fit_regularized is not available with ties='exact'"
            )

        method = string_like(method, "method", options=("elastic_net",), lower=False)

        defaults = {"maxiter": 50, "L1_wt": 1, "cnvrg_tol": 1e-10, "zero_tol": 1e-10}
        defaults.update(kwargs)

        results = fit_elasticnet(
            self,
            method=method,
            alpha=alpha,
            start_params=start_params,
            refit=refit,
            **defaults,
        )
        # The refit model is fit to arrays, so its results are not wrapped
        return _wrap_pandas(results) if refit else results

    def loglike(self, params):
        """
        Returns the log partial likelihood function evaluated at
        `params`

        Parameters
        ----------
        params : ndarray
            The proportional hazards model parameters.

        Returns
        -------
        float
            The value of the log partial likelihood function.
        """

        if self.ties == "breslow":
            return self.breslow_loglike(params)
        elif self.ties == "efron":
            return self.efron_loglike(params)
        else:
            return self._exact_partial_likelihood(params, 0)[0]

    def score(self, params):
        """
        Returns the score function evaluated at `params`

        Parameters
        ----------
        params : ndarray
            The proportional hazards model parameters.

        Returns
        -------
        ndarray
            The score vector.
        """

        if self.ties == "breslow":
            return self.breslow_gradient(params)
        elif self.ties == "efron":
            return self.efron_gradient(params)
        else:
            return self._exact_partial_likelihood(params, 1)[1]

    def hessian(self, params):
        """
        Returns the Hessian matrix of the log partial likelihood
        function evaluated at `params`

        Parameters
        ----------
        params : ndarray
            The proportional hazards model parameters.

        Returns
        -------
        ndarray
            The Hessian matrix.
        """

        if self.ties == "breslow":
            return self.breslow_hessian(params)
        elif self.ties == "efron":
            return self.efron_hessian(params)
        else:
            return self._exact_partial_likelihood(params, 2)[2]

    def _exact_partial_likelihood(self, params, order):
        """
        The exact log partial likelihood and its derivatives

        Parameters
        ----------
        params : ndarray
            The proportional hazards model parameters.
        order : int
            The highest derivative that is computed, 0, 1 or 2.

        Returns
        -------
        like : float
            The log partial likelihood.
        grad : ndarray or None
            The gradient, if order is at least 1.
        hess : ndarray or None
            The Hessian, if order is 2.
        """

        surv = self.surv

        like = 0.0
        grad = np.zeros(len(params)) if order >= 1 else None
        hess = np.zeros((len(params), len(params))) if order == 2 else None

        # Loop over strata
        for stx in range(surv.nstrat):
            uft_ix = surv.ufailt_ix[stx]
            exog_s = surv.exog_s[stx]

            linpred = np.dot(exog_s, params)
            if surv.offset_s is not None:
                linpred += surv.offset_s[stx]
            lpmax = linpred.max()
            e_linpred = np.exp(linpred - lpmax)

            first, last = self._risk_range(stx)
            xp0, xp1, xp2 = 0.0, 0.0, 0.0

            # Iterate backward through the unique failure times.
            for i in range(len(uft_ix))[::-1]:
                # Update the sums of the Breslow method for new cases
                # entering the risk set.
                ix = surv.risk_enter[stx][i]
                xp0 += e_linpred[ix].sum()
                if order >= 1:
                    xp1 += np.dot(e_linpred[ix], exog_s[ix, :])
                if order == 2:
                    v = exog_s[ix, :]
                    xp2 += np.dot(v.T * e_linpred[ix], v)

                ix = uft_ix[i]
                like += linpred[ix].sum()
                if order >= 1:
                    grad += exog_s[ix, :].sum(0)

                if len(ix) == 1 and xp0 > _EXACT_MIN_SUM:
                    # With one failure, the exact and the Breslow terms are
                    # the same.
                    like -= lpmax + np.log(xp0)
                    if order >= 1:
                        xbar = xp1 / xp0
                        grad -= xbar
                    if order == 2:
                        hess -= xp2 / xp0 - np.outer(xbar, xbar)
                else:
                    at_risk = (first <= i) & (i <= last)
                    logden, mean, cov = _exact_terms(
                        linpred[at_risk], exog_s[at_risk, :], len(ix), order
                    )
                    like -= logden
                    if order >= 1:
                        grad -= mean
                    if order == 2:
                        hess -= cov

                # Update for cases leaving the risk set.
                ix = surv.risk_exit[stx][i]
                xp0 -= e_linpred[ix].sum()
                if order >= 1:
                    xp1 -= np.dot(e_linpred[ix], exog_s[ix, :])
                if order == 2:
                    v = exog_s[ix, :]
                    xp2 -= np.dot(v.T * e_linpred[ix], v)

        return like, grad, hess

    def breslow_loglike(self, params):
        """
        Returns the value of the log partial likelihood function
        evaluated at `params`, using the Breslow method to handle tied
        times

        Parameters
        ----------
        params : ndarray
            The proportional hazards model parameters.

        Returns
        -------
        float
            The value of the log partial likelihood function.
        """

        surv = self.surv

        like = 0.0

        # Loop over strata
        for stx in range(surv.nstrat):

            uft_ix = surv.ufailt_ix[stx]
            exog_s = surv.exog_s[stx]
            w = surv.weights_s[stx]
            nuft = len(uft_ix)

            linpred = np.dot(exog_s, params)
            if surv.offset_s is not None:
                linpred += surv.offset_s[stx]
            linpred -= linpred.max()
            e_linpred = np.exp(linpred) * w

            xp0 = 0.0

            # Iterate backward through the unique failure times.
            for i in range(nuft)[::-1]:

                # Update for new cases entering the risk set.
                ix = surv.risk_enter[stx][i]
                xp0 += e_linpred[ix].sum()

                # Account for all cases that fail at this point.
                ix = uft_ix[i]
                like += (w[ix] * (linpred[ix] - np.log(xp0))).sum()

                # Update for cases leaving the risk set.
                ix = surv.risk_exit[stx][i]
                xp0 -= e_linpred[ix].sum()

        return like

    def efron_loglike(self, params):
        """
        Returns the value of the log partial likelihood function
        evaluated at `params`, using the Efron method to handle tied
        times

        Parameters
        ----------
        params : ndarray
            The proportional hazards model parameters.

        Returns
        -------
        float
            The value of the log partial likelihood function.
        """

        surv = self.surv

        like = 0.0

        # Loop over strata
        for stx in range(surv.nstrat):

            # exog and linear predictor for this stratum
            exog_s = surv.exog_s[stx]
            w = surv.weights_s[stx]
            linpred = np.dot(exog_s, params)
            if surv.offset_s is not None:
                linpred += surv.offset_s[stx]
            linpred -= linpred.max()
            e_linpred = np.exp(linpred) * w

            xp0 = 0.0

            # Iterate backward through the unique failure times.
            uft_ix = surv.ufailt_ix[stx]
            nuft = len(uft_ix)
            for i in range(nuft)[::-1]:

                # Update for new cases entering the risk set.
                ix = surv.risk_enter[stx][i]
                xp0 += e_linpred[ix].sum()
                xp0f = e_linpred[uft_ix[i]].sum()

                # Account for all cases that fail at this point.
                ix = uft_ix[i]
                like += (w[ix] * linpred[ix]).sum()

                # Each step of the Efron approximation has the mean weight
                # of the cases that fail at this point.
                m = len(ix)
                meanwt = w[ix].sum() / m
                J = np.arange(m, dtype=np.float64) / m
                like -= meanwt * np.log(xp0 - J * xp0f).sum()

                # Update for cases leaving the risk set.
                ix = surv.risk_exit[stx][i]
                xp0 -= e_linpred[ix].sum()

        return like

    def breslow_gradient(self, params):
        """
        Returns the gradient of the log partial likelihood, using the
        Breslow method to handle tied times

        Parameters
        ----------
        params : ndarray
            The proportional hazards model parameters.

        Returns
        -------
        ndarray
            The gradient of the log partial likelihood function.
        """

        surv = self.surv

        grad = 0.0

        # Loop over strata
        for stx in range(surv.nstrat):

            # Indices of subjects in the stratum
            # strat_ix = surv.stratum_rows[stx]

            # Unique failure times in the stratum
            uft_ix = surv.ufailt_ix[stx]
            nuft = len(uft_ix)

            # exog and linear predictor for the stratum
            exog_s = surv.exog_s[stx]
            w = surv.weights_s[stx]
            linpred = np.dot(exog_s, params)
            if surv.offset_s is not None:
                linpred += surv.offset_s[stx]
            linpred -= linpred.max()
            e_linpred = np.exp(linpred) * w

            xp0, xp1 = 0.0, 0.0

            # Iterate backward through the unique failure times.
            for i in range(nuft)[::-1]:

                # Update for new cases entering the risk set.
                ix = surv.risk_enter[stx][i]
                if len(ix) > 0:
                    v = exog_s[ix, :]
                    xp0 += e_linpred[ix].sum()
                    xp1 += (e_linpred[ix][:, None] * v).sum(0)

                # Account for all cases that fail at this point.
                ix = uft_ix[i]
                grad += (w[ix][:, None] * (exog_s[ix, :] - xp1 / xp0)).sum(0)

                # Update for cases leaving the risk set.
                ix = surv.risk_exit[stx][i]
                if len(ix) > 0:
                    v = exog_s[ix, :]
                    xp0 -= e_linpred[ix].sum()
                    xp1 -= (e_linpred[ix][:, None] * v).sum(0)

        return grad

    def efron_gradient(self, params):
        """
        Returns the gradient of the log partial likelihood evaluated
        at `params`, using the Efron method to handle tied times

        Parameters
        ----------
        params : ndarray
            The proportional hazards model parameters.

        Returns
        -------
        ndarray
            The gradient of the log partial likelihood function.
        """

        surv = self.surv

        grad = 0.0

        # Loop over strata
        for stx in range(surv.nstrat):

            # Indices of cases in the stratum
            # strat_ix = surv.stratum_rows[stx]

            # exog and linear predictor of the stratum
            exog_s = surv.exog_s[stx]
            w = surv.weights_s[stx]
            linpred = np.dot(exog_s, params)
            if surv.offset_s is not None:
                linpred += surv.offset_s[stx]
            linpred -= linpred.max()
            e_linpred = np.exp(linpred) * w

            xp0, xp1 = 0.0, 0.0

            # Iterate backward through the unique failure times.
            uft_ix = surv.ufailt_ix[stx]
            nuft = len(uft_ix)
            for i in range(nuft)[::-1]:

                # Update for new cases entering the risk set.
                ix = surv.risk_enter[stx][i]
                if len(ix) > 0:
                    v = exog_s[ix, :]
                    xp0 += e_linpred[ix].sum()
                    xp1 += (e_linpred[ix][:, None] * v).sum(0)
                ixf = uft_ix[i]
                if len(ixf) > 0:
                    v = exog_s[ixf, :]
                    xp0f = e_linpred[ixf].sum()
                    xp1f = (e_linpred[ixf][:, None] * v).sum(0)

                    # Consider all cases that fail at this point.
                    grad += (w[ixf][:, None] * v).sum(0)

                    m = len(ixf)
                    meanwt = w[ixf].sum() / m
                    J = np.arange(m, dtype=np.float64) / m
                    numer = xp1 - np.outer(J, xp1f)
                    denom = xp0 - np.outer(J, xp0f)
                    ratio = numer / denom
                    rsum = ratio.sum(0)
                    grad -= meanwt * rsum

                # Update for cases leaving the risk set.
                ix = surv.risk_exit[stx][i]
                if len(ix) > 0:
                    v = exog_s[ix, :]
                    xp0 -= e_linpred[ix].sum()
                    xp1 -= (e_linpred[ix][:, None] * v).sum(0)

        return grad

    def breslow_hessian(self, params):
        """
        Returns the Hessian of the log partial likelihood evaluated at
        `params`, using the Breslow method to handle tied times

        Parameters
        ----------
        params : ndarray
            The proportional hazards model parameters.

        Returns
        -------
        ndarray
            The Hessian matrix of the log partial likelihood function.
        """

        surv = self.surv

        hess = 0.0

        # Loop over strata
        for stx in range(surv.nstrat):

            uft_ix = surv.ufailt_ix[stx]
            nuft = len(uft_ix)

            exog_s = surv.exog_s[stx]
            w = surv.weights_s[stx]

            linpred = np.dot(exog_s, params)
            if surv.offset_s is not None:
                linpred += surv.offset_s[stx]
            linpred -= linpred.max()
            e_linpred = np.exp(linpred) * w

            xp0, xp1, xp2 = 0.0, 0.0, 0.0

            # Iterate backward through the unique failure times.
            for i in range(nuft)[::-1]:

                # Update for new cases entering the risk set.
                ix = surv.risk_enter[stx][i]
                if len(ix) > 0:
                    xp0 += e_linpred[ix].sum()
                    v = exog_s[ix, :]
                    xp1 += (e_linpred[ix][:, None] * v).sum(0)
                    elx = e_linpred[ix]
                    xp2 += np.einsum("ij,ik,i->jk", v, v, elx)

                # Account for all cases that fail at this point.
                m = w[uft_ix[i]].sum()
                hess += m * (xp2 / xp0 - np.outer(xp1, xp1) / xp0**2)

                # Update for new cases entering the risk set.
                ix = surv.risk_exit[stx][i]
                if len(ix) > 0:
                    xp0 -= e_linpred[ix].sum()
                    v = exog_s[ix, :]
                    xp1 -= (e_linpred[ix][:, None] * v).sum(0)
                    elx = e_linpred[ix]
                    xp2 -= np.einsum("ij,ik,i->jk", v, v, elx)
        return -hess

    def efron_hessian(self, params):
        """
        Returns the Hessian matrix of the partial log-likelihood
        evaluated at `params`, using the Efron method to handle tied
        times

        Parameters
        ----------
        params : ndarray
            The proportional hazards model parameters.

        Returns
        -------
        ndarray
            The Hessian matrix of the log partial likelihood function.
        """

        surv = self.surv

        hess = 0.0

        # Loop over strata
        for stx in range(surv.nstrat):

            exog_s = surv.exog_s[stx]
            w = surv.weights_s[stx]

            linpred = np.dot(exog_s, params)
            if surv.offset_s is not None:
                linpred += surv.offset_s[stx]
            linpred -= linpred.max()
            e_linpred = np.exp(linpred) * w

            xp0, xp1, xp2 = 0.0, 0.0, 0.0

            # Iterate backward through the unique failure times.
            uft_ix = surv.ufailt_ix[stx]
            nuft = len(uft_ix)
            for i in range(nuft)[::-1]:

                # Update for new cases entering the risk set.
                ix = surv.risk_enter[stx][i]
                if len(ix) > 0:
                    xp0 += e_linpred[ix].sum()
                    v = exog_s[ix, :]
                    xp1 += (e_linpred[ix][:, None] * v).sum(0)
                    elx = e_linpred[ix]
                    xp2 += np.einsum("ij,ik,i->jk", v, v, elx)

                ixf = uft_ix[i]
                if len(ixf) > 0:
                    v = exog_s[ixf, :]
                    xp0f = e_linpred[ixf].sum()
                    xp1f = (e_linpred[ixf][:, None] * v).sum(0)
                    elx = e_linpred[ixf]
                    xp2f = np.einsum("ij,ik,i->jk", v, v, elx)

                # Account for all cases that fail at this point.
                m = len(uft_ix[i])
                meanwt = w[uft_ix[i]].sum() / m
                J = np.arange(m, dtype=np.float64) / m
                c0 = xp0 - J * xp0f
                hess += meanwt * xp2 * np.sum(1 / c0)
                hess -= meanwt * xp2f * np.sum(J / c0)
                mat = (xp1[None, :] - np.outer(J, xp1f)) / c0[:, None]
                hess -= meanwt * np.einsum("ij,ik->jk", mat, mat)

                # Update for new cases entering the risk set.
                ix = surv.risk_exit[stx][i]
                if len(ix) > 0:
                    xp0 -= e_linpred[ix].sum()
                    v = exog_s[ix, :]
                    xp1 -= (e_linpred[ix][:, None] * v).sum(0)
                    elx = e_linpred[ix]
                    xp2 -= np.einsum("ij,ik,i->jk", v, v, elx)

        return -hess

    def robust_covariance(self, params):
        """
        Returns a covariance matrix for the proportional hazards model
        regression coefficient estimates that is robust to certain
        forms of model misspecification

        Parameters
        ----------
        params : ndarray
            The parameter vector at which the covariance matrix is
            calculated.

        Returns
        -------
        ndarray
            The robust covariance matrix as a square ndarray.

        Notes
        -----
        This function uses the `groups` argument to determine groups
        within which observations may be dependent.  The covariance
        matrix is calculated using the Huber-White "sandwich" approach.
        With case weights, the score residuals are multiplied by the case
        weights before they are summed within the groups.
        """

        if self.groups is None:
            raise ValueError(
                "`groups` must be specified to calculate the robust covariance matrix"
            )
        if self.ties == "exact":
            raise NotImplementedError(
                "the robust covariance is not available with ties='exact'"
            )

        hess = self.hessian(params)

        score_obs = self.score_residuals(params)
        # observations that are not used have NaN residuals and do not
        # contribute to the score
        score_obs = np.where(np.isnan(score_obs), 0.0, score_obs)
        if self.weights is not None:
            score_obs = score_obs * self.weights[:, None]

        # Collapse
        grads = {}
        for i, g in enumerate(self.groups):
            if g not in grads:
                grads[g] = 0.0
            grads[g] += score_obs[i, :]
        grads = np.asarray(list(grads.values()))

        mat = grads[None, :, :]
        mat = mat.T * mat
        mat = mat.sum(1)

        hess_inv = np.linalg.inv(hess)
        cmat = np.dot(hess_inv, np.dot(mat, hess_inv))

        return cmat

    def _risk_range(self, stx):
        """
        First and last failure time at which each subject is at risk

        Parameters
        ----------
        stx : int
            The index of the stratum.

        Returns
        -------
        first : ndarray
            The index of the first unique failure time at which each subject of
            the stratum is at risk.
        last : ndarray
            The index of the last unique failure time at which each subject of
            the stratum is at risk. A subject is not at risk at any failure time
            if ``first > last``.
        """
        surv = self.surv
        nobs = surv.exog_s[stx].shape[0]
        first = np.zeros(nobs, dtype=np.intp)
        last = np.zeros(nobs, dtype=np.intp)
        for k, ix in enumerate(surv.risk_exit[stx]):
            first[ix] = k
        for k, ix in enumerate(surv.risk_enter[stx]):
            last[ix] = k
        return first, last

    def _residuals(self, params, score):
        """
        Score or martingale residuals at a given vector of parameters

        Parameters
        ----------
        params : ndarray
            The parameter vector at which the residuals are calculated.
        score : bool
            If True, the score residuals are returned, otherwise the
            martingale residuals.

        Returns
        -------
        ndarray
            The score residuals, with the shape of `exog`, or the martingale
            residuals, one for each observation. Observations that are not
            used are NaN.

        Notes
        -----
        The sums over the risk set at each failure time and, for each
        subject, the sums of the increments of the cumulative hazard over the
        failure times at which it is at risk are computed with
        `_sum_risk_sets` and `_sum_risk_intervals`, in a time that grows like
        ``n log(n)`` and not like ``n`` times the number of failure times.
        With case weights, the risk sets are weighted and the residuals are
        not.
        """
        surv = self.surv
        efron = self.ties == "efron"
        shape = self.exog.shape if score else self.exog.shape[:1]
        residuals = np.full(shape, np.nan, dtype=np.float64)

        for stx in range(surv.nstrat):
            uft_ix = surv.ufailt_ix[stx]
            exog_s = surv.exog_s[stx]
            w = surv.weights_s[stx]
            strat_ix = surv.stratum_rows[stx]

            linpred = np.dot(exog_s, params)
            if surv.offset_s is not None:
                linpred += surv.offset_s[stx]
            linpred -= linpred.max()
            e_linpred = np.exp(linpred)
            # the risk sets are weighted, the residuals are not
            we_linpred = e_linpred * w

            first, last = self._risk_range(stx)
            if score:
                # The score residuals do not change if the covariates are
                # shifted. Centering them keeps large common values from
                # cancelling in the compensator, the difference of the sums
                # over the failure times of x * h and of h * xbar.
                score_exog = exog_s - np.median(exog_s, axis=0)
                values = np.column_stack(
                    (we_linpred, we_linpred[:, None] * score_exog)
                )
                resid_s = np.zeros(exog_s.shape)
            else:
                values = we_linpred[:, None]
                resid_s = surv.status_s[stx].astype(np.float64)
            # the sums over the risk set at each failure time
            increments = _sum_risk_sets(values, first, last, len(uft_ix))

            # Replace the sums by the increment of the cumulative hazard, and
            # of the hazard times the average of the covariates, at each
            # failure time
            for i, ix in enumerate(uft_ix):
                xp0d = we_linpred[ix].sum()
                if score:
                    xp1 = increments[i, 1:]
                    xp1d = np.dot(we_linpred[ix], score_exog[ix, :])
                else:
                    xp1 = xp1d = np.zeros(1)
                h, hx, hf, hxf, xbar = _tie_terms(
                    increments[i, 0], xp1, xp0d, xp1d, len(ix), w[ix].sum(), efron
                )
                increments[i, 0] = h
                # The subjects that fail add their event and have the weight
                # 1 - f in the steps of the Efron approximation, which is
                # corrected here for the compensator subtracted below
                if score:
                    increments[i, 1:] = hx
                    resid_s[ix, :] += (score_exog[ix, :] - xbar) + (
                        e_linpred[ix, None] * (score_exog[ix, :] * hf - hxf)
                    )
                else:
                    resid_s[ix] += e_linpred[ix] * hf

            # the compensator of each subject over the times it is at risk
            compensator = _sum_risk_intervals(increments, first, last)
            if score:
                resid_s -= e_linpred[:, None] * (
                    score_exog * compensator[:, :1] - compensator[:, 1:]
                )
            else:
                resid_s -= e_linpred * compensator[:, 0]
            residuals[strat_ix] = resid_s

        return residuals

    def score_residuals(self, params):
        """
        Returns the score residuals calculated at a given vector of
        parameters

        Parameters
        ----------
        params : ndarray
            The parameter vector at which the score residuals are
            calculated.

        Returns
        -------
        ndarray
            The score residuals, returned as an ndarray having the
            same shape as `exog`.

        Notes
        -----
        The score residuals use the approximation for tied failure times of
        the model, Breslow or Efron. Their sum over the observations is the
        score of the partial likelihood. With case weights, the residuals use
        the weighted risk sets but are not multiplied by the case weights,
        and their sum weighted by the case weights is the score.

        Observations that are not used, for example observations in a
        stratum with no observed events, have undefined score residuals, and
        contain NaN in the returned matrix. The score residuals of used
        observations that are not at risk at any failure time are 0.
        """

        if self.ties == "exact":
            raise NotImplementedError(
                "score residuals are not available with ties='exact'"
            )

        return self._residuals(params, score=True)

    def _martingale_residuals(self, params):
        """
        Martingale residuals calculated at a given vector of parameters

        Parameters
        ----------
        params : ndarray
            The parameter vector at which the martingale residuals are
            calculated.

        Returns
        -------
        ndarray
            The martingale residuals, one for each observation, with NaN for
            observations that are not used.
        """

        return self._residuals(params, score=False)

    def weighted_covariate_averages(self, params):
        """
        Returns the hazard-weighted average of covariate values for
        subjects who are at-risk at a particular time

        Parameters
        ----------
        params : ndarray
            Parameter vector

        Returns
        -------
        averages : list of ndarray
            averages[stx][i,:] is a row vector containing the weighted
            average values (for all the covariates) of at-risk
            subjects at the i^th largest observed failure time in
            stratum `stx`, using the hazard multipliers times the case
            weights as weights.

        Notes
        -----
        Used to calculate the Schoenfeld residuals of the Breslow method.

        Tied failure times are handled as in the Breslow method, also if the
        model uses ``ties="efron"``. The Schoenfeld and the score residuals
        of a model with ``ties="efron"`` use averages that are adjusted for
        the ties and not these averages.
        """
        return self._covariate_averages(params)

    def _covariate_averages(self, params, efron=False):
        # Implements weighted_covariate_averages.  If efron is True, the
        # average at a time with m tied failures is the mean over
        # j = 0, ..., m - 1 of the averages in which the tied failures
        # have their weights multiplied by 1 - j / m.

        surv = self.surv

        averages = []
        xp0, xp1 = 0.0, 0.0

        # Loop over strata
        for stx in range(surv.nstrat):

            uft_ix = surv.ufailt_ix[stx]
            exog_s = surv.exog_s[stx]
            nuft = len(uft_ix)

            average_s = np.zeros((len(uft_ix), exog_s.shape[1]), dtype=np.float64)

            linpred = np.dot(exog_s, params)
            if surv.offset_s is not None:
                linpred += surv.offset_s[stx]
            linpred -= linpred.max()
            e_linpred = np.exp(linpred) * surv.weights_s[stx]

            # Iterate backward through the unique failure times.
            for i in range(nuft)[::-1]:

                # Update for new cases entering the risk set.
                ix = surv.risk_enter[stx][i]
                xp0 += e_linpred[ix].sum()
                xp1 += np.dot(e_linpred[ix], exog_s[ix, :])

                if efron:
                    ixf = uft_ix[i]
                    xp0f = e_linpred[ixf].sum()
                    xp1f = np.dot(e_linpred[ixf], exog_s[ixf, :])
                    J = np.arange(len(ixf), dtype=np.float64) / len(ixf)
                    numer = xp1 - np.outer(J, xp1f)
                    denom = xp0 - np.outer(J, xp0f)
                    average_s[i, :] = (numer / denom).mean(0)
                else:
                    average_s[i, :] = xp1 / xp0

                # Update for cases leaving the risk set.
                ix = surv.risk_exit[stx][i]
                xp0 -= e_linpred[ix].sum()
                xp1 -= np.dot(e_linpred[ix], exog_s[ix, :])

            averages.append(average_s)

        return averages

    def baseline_cumulative_hazard(self, params):
        """
        Estimate the baseline cumulative hazard and survival
        functions

        Parameters
        ----------
        params : ndarray
            The model parameters.

        Returns
        -------
        list
            A list of triples (time, hazard, survival) containing the
            time values and corresponding cumulative hazard and
            survival function values for each stratum.

        Notes
        -----
        The cumulative hazard is the Breslow estimator, or with
        ``ties="efron"`` its Efron version, evaluated at each failure time
        so that it includes the jump at that time. With case weights, the
        Breslow increment at a failure time is the weighted number of
        failures over the weighted sum of the hazard multipliers of the
        risk set.

        .. versionchanged:: 0.16.0

           The cumulative hazard includes the jump at each failure time and
           uses the Efron increments for ``ties="efron"``.
        """

        efron = self.ties == "efron"
        surv = self.surv
        rslt = []

        # Loop over strata
        for stx in range(surv.nstrat):

            uft = surv.ufailt[stx]
            uft_ix = surv.ufailt_ix[stx]
            exog_s = surv.exog_s[stx]
            nuft = len(uft_ix)

            w = surv.weights_s[stx]
            linpred = np.dot(exog_s, params)
            if surv.offset_s is not None:
                linpred += surv.offset_s[stx]
            e_linpred = np.exp(linpred) * w

            xp0 = 0.0
            h0 = np.zeros(nuft, dtype=np.float64)

            # Iterate backward through the unique failure times.
            for i in range(nuft)[::-1]:

                # Update for new cases entering the risk set.
                ix = surv.risk_enter[stx][i]
                xp0 += e_linpred[ix].sum()

                # Account for all cases that fail at this point.
                ix = uft_ix[i]
                ndeath = len(ix)
                wdeath = w[ix].sum()
                if efron and ndeath > 1:
                    # Efron: the tied failures leave the risk set in
                    # ndeath equal steps.
                    xp0d = e_linpred[ix].sum()
                    f = np.arange(ndeath, dtype=np.float64) / ndeath
                    h0[i] = wdeath / ndeath * np.sum(1 / (xp0 - f * xp0d))
                else:
                    h0[i] = wdeath / xp0

                # Update for cases leaving the risk set.
                ix = surv.risk_exit[stx][i]
                xp0 -= e_linpred[ix].sum()

            cumhaz = np.cumsum(h0)
            current_strata_surv = np.exp(-cumhaz)
            rslt.append([uft, cumhaz, current_strata_surv])

        return rslt

    def baseline_cumulative_hazard_function(self, params):
        """
        Returns a function that calculates the baseline cumulative
        hazard function for each stratum

        Parameters
        ----------
        params : ndarray
            The model parameters.

        Returns
        -------
        dict
            A dict mapping stratum names to the estimated baseline
            cumulative hazard function.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The cumulative hazard includes the jump at each failure time and
           uses the Efron increments for ``ties="efron"``.
        """

        from scipy.interpolate import interp1d

        surv = self.surv
        base = self.baseline_cumulative_hazard(params)

        cumhaz_f = {}
        for stx in range(surv.nstrat):
            time_h = base[stx][0]
            cumhaz = base[stx][1]
            # The cumulative hazard is 0 before the first failure time
            time_h = np.r_[-np.inf, time_h, np.inf]
            cumhaz = np.r_[0.0, cumhaz, cumhaz[-1]]
            func = interp1d(time_h, cumhaz, kind="zero")
            cumhaz_f[self.surv.stratum_names[stx]] = func

        return cumhaz_f

    @Appender(
        _predict_docstring
        % {
            "params_doc": _predict_params_doc,
            "cov_params_doc": _predict_cov_params_docstring,
            "extra_params_doc": _predict_pred_only_docstring,
            "results_notes_doc": "",
        }
    )
    def predict(
        self,
        params,
        exog=None,
        cov_params=None,
        endog=None,
        strata=None,
        offset=None,
        pred_type="lhr",
        pred_only=False,
    ):

        # This function breaks mediation, because it does not simply
        # return the predicted values as an array.

        pred_type = string_like(
            pred_type, "pred_type", options=("lhr", "hr", "surv", "cumhaz")
        )
        # Forms that gave a right result before 0.16.0 are deprecated. Several
        # parameter vectors are the columns of params. With an offset they
        # gave wrong results, and so raise.
        params_ndim = 1
        if (
            pred_type in ("lhr", "hr")
            and np.ndim(params) == 2
            and np.shape(params)[1] > 1
            and offset is None
            and (exog is not None or self.offset is None)
        ):
            _warn_predict_form(
                "A 2-d params",
                "Each column is used as one parameter vector",
                "Predict with one parameter vector at a time",
            )
            params_ndim = 2
        params = array_like(params, "params", ndim=params_ndim)
        if (
            pred_type != "lhr"
            and np.ndim(cov_params) > 2
            and any(size != 1 for size in np.shape(cov_params)[2:])
        ):
            _warn_predict_form(
                "cov_params with more than 2 dimensions",
                "It is not used",
                "cov_params is only used if pred_type is 'lhr'",
            )
            cov_params = None
        cov_params = array_like(cov_params, "cov_params", ndim=2, optional=True)
        pred_only = bool_like(pred_only, "pred_only")
        # pandas inputs are used by position, not by their index
        if pred_type in ("lhr", "hr") and any(s > 1 for s in np.shape(endog)[1:]):
            _warn_predict_form(
                "An endog with more than one column",
                "It is not used",
                "endog is only used if pred_type is 'surv' or 'cumhaz'",
            )
            endog = None
        endog = array_like(endog, "endog", ndim=1, optional=True)
        if any(size > 1 for size in np.shape(strata)[1:]):
            if pred_type in ("lhr", "hr"):
                _warn_predict_form(
                    "A strata with more than one column",
                    "It is not used",
                    "strata is only used if pred_type is 'surv' or 'cumhaz'",
                )
                strata = None
            elif np.shape(strata) == (
                1,
                len(self.exog if exog is None else exog),
            ) and (endog is None or len(endog) == np.shape(strata)[1]):
                _warn_predict_form(
                    "A strata with one row and several columns",
                    "It is used as a 1-d array",
                    "Pass a 1-d strata",
                )
                strata = np.ravel(strata)
        strata = array_like(strata, "strata", dtype=None, ndim=1, optional=True)
        offset = array_like(offset, "offset", ndim=1, optional=True)
        exog = array_like(exog, "exog", optional=True)

        class bunch:
            predicted_values = None
            standard_errors = None

        ret_val = bunch()

        # Do not do anything with offset here because we want to allow
        # different offsets to be specified even if exog is the model
        # exog.
        exog_provided = True
        if exog is None:
            exog = self.exog
            exog_provided = False

        lhr = np.dot(exog, params)
        if offset is not None:
            lhr += offset
        # Never use self.offset unless we are also using self.exog
        elif self.offset is not None and not exog_provided:
            lhr += self.offset

        # Handle lhr and hr prediction first, since they do not make
        # use of the hazard function.

        if pred_type == "lhr":
            ret_val.predicted_values = lhr
            if cov_params is not None:
                mat = np.dot(exog, cov_params)
                va = (mat * exog).sum(axis=1)
                ret_val.standard_errors = np.sqrt(va)
            if pred_only:
                return ret_val.predicted_values
            return ret_val

        hr = np.exp(lhr)

        if pred_type == "hr":
            ret_val.predicted_values = hr
            if pred_only:
                return ret_val.predicted_values
            return ret_val

        # Makes sure endog is defined
        if endog is None and exog_provided:
            msg = "If `exog` is provided `endog` must be provided."
            raise ValueError(msg)
        # Use model endog if using model exog
        elif endog is None and not exog_provided:
            endog = self.endog

        # Make sure strata is defined
        if strata is None:
            if exog_provided and self.surv.nstrat > 1:
                raise ValueError("`strata` must be provided")
            if self.strata is None:
                strata = [
                    self.surv.stratum_names[0],
                ] * len(endog)
            else:
                strata = self.strata

        cumhaz = np.nan * np.ones(len(endog), dtype=np.float64)
        stv = np.unique(strata)
        bhaz = self.baseline_cumulative_hazard_function(params)
        # Strata of the model without failures are not in bhaz. Their
        # estimated baseline cumulative hazard is 0 at all times.
        model_strata = () if self.strata is None else np.unique(self.strata)
        for stx in stv:
            ix = np.flatnonzero(strata == stx)
            if stx not in bhaz and stx in model_strata:
                cumhaz[ix] = 0.0
                continue
            func = bhaz[stx]
            cumhaz[ix] = func(endog[ix]) * hr[ix]

        if pred_type == "cumhaz":
            ret_val.predicted_values = cumhaz

        elif pred_type == "surv":
            ret_val.predicted_values = np.exp(-cumhaz)

        if pred_only:
            return ret_val.predicted_values

        return ret_val

    def get_distribution(self, params, scale=1.0, exog=None):
        """
        Returns a scipy distribution object corresponding to the
        distribution of uncensored endog (duration) values for each
        case

        Parameters
        ----------
        params : array_like
            The proportional hazards model parameters.
        scale : float, optional
            The scale of the distribution.  The proportional hazards model
            has no scale parameter, so the only valid value is 1.  The
            argument is accepted so that `get_distribution` can be called
            like the ``get_distribution`` of models that have a scale
            parameter, as `statsmodels.stats.mediation.Mediation` does
            with the scale of the fitted mediator model, which is 1 for
            proportional hazards regression.

            .. versionchanged:: 0.16.0

               A value other than 1 gives a ``FutureWarning``.  It is
               ignored, and will raise a ``ValueError`` after statsmodels
               0.18 is released.
        exog : ndarray, optional
            A design matrix, defaults to model.exog.

        Returns
        -------
        rv_discrete_float
            A discrete distribution with a row for each case, see
            `rv_discrete_float`.

        Notes
        -----
        The distributions are obtained from a simple discrete estimate
        of the survivor function that puts all mass on the observed
        failure times within a stratum.
        """

        scale = float_like(scale, "scale", optional=True)
        if scale is not None and scale != 1:
            warnings.warn(
                "The proportional hazards model has no scale parameter, so "
                f"scale must be 1. The scale {scale} is ignored. After "
                "statsmodels 0.18 is released, a scale other than 1 will "
                "raise a ValueError.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        surv = self.surv
        bhaz = self.baseline_cumulative_hazard(params)

        # The arguments to rv_discrete_float, first obtained by
        # stratum
        pk, xk = [], []

        if exog is None:
            exog_split = surv.exog_s
        else:
            exog_split = self.surv._split(exog)

        for stx in range(self.surv.nstrat):

            exog_s = exog_split[stx]

            linpred = np.dot(exog_s, params)
            if surv.offset_s is not None:
                linpred += surv.offset_s[stx]
            e_linpred = np.exp(linpred)

            # The unique failure times for this stratum (the support
            # of the distribution).
            pts = bhaz[stx][0]

            # The individual cumulative hazards for everyone in this
            # stratum, just before each failure time, so that the mass at
            # a failure time is the drop of the survival function there
            # and the mass that remains after the last failure time is put
            # on it.
            cumhaz_left = np.r_[0.0, bhaz[stx][1][:-1]]
            ichaz = np.outer(e_linpred, cumhaz_left)

            # The individual survival functions.
            usurv = np.exp(-ichaz)
            z = np.zeros((usurv.shape[0], 1))
            usurv = np.concatenate((usurv, z), axis=1)

            # The individual survival probability masses.
            probs = -np.diff(usurv, 1)

            pk.append(probs)
            xk.append(np.outer(np.ones(probs.shape[0]), pts))

        # Pad to make all strata have the same shape
        mxc = max([x.shape[1] for x in xk])
        for k in range(self.surv.nstrat):
            if xk[k].shape[1] < mxc:
                xk1 = np.zeros((xk[k].shape[0], mxc))
                pk1 = np.zeros((pk[k].shape[0], mxc))
                xk1[:, 0 : xk[k].shape[1]] = xk[k]
                pk1[:, 0 : pk[k].shape[1]] = pk[k]
                xk[k], pk[k] = xk1, pk1

        # Put the support points and probabilities into single matrices
        xka = np.nan * np.ones((len(self.endog), mxc))
        pka = np.ones((len(self.endog), mxc), dtype=np.float64) / mxc
        for stx in range(self.surv.nstrat):
            ix = self.surv.stratum_rows[stx]
            xka[ix, :] = xk[stx]
            pka[ix, :] = pk[stx]

        dist = rv_discrete_float(xka, pka)

        return dist


class PHRegResults(base.LikelihoodModelResults):
    """
    Class to contain results of fitting a Cox proportional hazards
    survival model

    PHRegResults inherits from statsmodels.LikelihoodModelResults

    Parameters
    ----------
    See statsmodels.LikelihoodModelResults

    Attributes
    ----------
    model : class instance
        PHReg model instance that called fit.
    normalized_cov_params : ndarray or DataFrame
        The sampling covariance matrix of the estimates
    params : ndarray or Series
        The coefficients of the fitted model.  Each coefficient is the
        log hazard ratio corresponding to a 1 unit difference in a
        single covariate while holding the other covariates fixed.
    bse : ndarray or Series
        The standard errors of the fitted parameters.

    See Also
    --------
    statsmodels.LikelihoodModelResults

    Notes
    -----
    With pandas data, the results for the parameters have the names of the
    parameters, and the residuals and the predictions of `predict` without
    `exog` have the row labels of the data.

    .. versionchanged:: 0.16.0

       With pandas data, including a formula with a DataFrame, these results
       are Series or DataFrames. They were arrays. Use ``iloc`` to select by
       position.
    """

    def __init__(self, model, params, cov_params, scale=1.0, covariance_type="naive"):

        # There is no scale parameter, but we need it for
        # meta-procedures that work with results.

        self.covariance_type = covariance_type
        self.df_resid = model.df_resid
        self.df_model = model.df_model
        # Snapshot now, rather than reading through to model.groups later,
        # so this result is unaffected by any later fit() call that passes
        # a different `groups` argument on the same model instance.
        self.groups = model.groups

        super().__init__(model, params, scale=1.0, normalized_cov_params=cov_params)

    @cache_readonly
    def standard_errors(self):
        """Returns the standard errors of the parameter estimates"""
        return np.sqrt(np.diag(self.cov_params()))

    @cache_readonly
    def bse(self):
        """Returns the standard errors of the parameter estimates"""
        return self.standard_errors

    def get_distribution(self):
        """
        Returns a scipy distribution object corresponding to the
        distribution of uncensored endog (duration) values for each
        case

        Returns
        -------
        rv_discrete_float
            A discrete distribution with a row for each case, see
            `rv_discrete_float`.

        Notes
        -----
        The distributions are obtained from a simple discrete estimate
        of the survivor function that puts all mass on the observed
        failure times within a stratum.
        """

        return self.model.get_distribution(self.params)

    @Appender(
        _predict_docstring
        % {
            "params_doc": "",
            "cov_params_doc": "",
            "extra_params_doc": _predict_transform_docstring,
            "results_notes_doc": _predict_labels_docstring,
        }
    )
    def predict(
        self,
        endog=None,
        exog=None,
        strata=None,
        offset=None,
        transform=True,
        pred_type="lhr",
    ):
        predicted = super().predict(
            exog=exog,
            transform=transform,
            cov_params=self.cov_params(),
            endog=endog,
            strata=strata,
            offset=offset,
            pred_type=pred_type,
        )
        if exog is None:
            # the predictions for the data of the model have its row labels
            label = self.model.data.attach_in_sample
            values = label(predicted.predicted_values)
            if get_option("future.pandas_predict"):
                predicted.predicted_values = values
                predicted.standard_errors = label(predicted.standard_errors)
            elif values is not predicted.predicted_values:
                warnings.warn(
                    "predict without exog returns arrays for a model with "
                    "pandas data. In statsmodels 0.18, predicted_values and "
                    "standard_errors will be Series with the index of the "
                    "data. Set the option future.pandas_predict to True, for "
                    'example with statsmodels.set_option("future.pandas_predict"'
                    ", True), to get that now.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        return predicted

    def _group_stats(self, groups):
        """
        Descriptive statistics of the groups

        Parameters
        ----------
        groups : array_like
            Labels defining the groups.

        Returns
        -------
        tuple
            The minimum, maximum, and mean group size, and the number
            of groups.
        """
        gsizes = np.unique(groups, return_counts=True)
        gsizes = gsizes[1]
        return gsizes.min(), gsizes.max(), gsizes.mean(), len(gsizes)

    @cache_readonly
    def weighted_covariate_averages(self):
        """
        The average covariate values within the at-risk set at each
        event time point, weighted by hazard

        Tied failure times are handled as in the Breslow method, also if the
        model uses ``ties="efron"``.
        """
        return self.model.weighted_covariate_averages(self.params)

    @cache_readonly
    def score_residuals(self):
        """
        A matrix containing the score residuals

        The score residuals use the Breslow or Efron approximation of the
        model for tied failure times.
        """
        return self.model.score_residuals(self.params)

    @cache_readonly
    def baseline_cumulative_hazard(self):
        """
        A list (corresponding to the strata) containing the baseline
        cumulative hazard function evaluated at the event points
        """
        return self.model.baseline_cumulative_hazard(self.params)

    @cache_readonly
    def baseline_cumulative_hazard_function(self):
        """
        A dict mapping the stratum labels to functions that calculate the
        baseline cumulative hazard function
        """
        return self.model.baseline_cumulative_hazard_function(self.params)

    @cache_readonly
    def schoenfeld_residuals(self):
        """
        A matrix containing the Schoenfeld residuals

        Schoenfeld residuals for censored observations are set to zero.
        With case weights, the averages of the risk sets are weighted by the
        case weights, and the residuals are not multiplied by them.
        """

        if self.model.ties == "exact":
            raise NotImplementedError(
                "Schoenfeld residuals are not available with ties='exact'"
            )

        surv = self.model.surv
        if self.model.ties == "efron":
            w_avg = self.model._covariate_averages(self.params, efron=True)
        else:
            w_avg = self.weighted_covariate_averages

        # Initialize at NaN since rows that belong to strata with no
        # events have undefined residuals.
        sch_resid = np.nan * np.ones(self.model.exog.shape, dtype=np.float64)

        # Loop over strata
        for stx in range(surv.nstrat):

            uft = surv.ufailt[stx]
            exog_s = surv.exog_s[stx]
            time_s = surv.time_s[stx]
            strat_ix = surv.stratum_rows[stx]

            ii = np.searchsorted(uft, time_s)

            # These subjects are censored after the last event in
            # their stratum, so have empty risk sets and undefined
            # residuals.
            jj = np.flatnonzero(ii < len(uft))

            sch_resid[strat_ix[jj], :] = exog_s[jj, :] - w_avg[stx][ii[jj], :]

        jj = np.flatnonzero(self.model.status == 0)
        sch_resid[jj, :] = np.nan

        return sch_resid

    @cache_readonly
    def martingale_residuals(self):
        """
        The martingale residuals

        The martingale residual of an observation is its event indicator
        minus its cumulative hazard while it is at risk, using the Breslow or
        Efron approximation for ties of the model. The residuals of a stratum
        add up to 0 at the estimated parameters. With ``ties="exact"``, the
        cumulative hazard uses the Breslow approximation, and the residuals
        of a stratum add up to 0 as well. Observations that are not
        used, for example observations in a stratum without events, have NaN
        residuals. With
        case weights, the cumulative hazard uses the weighted risk sets, the
        residuals are not multiplied by the case weights, and their sum
        weighted by the case weights is 0.

        .. versionchanged:: 0.16.0

           The cumulative hazard of an observation includes the increment at
           its own time and accounts for delayed entry. The residuals of a
           stratum did not add up to 0 before.
        """
        return self.model._martingale_residuals(self.params)

    def summary(self, yname=None, xname=None, title=None, alpha=0.05):
        """
        Summarize the proportional hazards regression results

        Parameters
        ----------
        yname : str, optional
            The name of the dependent variable, default is the name of
            `endog` in the model
        xname : list of str, optional
            Names for the exogenous variables, default is `x#` for # in
            the number of regressors. Must match the number of parameters
            in the model
        title : str, optional
            Title for the top table. If not None, then this replaces
            the default title
        alpha : float, optional
            significance level for the confidence intervals

        Returns
        -------
        smry : Summary instance
            this holds the summary tables and text, which can be
            printed or converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary2.Summary : class to hold summary results
        """

        from statsmodels.iolib import summary2

        smry = summary2.Summary()
        float_format = "%8.3f"

        info = {}
        info["Model:"] = "PH Reg"
        if yname is None:
            yname = self.model.endog_names
        info["Dependent variable:"] = yname
        info["Ties:"] = self.model.ties.capitalize()
        info["Sample size:"] = str(self.model.surv.n_obs)
        info["Num. events:"] = str(int(sum(self.model.status)))

        # Results pickled by statsmodels 0.14 do not keep their own groups,
        # and summary read them from the model, as it does here
        groups = getattr(self, "groups", self.model.groups)
        if groups is not None:
            mn, mx, avg, num = self._group_stats(groups)
            info["Num groups:"] = f"{num:.0f}"
            info["Min group size:"] = f"{mn:.0f}"
            info["Max group size:"] = f"{mx:.0f}"
            info["Avg group size:"] = f"{avg:.1f}"

        if self.model.strata is not None:
            mn, mx, avg, num = self._group_stats(self.model.strata)
            info["Num strata:"] = f"{num:.0f}"
            info["Min stratum size:"] = f"{mn:.0f}"
            info["Max stratum size:"] = f"{mx:.0f}"
            info["Avg stratum size:"] = f"{avg:.1f}"

        smry.add_dict(info, align="l", float_format=float_format)

        param = summary2.summary_params(self, alpha=alpha, use_t=self.use_t)
        param = param.rename(columns={"Coef.": "log HR", "Std.Err.": "log HR SE"})
        param.insert(2, "HR", np.exp(param["log HR"]))
        a = f"[{alpha / 2:.3f}"
        param.loc[:, a] = np.exp(param.loc[:, a])
        a = f"{1 - alpha / 2:.3f}]"
        param.loc[:, a] = np.exp(param.loc[:, a])
        if xname is not None:
            param.index = xname
        smry.add_df(param, float_format=float_format)
        smry.add_title(title=title, results=self)
        smry.add_text("Confidence intervals are for the hazard ratios")

        dstrat = self.model.surv.nstrat_orig - self.model.surv.nstrat
        if dstrat > 0:
            if dstrat == 1:
                smry.add_text("1 stratum dropped for having no events")
            else:
                smry.add_text(f"{dstrat:d} strata dropped for having no events")

        if self.model.entry is not None:
            n_entry = sum(self.model.entry != 0)
            if n_entry == 1:
                smry.add_text("1 observation has a positive entry time")
            else:
                smry.add_text(f"{n_entry:d} observations have positive entry times")

        if groups is not None:
            smry.add_text("Standard errors account for dependence within groups")

        if hasattr(self, "regularized"):
            smry.add_text("Standard errors do not account for the regularization")

        return smry


class PHRegResultsWrapper(base.LikelihoodResultsWrapper):
    """
    Wrapper of PHRegResults that attaches the labels of pandas data

    Parameters
    ----------
    results : PHRegResults
        The results instance to wrap.
    """

    _attrs = {
        "standard_errors": "columns",
        "martingale_residuals": "rows",
        "score_residuals": "rows_params",
        "schoenfeld_residuals": "rows_params",
    }
    _wrap_attrs = wrap.union_dicts(base.LikelihoodResultsWrapper._wrap_attrs, _attrs)


wrap.populate_wrapper(PHRegResultsWrapper, PHRegResults)


def _wrap_pandas(results):
    """Wrap the results of a model with pandas data to label them"""
    if isinstance(results.model.data, PandasData):
        return PHRegResultsWrapper(results)
    return results


class rv_discrete_float:
    """
    A class representing a collection of discrete distributions

    Parameters
    ----------
    xk : 2D ndarray
        The support points, should be non-decreasing within each
        row.
    pk : 2D ndarray
        The probabilities, should sum to one within each row.

    Notes
    -----
    Each row of `xk`, and the corresponding row of `pk` describe a
    discrete distribution.

    `xk` and `pk` should both be two-dimensional ndarrays.  Each row
    of `pk` should sum to 1.

    This class is used as a substitute for scipy.distributions.
    rv_discrete, since that class does not allow non-integer support
    points, or vectorized operations.

    Only a limited number of methods are implemented here compared to
    the other scipy distribution classes.

    .. versionchanged:: 0.16.0

       Complex ``xk`` and ``pk`` with a nonzero imaginary part are deprecated and give a
       ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """

    def __init__(self, xk, pk):

        self.xk = _check_complex(xk, "xk")
        self.pk = _check_complex(pk, "pk")
        self.cpk = np.cumsum(self.pk, axis=1)

    @deprecate_kwarg("random_state", "rng")
    def rvs(self, n=None, rng=None):
        """
        Returns a random sample from the discrete distribution

        A vector is returned containing a single draw from each row of
        `xk`, using the probabilities of the corresponding row of `pk`

        Parameters
        ----------
        n : int, optional
            The number of draws, which is the number of distributions (the
            rows of `xk`), since one value is drawn from each distribution.
            The argument is accepted so that `rvs` can be called with a
            sample size like the ``rvs`` of other distributions, as
            `statsmodels.stats.mediation.Mediation` does.

            .. versionchanged:: 0.16.0

               A value other than the number of rows of `xk` gives a
               ``FutureWarning``.  It is ignored, and will raise a
               ``ValueError`` after statsmodels 0.18 is released.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int, a new
            ``RandomState`` instance is created, seeded with `rng`; this
            integer-seeding behavior is deprecated and will change to
            creating a ``Generator`` in a future release. If `rng` is
            already a ``Generator`` or ``RandomState`` instance, that
            instance is used.
        random_state : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            .. deprecated:: 0.15

               random_state has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.

        Returns
        -------
        ndarray
            A vector containing one random draw for each row of `xk`.
        """

        n_dist = self.xk.shape[0]
        n = int_like(n, "n", optional=True)
        if n is not None and n != n_dist:
            warnings.warn(
                f"rvs draws one value from each of the {n_dist} "
                f"distributions, so n must be {n_dist}. n={n} is ignored. "
                "After statsmodels 0.18 is released, a value of n other "
                f"than {n_dist} will raise a ValueError.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        n = n_dist
        rng = check_random_state(rng, deprecated=True)
        u = rng.uniform(size=n)
        ix = (self.cpk < u[:, None]).sum(1)
        ii = np.arange(n, dtype=np.int32)
        return self.xk[(ii, ix)]

    def mean(self):
        """
        Returns a vector containing the mean values of the discrete
        distributions

        A vector is returned containing the mean value of each row of
        `xk`, using the probabilities in the corresponding row of
        `pk`.

        Returns
        -------
        ndarray
            The mean value of each row of `xk`.
        """

        return (self.xk * self.pk).sum(1)

    def var(self):
        """
        Returns a vector containing the variances of the discrete
        distributions

        A vector is returned containing the variance for each row of
        `xk`, using the probabilities in the corresponding row of
        `pk`.

        Returns
        -------
        ndarray
            The variance of each row of `xk`.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The variance is returned. Before, the square of the mean was
           returned.
        """

        mn = self.mean()
        xkc = self.xk - mn[:, None]

        return (self.pk * xkc**2).sum(1)

    def std(self):
        """
        Returns a vector containing the standard deviations of the
        discrete distributions

        A vector is returned containing the standard deviation for
        each row of `xk`, using the probabilities in the corresponding
        row of `pk`.

        Returns
        -------
        ndarray
            The standard deviation of each row of `xk`.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The standard deviation is returned. Before, the mean was
           returned.
        """

        return np.sqrt(self.var())
