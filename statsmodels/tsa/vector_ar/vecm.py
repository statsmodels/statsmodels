from collections import defaultdict
import warnings

import numpy as np
from numpy import hstack, vstack
from numpy.linalg import inv, svd
import pandas as pd
import scipy
import scipy.stats

from statsmodels.base.data import PandasData
import statsmodels.base.wrapper as wrap
from statsmodels.iolib.summary import Summary
from statsmodels.iolib.table import SimpleTable
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._lstsq import default_rcond
from statsmodels.tools._validation import array_like, int_like, is_int_like, string_like
from statsmodels.tools._validation.labels import _match_to_first, match_by_labels
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    HypothesisTestWarning,
    MissingDataError,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import pinv_extended
import statsmodels.tsa.base.tsa_model as tsbase
from statsmodels.tsa.coint_tables import _restricted_crit_vals, c_sja, c_sjt
from statsmodels.tsa.tsatools import duplication_matrix, lagmat, vec
from statsmodels.tsa.vector_ar import irf
from statsmodels.tsa.vector_ar.hypothesis_test_results import (
    CausalityTestResults,
    WhitenessTestResults,
)
import statsmodels.tsa.vector_ar.plotting as plot
from statsmodels.tsa.vector_ar.util import (
    _causing_bool_to_int,
    get_index,
    seasonal_dummies,
    varsim,
)
from statsmodels.tsa.vector_ar.var_model import (
    VAR,
    LagOrderResults,
    _compute_acov,
    _mc_error_band,
    forecast,
    forecast_interval,
    ma_rep,
    orth_ma_rep,
    test_normality,
)

# The values of deterministic in VECM, "" and "nc" are aliases of "n"
_DETERMINISTIC_OPTIONS = (
    "", "n", "nc", "co", "ci", "lo", "li", "coli", "cili", "colo", "cilo"
)
# The five cases of Johansen (1995)
_JOHANSEN_CASES = ("n", "ci", "co", "coli", "colo")


def select_order(
    data,
    maxlags: int,
    deterministic: str = "n",
    seasons: int = 0,
    exog=None,
    exog_coint=None,
):
    """
    Compute lag order selections based on each of the available information
    criteria.

    Parameters
    ----------
    data : array_like (nobs_tot x neqs)
        The observed data.

        .. deprecated:: 0.16.0

           A Series or DataFrame `exog` or `exog_coint` is paired with the
           rows of `data` by position, with a ``LabelMatchingWarning`` where
           matching by label would change the result. After statsmodels 0.18
           is released, their index is matched to that of `data`, as it is now
           with the option ``future.match_labels`` (see
           :ref:`labelled_inputs`).
    maxlags : int
        All orders until maxlag will be compared according to the information
        criteria listed in the Results-section of this docstring.
    deterministic : {"n", "co", "ci", "lo", "li", "coli", "cili", "colo", "cilo"}, optional
        * ``"n"`` - no deterministic terms
        * ``"co"`` - constant outside the cointegration relation
        * ``"ci"`` - constant within the cointegration relation
        * ``"lo"`` - linear trend outside the cointegration relation
        * ``"li"`` - linear trend within the cointegration relation

        Combinations of these are possible (e.g., ``"cili"`` or ``"colo"`` for
        linear trend with intercept). See the docstring of the
        :class:`VECM`-class for more information.

        .. deprecated:: 0.16.0

           Other values, which VECM does not accept, are deprecated and will
           raise a ValueError after statsmodels 0.18 is released. They add a
           constant if they contain "co" or "ci", and a linear trend if they
           contain "lo" or "li".
    seasons : int, optional
        Number of periods in a seasonal cycle. 0 means no seasons.
    exog : ndarray (nobs_tot x #det_terms), optional
        Deterministic terms outside the cointegration relation.
    exog_coint : ndarray (nobs_tot x #det_terms_coint), optional
        Deterministic terms inside the cointegration relation.

    Returns
    -------
    selected_orders : :class:`statsmodels.tsa.vector_ar.var_model.LagOrderResults`

    Notes
    -----
    The information criteria are those of a VAR in levels with the
    deterministic terms as exogenous variables and the constant that ``VAR``
    adds by default. For ``"co"`` and ``"ci"`` the two constants are collinear,
    which is not reported as a ``SingularMatrixWarning``, as it is not for a
    collinear ``exog`` or ``exog_coint``.
    """
    ic = defaultdict(list)
    exog, exog_coint = _match_to_first(
        data,
        exog,
        exog_coint,
        names=["data", "exog", "exog_coint"],
        func="select_order",
    ).arrays
    deterministic = string_like(deterministic, "deterministic")
    if deterministic not in _DETERMINISTIC_OPTIONS:
        documented = [v for v in _DETERMINISTIC_OPTIONS if v not in ("", "nc")]
        options = ", ".join(f'"{v}"' for v in documented)
        warnings.warn(
            f"deterministic must be one of {options}, got {deterministic!r}. "
            "Other values are deprecated and will raise a ValueError after "
            "statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    maxlags = int_like(maxlags, "maxlags", optional=False)
    if maxlags < 0:
        raise ValueError(f"maxlags must be non-negative, got {maxlags}")
    exog = array_like(exog, "exog", dtype=np.floating, optional=True)
    exog_coint = array_like(exog_coint, "exog_coint", dtype=np.floating, optional=True)
    for p in range(1, maxlags + 2):  # +2 because k_ar_VECM == k_ar_VAR - 1
        exogs = []
        if "co" in deterministic or "ci" in deterministic:
            exogs.append(np.ones(len(data)).reshape(-1, 1))
        if "lo" in deterministic or "li" in deterministic:
            exogs.append(1 + np.arange(len(data)).reshape(-1, 1))
        if exog_coint is not None:
            exogs.append(exog_coint)
        if seasons > 0:
            exogs.append(seasonal_dummies(seasons, len(data)).reshape(-1, seasons - 1))
        if exog is not None:
            exogs.append(exog)
        exogs = hstack(exogs) if exogs else None
        var_model = VAR(data, exogs)
        # exclude some periods ==> same amount of data used for each lag order
        # warn_singular=False: when "co" or "ci" is requested, exogs already
        # includes a constant column, which VAR's own default trend="c" then
        # duplicates, matching JMulTi's lag-order-selection procedure; the
        # resulting design matrix is rank-deficient by construction, so a
        # warning would not tell the user anything. The duplicated column
        # is counted in the number of parameters of AIC, BIC and HQIC, which
        # therefore differ from those of the model without the duplicate.
        # A rank deficiency of a user supplied exog is not reported either.
        var_result = var_model._estimate_var(
            lags=p, offset=maxlags + 1 - p, warn_singular=False
        )

        for k, v in var_result.info_criteria.items():
            ic[k].append(v)
    # -1+1 in the following line is only here for clarification.
    # -1 because k_ar_VECM == k_ar_VAR - 1
    # +1 because p == index +1 (we start with p=1, not p=0)
    selected_orders = {
        ic_name: np.array(ic_value).argmin() - 1 + 1 for ic_name, ic_value in ic.items()
    }

    return LagOrderResults(ic, selected_orders, True)


def _linear_trend(nobs, k_ar, coint=False):
    """
    Construct an ndarray representing a linear trend in a VECM.

    Parameters
    ----------
    nobs : int
        Number of observations excluding the presample.
    k_ar : int
        Number of lags in levels.
    coint : bool, optional
        If True (False), the returned array represents a linear trend inside
        (outside) the cointegration relation.

    Returns
    -------
    ret : ndarray (nobs)
        An ndarray representing a linear trend in a VECM

    Notes
    -----
    The returned array's size is nobs and not nobs_tot so it cannot be used to
    construct the exog-argument of VECM's __init__ method.
    """
    ret = np.arange(nobs) + k_ar
    if not coint:
        ret += 1
    return ret


def _num_det_vars(det_string, seasons=0):
    """
    Gives the number of deterministic variables specified by det_string and
    seasons.

    Parameters
    ----------
    det_string : {"n", "co", "ci", "lo", "li"}
        * "n" - no deterministic terms
        * "co" - constant outside the cointegration relation
        * "ci" - constant within the cointegration relation
        * "lo" - linear trend outside the cointegration relation
        * "li" - linear trend within the cointegration relation

        Combinations of these are possible (e.g., "cili" or "colo" for linear
        trend with intercept). See the docstring of the :class:`VECM`-class for
        more information.
    seasons : int, optional
        Number of periods in a seasonal cycle.

    Returns
    -------
    num : int
        Number of deterministic terms and number dummy variables for seasonal
        terms.
    """
    num = 0
    if "ci" in det_string or "co" in det_string:
        num += 1
    if "li" in det_string or "lo" in det_string:
        num += 1
    if seasons > 0:
        num += seasons - 1
    return num


def _deterministic_to_exog(
    deterministic,
    seasons,
    nobs_tot,
    first_season=0,
    seasons_centered=False,
    exog=None,
    exog_coint=None,
):
    """
    Translate all information about deterministic terms into a single array.

    These information is taken from `deterministic` and `seasons` as well as
    from the `exog` and `exog_coint` arrays. The resulting array form can then
    be used e.g., in VAR's __init__ method.

    Parameters
    ----------
    deterministic : str
        A string specifying the deterministic terms in the model. See VECM's
        docstring for more information.
    seasons : int
        Number of periods in a seasonal cycle.
    nobs_tot : int
        Number of observations including the presample.
    first_season : int, optional
        Season of the first observation.
    seasons_centered : bool, optional
        If True, the seasonal dummy variables are demeaned such that they are
        orthogonal to an intercept term.
    exog : ndarray (nobs_tot x #det_terms), optional
        An ndarray representing deterministic terms outside the cointegration
        relation.
    exog_coint : ndarray (nobs_tot x #det_terms_coint), optional
        An ndarray representing deterministic terms inside the cointegration
        relation.

    Returns
    -------
    exog : ndarray or None
        None, if the function's arguments do not contain deterministic terms.
        Otherwise, an ndarray representing these deterministic terms.
    """
    exogs = []
    deterministic = string_like(deterministic, "deterministic")
    if "co" in deterministic or "ci" in deterministic:
        exogs.append(np.ones(nobs_tot))
    if exog_coint is not None:
        exogs.append(exog_coint)
    if "lo" in deterministic or "li" in deterministic:
        exogs.append(np.arange(nobs_tot))
    if seasons > 0:
        exogs.append(
            seasonal_dummies(
                seasons,
                nobs_tot,
                first_period=first_season,
                centered=seasons_centered,
            )
        )
    if exog is not None:
        exogs.append(exog)
    return np.column_stack(exogs) if exogs else None


def _endog_matrices(
    endog,
    exog,
    exog_coint,
    diff_lags,
    deterministic,
    seasons=0,
    first_season=0,
):
    """
    Returns different matrices needed for parameter estimation

    Compare p. 186 in [1]_. The returned matrices consist of elements of the
    data as well as elements representing deterministic terms. A tuple of
    consisting of these matrices is returned.

    Parameters
    ----------
    endog : ndarray (neqs x nobs_tot)
        The whole sample including the presample.
    exog : ndarray (nobs_tot x #det_terms) or None
        Deterministic terms outside the cointegration relation.
    exog_coint : ndarray (nobs_tot x #det_terms_coint) or None
        Deterministic terms inside the cointegration relation.
    diff_lags : int
        Number of lags in the VEC representation.
    deterministic : {"n", "co", "ci", "lo", "li"}
        * ``"n"`` - no deterministic terms
        * ``"co"`` - constant outside the cointegration relation
        * ``"ci"`` - constant within the cointegration relation
        * ``"lo"`` - linear trend outside the cointegration relation
        * ``"li"`` - linear trend within the cointegration relation

        Combinations of these are possible (e.g., ``"cili"`` or ``"colo"`` for
        linear trend with intercept). See the docstring of the
        :class:`VECM`-class for more information.
    seasons : int, optional
        Number of periods in a seasonal cycle. 0 means no seasons.
    first_season : int, optional
        The season of the first observation. `0` means first season, `1` means
        second season, ..., `seasons-1` means the last season.

    Returns
    -------
    y_1_T : ndarray (neqs x nobs)
        The (transposed) data without the presample.
        :math:`(y_1, \\ldots, y_T)`
    delta_y_1_T : ndarray (neqs x nobs)
        The first differences of endog.
        :math:`(y_1, \\ldots, y_T) - (y_0, \\ldots, y_{T-1})`
    y_lag1 : ndarray (neqs x nobs)
        (dimensions assuming no deterministic terms are given)
        Endog of the previous period (lag 1).
        :math:`(y_0, \\ldots, y_{T-1})`
    delta_x : ndarray (k_ar_diff*neqs x nobs)
        (dimensions assuming no deterministic terms are given)
        Lagged differenced endog, used as regressor for the short term
        equation.

    References
    ----------
    .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series Analysis*. Springer.
    """
    deterministic = string_like(deterministic, "deterministic")
    # p. 286:
    p = diff_lags + 1
    y = endog
    K = y.shape[0]
    y_1_T = y[:, p:]
    T = y_1_T.shape[1]
    delta_y = np.diff(y)
    delta_y_1_T = delta_y[:, p - 1 :]

    y_lag1 = y[:, p - 1 : -1]
    if "co" in deterministic and "ci" in deterministic:
        raise ValueError(
            "Both 'co' and 'ci' as deterministic terms given. "
            "Please choose one of the two."
        )
    y_lag1_stack = [y_lag1]
    if "ci" in deterministic:  # pp. 257, 299, 306, 307
        y_lag1_stack.append(np.ones(T))
    if "li" in deterministic:  # p. 299
        y_lag1_stack.append(_linear_trend(T, p, coint=True))
    if exog_coint is not None:
        y_lag1_stack.append(exog_coint[-T - 1 : -1].T)
    y_lag1 = np.vstack(y_lag1_stack)

    # p. 286:
    delta_x = np.zeros((diff_lags * K, T))
    if diff_lags > 0:
        for j in range(delta_x.shape[1]):
            delta_x[:, j] = delta_y[
                :, j + p - 2 : None if j - 1 < 0 else j - 1 : -1
            ].T.reshape(K * (p - 1))
    delta_x_stack = [delta_x]
    # p. 299, p. 303:
    if "co" in deterministic:
        delta_x_stack.append(np.ones(T))
    if seasons > 0:
        delta_x_stack.append(
            seasonal_dummies(
                seasons,
                delta_x.shape[1],
                first_period=first_season + diff_lags + 1,
                centered=True,
            ).T
        )
    if "lo" in deterministic:
        delta_x_stack.append(_linear_trend(T, p))
    if exog is not None:
        delta_x_stack.append(exog[-T:].T)
    delta_x = np.vstack(delta_x_stack)

    return y_1_T, delta_y_1_T, y_lag1, delta_x


def _full_rank_svd(matrix):
    """
    SVD of a matrix of full column rank with its columns scaled

    Parameters
    ----------
    matrix : ndarray
        A 2-dimensional array with at least as many rows as columns.

    Returns
    -------
    u : ndarray
        The left singular vectors, an orthonormal basis of the column space.
    s : ndarray
        The singular values of the scaled matrix, in decreasing order.
    vh : ndarray
        The right singular vectors of the scaled matrix.
    scale : ndarray
        The largest absolute value of each column.
        ``matrix = (u * s) @ vh * scale``.

    Raises
    ------
    LinAlgError
        If a column is zero, if there are more columns than rows, or if the
        scaled matrix does not have full column rank by the rule of
        ``default_rcond``.

    Notes
    -----
    Scaling the columns before the rank check makes the decision independent
    of the units of the variables.
    """
    scale = np.max(np.abs(matrix), axis=0, initial=0)
    if np.any(scale == 0):
        raise np.linalg.LinAlgError("Singular matrix")
    u, s, vh = svd(matrix / scale, full_matrices=False)
    if s.size < matrix.shape[1] or (
        s.size and s[-1] <= default_rcond(*matrix.shape) * s[0]
    ):
        raise np.linalg.LinAlgError("Singular matrix")
    return u, s, vh, scale


def _r_matrices(delta_y_1_T, y_lag1, delta_x):
    """
    Returns two ndarrays needed for parameter estimation as well as the
    calculation of standard errors.

    Parameters
    ----------
    delta_y_1_T : ndarray (neqs x nobs)
        The first differences of endog.
        :math:`(y_1, \\ldots, y_T) - (y_0, \\ldots, y_{T-1})`
    y_lag1 : ndarray (neqs x nobs)
        (dimensions assuming no deterministic terms are given)
        Endog of the previous period (lag 1).
        :math:`(y_0, \\ldots, y_{T-1})`
    delta_x : ndarray (k_ar_diff*neqs x nobs)
        (dimensions assuming no deterministic terms are given)
        Lagged differenced endog, used as regressor for the short term
        equation.

    Returns
    -------
    result : tuple of ndarray
        A tuple of two ndarrays. (See p. 292 in [1]_ for the definition of
        R_0 and R_1.)

    References
    ----------
    .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series Analysis*. Springer.
    """

    # Project onto an orthonormal basis, rather than inverting the Gram
    # matrix of the short-run regressors. This also handles zero regressors
    # without constructing an nobs-by-nobs projection matrix.
    q, _, _, _ = _full_rank_svd(delta_x.T)

    def _residualize(mat):
        return mat - (mat @ q) @ q.T

    r0 = _residualize(delta_y_1_T)  # p. 292
    r1 = _residualize(y_lag1)
    return r0, r1


def _sij(delta_x, delta_y_1_T, y_lag1):
    """
    Returns the factors of the cointegration relations of the ML estimator

    Parameters
    ----------
    delta_x : ndarray (k_ar_diff*neqs x nobs)
        (dimensions assuming no deterministic terms are given)
    delta_y_1_T : ndarray (neqs x nobs)
        :math:`(y_1, \\ldots, y_T) - (y_0, \\ldots, y_{T-1})`
    y_lag1 : ndarray (neqs x nobs)
        (dimensions assuming no deterministic terms are given)
        :math:`(y_0, \\ldots, y_{T-1})`

    Returns
    -------
    s11_ : ndarray
        A whitening factor W of :math:`S_{11}`, with ``W.T @ S_11 @ W = I``.
    v : ndarray
        The eigenvectors :math:`v_i` of p. 295 in [1]_ in the whitened
        coordinates, ordered by decreasing eigenvalues :math:`\\lambda_i`.
        The first r columns of ``s11_ @ v`` span the cointegration relations
        of a model of cointegration rank r.

    Notes
    -----
    The eigenvalues are the squared canonical correlations of the residuals
    :math:`R_0` and :math:`R_1` of p. 292 in [1]_, and the eigenvectors the
    right singular vectors of the product of orthonormal bases of the two
    residual spaces. Forming and inverting the moment matrices
    :math:`S_{ij}` would square the condition numbers of the residuals.

    References
    ----------
    .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series Analysis*. Springer.
    """
    nobs = y_lag1.shape[1]
    r0, r1 = _r_matrices(delta_y_1_T, y_lag1, delta_x)
    # GH 9081, the canonical correlations of the residual spaces
    u0, _, _, _ = _full_rank_svd(r0.T)
    u1, singular_values, vh1, scale1 = _full_rank_svd(r1.T)
    _, _, vh = svd(u0.T @ u1, full_matrices=False)

    # A whitening factor: s11_.T @ s11 @ s11_ = I. It need not be the
    # symmetric inverse square root. Keeping the factors separate avoids
    # forming that ill-conditioned matrix before computing beta.
    s11_ = (vh1.T / singular_values) / scale1[:, None] * np.sqrt(nobs)
    return s11_, vh.T


class CointRankResults:
    """
    A class for holding the results from testing the cointegration rank

    Parameters
    ----------
    rank : int (0 <= `rank` <= `neqs`)
        The rank to choose according to the Johansen cointegration rank
        test.
    neqs : int
        Number of variables in the time series.
    test_stats : sequence of float (`rank` + 1 if `rank` < `neqs` else `rank`)
        A one-dimensional sequence containing the test statistics of
        the conducted tests.
    crit_vals : sequence of float (`rank` +1 if `rank` < `neqs` else `rank`)
        A one-dimensional sequence containing the critical values
        corresponding to the entries in the `test_stats` argument.
    method : {"trace", "maxeig"}, optional
        If ``"trace"``, the trace test statistic is used. If ``"maxeig"``, the
        maximum eigenvalue test statistic is used.
    signif : {0.1, 0.05, 0.01}, optional
        The test's significance level.
    """

    def __init__(self, rank, neqs, test_stats, crit_vals, method="trace", signif=0.05):
        self.rank = rank
        self.neqs = neqs
        self.r_1 = [
            neqs if method == "trace" else i + 1 for i in range(min(rank + 1, neqs))
        ]
        self.test_stats = test_stats
        self.crit_vals = crit_vals
        self.method = method
        self.signif = signif

    def summary(self):
        """
        Summary table of the tests.

        Returns
        -------
        SimpleTable
            One row for each test with the rank in the null hypothesis
            (``r_0``), the rank in the alternative (``r_1``), the test
            statistic and the critical value.
        """
        headers = ["r_0", "r_1", "test statistic", "critical value"]
        title = (
            "Johansen cointegration test using "
            + ("trace" if self.method == "trace" else "maximum eigenvalue")
            + f" test statistic with {self.signif:.0%}"
            + " significance level"
        )
        num_tests = min(self.rank, self.neqs - 1)
        data = [
            [i, self.r_1[i], self.test_stats[i], self.crit_vals[i]]
            for i in range(num_tests + 1)
        ]
        data_fmt = {
            "data_fmts": ["%s", "%s", "%#0.4g", "%#0.4g"],
            "data_aligns": "r",
        }
        html_data_fmt = dict(data_fmt)
        html_data_fmt["data_fmts"] = [
            "<td>" + i + "</td>" for i in html_data_fmt["data_fmts"]
        ]
        return SimpleTable(
            data=data,
            headers=headers,
            title=title,
            txt_fmt=data_fmt,
            html_fmt=html_data_fmt,
            ltx_fmt=data_fmt,
        )

    def __str__(self):
        return self.summary().as_text()


def select_coint_rank(
    endog,
    det_order=None,
    k_ar_diff=1,
    method="trace",
    signif=0.05,
    *,
    deterministic=None,
):
    """
    Calculate the cointegration rank of a VECM

    Parameters
    ----------
    endog : array_like (nobs_tot x neqs)
        The data with presample.
    det_order : {-1, 0, 1}, optional
        * -1 - no deterministic terms, as ``deterministic="n"``
        * 0 - constant outside the cointegration relation, for data that can
          have a linear trend, as ``deterministic="co"``
        * 1 - the data are detrended before the test (see Notes)

        Either `det_order` or `deterministic` must be given.
    k_ar_diff : int, nonnegative, optional
        Number of lagged differences in the model. Default is 1.
    method : {"trace", "maxeig"}, optional
        If ``"trace"``, the trace test statistic is used. If ``"maxeig"``, the
        maximum eigenvalue test statistic is used.
    signif : {0.1, 0.05, 0.01}, optional
        The test's significance level.
    deterministic : {"n", "ci", "co", "coli", "colo"}, optional
        * ``"n"`` - no deterministic terms
        * ``"ci"`` - constant within the cointegration relation, for data
          without a linear trend
        * ``"co"`` - constant outside the cointegration relation, for data with
          a linear trend that the cointegration relations do not have
        * ``"coli"`` - constant outside and linear trend within the
          cointegration relation, for data with a linear trend
        * ``"colo"`` - constant and linear trend outside the cointegration
          relation, for data with a quadratic trend

        These are the five cases of Johansen (1995), in the notation of
        :class:`VECM`.

        .. versionadded:: 0.16.0

    Returns
    -------
    rank : :class:`CointRankResults`
        A :class:`CointRankResults` object containing the cointegration rank suggested
        by the test and allowing a summary to be printed.

    See Also
    --------
    statsmodels.tsa.vector_ar.vecm.coint_johansen

    Notes
    -----
    With ``det_order=1`` the rank is often too large for data with linear
    trends. Use ``deterministic="coli"`` for such data. See the Notes of
    :func:`~statsmodels.tsa.vector_ar.vecm.coint_johansen`.

    .. versionchanged:: 0.16.0

       The test statistics, and so the rank, were wrong for ``k_ar_diff=0``
       before, because the levels were not lagged. The results for
       ``k_ar_diff`` of 1 or more are unchanged.
    """
    method = string_like(method, "method", options=("trace", "maxeig"), lower=False)

    if deterministic is None and det_order not in [None, -1, 0, 1]:
        if is_int_like(det_order) and det_order > 1:
            raise ValueError(
                "A det_order greather than 1 is not supported."
                "Use a value of -1, 0, or 1."
            )
        else:
            raise ValueError("det_order must be -1, 0, or 1.")

    possible_signif_values = [0.1, 0.05, 0.01]
    if signif not in possible_signif_values:
        raise ValueError("Please choose a significance level from 0.1, 0.05, or 0.01")

    endog = array_like(endog, "endog", dtype=np.floating)
    coint_result = coint_johansen(
        endog, det_order, k_ar_diff, deterministic=deterministic
    )
    test_stat = coint_result.lr1 if method == "trace" else coint_result.lr2
    crit_vals = coint_result.cvt if method == "trace" else coint_result.cvm
    signif_index = possible_signif_values.index(signif)

    neqs = endog.shape[1]
    r_0 = 0  # rank in null hypothesis
    while r_0 < neqs:
        if test_stat[r_0] < crit_vals[r_0, signif_index]:
            break  # we accept current rank
        r_0 += 1  # we reject current rank and test next possible rank

    return CointRankResults(
        r_0,
        neqs,
        test_stat[: r_0 + 1],
        crit_vals[: r_0 + 1, signif_index],
        method,
        signif,
    )


def coint_johansen(endog, det_order=None, k_ar_diff=1, *, deterministic=None):
    """
    Johansen cointegration test of the cointegration rank of a VECM

    Parameters
    ----------
    endog : array_like (nobs_tot x neqs)
        Data to test
    det_order : {-1, 0, 1}, optional
        * -1 - no deterministic terms, as ``deterministic="n"``
        * 0 - constant outside the cointegration relation, for data that can
          have a linear trend, as ``deterministic="co"``
        * 1 - the data are detrended before the test (see Notes)

        Either `det_order` or `deterministic` must be given.
    k_ar_diff : int, nonnegative, optional
        Number of lagged differences in the model. Default is 1.
    deterministic : {"n", "ci", "co", "coli", "colo"}, optional
        * ``"n"`` - no deterministic terms
        * ``"ci"`` - constant within the cointegration relation, for data
          without a linear trend
        * ``"co"`` - constant outside the cointegration relation, for data with
          a linear trend that the cointegration relations do not have
        * ``"coli"`` - constant outside and linear trend within the
          cointegration relation, for data with a linear trend
        * ``"colo"`` - constant and linear trend outside the cointegration
          relation, for data with a quadratic trend

        These are the five cases of Johansen (1995), in the notation of
        :class:`VECM`.

        .. versionadded:: 0.16.0

    Returns
    -------
    result : JohansenTestResult
        An object containing the test's results. The most important attributes
        of the result class are:

        * trace_stat and trace_stat_crit_vals
        * max_eig_stat and max_eig_stat_crit_vals

    See Also
    --------
    statsmodels.tsa.vector_ar.vecm.select_coint_rank

    Notes
    -----
    The implementation might change to make more use of the existing VECM
    framework.

    With ``det_order=1`` a linear trend is removed from each series by OLS
    before the test, which is not one of the five cases of Johansen (1995) in
    the table of :class:`VECM`. The statistics are not the likelihood ratios of
    ``VECM`` with ``deterministic="coli"`` or ``"colo"``, and the critical
    values are those of ``"colo"``, a trend outside the cointegration relation.
    For data with linear trends the test rejects a true null hypothesis too
    often: in simulations of independent random walks with drift, 20% of the
    time for two variables and 12% for four, at the 5% level. Use
    ``deterministic="coli"`` for such data.

    With `deterministic`, the statistics are the likelihood ratios of the
    :class:`VECM` with the same `deterministic`. A constant or trend within the
    cointegration relation is the last column of ``rkt``, and its coefficients
    are the last row of ``evec``. The critical values of ``"n"``, ``"co"`` and
    ``"colo"`` are those of MacKinnon, Haug and Michelis (1996). Those of
    ``"ci"`` and ``"coli"`` were simulated.

    The eigenvalues and eigenvectors are computed from a QR decomposition and
    a singular value decomposition using the algorithm of [2]_, which avoids
    forming the moment matrices. This requires one matrix with the lagged
    differences, the levels and the differences of ``endog``, so the memory
    use is larger than if only the moment matrices were stored. A
    ``LinAlgError`` is raised if these columns are linearly dependent, for
    example if ``endog`` contains a duplicated series.

    .. versionchanged:: 0.16.0

       The eigenvalues, the eigenvectors and the test statistics were wrong
       for ``k_ar_diff=0`` before, because the levels were not lagged. The
       results for ``k_ar_diff`` of 1 or more are unchanged.

    References
    ----------
    .. [1] Lütkepohl, H. 2005. New Introduction to Multiple Time Series
        Analysis. Springer.
    .. [2] Doornik, J. A. and O'Brien, R. J. 2002. Numerically stable
        cointegration analysis. Computational Statistics & Data Analysis,
        40(1), 185-193.

    Examples
    --------
    Test for cointegration in data with a linear trend:

    >>> from statsmodels.datasets import danish_data
    >>> from statsmodels.tsa.vector_ar.vecm import coint_johansen
    >>> data = danish_data.load_pandas().data[["lrm", "lry", "ibo", "ide"]]
    >>> res = coint_johansen(data, k_ar_diff=1, deterministic="coli")
    >>> res.trace_stat.round(2)
    array([59.51, 26.64, 10.75,  2.13])
    """
    import warnings

    endog = array_like(endog, "endog", dtype=np.floating)
    if (det_order is None) == (deterministic is None):
        raise ValueError("Exactly one of det_order and deterministic must be given.")
    deterministic = string_like(
        deterministic, "deterministic", optional=True, options=_JOHANSEN_CASES
    )
    if deterministic is None and det_order not in [-1, 0, 1]:
        warnings.warn(
            "Critical values are only available for a det_order of -1, 0, or 1.",
            category=HypothesisTestWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if endog.shape[1] > 12:
        warnings.warn(
            "Critical values are only available for time series "
            "with 12 variables at most.",
            category=HypothesisTestWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    def detrend(y, order):
        if order == -1:
            return y
        # the OLS residuals of each column, computed as OLS does, which
        # deprecates endog with more than one column
        x = np.vander(np.linspace(-1, 1, len(y)), order + 1)
        pinv_x, _ = pinv_extended(x, rcond=default_rcond(*x.shape))
        return y - np.dot(x, np.dot(pinv_x, y))

    nobs, neqs = endog.shape

    if deterministic is None:
        # det_order detrends the data, f the transformed series
        f = min(det_order, 0)
        endog = detrend(endog, det_order)
    else:
        # the order of the polynomial outside the cointegration relation
        f = {"n": -1, "ci": -1, "co": 0, "coli": 0, "colo": 1}[deterministic]
    dx = np.diff(endog, 1, axis=0)
    z = lagmat(dx, k_ar_diff)
    z = z[k_ar_diff:]
    z = detrend(z, f)

    dx = dx[k_ar_diff:]

    dx = detrend(dx, f)
    # levels lagged once, y_{t-1}, aligned with dx. For k_ar_diff > 0 any
    # lag y_{t-j}, 1 <= j <= k_ar_diff + 1, gives the same residuals after
    # partialling out the lagged differences, but for k_ar_diff = 0 there is
    # nothing to partial out and the lag must be one.
    lx = endog[k_ar_diff:-1]
    if deterministic == "ci":
        lx = np.column_stack((lx, np.ones(len(lx))))
    elif deterministic == "coli":
        lx = np.column_stack((lx, _linear_trend(len(lx), k_ar_diff + 1, coint=True)))
    lx = detrend(lx, f)
    # Doornik and O'Brien (2002), Algorithm 3: the thin QR of the lagged
    # differences, the levels and the differences partials out the lagged
    # differences, and the SVD of R10 R00^{-1} gives the eigenvalues and the
    # eigenvectors normalized to d' Skk d = I.
    k = z.shape[1]
    # the levels and a deterministic term within the cointegration relation
    k_levels = lx.shape[1]
    if lx.shape[0] < k + k_levels + neqs:
        raise ValueError(
            "endog has too few observations for the number of variables and "
            "k_ar_diff; at least k_ar_diff * neqs + 2 * neqs + k_ar_diff + 1 "
            "observations are required, and one more with a deterministic term "
            "within the cointegration relation."
        )
    regressors = np.column_stack((z, lx, dx))
    r = np.linalg.qr(regressors, mode="r")
    # R_ii is the part of column i that is orthogonal to the columns before
    # it, so a tiny relative value means that the columns are linearly
    # dependent (for example duplicated or collinear series).
    if np.any(np.abs(np.diag(r)) <= 1e-12 * np.linalg.norm(regressors, axis=0)):
        raise np.linalg.LinAlgError(
            "Singular matrix: the lagged differences, the levels and the "
            "differences of endog are linearly dependent."
        )
    r11 = r[k : k + k_levels, k : k + k_levels]
    resids = np.column_stack((lx, dx))
    # Old SciPy versions raise for an empty system when k_ar_diff is 0
    if k > 0:
        resids = resids - z @ scipy.linalg.solve_triangular(
            r[:k, :k], r[:k, k:]
        )
    rkt = resids[:, :k_levels]  # level on lagged diffs
    r0t = resids[:, k_levels:]
    u, s, _ = svd(
        scipy.linalg.solve_triangular(
            r[k + k_levels :, k + k_levels :],
            r[k : k + k_levels, k + k_levels :].T,
            trans="T",
        ).T,
        full_matrices=False,
    )
    a = s**2 / (1 + s**2)
    # log(1 - a) without the cancellation for eigenvalues close to 1
    log_1m_a = -np.log1p(s**2)
    d = np.sqrt(rkt.shape[0]) * scipy.linalg.solve_triangular(r11, u)
    aind = np.arange(neqs)
    # Normalize by first non-zero element of d, usually [0, 0]
    # GH 5517. d is nonsingular (r11 is checked above and u is orthogonal),
    # so it has a non-zero element.
    non_zero_d = d.flat != 0
    d *= np.sign(d.flat[non_zero_d][0])

    #  Compute the trace and max eigenvalue statistics
    lr1 = np.zeros(neqs)
    lr2 = np.zeros(neqs)
    cvm = np.zeros((neqs, 3))
    cvt = np.zeros((neqs, 3))
    t, junk = rkt.shape
    for i in range(neqs):
        lr1[i] = -t * np.sum(log_1m_a[i:], 0)
        lr2[i] = -t * log_1m_a[i]
        if deterministic in ("ci", "coli"):
            cvt[i, :], cvm[i, :] = _restricted_crit_vals(neqs - i, deterministic)
        else:
            order = det_order if deterministic is None else f
            cvm[i, :] = c_sja(neqs - i, order)
            cvt[i, :] = c_sjt(neqs - i, order)
        aind[i] = i

    return JohansenTestResult(rkt, r0t, a, d, lr1, lr2, cvt, cvm, aind)


class JohansenTestResult:
    """
    Results class for Johansen's cointegration test

    Notes
    -----
    See p. 292 in [1]_ for r0t and rkt

    References
    ----------
    .. [1] Lütkepohl, H. 2005. New Introduction to Multiple Time Series
        Analysis. Springer.
    """

    def __init__(self, rkt, r0t, eig, evec, lr1, lr2, cvt, cvm, ind):
        self._meth = "johansen"
        self._rkt = rkt
        self._r0t = r0t
        self._eig = eig
        self._evec = evec
        self._lr1 = lr1
        self._lr2 = lr2
        self._cvt = cvt
        self._cvm = cvm
        self._ind = ind

    @property
    def rkt(self):
        """Residuals for :math:`Y_{-1}`"""
        return self._rkt

    @property
    def r0t(self):
        """Residuals for :math:`\\Delta Y`"""
        return self._r0t

    @property
    def eig(self):
        """
        Eigenvalues of the Johansen problem, in decreasing order.

        The squared canonical correlations of `r0t` and `rkt`, the
        eigenvalues :math:`\\lambda` of
        :math:`|\\lambda S_{kk} - S_{k0} S_{00}^{-1} S_{0k}| = 0` with the
        moment matrices :math:`S_{ij}` of the residuals divided by the number
        of observations (Lütkepohl 2005, p. 295).
        """
        return self._eig

    @property
    def evec(self):
        """
        Eigenvectors of the Johansen problem, in the columns.

        Normalized so that :math:`v' S_{kk} v = I`. The signs of the columns
        are not normalized, except that the matrix is multiplied by -1 if
        needed so that its first nonzero element (in general ``evec[0, 0]``)
        is positive.
        """
        return self._evec

    @property
    def trace_stat(self):
        """Trace statistic"""
        return self._lr1

    @property
    def lr1(self):
        """Trace statistic"""
        return self._lr1

    @property
    def max_eig_stat(self):
        """Maximum eigenvalue statistic"""
        return self._lr2

    @property
    def lr2(self):
        """Maximum eigenvalue statistic"""
        return self._lr2

    @property
    def trace_stat_crit_vals(self):
        """Critical values (90%, 95%, 99%) of trace statistic"""
        return self._cvt

    @property
    def cvt(self):
        """Critical values (90%, 95%, 99%) of trace statistic"""
        return self._cvt

    @property
    def cvm(self):
        """Critical values (90%, 95%, 99%) of maximum eigenvalue statistic."""
        return self._cvm

    @property
    def max_eig_stat_crit_vals(self):
        """Critical values (90%, 95%, 99%) of maximum eigenvalue statistic."""
        return self._cvm

    @property
    def ind(self):
        """Order of eigenvalues"""
        return self._ind

    @property
    def meth(self):
        """Test method"""
        return self._meth


def _handle_missing_rows(endog, exog, exog_coint, missing):
    """
    Handle the missing values of endog, exog and exog_coint together.

    The missing data handling of the base class drops the rows and the
    columns of a 2-d extra array, so the rows of exog_coint are handled
    here, before the base class handles endog and exog.
    """
    nobs = len(endog)
    if len(exog_coint) != nobs:
        raise ValueError("exog_coint must have as many rows as endog")
    arrays = (endog, exog, exog_coint)
    nan_rows = np.zeros(nobs, dtype=bool)
    for arr in arrays:
        if arr is not None:
            nan_rows |= pd.isna(np.asarray(arr)).reshape(nobs, -1).any(axis=1)
    if not nan_rows.any():
        return arrays
    if missing == "raise":
        raise MissingDataError("NaNs were encountered in the data")
    keep = ~nan_rows
    return tuple(
        None
        if arr is None
        else arr.iloc[keep]
        if isinstance(arr, (pd.Series, pd.DataFrame))
        else np.asarray(arr)[keep]
        for arr in arrays
    )


class VECM(tsbase.TimeSeriesModel):
    """
    Class representing a Vector Error Correction Model (VECM).

    A VECM(:math:`k_{ar}-1`) has the following form

    .. math:: \\Delta y_t = \\Pi y_{t-1} + \\Gamma_1 \\Delta y_{t-1} + \\ldots + \\Gamma_{k_{ar}-1} \\Delta y_{t-k_{ar}+1} + u_t

    where

    .. math:: \\Pi = \\alpha \\beta'

    as described in chapter 7 of [1]_.

    Parameters
    ----------
    endog : array_like (nobs_tot x neqs)
        2-d endogenous response variable.

        .. deprecated:: 0.16.0

           A Series or DataFrame `exog_coint` is paired with the rows of
           `endog` by position, with a ``LabelMatchingWarning`` where matching
           by label would change the result. After statsmodels 0.18 is
           released, its index is matched to that of `endog`, as it is now
           with the option ``future.match_labels`` (see
           :ref:`labelled_inputs`).
    exog : array_like (nobs_tot x #det_terms), optional
        Deterministic terms outside the cointegration relation. A 1-d array
        is a single term.
    exog_coint : ndarray (nobs_tot x #det_terms_coint), optional
        Deterministic terms inside the cointegration relation.
    dates : array_like of datetime, optional
        See :class:`statsmodels.tsa.base.tsa_model.TimeSeriesModel` for more
        information.
    freq : str, optional
        See :class:`statsmodels.tsa.base.tsa_model.TimeSeriesModel` for more
        information.
    missing : str, optional
        See :class:`statsmodels.base.model.Model` for more information.

        .. versionchanged:: 0.16.0

           The missing values of `exog_coint` are handled with those of
           `endog` and `exog`. Before, ``missing="drop"`` did not drop the
           rows of `exog_coint`, so that the rows of `endog` before a
           dropped row were used with the next row of `exog_coint`.
    k_ar_diff : int, optional
        Number of lagged differences in the model. Equals :math:`k_{ar} - 1` in
        the formula above.
    coint_rank : int, optional
        Cointegration rank, equals the rank of the matrix :math:`\\Pi` and the
        number of columns of :math:`\\alpha` and :math:`\\beta`.
    deterministic : {"n", "co", "ci", "lo", "li", "coli", "cili", "colo", "cilo"}, optional
        * ``"n"`` - no deterministic terms
        * ``"co"`` - constant outside the cointegration relation
        * ``"ci"`` - constant within the cointegration relation
        * ``"lo"`` - linear trend outside the cointegration relation
        * ``"li"`` - linear trend within the cointegration relation

        Combinations of these are possible (e.g., ``"cili"`` or ``"colo"`` for
        linear trend with intercept). When using a constant term you have to
        choose whether you want to restrict it to the cointegration relation
        (i.e., ``"ci"``) or leave it unrestricted (i.e., ``"co"``). Do not use
        both ``"ci"`` and ``"co"``. The same applies for ``"li"`` and ``"lo"``
        when using a linear term. The string is not case sensitive. See the
        Notes-section for more information.
    seasons : int, optional
        Number of periods in a seasonal cycle. 0 means no seasons.
    first_season : int, optional
        Season of the first observation, 0 for the first season up to
        ``seasons - 1`` for the last. Other values are taken modulo `seasons`.

    Notes
    -----
    A VECM(:math:`k_{ar} - 1`) with deterministic terms has the form

    .. math::

       \\Delta y_t = \\alpha \\begin{pmatrix}\\beta' & \\eta'\\end{pmatrix} \\begin{pmatrix}y_{t-1}\\\\D^{co}_{t-1}\\end{pmatrix} + \\Gamma_1 \\Delta y_{t-1} + \\dots + \\Gamma_{k_{ar}-1} \\Delta y_{t-k_{ar}+1} + C D_t + u_t.

    In :math:`D^{co}_{t-1}` we have the deterministic terms which are inside
    the cointegration relation (or restricted to the cointegration relation).
    :math:`\\eta` is the corresponding estimator. To pass a deterministic term
    inside the cointegration relation, we can use the `exog_coint` argument.
    For the two special cases of an intercept and a linear trend there exists
    a simpler way to declare these terms: we can pass ``"ci"`` and ``"li"``
    respectively to the `deterministic` argument. So for an intercept inside
    the cointegration relation we can either pass ``"ci"`` as `deterministic`
    or `np.ones(len(data))` as `exog_coint` if `data` is passed as the
    `endog` argument. This ensures that :math:`D_{t-1}^{co} = 1` for all
    :math:`t`.

    We can also use deterministic terms outside the cointegration relation.
    These are defined in :math:`D_t` in the formula above with the
    corresponding estimators in the matrix :math:`C`. We specify such terms by
    passing them to the `exog` argument. For an intercept and/or linear trend
    we again have the possibility to use `deterministic` alternatively. For
    an intercept we pass ``"co"`` and for a linear trend we pass ``"lo"`` where
    the `o` stands for `outside`.

    The linear trend of ``"li"`` and ``"lo"`` is :math:`t = 1, 2, \\ldots`,
    counted from the first row of `endog` (the presample included), so
    ``"li"`` equals ``1 + np.arange(len(data))`` as `exog_coint` and ``"lo"``
    equals the same array as `exog`. The seasonal dummies are centered and
    enter :math:`D_t`.

    The following table shows the five cases considered in [2]_. The last
    column indicates which string to pass to the `deterministic` argument for
    each of these cases.

    ====  ===============================  ===================================  =============
    Case  Intercept                        Slope of the linear trend            `deterministic`
    ====  ===============================  ===================================  =============
    I     0                                0                                    ``"n"``
    II    :math:`- \\alpha \\beta^T \\mu`     0                                    ``"ci"``
    III   :math:`\\neq 0`                   0                                    ``"co"``
    IV    :math:`\\neq 0`                   :math:`- \\alpha \\beta^T \\gamma`      ``"coli"``
    V     :math:`\\neq 0`                   :math:`\\neq 0`                       ``"colo"``
    ====  ===============================  ===================================  =============

    .. deprecated:: 0.16.0

       A `coint_rank` larger than the number of variables is deprecated and
       will raise a ValueError after statsmodels 0.18 is released. Such a
       model is estimated with the rank equal to the number of variables,
       but the larger rank is kept in the results (for example in the
       degrees of freedom of ``test_whiteness``).

    References
    ----------
    .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series Analysis*. Springer.

    .. [2] Johansen, S. 1995. *Likelihood-Based Inference in Cointegrated *
           *Vector Autoregressive Models*. Oxford University Press.
    """

    def __init__(
        self,
        endog,
        exog=None,
        exog_coint=None,
        dates=None,
        freq=None,
        missing="none",
        k_ar_diff=1,
        coint_rank=1,
        deterministic="n",
        seasons=0,
        first_season=0,
    ):
        (exog_coint,) = _match_to_first(
            endog, exog_coint, names=["endog", "exog_coint"], func="VECM"
        ).arrays
        self._exog_coint_names = getattr(exog_coint, "columns", None)
        exog_coint = _to_float(exog_coint)
        if exog_coint is not None and missing in ("drop", "raise"):
            endog, exog, exog_coint = _handle_missing_rows(
                endog, exog, exog_coint, missing
            )

        super().__init__(endog, exog, dates, freq, missing=missing)
        if exog_coint is not None and not exog_coint.shape[0] == len(endog):
            raise ValueError("exog_coint must have as many rows as endog")
        if self.endog.ndim == 1:
            raise ValueError("Only gave one variable to VECM")
        self.y = self.endog.T
        self.exog_coint = exog_coint
        self.neqs = self.endog.shape[1]
        # A NumPy integer such as int8 keeps its dtype in the index
        # arithmetic and overflows there
        if is_int_like(k_ar_diff, strict=True):
            k_ar_diff = int(k_ar_diff)
        if is_int_like(seasons, strict=True):
            seasons = int(seasons)
        if is_int_like(first_season, strict=True):
            first_season = int(first_season)
        self.k_ar = k_ar_diff + 1
        self.k_ar_diff = k_ar_diff
        if coint_rank < 0:
            raise ValueError(
                f"coint_rank must be between 0 and neqs ({self.neqs}), got "
                f"{coint_rank}."
            )
        if coint_rank > self.neqs:
            warnings.warn(
                f"coint_rank must be between 0 and neqs ({self.neqs}), got "
                f"{coint_rank}. The model is estimated with rank {self.neqs}. "
                "A coint_rank larger than neqs is deprecated and will raise a "
                "ValueError after statsmodels 0.18 is released.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        self.coint_rank = coint_rank
        deterministic = string_like(
            deterministic, "deterministic", options=_DETERMINISTIC_OPTIONS
        )
        deterministic = "n" if deterministic == "nc" else deterministic

        self.deterministic = deterministic
        self.seasons = seasons
        self.first_season = first_season
        self.load_coef_repr = "ec"  # name for loading coef. (alpha) in summary

    def fit(self, method="ml"):
        """
        Estimates the parameters of a VECM.

        The estimation procedure is described on pp. 269-304 in [1]_.

        .. versionchanged:: 0.16.0

           The estimates are computed from singular value decompositions of
           the data, with each variable divided by its largest absolute
           value, instead of from inverted moment matrices. Changing the
           units of a variable only rescales the estimates, and nearly
           collinear variables are handled accurately. Before, both could
           give inaccurate estimates, fitted values and log-likelihoods.
           Collinear short-run regressors, deterministic terms or exogenous
           variables, or more of them than observations, raise LinAlgError.

        Parameters
        ----------
        method : {"ml"}, optional
            Estimation method to use. "ml" stands for Maximum Likelihood.

        Returns
        -------
        est : :class:`VECMResults`
            With pandas data it is wrapped, so that its results have the
            labels of the data.

        References
        ----------
        .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series Analysis*. Springer.
        """
        _ = string_like(method, "method", options=("ml",), lower=False)
        results = self._estimate_vecm_ml()
        if isinstance(self.data, PandasData):
            return VECMResultsWrapper(results)
        return results

    def _estimate_vecm_ml(self):
        y_1_T, delta_y_1_T, y_lag1, delta_x = _endog_matrices(
            self.y,
            self.exog,
            self.exog_coint,
            self.k_ar_diff,
            self.deterministic,
            self.seasons,
            self.first_season,
        )
        T = y_1_T.shape[1]

        s11_, v = _sij(delta_x, delta_y_1_T, y_lag1)

        # A coint_rank larger than neqs is the model of rank neqs
        rank = min(self.coint_rank, self.neqs)
        beta_tilde = s11_ @ v[:, :rank]
        # Normalize beta tilde such that eye(r) forms its first r rows.
        beta_tilde = np.linalg.solve(beta_tilde[:rank].T, beta_tilde.T).T

        # Conditional on beta, the adjustment and short-run coefficients
        # are a single least-squares problem. Do not reintroduce covariance
        # normal equations after obtaining beta from the stable SVD.
        regressors = np.vstack((beta_tilde.T @ y_lag1, delta_x)).T
        u, singular_values, vh, scale = _full_rank_svd(regressors)
        projected = u.T @ delta_y_1_T.T
        parameters = ((vh.T / singular_values) @ projected) / scale[:, None]
        alpha_tilde = parameters[:rank].T
        gamma_tilde = parameters[rank:].T
        # Obtain fitted observations from the orthogonal projection. Large
        # coefficients can cancel when multiplied by collinear regressors,
        # even after those coefficients have been estimated accurately.
        temp = delta_y_1_T - (u @ projected).T
        sigma_u_tilde = temp.dot(temp.T) / T

        result = VECMResults(
            self.y,
            self.exog,
            self.exog_coint,
            self.k_ar,
            self.coint_rank,
            alpha_tilde,
            beta_tilde,
            gamma_tilde,
            sigma_u_tilde,
            deterministic=self.deterministic,
            seasons=self.seasons,
            delta_y_1_T=delta_y_1_T,
            y_lag1=y_lag1,
            delta_x=delta_x,
            model=self,
            names=self.endog_names,
            dates=self.data.dates,
            first_season=self.first_season,
        )
        # Keep the fitted values and residuals of the projection, which are
        # more accurate than those recomputed from the estimates
        result._cache = {"fittedvalues": (y_1_T - temp).T, "resid": temp.T}
        return result

    @property
    def _lagged_param_names(self):
        """
        Returns parameter names (for Gamma and deterministics) for the summary.

        Returns
        -------
        param_names : list of str
            Returns a list of parameter names for the lagged endogenous
            parameters which are called :math:`\\Gamma` in [1]_
            (see chapter 6).
            If present in the model, also names for deterministic terms outside
            the cointegration relation are returned. They name the elements of
            the matrix C in [1]_ (p. 299).

        References
        ----------
        .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series Analysis*. Springer.
        """
        param_names = []

        # 1. Deterministic terms outside cointegration relation
        if "co" in self.deterministic:
            param_names += [f"const.{n}" for n in self.endog_names]

        if self.seasons > 0:
            param_names += [
                f"season{s:d}.{n}"
                for s in range(1, self.seasons)
                for n in self.endog_names
            ]

        if "lo" in self.deterministic:
            param_names += [f"lin_trend.{n}" for n in self.endog_names]

        if self.exog is not None:
            param_names += [
                f"exog{exog_no:d}.{n}"
                for exog_no in range(1, self.exog.shape[1] + 1)
                for n in self.endog_names
            ]

        # 2. lagged endogenous terms
        param_names += [
            f"L{i + 1:d}.{n1}.{n2}"
            for n2 in self.endog_names
            for i in range(self.k_ar_diff)
            for n1 in self.endog_names
        ]

        return param_names

    @property
    def _load_coef_param_names(self):
        """
        Returns parameter names (for alpha) for the summary.

        Returns
        -------
        param_names : list of str
            Returns a list of parameter names for the loading coefficients
            which are called :math:`\\alpha` in [1]_ (see chapter 6).

        References
        ----------
        .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series Analysis*. Springer.
        """
        param_names = []

        if self.coint_rank == 0:
            return None

        # loading coefficients (alpha) # called "ec" in JMulTi, "ECT" in tsDyn,
        param_names += [  # and "_ce" in Stata
            self.load_coef_repr + f"{i + 1:d}.{self.endog_names[j]}"
            for j in range(self.neqs)
            for i in range(self.coint_rank)
        ]

        return param_names

    @property
    def _coint_param_names(self):
        """
        Returns parameter names (for beta and deterministics) for the summary.

        Returns
        -------
        param_names : list of str
            Returns a list of parameter names for the cointegration matrix
            as well as deterministic terms inside the cointegration relation
            (if present in the model).
        """
        # 1. cointegration matrix/vector
        param_names = []

        param_names += [
            ("beta.%d." + self.load_coef_repr + "%d") % (j + 1, i + 1)
            for i in range(self.coint_rank)
            for j in range(self.neqs)
        ]

        # 2. deterministic terms inside cointegration relation
        if "ci" in self.deterministic:
            param_names += [
                "const." + self.load_coef_repr + f"{i + 1:d}"
                for i in range(self.coint_rank)
            ]

        if "li" in self.deterministic:
            param_names += [
                "lin_trend." + self.load_coef_repr + f"{i + 1:d}"
                for i in range(self.coint_rank)
            ]

        if self.exog_coint is not None:
            param_names += [
                f"exog_coint{n + 1:d}.{exog_no}"
                for exog_no in range(1, self.exog_coint.shape[1] + 1)
                for n in range(self.neqs)
            ]

        return param_names


class VECMResults:
    """Class for holding estimation related results of a vector error
    correction model (VECM).

    Parameters
    ----------
    endog : ndarray (neqs x nobs_tot)
        Array of observations.
    exog : ndarray (nobs_tot x #det_terms) or None
        Deterministic terms outside the cointegration relation.
    exog_coint : ndarray (nobs_tot x #det_terms_coint) or None
        Deterministic terms inside the cointegration relation.
    k_ar : int, >= 1
        Lags in the VAR representation. This implies that the number of lags in
        the VEC representation (=lagged differences) equals :math:`k_{ar} - 1`.
    coint_rank : int, 0 <= `coint_rank` <= neqs
        Cointegration rank, equals the rank of the matrix :math:`\\Pi` and the
        number of columns of :math:`\\alpha` and :math:`\\beta`.
    alpha : ndarray (neqs x `coint_rank`)
        Estimate for the parameter :math:`\\alpha` of a VECM.
    beta : ndarray ((neqs + #det. terms inside the coint. relation) x `coint_rank`)
        Estimate for the parameter :math:`\\beta` of a VECM, stacked with the
        coefficients for any deterministic terms inside the cointegration
        relation. Split internally into the `beta` and `det_coef_coint`
        attributes.
    gamma : ndarray (neqs x (neqs*(k_ar-1) + #det. terms outside the coint. relation))
        Array containing the estimates of the :math:`k_{ar}-1` parameter
        matrices :math:`\\Gamma_1, \\dots, \\Gamma_{k_{ar}-1}` of a
        VECM(:math:`k_{ar}-1`), stacked horizontally from left to right and
        followed by the coefficients for any deterministic terms outside the
        cointegration relation. Split internally into the `gamma` and
        `det_coef` attributes.
    sigma_u : ndarray (neqs x neqs)
        Estimate of white noise process covariance matrix :math:`\\Sigma_u`.
    deterministic : {"n", "co", "ci", "lo", "li", "coli", "cili", "colo", "cilo"}, optional
        * ``"n"`` - no deterministic terms
        * ``"co"`` - constant outside the cointegration relation
        * ``"ci"`` - constant within the cointegration relation
        * ``"lo"`` - linear trend outside the cointegration relation
        * ``"li"`` - linear trend within the cointegration relation

        Combinations of these are possible (e.g., ``"cili"`` or ``"colo"`` for
        linear trend with intercept). See the docstring of the
        :class:`VECM`-class for more information.
    seasons : int, optional
        Number of periods in a seasonal cycle. 0 means no seasons.
    first_season : int, optional
        Season of the first observation.
    delta_y_1_T : ndarray, optional
        Auxiliary array for internal computations. It will be calculated if
        not given as parameter.
    y_lag1 : ndarray, optional
        Auxiliary array for internal computations. It will be calculated if
        not given as parameter.
    delta_x : ndarray, optional
        Auxiliary array for internal computations. It will be calculated if
        not given as parameter.
    model : :class:`VECM`
        An instance of the :class:`VECM`-class.
    names : list of str
        Each str in the list represents the name of a variable of the time
        series.
    dates : array_like
        For example a DatetimeIndex of length nobs_tot.

    Attributes
    ----------
    nobs : int
        Number of observations (excluding the presample).
    model : see Parameters
    y_all : see `endog` in Parameters
    exog : see Parameters
    exog_coint : see Parameters
    names : see Parameters
    dates : see Parameters
    neqs : int
        Number of variables in the time series.
    k_ar : see Parameters
    deterministic : see Parameters
    seasons : see Parameters
    first_season : see Parameters
    alpha : see Parameters
    beta : ndarray (neqs x `coint_rank`)
        Estimate for the parameter :math:`\\beta` of a VECM. This is `beta`
        from Parameters with the coefficients for deterministic terms inside
        the cointegration relation split off (see `det_coef_coint`).
    gamma : ndarray (neqs x neqs*(k_ar-1))
        Array containing the estimates of the :math:`k_{ar}-1` parameter
        matrices :math:`\\Gamma_1, \\dots, \\Gamma_{k_{ar}-1}`. This is `gamma`
        from Parameters with the coefficients for deterministic terms outside
        the cointegration relation split off (see `det_coef`).
    sigma_u : see Parameters
    det_coef_coint : ndarray (#(deterministic terms inside the coint. rel.) x `coint_rank`)
        Estimated coefficients for the all deterministic terms inside the
        cointegration relation.
    const_coint : ndarray (1 x `coint_rank`)
        If there is a constant deterministic term inside the cointegration
        relation, then `const_coint` is the first row of `det_coef_coint`.
        Otherwise it's an ndarray of zeros.
    lin_trend_coint : ndarray (1 x `coint_rank`)
        If there is a linear deterministic term inside the cointegration
        relation, then `lin_trend_coint` contains the corresponding estimated
        coefficients. As such it represents the corresponding row of
        `det_coef_coint`. If there is no linear deterministic term inside
        the cointegration relation, then `lin_trend_coint` is an ndarray of
        zeros.
    exog_coint_coefs : ndarray (exog_coint.shape[1] x `coint_rank`) or None
        If deterministic terms inside the cointegration relation are passed via
        the `exog_coint` parameter, then `exog_coint_coefs` contains the
        corresponding estimated coefficients. As such `exog_coint_coefs`
        represents the last rows of `det_coef_coint`.
        If no deterministic terms were passed via the `exog_coint` parameter,
        this attribute is `None`.
    det_coef : ndarray (neqs x #(deterministic terms outside the coint. rel.))
        Estimated coefficients for the all deterministic terms outside the
        cointegration relation.
    const : ndarray (neqs x 1) or (neqs x 0)
        If a constant deterministic term outside the cointegration is specified
        within the deterministic parameter, then `const` is the first column
        of `det_coef`. Otherwise it's an ndarray of size zero.
    seasonal : ndarray (neqs x (seasons - 1)) or (neqs x 0)
        If the `seasons` parameter is > 0, then seasonal contains the
        estimated coefficients corresponding to the seasonal terms. Otherwise
        it's an ndarray of size zero.
    lin_trend : ndarray (neqs x 1) or (neqs x 0)
        If a linear deterministic term outside the cointegration is specified
        within the deterministic parameter, then `lin_trend` contains the
        corresponding estimated coefficients. As such it represents the
        corresponding column of `det_coef`. If there is no linear
        deterministic term outside the cointegration relation, then
        `lin_trend` is an ndarray of size zero.
    exog_coefs : ndarray (neqs x exog.shape[1]) or (neqs x 0)
        If deterministic terms outside the cointegration relation are passed
        via the `exog` parameter, then `exog_coefs` contains the
        corresponding estimated coefficients. As such `exog_coefs` represents
        the last columns of `det_coef`.
        If no deterministic terms were passed via the `exog` parameter, this
        attribute is an ndarray of size zero.
    _delta_y_1_T : see delta_y_1_T in Parameters
    _y_lag1 : see y_lag1 in Parameters
    _delta_x : see delta_x in Parameters
    coint_rank : int
        Cointegration rank, equals the rank of the matrix :math:`\\Pi` and the
        number of columns of :math:`\\alpha` and :math:`\\beta`.
    llf : float
        The model's log-likelihood.
    cov_params_default : ndarray (d x d)
        Covariance matrix of the parameters. The number of rows and columns, d
        (used in the dimension specification of this argument),
        is equal to neqs * (neqs+num_det_coef_coint + neqs*(k_ar-1)+number of
        deterministic dummy variables outside the cointegration relation),
        in the order of
        :math:`vec([\\alpha (\\beta', \\eta'), \\Gamma_1, \\ldots, \\Gamma_{k_{ar}-1}, C])`.
        For
        the case with no deterministic terms this matrix is defined on p. 287
        in [1]_ as :math:`\\Sigma_{co}` and its relationship to the
        ML-estimators can be seen in eq. (7.2.21) on p. 296 in [1]_.
    cov_params_wo_det : ndarray
        Covariance matrix of the parameters
        :math:`\\tilde{\\Pi}, \\tilde{\\Gamma}` where
        :math:`\\tilde{\\Pi} = \\tilde{\\alpha} \\tilde{\\beta'}`.
        Equals `cov_params_default` without the rows and columns related to
        deterministic terms. This matrix is defined as :math:`\\Sigma_{co}` on
        p. 287 in [1]_.
    stderr_params : ndarray (d)
        Array containing the standard errors of :math:`\\Pi`, :math:`\\Gamma`,
        and estimated parameters related to deterministic terms.
    stderr_coint : ndarray (neqs+num_det_coef_coint x `coint_rank`)
        Array containing the standard errors of :math:`\\beta` and estimated
        parameters related to deterministic terms inside the cointegration
        relation.
    stderr_alpha :  ndarray (neqs x `coint_rank`)
        The standard errors of :math:`\\alpha`.
    stderr_beta : ndarray (neqs x `coint_rank`)
        The standard errors of :math:`\\beta`.
    stderr_det_coef_coint : ndarray (num_det_coef_coint x `coint_rank`)
        The standard errors of estimated the parameters related to
        deterministic terms inside the cointegration relation.
    stderr_gamma : ndarray (neqs x neqs*(k_ar-1))
        The standard errors of :math:`\\Gamma_1, \\ldots, \\Gamma_{k_{ar}-1}`.
    stderr_det_coef : ndarray (neqs x det. terms outside the coint. relation)
        The standard errors of estimated the parameters related to
        deterministic terms outside the cointegration relation.
    tvalues_alpha : ndarray (neqs x `coint_rank`)
    tvalues_beta : ndarray (neqs x `coint_rank`)
    tvalues_det_coef_coint : ndarray (num_det_coef_coint x `coint_rank`)
    tvalues_gamma : ndarray (neqs x neqs*(k_ar-1))
    tvalues_det_coef : ndarray (neqs x det. terms outside the coint. relation)
    pvalues_alpha : ndarray (neqs x `coint_rank`)
    pvalues_beta : ndarray (neqs x `coint_rank`)
    pvalues_det_coef_coint : ndarray (num_det_coef_coint x `coint_rank`)
    pvalues_gamma : ndarray (neqs x neqs*(k_ar-1))
    pvalues_det_coef : ndarray (neqs x det. terms outside the coint. relation)
    var_rep : ndarray (k_ar x neqs x neqs)
        KxK parameter matrices :math:`A_i` of the corresponding VAR
        representation. If the return value is assigned to a variable ``A``,
        these matrices can be accessed via ``A[i]`` for
        :math:`i=0, \\ldots, k_{ar}-1`.
    cov_var_repr : ndarray (neqs**2 * k_ar x neqs**2 * k_ar)
        This matrix is called :math:`\\Sigma^{co}_{\\alpha}` on p. 289 in [1]_.
        It is needed e.g., for impulse-response-analysis.
    fittedvalues : ndarray (nobs x neqs)
        The predicted in-sample values of the models' endogenous variables.
    resid : ndarray (nobs x neqs)
        The residuals.

    Notes
    -----
    With pandas data, `fittedvalues` and `resid` are DataFrames with the row
    labels of the data and a column for each variable. The matrices of
    estimates, their standard errors, t-values and p-values, `stderr_coint`,
    `sigma_u` and `cov_var_repr` are DataFrames too. Their rows are the
    equations, named as the variables, and the columns of the loading
    coefficients and cointegration relations are ``"ec1"``, ``"ec2"``, ...
    The other names are those used in `summary`, for example ``"L1.y1"``,
    ``"const"``, ``"season1"``, ``"lin_trend"``, ``"exog1"`` and
    ``"exog_coint1"``. The rows of the matrices of the deterministic terms
    inside the cointegration relation are those terms, and the rows of
    `cov_var_repr` are pairs of a lagged variable and an equation.

    With NumPy data all of these are arrays.

    .. versionchanged:: 0.16.0

       With pandas data, these results are DataFrames. They were arrays. Use
       ``iloc`` to select by position.

    References
    ----------
    .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series Analysis*. Springer.
    """

    def __init__(
        self,
        endog,
        exog,
        exog_coint,
        k_ar,
        coint_rank,
        alpha,
        beta,
        gamma,
        sigma_u,
        deterministic="n",
        seasons=0,
        first_season=0,
        delta_y_1_T=None,
        y_lag1=None,
        delta_x=None,
        model=None,
        names=None,
        dates=None,
    ):
        self.model = model
        self.y_all = endog
        self.exog = exog
        self.exog_coint = exog_coint
        self.names = names
        self.dates = dates
        self.neqs = endog.shape[0]
        self.k_ar = k_ar
        deterministic = string_like(deterministic, "deterministic")
        self.deterministic = deterministic
        self.seasons = seasons
        self.first_season = first_season

        self.coint_rank = coint_rank

        self.alpha = alpha
        self.beta, self.det_coef_coint = np.vsplit(beta, [self.neqs])
        self.gamma, self.det_coef = np.hsplit(gamma, [self.neqs * (self.k_ar - 1)])

        if "ci" in deterministic:
            self.const_coint = self.det_coef_coint[:1, :]
        else:
            self.const_coint = np.zeros(coint_rank).reshape((1, -1))
        if "li" in deterministic:
            start = 1 if "ci" in deterministic else 0
            self.lin_trend_coint = self.det_coef_coint[start : start + 1, :]
        else:
            self.lin_trend_coint = np.zeros(coint_rank).reshape(1, -1)
        if self.exog_coint is not None:
            start = ("ci" in deterministic) + ("li" in deterministic)
            self.exog_coint_coefs = self.det_coef_coint[start:, :]
        else:
            self.exog_coint_coefs = None

        split_const_season = 1 if "co" in deterministic else 0
        split_season_lin = split_const_season + ((seasons - 1) if seasons else 0)
        if "lo" in deterministic:
            split_lin_exog = split_season_lin + 1
        else:
            split_lin_exog = split_season_lin
        self.const, self.seasonal, self.lin_trend, self.exog_coefs = np.hsplit(
            self.det_coef,
            [split_const_season, split_season_lin, split_lin_exog],
        )

        self.sigma_u = sigma_u

        if y_lag1 is not None and delta_x is not None and delta_y_1_T is not None:
            self._delta_y_1_T = delta_y_1_T
            self._y_lag1 = y_lag1
            self._delta_x = delta_x
        else:
            (
                _y_1_T,
                self._delta_y_1_T,
                self._y_lag1,
                self._delta_x,
            ) = _endog_matrices(
                endog,
                self.exog,
                self.exog_coint,
                k_ar - 1,
                deterministic,
                seasons,
                first_season,
            )
        self.nobs = self._y_lag1.shape[1]

    def _axis_names(self):
        """Names of the axes of the matrices that VECMResultsWrapper labels"""
        eq = list(self.names)
        coint_det = ["const"] if "ci" in self.deterministic else []
        if "li" in self.deterministic:
            coint_det.append("lin_trend")
        exog_coint = []
        if self.exog_coint is not None:
            k_exog_coint = self.det_coef_coint.shape[0] - len(coint_det)
            exog_coint = [f"exog_coint{i + 1}" for i in range(k_exog_coint)]
        coint_det += exog_coint

        const = ["const"] if "co" in self.deterministic else []
        season = [f"season{i}" for i in range(1, self.seasons)]
        lin_trend = ["lin_trend"] if "lo" in self.deterministic else []
        exog = []
        if self.exog is not None:
            exog = [f"exog{i + 1}" for i in range(self.exog_coefs.shape[1])]
        lags = [f"L{i + 1}.{name}" for i in range(self.k_ar) for name in eq]
        # the rank is at most neqs, also if coint_rank is larger
        rank = self.alpha.shape[1]
        ec = [f"{self.model.load_coef_repr}{i + 1}" for i in range(rank)]
        return {
            "eq": eq,
            "ec": ec,
            "coint_det": coint_det,
            "exog_coint": exog_coint,
            "eq_coint_det": eq + coint_det,
            # const_coint and lin_trend_coint are zeros without these terms
            "const_coint": ["const"],
            "lin_trend_coint": ["lin_trend"],
            "det": const + season + lin_trend + exog,
            "const": const,
            "season": season,
            "lin_trend": lin_trend,
            "exog": exog,
            "gamma": lags[: self.neqs * (self.k_ar - 1)],
            "var_coefs": pd.MultiIndex.from_product((lags, eq)),
        }

    @cache_readonly
    def llf(self):  # Lutkepohl p. 295 (7.2.20)
        """Compute the VECM's loglikelihood"""
        K = self.neqs
        T = self.nobs
        # The determinant of the fitted innovation covariance is the product
        # of the squared residual singular values divided by T**K. Evaluate
        # it in log space, without forming an ill-conditioned covariance or
        # subtracting canonical roots close to one.
        singular_values = svd(self.resid, compute_uv=False)
        logdet = 2 * np.log(singular_values).sum() - K * np.log(T)
        return -T * (K * (np.log(2 * np.pi) + 1) + logdet) / 2

    @cache_readonly
    def _cov_sigma(self):
        sigma_u = self.sigma_u
        d = duplication_matrix(self.neqs)
        d_K_plus = np.linalg.pinv(d)
        # compare p. 93, 297 Lutkepohl (2005)
        return 2 * (d_K_plus @ np.kron(sigma_u, sigma_u) @ d_K_plus.T)

    @cache_readonly
    def cov_params_default(self):  # p.296 (7.2.21)
        # Sigma_co described on p. 287
        beta = self.beta
        if self.det_coef_coint.size > 0:
            beta = vstack((beta, self.det_coef_coint))
        dt = self.deterministic
        num_det = ("co" in dt) + ("lo" in dt)
        num_det += (self.seasons - 1) if self.seasons else 0
        if self.exog is not None:
            num_det += self.exog.shape[1]
        b_id = scipy.linalg.block_diag(
            beta, np.identity(self.neqs * (self.k_ar - 1) + num_det)
        )

        y_lag1 = self._y_lag1
        b_y = beta.T.dot(y_lag1)
        omega11 = b_y.dot(b_y.T)
        omega12 = b_y.dot(self._delta_x.T)
        omega21 = omega12.T
        omega22 = self._delta_x.dot(self._delta_x.T)
        omega = np.block([[omega11, omega12], [omega21, omega22]])

        mat1 = b_id.dot(inv(omega)).dot(b_id.T)
        return np.kron(mat1, self.sigma_u)

    @cache_readonly
    def cov_params_wo_det(self):
        # rows & cols to be dropped (related to deterministic terms inside the
        # cointegration relation)
        start_i = self.neqs**2  # first elements belong to alpha @ beta.T
        end_i = start_i + self.neqs * self.det_coef_coint.shape[0]
        to_drop_i = np.arange(start_i, end_i)

        # rows & cols to be dropped (related to deterministic terms outside of
        # the cointegration relation)
        cov = self.cov_params_default
        cov_size = len(cov)
        to_drop_o = np.arange(cov_size - self.det_coef.size, cov_size)

        to_drop = np.union1d(to_drop_i, to_drop_o)

        mask = np.ones(cov.shape, dtype=bool)
        mask[to_drop] = False
        mask[:, to_drop] = False
        cov_size_new = mask.sum(axis=0)[0]
        return cov[mask].reshape((cov_size_new, cov_size_new))

    # standard errors:
    @cache_readonly
    def stderr_params(self):
        return np.sqrt(np.diag(self.cov_params_default))

    @cache_readonly
    def stderr_coint(self):
        """
        Standard errors of beta and deterministic terms inside the
        cointegration relation.

        Returns
        -------
        ndarray
            Standard errors of beta and deterministic terms

        Notes
        -----
        .. versionchanged:: 0.16.0

           With a cointegration rank of 2 or more, the standard errors were
           assigned to the wrong elements of beta and of the deterministic
           terms if two or more rows are estimated. The t-values, p-values and
           confidence intervals of these elements were wrong as well.

        See p. 297 in [1]_. Using the rule

        .. math::

           vec(B R) = (B' \\otimes I) vec(R)

        for two matrices B and R which are compatible for multiplication.
        This is rule (3) on p. 662 in [1]_.

        References
        ----------
        .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series Analysis*. Springer.
        """
        r = self.coint_rank
        _, r1 = _r_matrices(self._delta_y_1_T, self._y_lag1, self._delta_x)
        r12 = r1[r:]
        if r12.size == 0:
            return np.zeros((r, r))
        mat1 = inv(r12.dot(r12.T))
        mat1 = np.kron(mat1.T, np.identity(r))
        det = self.det_coef_coint.shape[0]
        mat2 = np.kron(
            np.identity(self.neqs - r + det),
            inv(self.alpha.T @ inv(self.sigma_u) @ self.alpha),
        )
        first_rows = np.zeros((r, r))
        last_rows_1d = np.sqrt(np.diag(mat1.dot(mat2)))
        # the relations vary fastest in the Kronecker products, so the diagonal
        # runs along the rows of beta
        last_rows = last_rows_1d.reshape((self.neqs - r + det, r))
        return vstack((first_rows, last_rows))

    @cache_readonly
    def stderr_alpha(self):
        ret_1dim = self.stderr_params[: self.alpha.size]
        return ret_1dim.reshape(self.alpha.shape, order="F")

    @cache_readonly
    def stderr_beta(self):
        ret_1dim = self.stderr_coint[: self.beta.shape[0]]
        return ret_1dim.reshape(self.beta.shape, order="F")

    @cache_readonly
    def stderr_det_coef_coint(self):
        if self.det_coef_coint.size == 0:
            return self.det_coef_coint  # 0-size array
        ret_1dim = self.stderr_coint[self.beta.shape[0] :]
        return ret_1dim.reshape(self.det_coef_coint.shape, order="F")

    @cache_readonly
    def stderr_gamma(self):
        start = self.alpha.shape[0] * (
            self.beta.shape[0] + self.det_coef_coint.shape[0]
        )
        ret_1dim = self.stderr_params[start : start + self.gamma.size]
        return ret_1dim.reshape(self.gamma.shape, order="F")

    @cache_readonly
    def stderr_det_coef(self):
        if self.det_coef.size == 0:
            return self.det_coef  # 0-size array
        ret1_1dim = self.stderr_params[-self.det_coef.size :]
        return ret1_1dim.reshape(self.det_coef.shape, order="F")

    # t-values:
    @cache_readonly
    def tvalues_alpha(self):
        return self.alpha / self.stderr_alpha

    @cache_readonly
    def tvalues_beta(self):
        r = self.coint_rank
        first_rows = np.zeros((r, r))
        last_rows = self.beta[r:] / self.stderr_beta[r:]
        return vstack((first_rows, last_rows))

    @cache_readonly
    def tvalues_det_coef_coint(self):
        if self.det_coef_coint.size == 0:
            return self.det_coef_coint  # 0-size array
        return self.det_coef_coint / self.stderr_det_coef_coint

    @cache_readonly
    def tvalues_gamma(self):
        return self.gamma / self.stderr_gamma

    @cache_readonly
    def tvalues_det_coef(self):
        if self.det_coef.size == 0:
            return self.det_coef  # 0-size array
        return self.det_coef / self.stderr_det_coef

    # p-values:
    @cache_readonly
    def pvalues_alpha(self):
        return 2 * scipy.stats.norm.sf(abs(self.tvalues_alpha))

    @cache_readonly
    def pvalues_beta(self):
        first_rows = np.zeros((self.coint_rank, self.coint_rank))
        tval_last = self.tvalues_beta[self.coint_rank :]
        last_rows = 2 * scipy.stats.norm.sf(abs(tval_last))  # student-t
        return vstack((first_rows, last_rows))

    @cache_readonly
    def pvalues_det_coef_coint(self):
        if self.det_coef_coint.size == 0:
            return self.det_coef_coint  # 0-size array
        return 2 * scipy.stats.norm.sf(abs(self.tvalues_det_coef_coint))

    @cache_readonly
    def pvalues_gamma(self):
        return 2 * scipy.stats.norm.sf(abs(self.tvalues_gamma))

    @cache_readonly
    def pvalues_det_coef(self):
        if self.det_coef.size == 0:
            return self.det_coef  # 0-size array
        return 2 * scipy.stats.norm.sf(abs(self.tvalues_det_coef))

    # confidence intervals
    def _make_conf_int(self, est, stderr, alpha):
        struct_arr = np.zeros(est.shape, dtype=[("lower", float), ("upper", float)])
        struct_arr["lower"] = est - scipy.stats.norm.ppf(1 - alpha / 2) * stderr
        struct_arr["upper"] = est + scipy.stats.norm.ppf(1 - alpha / 2) * stderr
        return struct_arr

    def conf_int_alpha(self, alpha=0.05):
        """
        Confidence intervals of the loading coefficients alpha.

        Parameters
        ----------
        alpha : float, optional
            Significance level, 0 < `alpha` < 1. The intervals are the
            estimates plus and minus ``norm.ppf(1 - alpha / 2)`` standard
            errors.

        Returns
        -------
        ndarray (neqs x `coint_rank`)
            A structured array with the fields ``"lower"`` and ``"upper"``.
        """
        return self._make_conf_int(self.alpha, self.stderr_alpha, alpha)

    def conf_int_beta(self, alpha=0.05):
        """
        Confidence intervals of the cointegration matrix beta.

        Parameters
        ----------
        alpha : float, optional
            Significance level, 0 < `alpha` < 1.

        Returns
        -------
        ndarray (neqs x `coint_rank`)
            A structured array with the fields ``"lower"`` and ``"upper"``.
            The first `coint_rank` rows are normalized to the identity and
            have intervals of width zero.
        """
        return self._make_conf_int(self.beta, self.stderr_beta, alpha)

    def conf_int_det_coef_coint(self, alpha=0.05):
        """
        Confidence intervals of the deterministic terms inside the relation.

        Parameters
        ----------
        alpha : float, optional
            Significance level, 0 < `alpha` < 1.

        Returns
        -------
        ndarray (#det. terms inside the coint. relation x `coint_rank`)
            A structured array with the fields ``"lower"`` and ``"upper"``,
            with no rows if the model has no such terms.
        """
        return self._make_conf_int(
            self.det_coef_coint, self.stderr_det_coef_coint, alpha
        )

    def conf_int_gamma(self, alpha=0.05):
        """
        Confidence intervals of the short-run parameters Gamma.

        Parameters
        ----------
        alpha : float, optional
            Significance level, 0 < `alpha` < 1.

        Returns
        -------
        ndarray (neqs x neqs*(k_ar-1))
            A structured array with the fields ``"lower"`` and ``"upper"``.
        """
        return self._make_conf_int(self.gamma, self.stderr_gamma, alpha)

    def conf_int_det_coef(self, alpha=0.05):
        """
        Confidence intervals of the deterministic terms outside the relation.

        Parameters
        ----------
        alpha : float, optional
            Significance level, 0 < `alpha` < 1.

        Returns
        -------
        ndarray (neqs x #det. terms outside the coint. relation)
            A structured array with the fields ``"lower"`` and ``"upper"``,
            with no columns if the model has no such terms.
        """
        return self._make_conf_int(self.det_coef, self.stderr_det_coef, alpha)

    @cache_readonly
    def var_rep(self):
        pi = self.alpha.dot(self.beta.T)
        gamma = self.gamma
        K = self.neqs
        A = np.zeros((self.k_ar, K, K))
        A[0] = pi + np.identity(K)
        if self.gamma.size > 0:
            A[0] += gamma[:, :K]
            A[self.k_ar - 1] = -gamma[:, K * (self.k_ar - 2) :]
            for i in range(1, self.k_ar - 1):
                A[i] = gamma[:, K * i : K * (i + 1)] - gamma[:, K * (i - 1) : K * i]
        return A

    @cache_readonly
    def cov_var_repr(self):
        """
        Gives the covariance matrix of the corresponding VAR-representation.

        More precisely, the covariance matrix of the vector consisting of the
        columns of the corresponding VAR coefficient matrices (i.e.
        vec(self.var_rep)).

        Returns
        -------
        cov : ndarray (neqs**2 * k_ar x neqs**2 * k_ar)
        """
        # This implementation is using the fact that for a random variable x
        # with covariance matrix Sigma_x the following holds:
        # B @ x with B being a suitably sized matrix has the covariance matrix
        # B @ Sigma_x @ B.T. The arrays called vecm_var_transformation and
        # self.cov_params_wo_det in the code play the roles of B and Sigma_x
        # respectively. The elements of the random variable x are the elements
        # of the estimated matrices Pi (alpha @ beta.T) and Gamma.
        # Alternatively the following code (commented out) would yield the same
        # result (following p. 289 in Lutkepohl):
        # K, p = self.neqs, self.k_ar
        # w = np.identity(K * p)
        # w[np.arange(K, len(w)), np.arange(K, len(w))] *= (-1)
        # w[np.arange(K, len(w)), np.arange(len(w)-K)] = 1
        #
        # w_eye = np.kron(w, np.identity(K))
        #
        # return w_eye.T @ self.cov_params_default @ w_eye

        if self.k_ar - 1 == 0:
            return self.cov_params_wo_det

        vecm_var_transformation = np.zeros(
            (self.neqs**2 * self.k_ar, self.neqs**2 * self.k_ar)
        )
        eye = np.identity(self.neqs**2)
        # for A_1:
        vecm_var_transformation[: self.neqs**2, : 2 * self.neqs**2] = hstack((eye, eye))
        # for A_i, where i = 2, ..., k_ar-1
        for i in range(2, self.k_ar):
            start_row = self.neqs**2 + (i - 2) * self.neqs**2
            start_col = self.neqs**2 + (i - 2) * self.neqs**2
            vecm_var_transformation[
                start_row : start_row + self.neqs**2,
                start_col : start_col + 2 * self.neqs**2,
            ] = hstack((-eye, eye))
        # for A_p:
        vecm_var_transformation[-self.neqs**2 :, -self.neqs**2 :] = -eye
        vvt = vecm_var_transformation
        return vvt @ self.cov_params_wo_det @ vvt.T

    def ma_rep(self, maxn=10):
        """
        Compute the MA coefficient matrices of the VAR representation.

        Parameters
        ----------
        maxn : int, optional
            Number of coefficient matrices to compute after the identity.

        Returns
        -------
        ndarray (maxn + 1 x neqs x neqs)
            The matrices :math:`\\Phi_0 = I, \\Phi_1, \\ldots, \\Phi_{maxn}`.
        """
        return ma_rep(self.var_rep, maxn)

    @cache_readonly
    def _chol_sigma_u(self):
        return np.linalg.cholesky(self.sigma_u)

    def orth_ma_rep(self, maxn=10, P=None):
        """Compute orthogonalized MA coefficient matrices.

        For this purpose a matrix  P is used which fulfills
        :math:`\\Sigma_u = PP^\\prime`. P defaults to the Cholesky
        decomposition of :math:`\\Sigma_u`

        Parameters
        ----------
        maxn : int, optional
            Number of coefficient matrices to compute
        P : ndarray (neqs x neqs), optional
            Matrix such that :math:`\\Sigma_u = PP'`. Defaults to Cholesky
            decomposition.

        Returns
        -------
        coefs : ndarray (maxn + 1 x neqs x neqs)
        """
        return orth_ma_rep(self, maxn, P)

    def _match_forecast_terms(self, steps, exog_fc, exog_coint_fc):
        """
        Match the labels of the future deterministic terms of predict

        The rows of a DataFrame are matched to the forecast index and its
        columns to the columns of the terms in the sample.
        """
        model = self.model
        if model is None:
            return exog_fc, exog_coint_fc
        if self.exog is not None:
            exog_fc = model._match_new_exog(
                exog_fc, steps, "exog_fc", self.exog.shape[1]
            )
        names = getattr(model, "_exog_coint_names", None)
        if names is not None and np.shape(exog_coint_fc)[1:] == (len(names),):
            exog_coint_fc = match_by_labels(
                exog_coint_fc,
                names=["exog_coint_fc"],
                reference=names,
                reference_name="the columns of exog_coint",
                axis=1,
            ).arrays[0]
        exog_coint_fc = model._match_new_exog(
            exog_coint_fc, steps - 1, "exog_coint_fc"
        )
        return exog_fc, exog_coint_fc

    def predict(self, steps=5, alpha=None, exog_fc=None, exog_coint_fc=None):
        """
        Calculate future values of the time series.

        Parameters
        ----------
        steps : int, optional
            Prediction horizon.
        alpha : float or None, optional
            If None, compute point forecast only. If float, compute
            confidence intervals too. In this case the argument (which must
            satisfy 0 < `alpha` < 1) is the significance level, so that
            ``alpha=0.05`` gives 95% intervals.
        exog_fc : ndarray (steps x self.exog.shape[1]), optional
            If self.exog is not None, then information about the future values
            of exog have to be passed via this parameter. The ndarray may be
            larger in it's first dimension. In this case only the first steps
            rows will be considered.
        exog_coint_fc : ndarray (steps - 1 x self.exog_coint.shape[1]), optional
            If self.exog_coint is not None, then information about the future
            values of exog_coint have to be passed via this parameter. The
            terms inside the cointegration relation enter lagged once, so the
            forecast of the first period uses the last row of exog_coint and
            only ``steps - 1`` future values are needed. The ndarray may be
            larger in it's first dimension. In this case only the first
            ``steps - 1`` rows will be considered. A 1-d array is a single
            term.

            .. deprecated:: 0.16.0

               A Series or DataFrame `exog_fc` or `exog_coint_fc` is paired
               with the forecast periods and the terms by position, with a
               ``LabelMatchingWarning`` where matching by label would change
               the result. After statsmodels 0.18 is released, the rows and
               columns are matched by label, as they are now with the option
               ``future.match_labels`` (see :ref:`labelled_inputs`).

        Returns
        -------
        forecast : ndarray (steps x neqs) or ForecastInterval
            In case of a point forecast: each row of the returned ndarray
            represents the forecast of the neqs variables for a specific
            period. The first row (index [0]) is the forecast for the next
            period, the last row (index [steps-1]) is the steps-periods-ahead-
            forecast. If `alpha` is not None, a
            :class:`~statsmodels.tsa.vector_ar.hypothesis_test_results.ForecastInterval`
            with the point forecast and the lower and upper bounds, each an
            ndarray (steps x neqs).
        """
        exog_fc, exog_coint_fc = self._match_forecast_terms(
            steps, exog_fc, exog_coint_fc
        )
        exog_fc = array_like(exog_fc, "exog_fc", dtype=np.floating, optional=True)
        exog_coint_fc = array_like(
            exog_coint_fc, "exog_coint_fc", dtype=np.floating, optional=True
        )
        if self.exog is not None and exog_fc is None:
            raise ValueError(
                "exog_fc is None: Please pass the future values "
                "of the VECM's exog terms via the exog_fc "
                "argument!"
            )
        if self.exog is None and exog_fc is not None:
            raise ValueError(
                "This VECMResult-instance's exog attribute is "
                "None. Please do not pass a non-None value as the "
                "method's exog_fc-argument."
            )
        if exog_fc is not None and exog_fc.shape[0] < steps:
            raise ValueError(
                "The argument exog_fc must have at least steps "
                "elements in its first dimension"
            )

        if self.exog_coint is not None and exog_coint_fc is None:
            raise ValueError(
                "exog_coint_fc is None: Please pass the future "
                "values of the VECM's exog_coint terms via the "
                "exog_coint_fc argument!"
            )
        if self.exog_coint is None and exog_coint_fc is not None:
            raise ValueError(
                "This VECMResult-instance's exog_coint attribute "
                "is None. Please do not pass a non-None value as "
                "the method's exog_coint_fc-argument."
            )
        if exog_coint_fc is not None and exog_coint_fc.shape[0] < steps - 1:
            raise ValueError(
                "The argument exog_coint_fc must have at least "
                "steps - 1 elements in its first dimension"
            )

        last_observations = self.y_all.T[-self.k_ar :]
        exog = []
        trend_coefs = []

        # adding deterministic terms outside cointegration relation
        exog_const = np.ones(steps)
        nobs_tot = self.nobs + self.k_ar
        if self.const.size > 0:
            exog.append(exog_const)
            trend_coefs.append(self.const.T)

        if self.seasons > 0:
            first_future_season = (self.first_season + nobs_tot) % self.seasons
            exog_seasonal = seasonal_dummies(
                self.seasons, steps, first_future_season, True
            )
            exog.append(exog_seasonal)
            trend_coefs.append(self.seasonal.T)

        exog_lin_trend = _linear_trend(self.nobs, self.k_ar)
        exog_lin_trend = exog_lin_trend[-1] + 1 + np.arange(steps)
        if self.lin_trend.size > 0:
            exog.append(exog_lin_trend)
            trend_coefs.append(self.lin_trend.T)

        if exog_fc is not None:
            exog.append(exog_fc[:steps])
            trend_coefs.append(self.exog_coefs.T)

        # adding deterministic terms inside cointegration relation
        if "ci" in self.deterministic:
            exog.append(exog_const)
            trend_coefs.append(self.alpha.dot(self.const_coint.T).T)
        exog_lin_trend_coint = _linear_trend(self.nobs, self.k_ar, coint=True)
        exog_lin_trend_coint = exog_lin_trend_coint[-1] + 1 + np.arange(steps)
        if "li" in self.deterministic:
            exog.append(exog_lin_trend_coint)
            trend_coefs.append(self.alpha.dot(self.lin_trend_coint.T).T)

        if exog_coint_fc is not None:
            if exog_coint_fc.ndim == 1:
                exog_coint_fc = exog_coint_fc[:, None]  # make 2-D
            exog_coint_fc = np.vstack(
                (self.exog_coint[-1:], exog_coint_fc[: steps - 1])
            )
            exog.append(exog_coint_fc)
            trend_coefs.append(self.alpha.dot(self.exog_coint_coefs.T).T)

        # glueing all deterministics together
        exog = np.column_stack(exog) if exog != [] else None
        if trend_coefs != []:
            trend_coefs = np.vstack(trend_coefs)
        else:
            trend_coefs = None

        # call the forecasting function of the VAR-module
        if alpha is not None:
            return forecast_interval(
                last_observations,
                self.var_rep,
                trend_coefs,
                self.sigma_u,
                steps,
                alpha=alpha,
                exog=exog,
            )
        else:
            return forecast(last_observations, self.var_rep, trend_coefs, steps, exog)

    def plot_forecast(self, steps, alpha=0.05, plot_conf_int=True, n_last_obs=None):
        """
        Plot the forecast.

        Parameters
        ----------
        steps : int
            Prediction horizon.
        alpha : float, 0 < `alpha` < 1, optional
            The significance level of the confidence intervals, so that
            ``alpha=0.05`` gives 95% intervals.
        plot_conf_int : bool, optional
            If True, plot bounds of confidence intervals.
        n_last_obs : int or None, optional
            If int, restrict plotted history to n_last_obs observations.
            If None, include the whole history in the plot.

        Returns
        -------
        Figure
            The figure that contains the plot.
        """
        mid, lower, upper = self.predict(steps, alpha=alpha)

        y = self.y_all.T
        y = y[self.k_ar :] if n_last_obs is None else y[-n_last_obs:]
        fig = plot.plot_var_forc(
            y,
            mid,
            lower,
            upper,
            names=self.names,
            plot_stderr=plot_conf_int,
            legend_options={"loc": "lower left"},
        )
        return fig

    def test_granger_causality(self, caused, causing=None, signif=0.05):
        r"""
        Test for Granger-causality.

        The concept of Granger-causality is described in chapter 7.6.3 of [1]_.
        Test |H0|: "The variables in `causing` do not Granger-cause those in
        `caused`" against  |H1|: "`causing` is Granger-causal for
        `caused`".

        Parameters
        ----------
        caused : int or str or sequence of int or str
            If int or str, test whether the variable specified via this index
            (int) or name (str) is Granger-caused by the variable(s) specified
            by `causing`.
            If a sequence of int or str, test whether the corresponding
            variables are Granger-caused by the variable(s) specified
            by `causing`.

            .. versionchanged:: 0.16.0

               A 0-d integer array is an index, as an int is, in `caused`
               and `causing`. It raised a TypeError. A bool in `caused` or a
               NumPy bool raises a TypeError.

            .. deprecated:: 0.16.0

               True and False in `causing`, which are the variables with
               index 1 and 0, emit a ``FutureWarning`` and will raise a
               ``TypeError`` in statsmodels 0.18.
        causing : int or str or sequence of int or str or None, optional
            If int or str, test whether the variable specified via this index
            (int) or name (str) is Granger-causing the variable(s) specified by
            `caused`.
            If a sequence of int or str, test whether the corresponding
            variables are Granger-causing the variable(s) specified by
            `caused`.
            If `None`, `causing` is assumed to be the complement of
            `caused` (the remaining variables of the system).
        signif : float, 0 < `signif` < 1, optional
            Significance level for computing critical values for test,
            defaulting to standard 0.05 level.

        Returns
        -------
        results : :class:`statsmodels.tsa.vector_ar.hypothesis_test_results.CausalityTestResults`

        References
        ----------
        .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series Analysis*. Springer.

        .. |H0| replace:: H\ :sub:`0`

        .. |H1| replace:: H\ :sub:`1`
        """
        if not (0 < signif < 1):
            raise ValueError("signif has to be between 0 and 1")

        # A variable is a name or an index (strict)
        if isinstance(caused, str) or is_int_like(caused, strict=True):
            caused = [caused]
        if not np.iterable(caused) or not all(
            isinstance(c, str) or is_int_like(c, strict=True) for c in caused
        ):
            raise TypeError(
                "caused has to be of type string or int (or a "
                "sequence of these types)."
            )
        caused = [
            self.names[int(c)] if is_int_like(c, strict=True) else c for c in caused
        ]
        caused_ind = [get_index(self.names, c) for c in caused]

        if causing is not None:

            causing = _causing_bool_to_int(causing)
            if isinstance(causing, str) or is_int_like(causing, strict=True):
                causing = [causing]
            if not np.iterable(causing) or not all(
                isinstance(c, str) or is_int_like(c, strict=True) for c in causing
            ):
                raise TypeError(
                    "causing has to be of type string or int (or "
                    "a sequence of these types) or None."
                )
            causing = [
                self.names[int(c)] if is_int_like(c, strict=True) else c
                for c in causing
            ]
            causing_ind = [get_index(self.names, c) for c in causing]

        if causing is None:
            causing_ind = [i for i in range(self.neqs) if i not in caused_ind]
            causing = [self.names[c] for c in causing_ind]

        y, k, t, p = self.y_all, self.neqs, self.nobs - 1, self.k_ar + 1
        exog = _deterministic_to_exog(
            self.deterministic,
            self.seasons,
            nobs_tot=self.nobs + self.k_ar,
            first_season=self.first_season,
            seasons_centered=True,
            exog=self.exog,
            exog_coint=self.exog_coint,
        )
        var_results = VAR(y.T, exog).fit(maxlags=p, trend="n")

        # num_restr is called N in Lutkepohl
        num_restr = len(causing) * len(caused) * (p - 1)
        num_det_terms = _num_det_vars(self.deterministic, self.seasons)
        if self.exog is not None:
            num_det_terms += self.exog.shape[1]
        if self.exog_coint is not None:
            num_det_terms += self.exog_coint.shape[1]

        # Make restriction matrix
        C = np.zeros((num_restr, k * num_det_terms + k**2 * (p - 1)), dtype=float)
        cols_det = k * num_det_terms
        row = 0
        for j in range(p - 1):
            for ing_ind in causing_ind:
                for ed_ind in caused_ind:
                    C[row, cols_det + ed_ind + k * ing_ind + k**2 * j] = 1
                    row += 1
        Ca = np.dot(C, vec(var_results.params[:-k].T))

        x_min_p_components = []
        if exog is not None:
            x_min_p_components.append(exog[-t:].T)

        x_min_p = np.zeros((k * p, t))
        for i in range(p - 1):  # fll first k * k_ar rows of x_min_p
            x_min_p[i * k : (i + 1) * k, :] = y[:, p - 1 - i : -1 - i] - y[:, :-p]
        x_min_p[-k:, :] = y[:, :-p]  # fill last rows of x_min_p
        x_min_p_components.append(x_min_p)

        x_min_p = np.vstack(x_min_p_components)
        x_x = np.dot(x_min_p, x_min_p.T)  # k*k_ar x k*k_ar
        x_x_11 = inv(x_x)[
            : k * (p - 1) + num_det_terms, : k * (p - 1) + num_det_terms
        ]  # k*(k_ar-1) x k*(k_ar-1)
        # For VAR-models with parameter restrictions the denominator in the
        # calculation of sigma_u is nobs and not (nobs-k*k_ar-num_det_terms).
        # Testing for Granger-causality means testing for restricted
        # parameters, thus the former of the two denominators is used. As
        # Lutkepohl states, both variants of the estimated sigma_u are
        # possible. (see Lutkepohl, p.198)
        # The choice of the denominator T has also the advantage of getting the
        # same results as the reference software JMulTi.
        sigma_u = var_results.sigma_u * (t - k * p - num_det_terms) / t
        sig_alpha_min_p = t * np.kron(x_x_11, sigma_u)  # k**2*(p-1)xk**2*(p-1)
        middle = inv(C @ sig_alpha_min_p @ C.T)

        wald_statistic = t * (Ca.T @ middle @ Ca)
        f_statistic = wald_statistic / num_restr
        df = (num_restr, k * var_results.df_resid)
        f_distribution = scipy.stats.f(*df)

        pvalue = f_distribution.sf(f_statistic)
        crit_value = f_distribution.ppf(1 - signif)
        return CausalityTestResults(
            causing,
            caused,
            f_statistic,
            crit_value,
            pvalue,
            df,
            signif,
            test="granger",
            method="f",
        )

    def test_inst_causality(self, causing, signif=0.05):
        r"""
        Test for instantaneous causality.

        The concept of instantaneous causality is described in chapters 3.6.3
        and 7.6.4 of [1]_. Test |H0|: "No instantaneous causality between the
        variables in `caused` and those in `causing`" against |H1|:
        "Instantaneous causality between `caused` and `causing` exists".
        Note that instantaneous causality is a symmetric relation
        (i.e., if `causing` is "instantaneously causing" `caused`, then also
        `caused` is "instantaneously causing" `causing`), thus the naming of
        the parameters (which is chosen to be in accordance with
        :meth:`test_granger_causality()`) may be misleading.

        Parameters
        ----------
        causing : int or str or sequence of int or str
            If int or str, test whether the corresponding variable is causing
            the variable(s) specified in caused.
            If sequence of int or str, test whether the corresponding variables
            are causing the variable(s) specified in caused.

            .. versionchanged:: 0.16.0

               A 0-d integer array is an index, as an int is. It raised a
               TypeError. A bool is not an index and raises a TypeError:
               True was the variable with index 1.
        signif : float, 0 < `signif` < 1, optional
            Significance level for computing critical values for test,
            defaulting to standard 0.05 level.

        Returns
        -------
        results : :class:`statsmodels.tsa.vector_ar.hypothesis_test_results.CausalityTestResults`

        Notes
        -----
        This method is not returning the same result as `JMulTi`. This is
        because the test is based on a VAR(k_ar) model in `statsmodels` (in
        accordance to pp. 104, 320-321 in [1]_) whereas `JMulTi` seems to be
        using a VAR(k_ar+1) model. Reducing the lag order by one in `JMulTi`
        leads to equal results in `statsmodels` and `JMulTi`.

        References
        ----------
        .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series Analysis*. Springer.

        .. |H0| replace:: H\ :sub:`0`

        .. |H1| replace:: H\ :sub:`1`
        """
        # A variable is a name or an index (strict)
        if isinstance(causing, str) or is_int_like(causing, strict=True):
            causing = [causing]
        if not np.iterable(causing) or not all(
            isinstance(c, str) or is_int_like(c, strict=True) for c in causing
        ):
            raise TypeError(
                "causing has to be of type string or int (or a sequence of "
                "these types)."
            )
        # pass the names, which also covers integer indices of numpy types
        causing = [
            self.names[int(c)] if is_int_like(c, strict=True) else c for c in causing
        ]

        exog = _deterministic_to_exog(
            self.deterministic,
            self.seasons,
            nobs_tot=self.nobs + self.k_ar,
            first_season=self.first_season,
            seasons_centered=True,
            exog=self.exog,
            exog_coint=self.exog_coint,
        )

        # Note: JMulTi seems to be using k_ar+1 instead of k_ar
        p = self.k_ar
        # fit with trend "n" because all trend information is already in exog
        var_results = VAR(self.y_all.T, exog).fit(maxlags=p, trend="n")
        var_results._results.names = self.names
        return var_results.test_inst_causality(causing=causing, signif=signif)

    def irf(self, periods=10):
        """
        Analyze the impulse responses of the VAR representation.

        Parameters
        ----------
        periods : int, optional
            Number of periods after the impulse.

        Returns
        -------
        :class:`statsmodels.tsa.vector_ar.irf.IRAnalysis`
            The impulse responses, with `irfs` from :meth:`ma_rep` and
            `orth_irfs` from :meth:`orth_ma_rep`.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The simulated error bands and ``plot_cum_effects`` are available.
           They raised an AttributeError. See :meth:`irf_resim` for the
           simulation.
        """
        return irf.IRAnalysis(self, periods=periods, vecm=True)

    def irf_errband_mc(
        self,
        orth=False,
        repl=1000,
        steps=10,
        signif=0.05,
        rng=None,
        burn=100,
        cum=False,
    ):
        """
        Compute Monte Carlo error bands of the impulse responses.

        .. versionadded:: 0.16.0

        Parameters
        ----------
        orth : bool, optional
            Compute the bands of the orthogonalized responses. The default is
            False.
        repl : int, optional
            Number of Monte Carlo replications. The default is 1000.
        steps : int, optional
            Number of periods after the impulse. The default is 10.
        signif : float, optional
            Significance level of the bands, between 0 and 1. The default is
            0.05, giving 95% bands.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            Source of random numbers used for the Monte Carlo
            replications. If `rng` is None, a new ``Generator`` is
            created using fresh entropy from the operating system. If
            `rng` is an int, a new ``RandomState`` instance is created,
            seeded with `rng`; this integer-seeding behavior is
            deprecated and will change to creating a ``Generator`` in a
            future release. If `rng` is already a ``Generator`` or
            ``RandomState`` instance, that instance is used.
        burn : int, optional
            Not used. The simulated samples start from the first `k_ar`
            observations, so there are no initial observations to discard.
        cum : bool, optional
            Simulate the cumulative responses. The default is False.

        Returns
        -------
        ErrorBand
            A result object with fields ``lower`` and ``upper``, the
            quantiles of the simulated responses, arrays of shape
            (steps + 1, neqs, neqs).

        See Also
        --------
        irf_resim
            The simulated responses.
        """
        sims = self.irf_resim(
            orth=orth, repl=repl, steps=steps, rng=rng, burn=burn, cum=cum
        )
        return _mc_error_band(sims, signif)

    def irf_resim(self, orth=False, repl=1000, steps=10, rng=None, burn=100, cum=False):
        """
        Simulate the impulse responses.

        .. versionadded:: 0.16.0

        Parameters
        ----------
        orth : bool, optional
            Simulate the orthogonalized responses. The default is False.
        repl : int, optional
            Number of Monte Carlo replications. The default is 1000.
        steps : int, optional
            Number of periods after the impulse. The default is 10.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            Source of random numbers used for the Monte Carlo
            replications. If `rng` is None, a new ``Generator`` is
            created using fresh entropy from the operating system. If
            `rng` is an int, a new ``RandomState`` instance is created,
            seeded with `rng`; this integer-seeding behavior is
            deprecated and will change to creating a ``Generator`` in a
            future release. If `rng` is already a ``Generator`` or
            ``RandomState`` instance, that instance is used.
        burn : int, optional
            Not used. The simulated samples start from the first `k_ar`
            observations, so there are no initial observations to discard.
        cum : bool, optional
            Simulate the cumulative responses. The default is False.

        Returns
        -------
        ndarray
            The simulated responses, of shape (repl, steps + 1, neqs, neqs).

        Notes
        -----
        Each replication simulates a sample from the estimated VECM with
        normal errors and estimates the VECM again from it, including the
        cointegration vectors. The cointegration rank, the number of lags and
        the deterministic terms are those of the model. The simulated samples
        start from the first `k_ar` observations and use the observed values
        of `exog` and `exog_coint`.
        """
        rng = check_random_state(rng, deprecated=True)
        neqs, k_ar = self.neqs, self.k_ar
        # the terms that are not lags of endog: deterministic and exogenous
        offset = np.zeros((k_ar + self.nobs, neqs))
        offset[k_ar:] = (
            self.alpha @ self.det_coef_coint.T @ self._y_lag1[neqs:]
            + self.det_coef @ self._delta_x[neqs * (k_ar - 1) :]
        ).T
        samples = varsim(
            self.var_rep,
            offset,
            self.sigma_u,
            steps=len(offset),
            initial_values=self.y_all[:, :k_ar].T,
            rng=rng,
            nsimulations=repl,
        )
        sims = np.zeros((repl, steps + 1, neqs, neqs))
        for i, sample in enumerate(samples):
            res = VECM(
                sample,
                exog=self.exog,
                exog_coint=self.exog_coint,
                k_ar_diff=k_ar - 1,
                coint_rank=min(self.coint_rank, neqs),
                deterministic=self.deterministic,
                seasons=self.seasons,
                first_season=self.first_season,
            ).fit()
            sims[i] = res.orth_ma_rep(steps) if orth else res.ma_rep(steps)
        return sims.cumsum(axis=1) if cum else sims

    @cache_readonly
    def fittedvalues(self):
        """
        Return the in-sample values of endog calculated by the model.

        Returns
        -------
        fitted : array (nobs x neqs)
            The predicted in-sample values of the models' endogenous variables.
        """
        beta = self.beta
        if self.det_coef_coint.size > 0:
            beta = vstack((beta, self.det_coef_coint))
        pi = np.dot(self.alpha, beta.T)

        gamma = self.gamma
        if self.det_coef.size > 0:
            gamma = hstack((gamma, self.det_coef))
        delta_y = np.dot(pi, self._y_lag1) + np.dot(gamma, self._delta_x)
        return (delta_y + self._y_lag1[: self.neqs]).T

    @cache_readonly
    def resid(self):
        """
        Return the difference between observed and fitted values.

        Returns
        -------
        resid : array (nobs x neqs)
            The residuals.
        """
        return self.y_all.T[self.k_ar :] - self.fittedvalues

    def test_normality(self, signif=0.05):
        r"""
        Test assumption of normal-distributed errors using Jarque-Bera-style
        omnibus :math:`\chi^2` test.

        Parameters
        ----------
        signif : float, optional
            The test's significance level.

        Returns
        -------
        result : :class:`statsmodels.tsa.vector_ar.hypothesis_test_results.NormalityTestResults`

        Notes
        -----
        |H0| : data are generated by a Gaussian-distributed process

        .. |H0| replace:: H\ :sub:`0`
        """
        return test_normality(self, signif=signif)

    def test_whiteness(self, nlags=10, signif=0.05, adjusted=False):
        """
        Test the whiteness of the residuals using the Portmanteau test.

        This test is described in [1]_, chapter 8.4.1.

        Parameters
        ----------
        nlags : int > 0, optional
            Number of autocovariances of the residuals in the statistic. The
            test has ``neqs**2 * (nlags - k_ar + 1) - neqs * coint_rank``
            degrees of freedom.

            .. versionchanged:: 0.16.0

               A ``ValueError`` is raised if the degrees of freedom are not
               positive.
        signif : float, 0 < `signif` < 1, optional
            Significance level of the critical value and the conclusion.
        adjusted : bool, optional
            If True, compute the adjusted (small sample) Portmanteau
            statistic, which weights the autocovariance of lag i with
            ``1 / (nobs - i)``.

        Returns
        -------
        result : :class:`statsmodels.tsa.vector_ar.hypothesis_test_results.WhitenessTestResults`

        Raises
        ------
        ValueError
            If `nlags` is too small for the test to have a positive number of
            degrees of freedom.

        References
        ----------
        .. [1] Lütkepohl, H. 2005. *New Introduction to Multiple Time Series Analysis*. Springer.
        """

        df = self.neqs**2 * (nlags - self.k_ar + 1) - self.neqs * self.coint_rank
        if df <= 0:
            min_nlags = self.k_ar + self.coint_rank // self.neqs
            raise ValueError(
                "The whiteness test requires positive degrees of freedom. "
                f"nlags must be at least {min_nlags}, got {nlags}."
            )

        statistic = 0
        u = np.asarray(self.resid)
        acov_list = _compute_acov(u, nlags)
        # self.sigma_u instead of cov(0) is necessary to get the same
        # result as JMulTi. The difference between the two is that sigma_u is
        # calculated with the usual residuals while in cov(0) the
        # residuals are demeaned. To me JMulTi's behaviour seems a bit strange
        # because it uses the usual residuals here but demeaned residuals in
        # the calculation of autocovariances with lag > 0. (used in the
        # argument of trace() four rows below this comment.)
        c0_inv = inv(self.sigma_u)  # instead of inv(cov(0))
        for t in range(1, nlags + 1):
            ct = acov_list[t]
            to_add = np.trace(ct.T @ c0_inv @ ct @ c0_inv)
            if adjusted:
                to_add /= self.nobs - t
            statistic += to_add
        statistic *= self.nobs**2 if adjusted else self.nobs

        dist = scipy.stats.chi2(df)
        pvalue = dist.sf(statistic)
        crit_value = dist.ppf(1 - signif)

        return WhitenessTestResults(
            statistic, crit_value, pvalue, df, signif, nlags, adjusted
        )

    def plot_data(self, with_presample=False):
        """
        Plot the input time series.

        Parameters
        ----------
        with_presample : bool, optional
            If `False`, the pre-sample data (the first `k_ar` values) will
            not be plotted.

        Returns
        -------
        Figure
            The figure that contains the plot.
        """
        y = self.y_all if with_presample else self.y_all[:, self.k_ar :]
        names = self.names
        if self.dates is None:
            dates = None
        else:
            dates = self.dates if with_presample else self.dates[self.k_ar :]
        fig = plot.plot_mts(y.T, names=names, index=dates)
        return fig

    def summary(self, alpha=0.05):
        """
        Return a summary of the estimation results.

        Parameters
        ----------
        alpha : float, 0 < `alpha` < 1, optional
            Significance level of the shown confidence intervals.

        Returns
        -------
        summary : :class:`statsmodels.iolib.summary.Summary`
            A summary containing information about estimated parameters.
        """
        from statsmodels.iolib.summary import summary_params

        summary = Summary()

        def make_table(
            self,
            params,
            std_err,
            t_values,
            p_values,
            conf_int,
            mask,
            names,
            title,
            strip_end=True,
        ):
            res = (
                self,
                params[mask],
                std_err[mask],
                t_values[mask],
                p_values[mask],
                conf_int[mask],
            )
            param_names = [
                ".".join(name.split(".")[:-1]) if strip_end else name
                for name in np.array(names)[mask].tolist()
            ]
            return summary_params(
                res,
                xname=param_names,
                alpha=alpha,
                use_t=False,
                title=title,
            )

        # ---------------------------------------------------------------------
        # Add tables with gamma and det_coef for each endogenous variable:
        lagged_params_components = []
        stderr_lagged_params_components = []
        tvalues_lagged_params_components = []
        pvalues_lagged_params_components = []
        conf_int_lagged_params_components = []
        if self.det_coef.size > 0:
            lagged_params_components.append(self.det_coef.flatten(order="F"))
            stderr_lagged_params_components.append(
                self.stderr_det_coef.flatten(order="F")
            )
            tvalues_lagged_params_components.append(
                self.tvalues_det_coef.flatten(order="F")
            )
            pvalues_lagged_params_components.append(
                self.pvalues_det_coef.flatten(order="F")
            )
            conf_int = self.conf_int_det_coef(alpha=alpha)
            lower = conf_int["lower"].flatten(order="F")
            upper = conf_int["upper"].flatten(order="F")
            conf_int_lagged_params_components.append(np.column_stack((lower, upper)))
        if self.k_ar - 1 > 0:
            lagged_params_components.append(self.gamma.flatten())
            stderr_lagged_params_components.append(self.stderr_gamma.flatten())
            tvalues_lagged_params_components.append(self.tvalues_gamma.flatten())
            pvalues_lagged_params_components.append(self.pvalues_gamma.flatten())
            conf_int = self.conf_int_gamma(alpha=alpha)
            lower = conf_int["lower"].flatten()
            upper = conf_int["upper"].flatten()
            conf_int_lagged_params_components.append(np.column_stack((lower, upper)))

        # if gamma or det_coef exists, then make a summary-table for them:
        if len(lagged_params_components) != 0:
            lagged_params = hstack(lagged_params_components)
            stderr_lagged_params = hstack(stderr_lagged_params_components)
            tvalues_lagged_params = hstack(tvalues_lagged_params_components)
            pvalues_lagged_params = hstack(pvalues_lagged_params_components)
            conf_int_lagged_params = vstack(conf_int_lagged_params_components)

            for i in range(self.neqs):
                masks = []
                offset = 0
                # 1. Deterministic terms outside cointegration relation
                if "co" in self.deterministic:
                    masks.append(offset + np.array(i, ndmin=1))
                    offset += self.neqs
                if self.seasons > 0:
                    for _ in range(self.seasons - 1):
                        masks.append(offset + np.array(i, ndmin=1))
                        offset += self.neqs
                if "lo" in self.deterministic:
                    masks.append(offset + np.array(i, ndmin=1))
                    offset += self.neqs
                if self.exog is not None:
                    for _ in range(self.exog.shape[1]):
                        masks.append(offset + np.array(i, ndmin=1))
                        offset += self.neqs
                # 2. Lagged endogenous terms
                if self.k_ar - 1 > 0:
                    start = i * self.neqs * (self.k_ar - 1)
                    end = (i + 1) * self.neqs * (self.k_ar - 1)
                    masks.append(offset + np.arange(start, end))
                    # offset += self.neqs**2 * (self.k_ar-1)

                # Create the table
                mask = np.concatenate(masks)
                eq_name = self.model.endog_names[i]
                title = (
                    "Det. terms outside the coint. relation "
                    f"& lagged endog. parameters for equation {eq_name}"
                )
                table = make_table(
                    self,
                    lagged_params,
                    stderr_lagged_params,
                    tvalues_lagged_params,
                    pvalues_lagged_params,
                    conf_int_lagged_params,
                    mask,
                    self.model._lagged_param_names,
                    title,
                )
                summary.tables.append(table)

        # Without cointegration there are no loading coefficients and no
        # cointegration relations
        if self.coint_rank == 0:
            if not summary.tables:
                raise ValueError(
                    "The model has no estimated parameters to summarize: "
                    "coint_rank is 0 and it has no lagged differences and no "
                    "deterministic terms outside the cointegration relation."
                )
            return summary

        # ---------------------------------------------------------------------
        # Loading coefficients (alpha):
        a = self.alpha.flatten()
        se_a = self.stderr_alpha.flatten()
        t_a = self.tvalues_alpha.flatten()
        p_a = self.pvalues_alpha.flatten()
        ci_a = self.conf_int_alpha(alpha=alpha)
        lower = ci_a["lower"].flatten()
        upper = ci_a["upper"].flatten()
        ci_a = np.column_stack((lower, upper))
        a_names = self.model._load_coef_param_names
        alpha_masks = []
        for i in range(self.neqs):
            start = i * self.coint_rank
            end = start + self.coint_rank
            mask = np.arange(start, end)

            # Create the table
            alpha_masks.append(mask)

            eq_name = self.model.endog_names[i]
            title = f"Loading coefficients (alpha) for equation {eq_name}"
            table = make_table(self, a, se_a, t_a, p_a, ci_a, mask, a_names, title)
            summary.tables.append(table)

        # ---------------------------------------------------------------------
        # Cointegration matrix/vector (beta) and det. terms inside coint. rel.:
        coint_components = []
        stderr_coint_components = []
        tvalues_coint_components = []
        pvalues_coint_components = []
        conf_int_coint_components = []
        coint_components.append(self.beta.T.flatten())
        stderr_coint_components.append(self.stderr_beta.T.flatten())
        tvalues_coint_components.append(self.tvalues_beta.T.flatten())
        pvalues_coint_components.append(self.pvalues_beta.T.flatten())
        conf_int = self.conf_int_beta(alpha=alpha)
        lower = conf_int["lower"].T.flatten()
        upper = conf_int["upper"].T.flatten()
        conf_int_coint_components.append(np.column_stack((lower, upper)))
        if self.det_coef_coint.size > 0:
            coint_components.append(self.det_coef_coint.flatten())
            stderr_coint_components.append(self.stderr_det_coef_coint.flatten())
            tvalues_coint_components.append(self.tvalues_det_coef_coint.flatten())
            pvalues_coint_components.append(self.pvalues_det_coef_coint.flatten())
            conf_int = self.conf_int_det_coef_coint(alpha=alpha)
            lower = conf_int["lower"].flatten()
            upper = conf_int["upper"].flatten()
            conf_int_coint_components.append(np.column_stack((lower, upper)))
        coint = hstack(coint_components)
        stderr_coint = hstack(stderr_coint_components)
        tvalues_coint = hstack(tvalues_coint_components)
        pvalues_coint = hstack(pvalues_coint_components)
        conf_int_coint = vstack(conf_int_coint_components)
        coint_names = self.model._coint_param_names

        for i in range(self.coint_rank):
            masks = []
            offset = 0

            # 1. Cointegration matrix (beta)
            start = i * self.neqs
            end = start + self.neqs
            masks.append(offset + np.arange(start, end))
            offset += self.neqs * self.coint_rank

            # 2. Deterministic terms inside cointegration relation
            if "ci" in self.deterministic:
                masks.append(offset + np.array(i, ndmin=1))
                offset += self.coint_rank
            if "li" in self.deterministic:
                masks.append(offset + np.array(i, ndmin=1))
                offset += self.coint_rank
            if self.exog_coint is not None:
                for _ in range(self.exog_coint.shape[1]):
                    masks.append(offset + np.array(i, ndmin=1))
                    offset += self.coint_rank

            # Create the table
            mask = np.concatenate(masks)
            title = (
                f"Cointegration relations for loading-coefficients-column {i + 1:d}"
            )
            table = make_table(
                self,
                coint,
                stderr_coint,
                tvalues_coint,
                pvalues_coint,
                conf_int_coint,
                mask,
                coint_names,
                title,
            )
            summary.tables.append(table)

        return summary


# Names of the rows and columns of the matrices of VECMResults, see
# VECMResults._axis_names
_MATRIX_AXES = {
    "alpha": ("eq", "ec"),
    "beta": ("eq", "ec"),
    "det_coef_coint": ("coint_det", "ec"),
    "const_coint": ("const_coint", "ec"),
    "lin_trend_coint": ("lin_trend_coint", "ec"),
    "exog_coint_coefs": ("exog_coint", "ec"),
    "gamma": ("eq", "gamma"),
    "det_coef": ("eq", "det"),
    "const": ("eq", "const"),
    "seasonal": ("eq", "season"),
    "lin_trend": ("eq", "lin_trend"),
    "exog_coefs": ("eq", "exog"),
    "stderr_coint": ("eq_coint_det", "ec"),
    "cov_var_repr": ("var_coefs", "var_coefs"),
}
_MATRIX_AXES.update(
    {
        f"{stat}_{name}": _MATRIX_AXES[name]
        for stat in ("stderr", "tvalues", "pvalues")
        for name in ("alpha", "beta", "det_coef_coint", "gamma", "det_coef")
    }
)


class VECMResultsWrapper(wrap.ResultsWrapper):
    """
    Wrapper of VECMResults that attaches the labels of pandas data

    Parameters
    ----------
    results : VECMResults
        The results instance to wrap.
    """

    _attrs = {"fittedvalues": "rows", "resid": "rows", "sigma_u": "cov_eq"}
    _wrap_attrs = _attrs

    def __getattribute__(self, attr):
        if attr != "predict" and attr not in _MATRIX_AXES:
            return super().__getattribute__(attr)
        results = object.__getattribute__(self, "_results")
        value = getattr(results, attr)
        # predict returns forecasts, not values for the rows of the data
        if attr == "predict" or value is None:
            return value
        names = results._axis_names()
        index, columns = (names[axis] for axis in _MATRIX_AXES[attr])
        # A coint_rank larger than neqs gives some matrices other shapes
        if value.shape != (len(index), len(columns)):
            return value
        return pd.DataFrame(value, index=index, columns=columns)
