import numpy as np

from statsmodels.regression.linear_model import OLS
from statsmodels.tools._validation import array_like


def _calc_nodewise_row(exog, idx, alpha):
    """
    Calculate the nodewise_row values for the idxth variable

    Used to estimate approx_inv_cov.

    Parameters
    ----------
    exog : ndarray
        The weighted design matrix for the current partition.
    idx : int
        Index of the current variable.
    alpha : scalar or array_like
        The penalty weight.  If a scalar, the same penalty weight
        applies to all variables in the model.  If a vector, it
        must have the same length as `params`, and contains a
        penalty weight for each coefficient.

    Returns
    -------
    ndarray
        An array of length p-1.

    Notes
    -----
    nodewise_row_i = arg min 1/(2n) ||exog_i - exog_-i gamma||_2^2
                             + alpha ||gamma||_1
    """

    p = exog.shape[1]
    ind = list(range(p))
    ind.pop(idx)

    # handle array alphas
    if not np.isscalar(alpha):
        alpha = alpha[ind]

    tmod = OLS(exog[:, idx], exog[:, ind])

    nodewise_row = tmod.fit_regularized(alpha=alpha).params

    return nodewise_row


def _calc_nodewise_weight(exog, nodewise_row, idx, alpha):
    """
    Calculate the nodewise_weight value for the idxth variable

    Used to estimate approx_inv_cov.

    Parameters
    ----------
    exog : ndarray
        The weighted design matrix for the current partition.
    nodewise_row : array_like
        The nodewise_row values for the current variable.
    idx : int
        Index of the current variable.
    alpha : scalar or array_like
        The penalty weight.  If a scalar, the same penalty weight
        applies to all variables in the model.  If a vector, it
        must have the same length as `params`, and contains a
        penalty weight for each coefficient.

    Returns
    -------
    scalar
        The nodewise weight value.

    Notes
    -----
    nodewise_weight_i = sqrt(1/n ||exog,i - exog_-i nodewise_row||_2^2
                             + alpha ||nodewise_row||_1)
    """

    n, p = exog.shape
    ind = list(range(p))
    ind.pop(idx)

    # with array alphas the penalty is sum_j alpha_j |nodewise_row_j|
    if np.isscalar(alpha):
        penalty = alpha * np.linalg.norm(nodewise_row, 1)
    else:
        penalty = np.sum(alpha[ind] * np.abs(nodewise_row))

    d = np.linalg.norm(exog[:, idx] - exog[:, ind].dot(nodewise_row)) ** 2
    d = np.sqrt(d / n + penalty)
    return d


def _calc_approx_inv_cov(nodewise_row_l, nodewise_weight_l):
    """
    Calculate the approximate inverse covariance matrix

    Parameters
    ----------
    nodewise_row_l : list
        A list of array-like object where each object corresponds to
        the nodewise_row values for the corresponding variable, should
        be length p.
    nodewise_weight_l : ndarray
        An array of scalars where each scalar corresponds to the nodewise_weight
        value for the corresponding variable, should be length p.

    Returns
    -------
    ndarray
        A p x p matrix.

    Notes
    -----
    nwr = nodewise_row
    nww = nodewise_weight

    approx_inv_cov_j = - 1 / nww_j [nwr_j,1,...,1,...nwr_j,p]
    """

    p = len(nodewise_weight_l)

    approx_inv_cov = -np.eye(p)
    for idx in range(p):
        ind = list(range(p))
        ind.pop(idx)
        approx_inv_cov[idx, ind] = nodewise_row_l[idx]
    approx_inv_cov *= -1 / nodewise_weight_l[:, None] ** 2

    return approx_inv_cov


class RegularizedInvCovariance:
    """
    Class for estimating regularized inverse covariance with nodewise regression

    Parameters
    ----------
    exog : array_like
        A weighted design matrix for covariance.

        .. versionchanged:: 0.16.0

           exog is converted to an ndarray, so that a DataFrame gives the
           result of its values. A DataFrame raised an ``InvalidIndexError``
           or a ``KeyError`` in ``fit``.

    Attributes
    ----------
    exog : ndarray
        A weighted design matrix for covariance.
    """

    def __init__(self, exog):

        self.exog = array_like(exog, "exog", dtype=np.floating)
        # Populated by `fit`; declared here so it exists (as None) even
        # before `fit` has been called.
        self._approx_inv_cov = None

    def fit(self, alpha=0):
        """
        Estimate the regularized inverse covariance using nodewise regression

        Parameters
        ----------
        alpha : float or array_like, optional
            Regularizing constant, the weight of the L1 penalty in the
            nodewise regressions. If an array, it contains a penalty weight
            for each column of `exog`; the regression of a column on the
            other columns uses their weights.

            .. versionchanged:: 0.16.0

               alpha can be an array of penalty weights.
        """

        n, p = self.exog.shape
        if not np.isscalar(alpha):
            alpha = array_like(alpha, "alpha", ndim=1, shape=(p,))

        nodewise_row_l = []
        nodewise_weight_l = []

        for idx in range(p):
            nodewise_row = _calc_nodewise_row(self.exog, idx, alpha)
            nodewise_row_l.append(nodewise_row)

            nodewise_weight = _calc_nodewise_weight(self.exog, nodewise_row, idx, alpha)
            nodewise_weight_l.append(nodewise_weight)

        nodewise_row_l = np.array(nodewise_row_l)
        nodewise_weight_l = np.array(nodewise_weight_l)

        approx_inv_cov = _calc_approx_inv_cov(nodewise_row_l, nodewise_weight_l)

        self._approx_inv_cov = approx_inv_cov

    def approx_inv_cov(self):
        """
        Returns the approximate inverse covariance matrix

        Returns
        -------
        ndarray or None
            A p x p matrix, or None if ``fit`` has not been called.
        """
        return self._approx_inv_cov
