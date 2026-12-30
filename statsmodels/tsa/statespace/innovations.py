"""
Innovations (single source of error) state space models

Author: Leoyzen Liu
License: Simplified-BSD
"""

import numpy as np

from statsmodels.tsa.statespace.mlemodel import MLEModel

_INNOVATIONS_MATRICES = ("w", "F", "g")
# The largest growth of an eigenvalue of the discount matrix over the sample.
# In simulations and on 68 real series, forecasts of fits with this limit were
# as good as or better than those with limits on the growth of 1.1, 2 and 100,
# or on the modulus of 1.001 to 1.02, and much better than with the unit circle.
_MAX_GROWTH = 10.0
# The limit for a likelihood that does not increase outside of the unit circle,
# the circle up to rounding errors: those of repeated eigenvalues are 1e-8
_UNIT_CIRCLE_GROWTH = 1.01


class InnovationsMLEModel(MLEModel):
    r"""
    Innovations state space model for maximum likelihood estimation

    The base class of `TBATSModel`. It is not part of the public API.

    Parameters
    ----------
    endog : array_like
        The observed time-series process :math:`y`.
    k_states : int
        The dimension of the state vector :math:`x_t` of the innovations
        form. The hidden state that holds the innovation is added to it.
    **kwargs
        Keyword arguments passed to `MLEModel`, for example default values for
        state space matrices or for Kalman filtering options. See
        `Representation` and `KalmanFilter` for more details.

    See Also
    --------
    statsmodels.tsa.statespace.mlemodel.MLEModel
    statsmodels.tsa.statespace.tbats.TBATSModel

    Notes
    -----
    The innovations state space model, also called the single source of
    error model, is

    .. math::

        y_t & = w' x_{t-1} + \varepsilon_t \\
        x_t & = F x_{t-1} + g \varepsilon_t

    with :math:`\varepsilon_t \sim N(0, \sigma^2)`. It is written in the form
    of `MLEModel` with the state vector
    :math:`\alpha_t = (x_{t-1}', \varepsilon_t)'`:

    .. math::

        y_t & = \begin{bmatrix} w' & 1 \end{bmatrix} \alpha_t \\
        \alpha_{t+1} & = \begin{bmatrix} F & g \\ 0 & 0 \end{bmatrix}
        \alpha_t + \begin{bmatrix} 0 \\ 1 \end{bmatrix} \eta_t

    with :math:`\eta_t \sim N(0, \sigma^2)` and no measurement error. If
    :math:`x_0` is known and the last element of :math:`\alpha_1` has
    variance :math:`\sigma^2`, the Kalman filter recovers
    :math:`\varepsilon_t` exactly as the one-step-ahead forecast error, and
    the state :math:`x_t` is the first ``k_states`` elements of the
    predicted state of period :math:`t + 1`.

    The blocks :math:`w'`, :math:`F` and :math:`g` are set and read with
    ``model["w", ...]``, ``model["F", ...]`` and ``model["g", ...]``, where
    ``model["w"]`` has shape (1, k_states), ``model["F"]`` has shape
    (k_states, k_states) and ``model["g"]`` has shape (k_states, 1).
    """

    def __init__(self, endog, k_states, **kwargs):
        kwargs["k_posdef"] = 1
        super().__init__(endog, k_states + 1, **kwargs)
        # The hidden state is the innovation of the period
        self.ssm["design", 0, -1] = 1
        self.ssm["selection", -1, 0] = 1

    def _innovations_key(self, key):
        # Translate an index of w, F or g into the system matrix and an index
        # of the full matrix that excludes the hidden state
        name, index = (key, ()) if isinstance(key, str) else (key[0], key[1:])
        k = self.k_states - 1
        if name == "w":
            matrix, shape = "design", (1, k)
        elif name == "F":
            matrix, shape = "transition", (k, k)
        else:
            matrix, shape = "transition", (k, 1)
        index = index + (slice(None),) * (2 - len(index))
        rows = np.arange(shape[0])[index[0]]
        cols = np.arange(shape[1])[index[1]]
        if name == "g":
            cols = np.full_like(cols, -1)
        # The shape of the result of the same index on a NumPy array
        natural = np.shape(rows) + np.shape(cols)
        return matrix, np.ix_(np.atleast_1d(rows), np.atleast_1d(cols)), natural

    def __setitem__(self, key, value):
        name = key if isinstance(key, str) else key[0]
        if name not in _INNOVATIONS_MATRICES:
            super().__setitem__(key, value)
            return
        matrix, index, natural = self._innovations_key(key)
        shape = (index[0].size, index[1].size)
        value = np.broadcast_to(np.asarray(value), natural).reshape(shape)
        # Setting through the representation keeps complex values
        self.ssm[(matrix,) + index] = value

    def __getitem__(self, key):
        name = key if isinstance(key, str) else key[0]
        if name not in _INNOVATIONS_MATRICES:
            return super().__getitem__(key)
        matrix, index, natural = self._innovations_key(key)
        return self.ssm[matrix][index].reshape(natural)

    def _innovations_matrices(self):
        # Views of w (k,), F (k, k) and g (k,) in the system matrices, without
        # the index translation of model["w"] etc., for the time-invariant
        # matrices of the innovations form
        design = self.ssm["design"]
        transition = self.ssm["transition"]
        return design[0, :-1], transition[:-1, :-1], transition[:-1, -1]

    def _system_matrices(self, dtype):
        # The design and transition matrices as views to write w, F and g
        # into, converted to dtype when it changes (complex-step
        # differentiation), as Representation.__setitem__ does
        for name in ("design", "transition"):
            matrix = getattr(self.ssm, "_" + name)
            if matrix.dtype != dtype:
                setattr(self.ssm, name, matrix.real.astype(dtype))
        return self.ssm["design"], self.ssm["transition"]

    @property
    def D(self):
        r"""
        The discount matrix :math:`D = F - g w'`

        The state of period :math:`t` depends on the initial state
        through :math:`D^t`.
        """
        w, F, g = self._innovations_matrices()
        return F - np.outer(g, w)

    def _largest_modulus(self):
        # The largest modulus of the eigenvalues of D
        D = self.D
        if not np.all(np.isfinite(D)):
            return np.inf
        return float(np.max(np.abs(np.linalg.eigvals(D)), initial=0.0))

    @property
    def _max_growth(self):
        return _MAX_GROWTH

    def _check_admissible(self, max_growth=None):
        # The model is forecastable when the eigenvalues of D are inside the
        # unit circle. For the likelihood given the seed states, the optimizers
        # do not reach the estimates of seasonal models, whose eigenvalues sit
        # very near the circle, when it is the limit, so the limit is on the
        # growth of an eigenvalue over the sample, |eig|^nobs, which approaches
        # the circle as nobs increases.
        max_growth = self._max_growth if max_growth is None else max_growth
        modulus = self._largest_modulus()
        return bool(self.nobs * np.log(max(modulus, 1.0)) <= np.log(max_growth))

    def _on_admissible_limit(self):
        # Whether the largest modulus is within 1% of the limit of
        # _check_admissible, in its distance from the unit circle
        limit = np.expm1(np.log(self._max_growth) / self.nobs)
        return self._largest_modulus() - 1 > 0.99 * limit
