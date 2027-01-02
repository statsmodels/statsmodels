"""
Linear mixed effects models are regression models for dependent data.
They can be used to estimate regression relationships involving both
means and variances.

These models are also known as multilevel linear models, and
hierarchical linear models.

The MixedLM class fits linear mixed effects models to data, and
provides support for some common post-estimation tasks.  This is a
group-based implementation that is most efficient for models in which
the data can be partitioned into independent groups.  Some models with
crossed effects can be handled by specifying a model with a single
group.

The data are partitioned into disjoint groups.  The probability model
for group i is:

Y = X*beta + Z*gamma + epsilon

where

* n_i is the number of observations in group i

* Y is a n_i dimensional response vector (called endog in MixedLM)

* X is a n_i x k_fe dimensional design matrix for the fixed effects
  (called exog in MixedLM)

* beta is a k_fe-dimensional vector of fixed effects parameters
  (called fe_params in MixedLM)

* Z is a design matrix for the random effects with n_i rows (called
  exog_re in MixedLM).  The number of columns in Z can vary by group
  as discussed below.

* gamma is a random vector with mean 0.  The covariance matrix for the
  first `k_re` elements of `gamma` (called cov_re in MixedLM) is
  common to all groups.  The remaining elements of `gamma` are
  variance components as discussed in more detail below. Each group
  receives its own independent realization of gamma.

* epsilon is a n_i dimensional vector of iid normal
  errors with mean 0 and variance sigma^2; the epsilon
  values are independent both within and between groups

Y, X and Z must be entirely observed.  beta, Psi, and sigma^2 are
estimated using ML or REML estimation, and gamma and epsilon are
random so define the probability model.

The marginal mean structure is E[Y | X, Z] = X*beta.  If only the mean
structure is of interest, GEE is an alternative to using linear mixed
models.

Two types of random effects are supported.  Standard random effects
are correlated with each other in arbitrary ways.  Every group has the
same number (`k_re`) of standard random effects, with the same joint
distribution (but with independent realizations across the groups).

Variance components are uncorrelated with each other, and with the
standard random effects.  Each variance component has mean zero, and
all realizations of a given variance component have the same variance
parameter.  The number of realized variance components per variance
parameter can differ across the groups.

The primary reference for the implementation details is:

MJ Lindstrom, DM Bates (1988).  "Newton Raphson and EM algorithms for
linear mixed effects models for repeated measures data".  Journal of
the American Statistical Association. Volume 83, Issue 404, pages
1014-1022.

See also this more recent document:

http://econ.ucsb.edu/~doug/245a/Papers/Mixed%20Effects%20Implement.pdf

All the likelihood, gradient, and Hessian calculations closely follow
Lindstrom and Bates 1988, adapted to support variance components.

The following two documents are written more from the perspective of
users:

http://lme4.r-forge.r-project.org/lMMwR/lrgprt.pdf

http://lme4.r-forge.r-project.org/slides/2009-07-07-Rennes/3Longitudinal-4.pdf

Notation:

* `cov_re` is the random effects covariance matrix (referred to above
  as Psi) and `scale` is the (scalar) error variance.  For a single
  group, the marginal covariance matrix of endog given exog is scale*I
  + Z * cov_re * Z' + sum_j vcomp[j] * Q_j * Q_j', where Z is the
  design matrix for the random effects and Q_j is the design matrix of
  the j-th variance component in one group.  The last term is absent if
  the model has no variance components.

* `vcomp` is a vector of variance parameters.  The length of `vcomp`
  is determined by the number of keys in either the `exog_vc` argument
  to ``MixedLM``, or the `vc_formula` argument when using formulas to
  fit a model.

Notes:
1. Three different parameterizations are used in different places.
The regression slopes (usually called `fe_params`) are identical in
all three parameterizations, but the variance parameters differ.  The
parameterizations are:

* The "user parameterization" in which cov(endog) = scale*I + Z *
  cov_re * Z' + sum_j vcomp[j] * Q_j * Q_j', as described above.  This
  is the main parameterization visible to the user.

* The "profile parameterization" in which cov(endog) = I +
  Z * cov_re1 * Z' + sum_j vcomp1[j] * Q_j * Q_j'.  This is the
  parameterization of the profile likelihood that is maximized to
  produce parameter estimates (see Lindstrom and Bates for details).
  The "user" cov_re and vcomp are equal to the "profile" cov_re1 and
  vcomp1 times the scale.  The variance component terms are absent if
  the model has no variance components.

* The "square root parameterization" in which we work with the Cholesky
  factor of cov_re1 instead of cov_re directly.  This is hidden from the
  user.

All three parameterizations can be packed into a vector by
(optionally) concatenating `fe_params` together with the lower
triangle or Cholesky square root of the dependence structure, followed
by the variance parameters for the variance components.  The are
stored as square roots if (and only if) the random effects covariance
matrix is stored as its Cholesky factor.  Note that when unpacking, it
is important to either square or reflect the dependence structure
depending on which parameterization is being used.

Two score methods are implemented.  One takes the score with respect
to the elements of the random effects covariance matrix (used for
inference once the MLE is reached), and the other takes the score with
respect to the parameters of the Cholesky square root of the random
effects covariance matrix (used for optimization).

The numerical optimization uses GLS to avoid explicitly optimizing
over the fixed effects parameters.  The likelihood that is optimized
is profiled over both the scale parameter (a scalar) and the fixed
effects parameters (if any).  As a result of this profiling, it is
difficult and unnecessary to calculate the Hessian of the profiled log
likelihood function, so that calculation is not implemented here.
Therefore, optimization methods requiring the Hessian matrix such as
the Newton-Raphson algorithm cannot be used for model fitting.

"""
from statsmodels.compat.numpy import np_matrix_rank
from statsmodels.compat.pandas import deprecate_kwarg
from statsmodels.compat.scipy import diags_array

import contextlib
from io import StringIO
import tokenize
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats.distributions import norm, t as student_t

from statsmodels._deprecated_names import VERSION_FLAG, deprecated_getattr
from statsmodels.base._penalties import Penalty
from statsmodels.base.elastic_net import _match_alpha
import statsmodels.base.model as base
from statsmodels.base.model import _constraint_names
from statsmodels.formula._manager import FormulaManager, _match_constraint_labels
from statsmodels.formula.formulatools import advance_eval_env, get_matrices_eval_env
from statsmodels.regression.linear_model import _validate_use_t
from statsmodels.stats.contrast import ContrastResults, _apply_future_shape
from statsmodels.tools import data as data_tools
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import array_like, bool_like, string_like
from statsmodels.tools._validation.validation import _check_complex, _to_float
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    SingularMatrixWarning,
    ValueWarning,
    _stacklevel_outside_statsmodels,
)

_warn_cov_sing = "The random effects covariance matrix is singular."


def _dot(x, y):
    """Return the dot product of the arrays, works for sparse and dense."""
    if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
        return np.dot(x, y)
    elif sparse.issparse(x):
        return x.dot(y)
    elif sparse.issparse(y):
        return y.T.dot(x.T).T


def _cholesky(a):
    """
    Return the Cholesky factor of a, and raise a LinAlgError if a is not positive
    definite.

    Pyodide has no floating point exception flags, so there
    ``np.linalg.cholesky`` returns an array of NaN instead of raising.
    """
    factor = np.linalg.cholesky(a)
    if not np.isfinite(factor).all():
        raise np.linalg.LinAlgError("Matrix is not positive definite")
    return factor


# From numpy, adapted to work with sparse and dense arrays.
def _multi_dot_three(A, B, C):
    """
    Find best ordering for three arrays and do the multiplication

    Doing it manually instead of using dynamic programming is
    approximately 15 times faster.
    """
    # cost1 = cost((AB)C)
    cost1 = (
        A.shape[0] * A.shape[1] * B.shape[1]  # (AB)
        + A.shape[0] * B.shape[1] * C.shape[1]
    )  # (--)C
    # cost2 = cost((AB)C)
    cost2 = (
        B.shape[0] * B.shape[1] * C.shape[1]  # (BC)
        + A.shape[0] * A.shape[1] * C.shape[1]
    )  # A(--)

    if cost1 < cost2:
        return _dot(_dot(A, B), C)
    else:
        return _dot(A, _dot(B, C))


def _dotsum(x, y):
    """
    Return sum(x * y), where '*' is the pointwise product, computed
    efficiently for dense and sparse matrices.
    """
    if sparse.issparse(x):
        return x.multiply(y).sum()
    else:
        # This way usually avoids allocating a temporary.
        return np.dot(x.ravel(), y.ravel())


class VCSpec:
    """
    Define the variance component structure of a multilevel model

    Parameters
    ----------
    names : list of str
        names[k] is the name of variance component k.
    colnames : list of list of list of str
        colnames[k][i] is the list of column names for
        mats[k][i].
    mats : list of list of array_like
        mats[k][i] is the design matrix for group index
        i in variance component k.

    Attributes
    ----------
    names : list of str
        names[k] is the name of variance component k.
    mats : list of list of array_like
        mats[k][i] is the design matrix for group index
        i in variance component k.
    colnames : list of list of list of str
        colnames[k][i] is the list of column names for
        mats[k][i].

    Notes
    -----
    The groups in colnames and mats must be in sorted order.
    """

    def __init__(self, names, colnames, mats):
        self.names = names
        self.colnames = colnames
        self.mats = mats


def _get_exog_re_names(self, exog_re):
    """
    Pass through if given a list of names. Otherwise, get pandas names
    or create some generic variable names as needed.
    """
    if self.k_re == 0:
        return []
    if isinstance(exog_re, pd.DataFrame):
        return exog_re.columns.tolist()
    elif isinstance(exog_re, pd.Series) and exog_re.name is not None:
        return [exog_re.name]
    elif isinstance(exog_re, list):
        return exog_re

    # Default names
    defnames = [f"x_re{k + 1:1d}" for k in range(self.k_re)]
    return defnames


class MixedLMParams:
    """
    This class represents a parameter state for a mixed linear model

    Parameters
    ----------
    k_fe : int
        The number of covariates with fixed effects.
    k_re : int
        The number of covariates with random coefficients (excluding
        variance components).
    k_vc : int
        The number of variance components parameters.

    Attributes
    ----------
    fe_params : ndarray
        The fixed effects parameters, of length `k_fe`.
    cov_re : ndarray
        The `k_re` x `k_re` random effects covariance matrix.
    vcomp : ndarray
        The variance components parameters, of length `k_vc`.

    Notes
    -----
    This object represents the parameter state for the model in which
    the scale parameter has been profiled out.

    `fe_params`, `cov_re` and `vcomp` are not set by the constructor, they
    are set by `from_packed` and `from_components` or by the caller.

    """

    def __init__(self, k_fe, k_re, k_vc):

        self.k_fe = k_fe
        self.k_re = k_re
        self.k_re2 = k_re * (k_re + 1) // 2
        self.k_vc = k_vc
        self.k_tot = self.k_fe + self.k_re2 + self.k_vc
        self._ix = np.tril_indices(self.k_re)

    def from_packed(params, k_fe, k_re, use_sqrt, has_fe):
        """
        Create a MixedLMParams object from packed parameter vector

        Parameters
        ----------
        params : array_like
            The model parameters packed into a single vector.
        k_fe : int
            The number of covariates with fixed effects
        k_re : int
            The number of covariates with random effects (excluding
            variance components).
        use_sqrt : bool
            If True, the random effects covariance matrix is provided
            as its Cholesky factor, otherwise the lower triangle of
            the covariance matrix is stored.
        has_fe : bool
            If True, `params` contains fixed effects parameters.
            Otherwise, the fixed effects parameters are set to zero.

        Returns
        -------
        MixedLMParams
            The MixedLMParams object built from the packed parameters.

        """
        params = np.asarray(params)
        k_re2 = int(k_re * (k_re + 1) / 2)

        # The number of covariance parameters.
        if has_fe:
            k_vc = len(params) - k_fe - k_re2
        else:
            k_vc = len(params) - k_re2

        pa = MixedLMParams(k_fe, k_re, k_vc)

        cov_re = np.zeros((k_re, k_re))
        ix = pa._ix
        if has_fe:
            pa.fe_params = params[0:k_fe]
            cov_re[ix] = params[k_fe : k_fe + k_re2]
        else:
            pa.fe_params = np.zeros(k_fe)
            cov_re[ix] = params[0:k_re2]

        if use_sqrt:
            cov_re = np.dot(cov_re, cov_re.T)
        else:
            cov_re = (cov_re + cov_re.T) - np.diag(np.diag(cov_re))

        pa.cov_re = cov_re
        if k_vc > 0:
            if use_sqrt:
                pa.vcomp = params[-k_vc:] ** 2
            else:
                pa.vcomp = params[-k_vc:]
        else:
            pa.vcomp = np.array([])

        return pa

    from_packed = staticmethod(from_packed)

    def from_components(fe_params=None, cov_re=None, cov_re_sqrt=None, vcomp=None):
        """
        Create a MixedLMParams object from each parameter component

        Parameters
        ----------
        fe_params : array_like, optional
            The fixed effects parameter (a 1-dimensional array).  If
            None, there are no fixed effects.
        cov_re : ndarray, optional
            The random effects covariance matrix (a square, symmetric
            2-dimensional array).
        cov_re_sqrt : ndarray, optional
            The Cholesky (lower triangular) square root of the random
            effects covariance matrix.
        vcomp : array_like, optional
            The variance component parameters.  If None, there are no
            variance components.

        Returns
        -------
        MixedLMParams
            The MixedLMParams object built from the given components.

        """
        if vcomp is None:
            vcomp = np.empty(0)
        if fe_params is None:
            fe_params = np.empty(0)
        if cov_re is None and cov_re_sqrt is None:
            cov_re = np.empty((0, 0))

        k_fe = len(fe_params)
        k_vc = len(vcomp)
        k_re = cov_re.shape[0] if cov_re is not None else cov_re_sqrt.shape[0]

        pa = MixedLMParams(k_fe, k_re, k_vc)
        pa.fe_params = fe_params
        if cov_re_sqrt is not None:
            pa.cov_re = np.dot(cov_re_sqrt, cov_re_sqrt.T)
        else:
            pa.cov_re = cov_re

        pa.vcomp = vcomp

        return pa

    from_components = staticmethod(from_components)

    def copy(self):
        """Return a copy of the object."""
        obj = MixedLMParams(self.k_fe, self.k_re, self.k_vc)
        obj.fe_params = self.fe_params.copy()
        obj.cov_re = self.cov_re.copy()
        obj.vcomp = self.vcomp.copy()
        return obj

    def get_packed(self, use_sqrt, has_fe=False):
        """
        Return the model parameters packed into a single vector

        Parameters
        ----------
        use_sqrt : bool
            If True, the Cholesky square root of `cov_re` is
            included in the packed result.  Otherwise the
            lower triangle of `cov_re` is included.
        has_fe : bool, optional
            If True, the fixed effects parameters are included
            in the packed result, otherwise they are omitted.

        Returns
        -------
        ndarray
            The packed parameter vector.
        """
        if self.k_re > 0:
            if use_sqrt:
                try:
                    L = _cholesky(self.cov_re)
                except np.linalg.LinAlgError:
                    L = np.diag(np.sqrt(np.diag(self.cov_re)))
                cpa = L[self._ix]
            else:
                cpa = self.cov_re[self._ix]
        else:
            cpa = np.zeros(0)

        if use_sqrt:
            vcomp = np.sqrt(self.vcomp)
        else:
            vcomp = self.vcomp

        if has_fe:
            pa = np.concatenate((self.fe_params, cpa, vcomp))
        else:
            pa = np.concatenate((cpa, vcomp))

        return pa


def _smw_solver(s, A, AtA, Qi, di):
    r"""
    Return a solver for the linear system

    .. math::

        (sI + ABA^\prime) y = x

    The returned function f satisfies f(x) = y as defined above.

    B and its inverse matrix are block diagonal.  The upper left block
    of :math:`B^{-1}` is Qi and its lower right block is diag(di).

    Parameters
    ----------
    s : scalar
        See above for usage
    A : ndarray or sparse matrix
        p x q matrix, in general q << p, may be sparse.
    AtA : square ndarray or sparse matrix
        :math:`A^\prime  A`, a q x q matrix.
    Qi : square symmetric ndarray
        The matrix `B` is q x q, where q = r + d.  `B` consists of a r
        x r diagonal block whose inverse is `Qi`, and a d x d diagonal
        block, whose inverse is diag(di).
    di : 1d array_like
        See documentation for Qi.

    Returns
    -------
    callable
        A function for solving a linear system, as documented above.

    Notes
    -----
    Uses Sherman-Morrison-Woodbury identity:
        https://en.wikipedia.org/wiki/Woodbury_matrix_identity

    """
    # Use SMW identity
    qmat = AtA / s
    m = Qi.shape[0]
    qmat[0:m, 0:m] += Qi

    if sparse.issparse(A):
        qmat[m:, m:] += diags_array(di)

        def solver(rhs):
            ql = A.T.dot(rhs)
            # Based on profiling, the next line can be the
            # majority of the entire run time of fitting the model.
            ql = sparse.linalg.spsolve(qmat, ql)
            if ql.ndim < rhs.ndim:
                # spsolve squeezes nx1 rhs
                ql = ql[:, None]
            ql = A.dot(ql)
            return rhs / s - ql / s**2

    else:
        d = qmat.shape[0]
        qmat.flat[m * (d + 1) :: d + 1] += di
        qmati = np.linalg.solve(qmat, A.T)

        def solver(rhs):
            # A is tall and qmati is wide, so we want
            # A * (qmati * rhs) not (A * qmati) * rhs
            ql = np.dot(qmati, rhs)
            ql = np.dot(A, ql)
            return rhs / s - ql / s**2

    return solver


def _smw_logdet(s, A, AtA, Qi, di, B_logdet):
    r"""
    Return the log determinant of

    .. math::

        sI + ABA^\prime

    Uses the matrix determinant lemma to accelerate the calculation.
    B is assumed to be positive definite, and s > 0, therefore the
    determinant is positive.

    Parameters
    ----------
    s : positive scalar
        See above for usage
    A : ndarray or sparse matrix
        p x q matrix, in general q << p.
    AtA : square ndarray or sparse matrix
        :math:`A^\prime  A`, a q x q matrix.
    Qi : square symmetric ndarray
        The matrix `B` is q x q, where q = r + d.  `B` consists of a r
        x r diagonal block whose inverse is `Qi`, and a d x d diagonal
        block, whose inverse is diag(di).
    di : 1d array_like
        See documentation for Qi.
    B_logdet : real
        The log determinant of B

    Returns
    -------
    float
        The log determinant of s*I + A*B*A'.

    Notes
    -----
    Uses the matrix determinant lemma:
        https://en.wikipedia.org/wiki/Matrix_determinant_lemma

    """
    p = A.shape[0]
    ld = p * np.log(s)
    qmat = AtA / s
    m = Qi.shape[0]
    qmat[0:m, 0:m] += Qi

    if sparse.issparse(qmat):
        qmat[m:, m:] += diags_array(di)

        # There are faster but much more difficult ways to do this
        # https://stackoverflow.com/questions/19107617
        lu = sparse.linalg.splu(qmat)
        dl = lu.L.diagonal().astype(np.complex128)
        du = lu.U.diagonal().astype(np.complex128)
        ld1 = np.log(dl).sum() + np.log(du).sum()
        ld1 = ld1.real
    else:
        d = qmat.shape[0]
        qmat.flat[m * (d + 1) :: d + 1] += di
        _, ld1 = np.linalg.slogdet(qmat)

    return B_logdet + ld + ld1


def _convert_vc(exog_vc):

    vc_names = []
    vc_colnames = []
    vc_mats = []

    # Get the groups in sorted order
    groups = set()
    for _k, v in exog_vc.items():
        groups |= set(v.keys())
    groups = list(groups)
    groups.sort()

    for k, v in exog_vc.items():
        vc_names.append(k)
        colnames, mats = [], []
        for g in groups:
            try:
                colnames.append(v[g].columns)
            except AttributeError:
                colnames.append([str(j) for j in range(v[g].shape[1])])
            mats.append(v[g])
        vc_colnames.append(colnames)
        vc_mats.append(mats)

    ii = np.argsort(vc_names)
    vc_names = [vc_names[i] for i in ii]
    vc_colnames = [vc_colnames[i] for i in ii]
    vc_mats = [vc_mats[i] for i in ii]

    return VCSpec(vc_names, vc_colnames, vc_mats)


class MixedLM(base.LikelihoodModel):
    """
    Linear Mixed Effects Model

    Parameters
    ----------
    endog : 1d array_like
        The dependent variable
    exog : 2d array_like
        A matrix of covariates used to determine the
        mean structure (the "fixed effects" covariates).
    groups : 1d array_like
        A vector of labels determining the groups -- data from
        different groups are independent.  A column vector or a
        DataFrame with one column is raveled.

        .. versionchanged:: 0.16.0

           A column vector or a one-column DataFrame is raveled, as endog
           is. A column vector raised a TypeError, and the groups of a
           DataFrame were its column names. Other 2-d input raises a
           ValueError.

        .. deprecated:: 0.16.0

           A list of tuples warns, with each distinct tuple as a group. It
           will raise a ValueError in statsmodels 0.18.

        .. versionchanged:: 0.16.0

           ``groups`` must have one entry per observation, otherwise a
           ValueError is raised. A shorter ``groups`` was accepted and
           the observations without a group were dropped silently, and a
           longer ``groups`` raised an IndexError.
    exog_re : 2d array_like, optional
        A matrix of covariates used to determine the variance and
        covariance structure (the "random effects" covariates).  If
        None, defaults to a random intercept for each group.
    exog_vc : VCSpec instance or dict-like (deprecated), optional
        A VCSPec instance defines the structure of the variance
        components in the model.  Alternatively, see notes below
        for a dictionary-based format.  The dictionary format is
        deprecated and will raise in statsmodels 0.17.0.

        .. versionchanged:: 0.16.0

           The FutureWarning for a dict names statsmodels 0.17.0 as the
           release in which a dict will raise.
    use_sqrt : bool, optional
        If True, optimization is carried out using the lower
        triangle of the square root of the random effects
        covariance matrix, otherwise it is carried out using the
        lower triangle of the random effects covariance matrix.
    missing : {"none", "drop", "raise"}, optional
        The approach to missing data handling

    Notes
    -----
    If `exog_vc` is not a `VCSpec` instance, then it must be a
    dictionary of dictionaries.  Specifically, `exog_vc[a][g]` is a
    matrix whose columns are linearly combined using independent
    random coefficients.  This random term then contributes to the
    variance structure of the data for group `g`.  The random
    coefficients all have mean zero, and have the same variance.  The
    matrix must be `m x k`, where `m` is the number of observations in
    group `g`.  The number of columns may differ among the top-level
    groups.

    The covariates in `exog`, `exog_re` and `exog_vc` may (but need
    not) partially or wholly overlap.

    `use_sqrt` should almost always be set to True.  The main use case
    for use_sqrt=False is when complicated patterns of fixed values in
    the covariance structure are set (using the `free` argument to
    `fit`) that cannot be expressed in terms of the Cholesky factor L.

    .. versionchanged:: 0.16.0

       Complex ``exog_re`` or ``exog_vc`` with a nonzero imaginary part is deprecated
       and gives a ``FutureWarning``. It will raise a ``TypeError`` after statsmodels
       0.18 is released.

    Examples
    --------
    A basic mixed model with fixed effects for the columns of
    ``exog`` and a random intercept for each distinct value of
    ``group``:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statsmodels.api as sm
    >>> from statsmodels.regression.mixed_linear_model import MixedLMParams
    >>> rng = np.random.default_rng(12345)
    >>> groups = pd.Series(np.repeat(np.arange(30), 10))
    >>> exog = sm.add_constant(rng.normal(size=(300, 2)))
    >>> exog_re = pd.DataFrame({0: np.ones(300), 1: rng.normal(size=300)})
    >>> effects = (rng.normal(size=(30, 2))[groups] * exog_re).sum(axis=1)
    >>> endog = exog @ [1.0, 0.5, -0.5] + effects + rng.normal(size=300)
    >>> model = sm.MixedLM(endog, exog, groups)
    >>> result = model.fit()

    A mixed model with fixed effects for the columns of ``exog`` and
    correlated random coefficients for the columns of ``exog_re``:

    >>> model = sm.MixedLM(endog, exog, groups, exog_re=exog_re)
    >>> result = model.fit()

    A mixed model with fixed effects for the columns of ``exog`` and
    independent random coefficients for the columns of ``exog_re``:

    >>> free = MixedLMParams.from_components(
    ...     fe_params=np.ones(exog.shape[1]),
    ...     cov_re=np.eye(exog_re.shape[1]))
    >>> model = sm.MixedLM(endog, exog, groups, exog_re=exog_re)
    >>> result = model.fit(free=free)

    A different way to specify independent random coefficients for the
    columns of ``exog_re``.  In this example ``groups`` must be a
    Pandas Series with compatible indexing with ``exog_re``, and
    ``exog_re`` has two columns.

    >>> g = groups.groupby(groups).groups
    >>> names = ['1', '2']
    >>> colnames = [[[name] for k in g] for name in names]
    >>> mats = [[exog_re.loc[g[k], [j]].to_numpy() for k in g] for j in [0, 1]]
    >>> vc = sm.VCSpec(names, colnames, mats)
    >>> model = sm.MixedLM(endog, exog, groups, exog_vc=vc)
    >>> result = model.fit()

    """

    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("groups", "exog_re")

    def __setstate__(self, state):
        self.__dict__.update(state)
        if not hasattr(self.data, "variance_param_names"):
            # Pickled by statsmodels 0.15, which labels bse_re with them now
            self.data.variance_param_names = self.data.param_names[self.k_fe :]

    def __init__(
        self,
        endog,
        exog,
        groups,
        exog_re=None,
        exog_vc=None,
        use_sqrt=True,
        missing="none",
        **kwargs,
    ):

        _allowed_kwargs = ["missing_idx", "model_spec", "formula"]
        for x in kwargs.keys():
            if x not in _allowed_kwargs:
                raise ValueError(
                    f"argument {x} not permitted for MixedLM initialization"
                )

        from statsmodels.base.data import _match_extra_rows

        extras = _match_extra_rows(
            type(self).__name__,
            endog,
            {"groups": groups, "exog_re": exog_re},
            kwargs,
        )
        groups, exog_re = extras["groups"], extras["exog_re"]
        self.use_sqrt = use_sqrt

        # Some defaults, fit sets them again
        self.reml = True
        self.fe_pen = None
        self.cov_pen = None
        self._freepat = None
        self._cov_sing = 0

        if isinstance(exog_vc, dict):
            warnings.warn(
                "Using deprecated variance components format. A dict for "
                "exog_vc will raise in statsmodels 0.17.0, use a VCSpec "
                "instance or MixedLM.from_formula with vc_formula instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            # Convert from old to new representation
            exog_vc = _convert_vc(exog_vc)

        if exog_vc is not None:
            # The design matrices are used as arrays, sparse arrays are kept
            mats = [
                [x if sparse.issparse(x) else array_like(x, "exog_vc") for x in mk]
                for mk in exog_vc.mats
            ]
            exog_vc = VCSpec(exog_vc.names, exog_vc.colnames, mats)
            self.k_vc = len(exog_vc.names)
            self.exog_vc = exog_vc
        else:
            self.k_vc = 0
            self.exog_vc = VCSpec([], [], [])

        # If there is one covariate, it may be passed in as a column
        # vector, convert these to 2d arrays.
        if (
            exog is not None
            and data_tools._is_using_ndarray_type(exog, None)
            and exog.ndim == 1
        ):
            exog = exog[:, None]
        exog_re = _check_complex(exog_re, "exog_re")
        if exog_re is not None and not isinstance(exog_re, (pd.Series, pd.DataFrame)):
            # A list would be taken as the names of the random effects
            exog_re = np.asarray(exog_re)
        if (
            exog_re is not None
            and data_tools._is_using_ndarray_type(exog_re, None)
            and exog_re.ndim == 1
        ):
            exog_re = exog_re[:, None]

        groups = self._groups_1d(groups)

        nobs_orig = len(endog)
        # Checked before rows with missing values are dropped
        array_like(groups, "groups", dtype=None, ndim=1, shape=(nobs_orig,))
        if missing == "drop":
            # The upstream missing data handling drops rows and columns of 2d
            # arrays, which is not correct for exog_re, so drop rows here
            endog, exog, groups, exog_re = self._drop_missing_rows(
                endog, exog, groups, exog_re
            )
            missing = "none"
        if self.k_vc > 0 and len(endog) != nobs_orig:
            # exog_vc is split by groups and cannot be aligned after dropping
            raise ValueError(
                "missing='drop' cannot be used with exog_vc when observations "
                "are dropped. Drop the missing values before creating the "
                "model or use from_formula."
            )

        # Calling super creates self.endog, etc. as ndarrays and the
        # original exog, endog, etc. are self.data.endog, etc.
        super().__init__(
            endog, exog, groups=groups, exog_re=exog_re, missing=missing, **kwargs
        )

        self._init_keys.extend(["use_sqrt", "exog_vc"])

        # Number of fixed effects parameters, exog can be a list or 1-d
        self.k_fe = self.exog.shape[1]

        if exog_re is None and len(self.exog_vc.names) == 0:
            # Default random effects structure (random intercepts).
            self.k_re = 1
            self.k_re2 = 1
            self.exog_re = np.ones((len(endog), 1), dtype=np.float64)
            self.data.exog_re = self.exog_re
            names = ["Group Var"]
            self.data.param_names = self.exog_names + names
            self.data.exog_re_names = names
            self.data.exog_re_names_full = names
            self.data.variance_param_names = names

        elif exog_re is not None:
            # Process exog_re the same way that exog is handled
            # upstream
            # TODO: this is wrong and should be handled upstream wholly
            self.data.exog_re = exog_re
            self.exog_re = array_like(exog_re, "exog_re", mindim=2)
            # Model dimensions
            # Number of random effect covariates
            self.k_re = self.exog_re.shape[1]
            # Number of covariance parameters
            self.k_re2 = self.k_re * (self.k_re + 1) // 2

        else:
            # All random effects are variance components
            self.k_re = 0
            self.k_re2 = 0

        if not self.data._param_names:
            # HACK: could have been set in from_formula already
            # needs refactor
            (
                param_names,
                exog_re_names,
                exog_re_names_full,
                variance_param_names,
            ) = self._make_param_names(exog_re)
            self.data.param_names = param_names
            self.data.exog_re_names = exog_re_names
            self.data.exog_re_names_full = exog_re_names_full
            self.data.variance_param_names = variance_param_names

        self.k_params = self.k_fe + self.k_re2

        # Convert the data to the internal representation, which is a
        # list of arrays, corresponding to the groups.
        group_labels = list(set(groups))
        group_labels.sort()
        row_indices = {s: [] for s in group_labels}
        for i, g in enumerate(groups):
            row_indices[g].append(i)
        self.row_indices = row_indices
        self.group_labels = group_labels
        self.n_groups = len(self.group_labels)

        # Split the data by groups
        self.endog_li = self.group_list(self.endog)
        self.exog_li = self.group_list(self.exog)
        self.exog_re_li = self.group_list(self.exog_re)

        # Precompute this.
        if self.exog_re is None:
            self.exog_re2_li = None
        else:
            self.exog_re2_li = [np.dot(x.T, x) for x in self.exog_re_li]

        # The total number of observations, summed over all groups
        self.nobs = len(self.endog)
        self.n_totobs = self.nobs

        # Precompute this
        self._aex_r = []
        self._aex_r2 = []
        for i in range(self.n_groups):
            a = self._augment_exog(i)
            self._aex_r.append(a)

            ma = _dot(a.T, a)
            self._aex_r2.append(ma)

        # Precompute this
        self._lin, self._quad = self._reparam()

    def _handle_data(self, endog, exog, missing, hasconst, **kwargs):
        # exog without columns has no constant. Checking for one computes
        # the rank of exog, which older NumPy (2.0 and 2.2) cannot do for a
        # matrix without columns.
        if exog is not None and np.ndim(exog) == 2 and np.shape(exog)[1] == 0:
            hasconst = False
        return super()._handle_data(endog, exog, missing, hasconst, **kwargs)

    @staticmethod
    def _groups_1d(groups):
        """
        Return groups as a 1-d array or Series

        A column vector or a DataFrame with one column is raveled, as endog
        is. A list of tuples is deprecated and becomes a 1-d array of tuples.
        Other 2-d input raises.
        """
        if isinstance(groups, pd.DataFrame):
            shape = groups.shape
            values = groups
        else:
            values = np.asarray(groups)
            shape = values.shape
        if len(shape) < 2:
            return groups
        if len(shape) > 2 or shape[1] != 1:
            # statsmodels 0.15 used each distinct tuple of a list as a group
            if isinstance(groups, (list, tuple)) and all(
                isinstance(group, tuple) and not any(map(pd.isna, group))
                for group in groups
            ):
                warnings.warn(
                    "A list of tuples as groups is deprecated and will raise a "
                    "ValueError in statsmodels 0.18. Each distinct tuple is a "
                    "group. Pass pandas.Series(groups) instead.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                return np.fromiter(groups, dtype=object, count=len(groups))
            raise ValueError(
                "groups must be 1-dimensional or a single column, it has "
                f"shape {shape}"
            )
        if isinstance(values, pd.DataFrame):
            return values.iloc[:, 0]
        return values[:, 0]

    @staticmethod
    def _drop_missing_rows(*arrays):
        """Drop the rows that have a missing value in any of the arrays"""
        nobs = len(arrays[0])
        missing = np.zeros(nobs, dtype=bool)
        for arr in arrays:
            if arr is not None:
                missing |= pd.isna(np.asarray(arr)).reshape(nobs, -1).any(axis=1)
        if not missing.any():
            return arrays
        keep = ~missing
        out = []
        for arr in arrays:
            if arr is None:
                out.append(None)
            elif isinstance(arr, (pd.Series, pd.DataFrame)):
                out.append(arr.iloc[keep])
            else:
                out.append(np.asarray(arr)[keep])
        return out

    def _make_param_names(self, exog_re):
        """
        Return the parameter names of the model and their subsets

        The names are the full list of parameter names, the names of the
        random effects covariates, the names of the random effects
        covariance parameters, and the names of the covariance parameters
        followed by the variance components.

        Parameters
        ----------
        exog_re : array_like
            The random effects covariates, used to derive the
            random effects variable names.

        Returns
        -------
        param_names : list of str
            The full list of parameter names (fixed effects, random
            effects covariance terms, and variance components).
        exog_re_names : list of str
            The names of the random effects covariates.
        cov_re_names : list of str
            The names of the random effects covariance parameters
            (excluding fixed effects and variance components).
        variance_param_names : list of str
            `cov_re_names` followed by the variance component names.
        """
        exog_names = list(self.exog_names)
        exog_re_names = _get_exog_re_names(self, exog_re)
        cov_re_names = []

        for i in range(len(exog_re_names)):
            for j in range(i + 1):
                if i == j:
                    cov_re_names.append(f"{exog_re_names[i]} Var")
                else:
                    cov_re_names.append(f"{exog_re_names[j]} x {exog_re_names[i]} Cov")

        variance_names = [x + " Var" for x in self.exog_vc.names]

        return (
            exog_names + cov_re_names + variance_names,
            exog_re_names,
            cov_re_names,
            cov_re_names + variance_names,
        )

    @classmethod
    def from_formula(
        cls,
        formula,
        data,
        re_formula=None,
        vc_formula=None,
        subset=None,
        use_sparse=False,
        missing="none",
        *args,
        **kwargs,
    ):
        """
        Create a Model from a formula and dataframe

        Parameters
        ----------
        formula : str or generic Formula object
            The formula specifying the model
        data : array_like
            The data for the model. See Notes.
        re_formula : str, optional
            A one-sided formula defining the variance structure of the
            model.  The default gives a random intercept for each
            group.
        vc_formula : dict-like, optional
            Formulas describing variance components.  `vc_formula[vc]` is
            the formula for the component with variance parameter named
            `vc`.  The formula is processed into a matrix, and the columns
            of this matrix are linearly combined with independent random
            coefficients having mean zero and a common variance.
        subset : array_like, optional
            An array-like object of booleans, integers, or index
            values that indicate the subset of df to use in the
            model. Assumes df is a `pandas.DataFrame`

            .. versionchanged:: 0.16.0

               `subset` selects the rows of `data` and of `groups`. It
               was ignored and all rows were used.
        use_sparse : bool, optional
            If True, use sparse matrices for variance component design matrices.
        missing : {"none", "drop", "raise"}, optional
            If "drop", the rows with a missing value in `groups` or in a
            variable of `formula`, `re_formula` or `vc_formula` are dropped.
            "none" (the default) and "raise" raise an error for missing
            values in the variables of `formula`.
        args : extra arguments
            These are passed to the model
        kwargs : extra keyword arguments
            These are passed to the model with one exception: ``eval_env``,
            the namespace in which variables of the formulas that are not in
            ``data`` are looked up. None (the default) or 1 is the namespace
            that calls ``from_formula``, and an integer k is the namespace k
            stack frames above ``from_formula``. -1 is an empty namespace,
            and a dict maps names to values.

            .. versionchanged:: 0.16.0

               An integer counts stack frames as in other models. Before, it
               referred to one frame lower for ``formula`` (2 was the
               calling namespace) than for ``re_formula`` and ``vc_formula``.

        Returns
        -------
        model : Model instance
            The model instance built from the formula and data.

        Raises
        ------
        TypeError
            If `groups` is not given.

            .. versionchanged:: 0.16.0

               A TypeError is raised, as for a missing argument. It was an
               AttributeError.

        Notes
        -----
        `data` must define __getitem__ with the keys in the formula
        terms args and kwargs are passed on to the model
        instantiation. E.g., a numpy structured or rec array, a
        dictionary, or a pandas DataFrame. Other data than a DataFrame is
        converted to a DataFrame.

        .. versionchanged:: 0.16.0

           Data that is not a DataFrame is converted. A dictionary or a
           structured array raised an AttributeError with
           ``re_formula="1"``, `vc_formula` or ``missing="drop"``.

        If the variance component is intended to produce random
        intercepts for disjoint subsets of a group, specified by
        string labels or a categorical data value, always use '0 +' in
        the formula so that no overall intercept is included.

        If the variance components specify random slopes and you do
        not also want a random group-level intercept in the model,
        then use '0 +' in the formula to exclude the intercept.

        The variance components formulas are processed separately for
        each group.  If a variable is categorical the results will not
        be affected by whether the group labels are distinct or
        re-used over the top-level groups.

        Examples
        --------
        Suppose we have data from an educational study with students
        nested in classrooms nested in schools.  The students take a
        test, and we want to relate the test scores to the students'
        ages, while accounting for the effects of classrooms and
        schools.  The school will be the top-level group, and the
        classroom is a nested group that is specified as a variance
        component.  Note that the schools may have different number of
        classrooms, and the classroom labels may (but need not be)
        different across the schools.

        >>> import numpy as np
        >>> import pandas as pd
        >>> from statsmodels.api import MixedLM
        >>> rng = np.random.default_rng(12345)
        >>> data = pd.DataFrame({
        ...     "school": np.repeat(np.arange(20), 15),
        ...     "classroom": np.tile(np.repeat(np.arange(3), 5), 20),
        ...     "age": rng.uniform(8, 10, 300),
        ...     "pretest": rng.normal(size=300)})
        >>> data["test_score"] = data["age"] + data["pretest"] + rng.normal(size=300)
        >>> vc = {'classroom': '0 + C(classroom)'}
        >>> model = MixedLM.from_formula('test_score ~ age', vc_formula=vc,
        ...     re_formula='1', groups='school', data=data)

        Now suppose we also have a previous test score called
        'pretest'.  If we want the relationship between pretest
        scores and the current test to vary by school, we can
        specify a random slope for the pretest score

        >>> vc = {'classroom': '0 + C(classroom)', 'pretest': '0 + pretest'}
        >>> model = MixedLM.from_formula('test_score ~ age + pretest',
        ...     vc_formula=vc, re_formula='1', groups='school', data=data)

        The following model is almost equivalent to the previous one,
        but here the school random intercept and pretest slope may
        be correlated.

        >>> vc = {'classroom': '0 + C(classroom)'}
        >>> model = MixedLM.from_formula('test_score ~ age + pretest',
        ...     vc_formula=vc, re_formula='1 + pretest', groups='school', data=data)

        """
        if "groups" not in kwargs.keys():
            raise TypeError(
                "'groups' is a required keyword argument in MixedLM.from_formula"
            )
        groups = kwargs["groups"]
        if not isinstance(data, pd.DataFrame):
            # re_formula="1", vc_formula and missing="drop" use DataFrame methods
            data = pd.DataFrame(data)

        # If `groups` is a variable name, retrieve the data for the
        # groups variable.
        group_name = "Group"
        if isinstance(groups, str):
            group_name = groups
            groups = np.asarray(data[groups])
        else:
            groups = np.asarray(groups)
        # Checked here since missing="drop" and vc_formula use groups below
        array_like(groups, "groups", dtype=None, ndim=1, shape=(data.shape[0],))
        del kwargs["groups"]

        if subset is not None:
            # select the same rows of groups as of data
            rows = pd.Series(np.arange(data.shape[0]), index=data.index).loc[subset]
            data = data.loc[subset]
            groups = groups[np.asarray(rows)]

        # Bypass all upstream missing data handling to properly handle
        # variance components
        if missing == "drop":
            data, groups = _handle_missing(
                data, groups, formula, re_formula, vc_formula
            )
            missing = "none"

        if re_formula is not None:
            if re_formula.strip() == "1":
                # Work around Patsy bug, fixed by 0.3.
                exog_re = np.ones((data.shape[0], 1))
                exog_re_names = [group_name]
            else:
                eval_env = get_matrices_eval_env(kwargs.get("eval_env", None))
                mgr = FormulaManager()
                exog_re = mgr.get_matrices(re_formula, data, eval_env=eval_env)
                exog_re_names = mgr.get_column_names(exog_re)
                exog_re_names = [
                    x.replace("Intercept", group_name) for x in exog_re_names
                ]
                exog_re = np.asarray(exog_re)
        else:
            exog_re = None
            if vc_formula is None:
                exog_re_names = [group_name]
            else:
                exog_re_names = []

        if vc_formula is not None:
            eval_env = get_matrices_eval_env(kwargs.get("eval_env", None))

            vc_mats = []
            vc_colnames = []
            vc_names = []
            gb = data.groupby(groups)
            kylist = sorted(gb.groups.keys())
            vcf = sorted(vc_formula.keys())
            mgr = FormulaManager()
            for vc_name in vcf:
                model_spec = mgr.get_spec(vc_formula[vc_name])
                vc_names.append(vc_name)
                evc_mats, evc_colnames = [], []
                for _group_ix, group in enumerate(kylist):
                    ii = gb.groups[group]
                    mat = mgr.get_matrices(
                        model_spec, data.loc[ii, :], eval_env=eval_env, pandas=True
                    )
                    evc_colnames.append(mat.columns.tolist())
                    if use_sparse:
                        evc_mats.append(sparse.csr_array(mat))
                    else:
                        evc_mats.append(np.asarray(mat))
                vc_mats.append(evc_mats)
                vc_colnames.append(evc_colnames)
            exog_vc = VCSpec(vc_names, vc_colnames, vc_mats)
        else:
            exog_vc = VCSpec([], [], [])

        kwargs["subset"] = None
        kwargs["exog_re"] = exog_re
        kwargs["exog_vc"] = exog_vc
        kwargs["groups"] = groups
        kwargs["missing"] = missing
        advance_eval_env(kwargs)
        mod = super().from_formula(formula, data, *args, **kwargs)

        # expand re names to account for pairs of RE
        (
            param_names,
            exog_re_names,
            exog_re_names_full,
            variance_param_names,
        ) = mod._make_param_names(exog_re_names)

        mod.data.param_names = param_names
        mod.data.exog_re_names = exog_re_names
        mod.data.exog_re_names_full = exog_re_names_full
        mod.data.variance_param_names = variance_param_names

        if vc_formula is not None:
            mod.data.vcomp_names = mod.exog_vc.names

        return mod

    def predict(self, params, exog=None):
        """
        Return predicted values from a design matrix

        Parameters
        ----------
        params : MixedLMParams or array_like
            Parameters of a mixed linear model.  Can be either a
            MixedLMParams instance, or a vector containing the packed
            model parameters in which the fixed effects parameters are
            at the beginning of the vector, or a vector containing
            only the fixed effects parameters.
        exog : array_like, optional
            Design / exogenous data for the fixed effects. Model exog
            is used if None.

        Returns
        -------
        ndarray
            An array of fitted values.  Note that these predicted values
            only reflect the fixed effects mean structure of the model.

        """
        if exog is None:
            exog = self.exog

        if isinstance(params, MixedLMParams):
            params = params.fe_params
        else:
            params = params[0 : self.k_fe]

        return np.dot(_to_float(exog), params)

    def group_list(self, array):
        """
        Return `array` split into subarrays corresponding to the
        grouping structure

        Parameters
        ----------
        array : None or array_like
            An array with the same length as endog to be split by
            group. If None, None is returned.

        Returns
        -------
        list of ndarray or None
            The list of subarrays, one per group, or None if `array`
            is None.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The rows are selected by position. A Series or DataFrame was
           indexed by label (a Series with an index other than 0, ..., n - 1
           gave wrong rows), and a list raised an AttributeError.
        """
        if array is None:
            return None

        array = np.asarray(array)
        if array.ndim == 1:
            return [np.array(array[self.row_indices[k]]) for k in self.group_labels]
        else:
            return [np.array(array[self.row_indices[k], :]) for k in self.group_labels]

    def fit_regularized(
        self,
        start_params=None,
        method="l1",
        alpha=0,
        ceps=1e-4,
        ptol=1e-6,
        maxit=200,
        **fit_kwargs,
    ):
        """
        Fit a model in which the fixed effects parameters are
        penalized.  The dependence parameters are held fixed at their
        estimated values in the unpenalized model.

        Parameters
        ----------
        start_params : array_like or MixedLMParams, optional
            Starting values for the optimization, passed to `fit`.

            .. versionchanged:: 0.16.0

               `start_params` is passed to `fit`, it was ignored.
        method : str or Penalty object, optional
            Method for regularization.  If a string, must be 'l1'.  A
            Penalty object is passed to `fit` as `fe_pen`.

            .. versionchanged:: 0.16.0

               A Penalty object shrinks the fixed effects, with the
               variances held fixed at their unpenalized estimates.
               The penalty only entered the profile likelihood, in which
               the fixed effects are the unpenalized GLS estimates, so
               the fixed effects were hardly changed.
        alpha : scalar or array_like, optional
            Scalar or vector of penalty weights.  If a scalar, the
            same weight is applied to all coefficients; if a vector,
            it contains a weight for each coefficient.  If method is a
            Penalty object, the weights are scaled by alpha.  For L1
            regularization, the weights are used directly.  The index of a
            Series is matched to the names of the fixed effects, see
            :ref:`labelled_inputs`.

            .. versionchanged:: 0.16.0

               For L1 regularization, a Series whose labels are not
               integers is matched to the names of the fixed effects, and a
               Series or an array with one value is the weight of every
               fixed effect. Before, these raised an exception.
        ceps : positive real scalar, optional
            Fixed effects parameters smaller than this value
            in magnitude are treated as being zero.
        ptol : positive real scalar, optional
            Convergence occurs when the sup norm difference
            between successive values of `fe_params` is less than
            `ptol`.
        maxit : int, optional
            The maximum number of iterations.
        **fit_kwargs
            Additional keyword arguments passed to fit.

        Returns
        -------
        MixedLMResults
            The model instance containing the fitted results.

        Notes
        -----
        The covariance structure is not updated as the fixed effects
        parameters are varied.

        The algorithm used here for L1 regularization is a "shooting"
        or cyclic coordinate descent algorithm.  It minimizes
        ``(y - X b)' V^{-1} (y - X b) + sum_j alpha_j |b_j|``, where `V` is
        the covariance of the observations of the unpenalized fit.  If
        method is a Penalty object, see `fit` for the criterion.

        .. versionchanged:: 0.16.0

           A coefficient that is zero in one iteration is updated again in the
           next ones. It was left at zero, so that the result could miss the
           minimum, mostly with correlated regressors.

        For both, `llf` of the results is the log-likelihood without the
        penalty at the penalized fixed effects and the variances of the
        unpenalized fit, and the standard errors are those of the
        unpenalized log-likelihood at these parameters.

        If method is 'l1', then `fe_pen` and `cov_pen` are used to
        obtain the covariance structure, but are ignored during the
        L1-penalized fitting.

        References
        ----------
        Friedman, J. H., Hastie, T. and Tibshirani, R. Regularized
        Paths for Generalized Linear Models via Coordinate
        Descent. Journal of Statistical Software, 33(1) (2008)
        http://www.jstatsoft.org/v33/i01/paper

        http://statweb.stanford.edu/~tibs/stat315a/Supplements/fuse.pdf

        """
        if isinstance(method, str) and (method.lower() != "l1"):
            raise ValueError("Invalid regularization method")
        # L1 regularization reads alpha[j] by label
        alpha = _match_alpha(
            alpha,
            self.exog_names,
            f"{type(self).__name__}.fit_regularized",
            lookup=not isinstance(method, Penalty),
        )

        # If method is a smooth penalty just optimize directly.
        if isinstance(method, Penalty):
            # Scale the penalty weights by alpha
            method.alpha = alpha
            fit_kwargs.update({"fe_pen": method})
            return self.fit(start_params=start_params, **fit_kwargs)

        if (
            not np.isscalar(alpha)
            and not isinstance(alpha, pd.Series)
            and np.size(alpha) == 1
            and self.k_fe != 1
        ):
            # an array with one value is the weight of every fixed effect, as
            # a scalar is
            alpha = np.asarray(alpha).ravel()[0]
        if np.isscalar(alpha):
            alpha = alpha * np.ones(self.k_fe, dtype=np.float64)

        # Fit the unpenalized model to get the dependence structure.
        # Use the unwrapped results so that the estimates are arrays and
        # not pandas objects when the model has pandas data.
        mdf = self.fit(start_params=start_params, **fit_kwargs)._results
        fe_params = mdf.fe_params.copy()
        cov_re = mdf.cov_re
        vcomp = mdf.vcomp
        scale = mdf.scale
        # The covariance of the observations is scale times the one of the
        # solver for the variances divided by scale, which drops the
        # directions with a variance below 1e-10 relative to scale
        cov_re_unscaled = cov_re / scale
        vcomp_unscaled = vcomp / scale
        re_good = self._re_degenerate(cov_re_unscaled)
        cov_re_inv = np.empty((0, 0))
        if self.k_re > 0 and re_good is None:
            cov_re_inv = np.linalg.inv(cov_re_unscaled)

        # The fixed effects held fixed by free are not changed
        fe_free = self._fe_free(mdf.freepat)

        for _itr in range(maxit):

            fe_params_s = fe_params.copy()
            for j in range(self.k_fe):

                if not fe_free[j]:
                    continue

                # The residuals
                fe_params[j] = 0.0
                expval = np.dot(self.exog, fe_params)
                resid_all = self.endog - expval

                # The loss function has the form
                # a*x^2 + b*x + pwt*|x|
                a, b = 0.0, 0.0
                for group_ix, group in enumerate(self.group_labels):

                    vc_var = self._expand_vcomp(vcomp_unscaled, group_ix)

                    exog = self.exog_li[group_ix]

                    resid = resid_all[self.row_indices[group]]
                    solver, _ = self._group_solver(group_ix, cov_re_inv, re_good, vc_var)

                    x = exog[:, j]
                    u = solver(x) / scale
                    a += np.dot(u, x)
                    b -= 2 * np.dot(u, resid)

                pwt1 = alpha[j]
                if b > pwt1:
                    fe_params[j] = -(b - pwt1) / (2 * a)
                elif b < -pwt1:
                    fe_params[j] = -(b + pwt1) / (2 * a)

            if np.abs(fe_params_s - fe_params).max() < ptol:
                break

        with self._fit_state(mdf.reml, mdf.cov_pen, mdf.freepat):
            return self._penalized_results(mdf, fe_params, True, ceps)

    def _penalized_fe_params(self, fe_pen, mdf):
        """
        The fixed effects that maximize the GLS criterion minus a penalty

        The covariance of the observations is held fixed at the one of the
        unpenalized fit `mdf`, and the criterion is the part of the
        log-likelihood that depends on the fixed effects,
        ``-(y - X b)' V^{-1} (y - X b) / 2``, minus ``fe_pen.func(b)``.

        Returns the fixed effects and whether the optimizer converged.
        """
        if self.k_fe == 0:
            return np.empty(0), True
        xtxy, _ = self._gls_moments(mdf.cov_re_unscaled, mdf.params_object.vcomp)
        # X' V^{-1} X and X' V^{-1} y, V is scale times the covariance of
        # the solver
        xvx = xtxy[:, :-1] / mdf.scale
        xvy = xtxy[:, -1] / mdf.scale

        def fun(b):
            return np.dot(b, np.dot(xvx, b)) / 2 - np.dot(b, xvy) + fe_pen.func(b)

        def grad(b):
            return np.dot(xvx, b) - xvy + fe_pen.deriv(b)

        def hess(b):
            d2 = np.asarray(fe_pen.deriv2(b))
            if d2.ndim < 2:
                # the diagonal of the Hessian of the penalty
                d2 = np.diag(d2 * np.ones(len(b)))
            return xvx + d2

        # The fixed effects held fixed by free stay at their values
        fe_free = self._fe_free(mdf.freepat)
        fe_params = mdf.fe_params.copy()

        def expand(b_free):
            b = fe_params.copy()
            b[fe_free] = b_free
            return b

        # The tolerance of the gradient is relative to the size of X' V^{-1} y
        gtol = 1e-10 * max(1.0, np.max(np.abs(xvy), initial=0.0))
        opt = minimize(
            lambda b: fun(expand(b)),
            fe_params[fe_free],
            jac=lambda b: grad(expand(b))[fe_free],
            hess=lambda b: hess(expand(b))[np.ix_(fe_free, fe_free)],
            method="trust-exact",
            options={"gtol": gtol},
        )
        return expand(opt.x), bool(opt.success)

    def _penalized_results(self, mdf, fe_params, converged, ceps=None):
        """
        The results at penalized fixed effects

        The variances are the ones of the unpenalized fit `mdf`. If `ceps` is
        not None, the fixed effects smaller than `ceps` in magnitude are set
        to zero by the L1 penalty: they get no standard errors and are not
        counted in aic and bic.
        """
        # Replace the fixed effects estimates with their penalized
        # values, leave the dependence parameters in their unpenalized
        # state.
        params_prof = mdf.params.copy()
        params_prof[0 : self.k_fe] = fe_params
        # The variance parameters of the profile parameterization, divided by
        # the scale of the unpenalized fit
        params_object = MixedLMParams.from_components(
            fe_params, cov_re=mdf.cov_re_unscaled, vcomp=mdf.params_object.vcomp
        )

        scale = self.get_scale(fe_params, params_object.cov_re, params_object.vcomp)

        # Get the Hessian including only the nonzero fixed effects,
        # then blow back up to the full size after inverting.
        hess, sing, scale_grad = self._hessian(params_object)
        if sing:
            warnings.warn(
                _warn_cov_sing,
                SingularMatrixWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        pcov = np.nan * np.ones_like(hess)
        # The parameters held fixed by free have no variance, as in fit
        ii = np.ones(len(params_prof), dtype=bool)
        if mdf.freepat is not None:
            ii = mdf.freepat.get_packed(use_sqrt=False, has_fe=True) != 0
            pcov[~ii, :] = 0
            pcov[:, ~ii] = 0
        if ceps is not None:
            ii[: self.k_fe] &= np.abs(fe_params) > ceps
        ii = np.flatnonzero(ii)
        hess1 = hess[ii, :][:, ii]
        pcov[np.ix_(ii, ii)] = np.linalg.inv(-hess1)

        results = MixedLMResults(self, params_prof, pcov / scale)
        results._cov_vparams = self._cov_vparams(
            pcov, params_prof[self.k_fe :], scale, scale_grad
        )
        results.params_object = params_object
        results.fe_params = fe_params
        results.cov_re = mdf.cov_re
        results.vcomp = mdf.vcomp
        results.scale = scale
        results.cov_re_unscaled = mdf.cov_re_unscaled
        results.method = mdf.method
        results.converged = converged
        results.cov_pen = mdf.cov_pen
        results.k_fe = self.k_fe
        results.k_re = self.k_re
        results.k_re2 = self.k_re2
        results.k_vc = self.k_vc
        # The attributes of the unpenalized fit that gave the variances
        results.hist = mdf.hist
        results.reml = mdf.reml
        results.use_sqrt = mdf.use_sqrt
        results.freepat = mdf.freepat
        if mdf.use_t:
            self._set_use_t(results)
        if ceps is not None:
            # The fixed effects set to zero are not counted in aic and bic
            results._fe_nonzero = np.abs(fe_params) > ceps

        return MixedLMResultsWrapper(results)

    def get_fe_params(self, cov_re, vcomp, tol=1e-10):
        """
        Use GLS to update the fixed effects parameter estimates

        Parameters
        ----------
        cov_re : array_like (2d)
            The covariance matrix of the random effects.
        vcomp : array_like (1d)
            The variance components.
        tol : float, optional
            A tolerance parameter to determine when covariances
            are singular.

        Returns
        -------
        params : ndarray
            The GLS estimates of the fixed effects parameters.
        singular : bool
            True if the covariance is singular

        Notes
        -----
        Directions of the random effects covariance matrix and variance
        components with an eigenvalue or variance below `tol` are dropped from
        the covariance of the observations. The estimates are then the limit of
        the GLS estimates as these variances go to zero, for example the OLS
        estimates if all variances are zero.
        """
        if self.k_fe == 0:
            return np.array([]), False

        xtxy, sing = self._gls_moments(cov_re, vcomp, tol)

        if sing:
            fe_params = np.dot(np.linalg.pinv(xtxy[:, 0:-1]), xtxy[:, -1])
        else:
            fe_params = np.linalg.solve(xtxy[:, 0:-1], xtxy[:, -1])

        return fe_params, sing

    def _gls_moments(self, cov_re, vcomp, tol=1e-10):
        """
        Return X' V^{-1} [X, y] and whether the covariance is singular

        V is the covariance of the observations for `cov_re` and `vcomp`,
        see `get_fe_params`.
        """
        sing = False
        re_good = None
        cov_re_inv = np.empty((0, 0))
        if self.k_re > 0:
            re_good = self._re_degenerate(cov_re, tol)
            if re_good is None:
                cov_re_inv = np.linalg.inv(cov_re)
            else:
                sing = True

        # Cache these quantities that do not change.
        if not hasattr(self, "_endex_li"):
            self._endex_li = []
            for group_ix, _ in enumerate(self.group_labels):
                mat = np.concatenate(
                    (self.exog_li[group_ix], self.endog_li[group_ix][:, None]), axis=1
                )
                self._endex_li.append(mat)

        xtxy = 0.0
        for group_ix, _group in enumerate(self.group_labels):
            vc_var = self._expand_vcomp(vcomp, group_ix)
            if vc_var.size > 0 and vc_var.min() < tol:
                sing = True
            exog = self.exog_li[group_ix]

            solver, _ = self._group_solver(group_ix, cov_re_inv, re_good, vc_var, tol=tol)
            u = solver(self._endex_li[group_ix])
            xtxy += np.dot(exog.T, u)

        return xtxy, sing

    def _reparam(self):
        """
        Return parameters of the map converting parameters from the
        form used in optimization to the form returned to the user

        Returns
        -------
        lin : list-like
            Linear terms of the map
        quad : list-like
            Quadratic terms of the map

        Notes
        -----
        If P are the standard form parameters and R are the
        transformed parameters (i.e., with the Cholesky square root
        covariance and square root transformed variance components),
        then P[i] = lin[i] * R + R' * quad[i] * R

        """
        k_fe, k_re, k_re2, k_vc = self.k_fe, self.k_re, self.k_re2, self.k_vc
        k_tot = k_fe + k_re2 + k_vc
        ix = np.tril_indices(self.k_re)

        lin = []
        for k in range(k_fe):
            e = np.zeros(k_tot)
            e[k] = 1
            lin.append(e)
        for _ in range(k_re2):
            lin.append(np.zeros(k_tot))
        for _ in range(k_vc):
            lin.append(np.zeros(k_tot))

        quad = []
        # Quadratic terms for fixed effects.
        for _ in range(k_tot):
            quad.append(np.zeros((k_tot, k_tot)))

        # Quadratic terms for random effects covariance.
        ii = np.tril_indices(k_re)
        ix = [(a, b) for a, b in zip(ii[0], ii[1], strict=True)]
        for i1 in range(k_re2):
            for i2 in range(k_re2):
                ix1 = ix[i1]
                ix2 = ix[i2]
                if (ix1[1] == ix2[1]) and (ix1[0] <= ix2[0]):
                    ii = (ix2[0], ix1[0])
                    k = ix.index(ii)
                    quad[k_fe + k][k_fe + i2, k_fe + i1] += 1
        for k in range(k_tot):
            quad[k] = 0.5 * (quad[k] + quad[k].T)

        # Quadratic terms for variance components.
        km = k_fe + k_re2
        for k in range(km, km + k_vc):
            quad[k][k, k] = 1

        return lin, quad

    def _expand_vcomp(self, vcomp, group_ix):
        """
        Replicate variance parameters to match a group's design

        Parameters
        ----------
        vcomp : array_like
            The variance parameters for the variance components.
        group_ix : int
            The group index

        Returns
        -------
        ndarray
            An expanded version of vcomp, in which each variance
            parameter is copied as many times as there are independent
            realizations of the variance component in the given group.
        """
        if len(vcomp) == 0 or len(self.exog_vc.names) == 0:
            return np.empty(0)
        vc_var = []
        for j in range(len(self.exog_vc.names)):
            d = self.exog_vc.mats[j][group_ix].shape[1]
            vc_var.append(vcomp[j] * np.ones(d))
        return np.concatenate(vc_var)

    def _augment_exog(self, group_ix):
        """
        Concatenate the columns for variance components to the columns
        for other random effects to obtain a single random effects
        exog matrix for a given group

        Parameters
        ----------
        group_ix : int
            The group index

        Returns
        -------
        ndarray or sparse matrix
            The combined random effects and variance component design
            matrix for the given group.
        """
        ex_r = self.exog_re_li[group_ix] if self.k_re > 0 else None
        if self.k_vc == 0:
            return ex_r

        ex = [ex_r] if self.k_re > 0 else []
        any_sparse = False
        for j, _ in enumerate(self.exog_vc.names):
            ex.append(self.exog_vc.mats[j][group_ix])
            any_sparse |= sparse.issparse(ex[-1])
        if any_sparse:
            for j, x in enumerate(ex):
                if not sparse.issparse(x):
                    ex[j] = sparse.csr_array(x)
            ex = sparse.hstack(ex)
            ex = sparse.csr_array(ex)
        else:
            ex = np.concatenate(ex, axis=1)

        return ex

    def _re_degenerate(self, cov_re, tol=1e-10):
        """
        Eigendirections of the random effects covariance that are not degenerate

        Parameters
        ----------
        cov_re : ndarray
            The covariance matrix of the random effects.
        tol : float, optional
            Eigenvalues below `tol` are degenerate.

        Returns
        -------
        tuple of ndarray or None
            None if no eigenvalue of `cov_re` is below `tol`. Otherwise the
            eigenvectors and the eigenvalues that are at least `tol`.
        """
        if self.k_re == 0:
            return None
        w, v = np.linalg.eigh(cov_re)
        if w.min() >= tol:
            return None
        ii = np.flatnonzero(w >= tol)
        return v[:, ii], w[ii]

    def _group_solver(
        self, group_ix, cov_re_inv, re_good, vc_var, logdet=None, tol=1e-10
    ):
        """
        Solver for the covariance matrix of the observations of a group

        The covariance matrix is ``V = I + Z B Z'``, where B is the block
        diagonal covariance matrix of the random effects and the variance
        components. Directions of the random effects covariance and variance
        components with a variance below `tol` are dropped from B. This is the
        limit of the solutions as these variances go to zero, and it is
        defined if B is singular, where the inverse of B does not exist.

        Parameters
        ----------
        group_ix : int
            The index of the group.
        cov_re_inv : ndarray
            The inverse of the random effects covariance, it is only used if
            `re_good` is None.
        re_good : tuple of ndarray or None
            The result of `_re_degenerate`.
        vc_var : ndarray
            The variance parameters of the variance components expanded for
            the group.
        logdet : float, optional
            The log determinant of the random effects covariance without the
            degenerate directions. If it is given, then the log determinant
            of V is also returned.
        tol : float, optional
            The tolerance for degenerate variances.

        Returns
        -------
        solver : callable
            A function that given x returns ``V^{-1} x``.
        logdet_v : float or None
            The log determinant of V if `logdet` is given, else None.
        """
        ex_r, ex2_r = self._aex_r[group_ix], self._aex_r2[group_ix]
        vc_good = vc_var >= tol
        if re_good is None and vc_good.all():
            qi = cov_re_inv
            vc_vari = 1 / vc_var
            ld_vc = np.sum(np.log(vc_var))
        else:
            k_re = self.k_re
            if re_good is None:
                re_cols = ex_r[:, :k_re]
                qi = cov_re_inv
            else:
                re_cols = ex_r[:, :k_re] @ re_good[0]
                qi = np.diag(1 / re_good[1])
            ii = np.flatnonzero(vc_good)
            vc_cols = ex_r[:, k_re:][:, ii]
            if sparse.issparse(ex_r):
                ex_r = sparse.hstack([sparse.csr_array(re_cols), vc_cols], format="csr")
                ex2_r = ex_r.T @ ex_r
            else:
                ex_r = np.concatenate((re_cols, vc_cols), axis=1)
                ex2_r = np.dot(ex_r.T, ex_r)
            vc_vari = 1 / vc_var[ii]
            ld_vc = np.sum(np.log(vc_var[ii]))

        if ex_r.shape[1] == 0:
            # No random effects left, so V is the identity.
            return (lambda rhs: rhs), (None if logdet is None else 0.0)

        solver = _smw_solver(1.0, ex_r, ex2_r, qi, vc_vari)
        if logdet is None:
            return solver, None
        return solver, _smw_logdet(1.0, ex_r, ex2_r, qi, vc_vari, logdet + ld_vc)

    def loglike(self, params, profile_fe=True):
        """
        Evaluate the (profile) log-likelihood of the linear mixed
        effects model.

        Parameters
        ----------
        params : MixedLMParams, or array_like
            The parameter value.  If array-like, must be a packed
            parameter vector containing only the covariance
            parameters.
        profile_fe : bool, optional
            If True, replace the provided value of `fe_params` with
            the GLS estimates.

        Returns
        -------
        float
            The log-likelihood value at `params`.

        Notes
        -----
        The scale parameter `scale` is always profiled out of the
        log-likelihood.  In addition, if `profile_fe` is true the
        fixed effects parameters are also profiled out.

        A singular random effects covariance matrix, or a variance
        component that is zero, is on the boundary of the parameter space.
        The log-likelihood is continuous there. Directions with a variance
        below 1e-10 are dropped from the covariance of the observations, which
        is the limit as these variances go to zero.

        """
        if type(params) is not MixedLMParams:
            params = MixedLMParams.from_packed(
                params, self.k_fe, self.k_re, self.use_sqrt, has_fe=False
            )

        cov_re = params.cov_re
        vcomp = params.vcomp

        # Move to the profile set
        if profile_fe:
            fe_params, sing = self.get_fe_params(cov_re, vcomp)
            if sing:
                self._cov_sing += 1
        else:
            fe_params = params.fe_params

        re_good = None
        if self.k_re > 0:
            try:
                cov_re_inv = np.linalg.inv(cov_re)
            except np.linalg.LinAlgError:
                cov_re_inv = np.linalg.pinv(cov_re)
                self._cov_sing += 1
            _, cov_re_logdet = np.linalg.slogdet(cov_re)
            re_good = self._re_degenerate(cov_re)
            if re_good is not None:
                # The log determinant of the covariance without the degenerate
                # directions, it is -inf if the covariance is singular.
                cov_re_logdet = np.sum(np.log(re_good[1]))
        else:
            cov_re_inv = np.zeros((0, 0))
            cov_re_logdet = 0

        # The residuals
        expval = np.dot(self.exog, fe_params)
        resid_all = self.endog - expval

        likeval = 0.0

        # Handle the covariance penalty
        if (self.cov_pen is not None) and (self.k_re > 0):
            likeval -= self.cov_pen.func(cov_re, cov_re_inv)

        # Handle the fixed effects penalty
        if self.fe_pen is not None:
            likeval -= self.fe_pen.func(fe_params)

        xvx, qf = 0.0, 0.0
        for group_ix, group in enumerate(self.group_labels):

            vc_var = self._expand_vcomp(vcomp, group_ix)

            exog = self.exog_li[group_ix]
            solver, ld = self._group_solver(
                group_ix, cov_re_inv, re_good, vc_var, logdet=cov_re_logdet
            )

            resid = resid_all[self.row_indices[group]]

            # Part 1 of the log likelihood (for both ML and REML)
            likeval -= ld / 2.0

            # Part 2 of the log likelihood (for both ML and REML)
            u = solver(resid)
            qf += np.dot(resid, u)

            # Adjustment for REML
            if self.reml:
                mat = solver(exog)
                xvx += np.dot(exog.T, mat)

        if self.reml:
            likeval -= (self.n_totobs - self.k_fe) * np.log(qf) / 2.0
            _, ld = np.linalg.slogdet(xvx)
            likeval -= ld / 2.0
            likeval -= (self.n_totobs - self.k_fe) * np.log(2 * np.pi) / 2.0
            likeval += (
                (self.n_totobs - self.k_fe) * np.log(self.n_totobs - self.k_fe) / 2.0
            )
            likeval -= (self.n_totobs - self.k_fe) / 2.0
        else:
            likeval -= self.n_totobs * np.log(qf) / 2.0
            likeval -= self.n_totobs * np.log(2 * np.pi) / 2.0
            likeval += self.n_totobs * np.log(self.n_totobs) / 2.0
            likeval -= self.n_totobs / 2.0

        return likeval

    def _gen_dV_dPar(self, ex_r, solver, group_ix, max_ix=None):
        """
        Yield the element-wise derivative of the marginal covariance
        matrix with respect to the random effects variance and
        covariance parameters

        Parameters
        ----------
        ex_r : ndarray or sparse matrix
            The random effects design matrix
        solver : callable
            A function that given x returns V^{-1}x, where V
            is the group's marginal covariance matrix.
        group_ix : int
            The group index
        max_ix : {None, int}, optional
            If not None, the generator ends when this index
            is reached.

        Yields
        ------
        jj : int
            The index of the covariance parameter.
        mat_l : ndarray
            The left factor of the derivative term.
        mat_r : ndarray
            The right factor of the derivative term.
        vsl : ndarray
            The left factor pre-multiplied by the solver.
        vsr : ndarray
            The right factor pre-multiplied by the solver.
        sym : bool
            True if the derivative term is with respect to a diagonal
            (variance) parameter.
        """
        axr = solver(ex_r)

        # Regular random effects
        jj = 0
        for j1 in range(self.k_re):
            for j2 in range(j1 + 1):
                if max_ix is not None and jj > max_ix:
                    return
                # Need 2d
                mat_l, mat_r = ex_r[:, j1 : j1 + 1], ex_r[:, j2 : j2 + 1]
                vsl, vsr = axr[:, j1 : j1 + 1], axr[:, j2 : j2 + 1]
                yield jj, mat_l, mat_r, vsl, vsr, j1 == j2
                jj += 1

        # Variance components
        for j, _ in enumerate(self.exog_vc.names):
            if max_ix is not None and jj > max_ix:
                return
            mat = self.exog_vc.mats[j][group_ix]
            axmat = solver(mat)
            yield jj, mat, mat, axmat, axmat, True
            jj += 1

    def score(self, params, profile_fe=True):
        """
        Return the score vector of the profile log-likelihood

        Parameters
        ----------
        params : MixedLMParams, or array_like
            The parameter value.  If array-like, must be a packed
            parameter vector containing only the covariance
            parameters.
        profile_fe : bool, optional
            If True, replace the provided value of `fe_params` with
            the GLS estimates.

        Returns
        -------
        ndarray
            The score vector, evaluated at `params`.

        Notes
        -----
        The score vector that is returned is computed with respect to
        the parameterization defined by this model instance's
        `use_sqrt` attribute.

        If `use_sqrt` is True, the packed entries are the Cholesky factor
        of the random effects covariance matrix and the square roots of
        the variance components. Their signs matter: the score is the
        derivative at exactly the vector that is passed in. If a
        MixedLMParams is passed instead, the Cholesky factor with a
        nonnegative diagonal is used. If `cov_re` is singular, for example
        ``[[1, 1], [1, 1]]``, the packing falls back to the square roots of
        its diagonal, so the packed vector does not reproduce `cov_re` and
        the returned score is not the derivative at a Cholesky factor of
        `cov_re`.

        .. versionchanged:: 0.16.0

           If `use_sqrt` is True, the score is the derivative at the packed
           vector with the signs of its entries. The signs of the diagonal
           of the Cholesky factor and of the square roots of the variance
           components used to be dropped.

        """
        signed_params = None
        if type(params) is not MixedLMParams:
            if self.use_sqrt:
                # from_packed squares the square roots, so keep their signs
                signed_params = params
            params = MixedLMParams.from_packed(
                params, self.k_fe, self.k_re, self.use_sqrt, has_fe=False
            )
        elif profile_fe:
            # Do not change the fixed effects of the caller's parameters
            params = params.copy()

        if profile_fe:
            params.fe_params, sing = self.get_fe_params(params.cov_re, params.vcomp)

            if sing:
                msg = "Random effects covariance is singular"
                warnings.warn(
                    msg,
                    SingularMatrixWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

        if self.use_sqrt:
            if signed_params is None:
                signed_params = params.get_packed(use_sqrt=True, has_fe=False)
            score_fe, score_re, score_vc = self._score_sqrt(
                np.concatenate((params.fe_params, signed_params)),
                calc_fe=not profile_fe,
            )
        else:
            score_fe, score_re, score_vc = self.score_full(
                params, calc_fe=not profile_fe
            )

        if self._freepat is not None:
            score_fe *= self._freepat.fe_params
            score_re *= self._freepat.cov_re[self._freepat._ix]
            score_vc *= self._freepat.vcomp

        if profile_fe:
            return np.concatenate((score_re, score_vc))
        else:
            return np.concatenate((score_fe, score_re, score_vc))

    def score_full(self, params, calc_fe):
        """
        Return the score with respect to untransformed parameters

        Calculates the score vector for the profiled log-likelihood of
        the mixed effects model with respect to the parameterization
        in which the random effects covariance matrix is represented
        in its full form (not using the Cholesky factor).

        Parameters
        ----------
        params : MixedLMParams
            The parameter at which the score function is evaluated.
        calc_fe : bool
            If True, calculate the score vector for the fixed effects
            parameters.  If False, this vector is not calculated, and
            a vector of zeros is returned in its place.

        Returns
        -------
        score_fe : ndarray
            The score vector with respect to the fixed effects
            parameters.
        score_re : ndarray
            The score vector with respect to the random effects
            parameters (excluding variance components parameters).
        score_vc : ndarray
            The score vector with respect to variance components
            parameters.

        Notes
        -----
        `score_re` is taken with respect to the parameterization in
        which `cov_re` is represented through its lower triangle
        (without taking the Cholesky square root).

        """
        fe_params = params.fe_params
        cov_re = params.cov_re
        vcomp = params.vcomp

        try:
            cov_re_inv = np.linalg.inv(cov_re)
        except np.linalg.LinAlgError:
            cov_re_inv = np.linalg.pinv(cov_re)
            self._cov_sing += 1
        re_good = self._re_degenerate(cov_re)

        score_fe = np.zeros(self.k_fe)
        score_re = np.zeros(self.k_re2)
        score_vc = np.zeros(self.k_vc)

        # Handle the covariance penalty.
        if self.cov_pen is not None:
            score_re -= self.cov_pen.deriv(cov_re, cov_re_inv)

        # Handle the fixed effects penalty.
        if calc_fe and (self.fe_pen is not None):
            score_fe -= self.fe_pen.deriv(fe_params)

        # resid' V^{-1} resid, summed over the groups (a scalar)
        rvir = 0.0

        # exog' V^{-1} resid, summed over the groups (a k_fe
        # dimensional vector)
        xtvir = 0.0

        # exog' V^{_1} exog, summed over the groups (a k_fe x k_fe
        # matrix)
        xtvix = 0.0

        # V^{-1} exog' dV/dQ_jj exog V^{-1}, where Q_jj is the jj^th
        # covariance parameter.
        xtax = [
            0.0,
        ] * (self.k_re2 + self.k_vc)

        # Temporary related to the gradient of log |V|
        dlv = np.zeros(self.k_re2 + self.k_vc)

        # resid' V^{-1} dV/dQ_jj V^{-1} resid (a scalar)
        rvavr = np.zeros(self.k_re2 + self.k_vc)

        for group_ix, _group in enumerate(self.group_labels):

            vc_var = self._expand_vcomp(vcomp, group_ix)

            exog = self.exog_li[group_ix]
            ex_r = self._aex_r[group_ix]
            solver, _ = self._group_solver(group_ix, cov_re_inv, re_good, vc_var)

            # The residuals
            resid = self.endog_li[group_ix]
            if self.k_fe > 0:
                expval = np.dot(exog, fe_params)
                resid = resid - expval

            if self.reml:
                viexog = solver(exog)
                xtvix += np.dot(exog.T, viexog)

            # Contributions to the covariance parameter gradient
            vir = solver(resid)
            for jj, matl, matr, vsl, vsr, sym in self._gen_dV_dPar(
                ex_r, solver, group_ix
            ):
                dlv[jj] = _dotsum(matr, vsl)
                if not sym:
                    dlv[jj] += _dotsum(matl, vsr)

                ul = _dot(vir, matl)
                ur = ul.T if sym else _dot(matr.T, vir)
                ulr = np.dot(ul, ur)
                rvavr[jj] += ulr
                if not sym:
                    rvavr[jj] += ulr.T

                if self.reml:
                    ul = _dot(viexog.T, matl)
                    ur = ul.T if sym else _dot(matr.T, viexog)
                    ulr = np.dot(ul, ur)
                    xtax[jj] += ulr
                    if not sym:
                        xtax[jj] += ulr.T

            # Contribution of log|V| to the covariance parameter
            # gradient.
            if self.k_re > 0:
                score_re -= 0.5 * dlv[0 : self.k_re2]
            if self.k_vc > 0:
                score_vc -= 0.5 * dlv[self.k_re2 :]

            rvir += np.dot(resid, vir)

            if calc_fe:
                xtvir += np.dot(exog.T, vir)

        fac = self.n_totobs
        if self.reml:
            fac -= self.k_fe

        if calc_fe and self.k_fe > 0:
            score_fe += fac * xtvir / rvir

        if self.k_re > 0:
            score_re += 0.5 * fac * rvavr[0 : self.k_re2] / rvir
        if self.k_vc > 0:
            score_vc += 0.5 * fac * rvavr[self.k_re2 :] / rvir

        if self.reml:
            xtvixi = np.linalg.inv(xtvix)
            for j in range(self.k_re2):
                score_re[j] += 0.5 * _dotsum(xtvixi.T, xtax[j])
            for j in range(self.k_vc):
                score_vc[j] += 0.5 * _dotsum(xtvixi.T, xtax[self.k_re2 + j])

        return score_fe, score_re, score_vc

    def _score_sqrt(self, signed_params, calc_fe=True):
        """
        Return the score with respect to transformed parameters

        Calculates the score vector with respect to the
        parameterization in which the random effects covariance matrix
        is represented through its Cholesky square root.

        Parameters
        ----------
        signed_params : ndarray
            The packed parameters, including `fe_params`, with the Cholesky
            factor of `cov_re` and the square roots of `vcomp`.  The score
            depends on their signs, which repacking from `cov_re` and `vcomp`
            does not preserve.
        calc_fe : bool, optional
            If True, calculate the score vector for the fixed effects
            parameters.  If False, this vector is not calculated, and
            a vector of zeros is returned in its place.

        Returns
        -------
        score_fe : ndarray
            The score vector with respect to the fixed effects
            parameters.
        score_re : ndarray
            The score vector with respect to the random effects
            parameters (excluding variance components parameters).
        score_vc : ndarray
            The score vector with respect to variance components
            parameters.

        """
        params_obj = MixedLMParams.from_packed(
            signed_params, self.k_fe, self.k_re, use_sqrt=True, has_fe=True
        )
        score_fe, score_re, score_vc = self.score_full(params_obj, calc_fe=calc_fe)

        score_full = np.concatenate((score_fe, score_re, score_vc))
        scr = 0.0
        for i in range(len(signed_params)):
            v = self._lin[i] + 2 * np.dot(self._quad[i], signed_params)
            scr += score_full[i] * v
        score_fe = scr[0 : self.k_fe]
        score_re = scr[self.k_fe : self.k_fe + self.k_re2]
        score_vc = scr[self.k_fe + self.k_re2 :]

        return score_fe, score_re, score_vc

    def hessian(self, params):
        """
        Return the model's Hessian matrix

        Calculates the Hessian matrix for the linear mixed effects
        model with respect to the parameterization in which the
        covariance matrix is represented directly (without square-root
        transformation).

        Parameters
        ----------
        params : MixedLMParams or array_like
            The model parameters at which the Hessian is calculated.
            If array-like, must contain the packed parameters including the
            fixed effects parameters, with the random effects covariance
            and the variance components packed as in the optimization (as
            the Cholesky factor and square roots if the model's `use_sqrt`
            is True).

        Returns
        -------
        hess : 2d ndarray
            The Hessian matrix, evaluated at `params`.
        sing : bool
            If True, the random effects covariance matrix is singular or a
            variance component is zero. The Hessian is the limit as these
            variances go to zero, directions with a variance below 1e-10 are
            dropped from the covariance of the observations.

        """
        hess, sing, _ = self._hessian(params)
        return hess, sing

    def _hessian(self, params):
        """
        Return the Hessian, see `hessian`, and the gradient of the scale

        The gradient of the scale is the derivative of the profiled error
        variance with respect to the variance parameters. It is the total
        derivative if the fixed effects in `params` are their GLS estimates.
        """
        if type(params) is not MixedLMParams:
            params = MixedLMParams.from_packed(
                params, self.k_fe, self.k_re, use_sqrt=self.use_sqrt, has_fe=True
            )

        fe_params = params.fe_params
        vcomp = params.vcomp
        cov_re = params.cov_re
        sing = False

        re_good = None
        if self.k_re > 0:
            try:
                cov_re_inv = np.linalg.inv(cov_re)
            except np.linalg.LinAlgError:
                cov_re_inv = np.linalg.pinv(cov_re)
                sing = True
            re_good = self._re_degenerate(cov_re)
        else:
            cov_re_inv = np.empty((0, 0))

        # Blocks for the fixed and random effects parameters.
        hess_fe = 0.0
        hess_re = np.zeros((self.k_re2 + self.k_vc, self.k_re2 + self.k_vc))
        hess_fere = np.zeros((self.k_re2 + self.k_vc, self.k_fe))

        fac = self.n_totobs
        if self.reml:
            fac -= self.exog.shape[1]

        rvir = 0.0
        xtvix = 0.0
        xtax = [
            0.0,
        ] * (self.k_re2 + self.k_vc)
        m = self.k_re2 + self.k_vc
        B = np.zeros(m)
        D = np.zeros((m, m))
        F = [[0.0] * m for k in range(m)]
        for group_ix, _group in enumerate(self.group_labels):

            vc_var = self._expand_vcomp(vcomp, group_ix)
            if len(vc_var) > 0 and vc_var.min() < 1e-10:
                sing = True

            exog = self.exog_li[group_ix]
            ex_r = self._aex_r[group_ix]
            solver, _ = self._group_solver(group_ix, cov_re_inv, re_good, vc_var)

            # The residuals
            resid = self.endog_li[group_ix]
            if self.k_fe > 0:
                expval = np.dot(exog, fe_params)
                resid = resid - expval

            viexog = solver(exog)
            xtvix += np.dot(exog.T, viexog)
            vir = solver(resid)
            rvir += np.dot(resid, vir)

            for jj1, matl1, matr1, vsl1, vsr1, sym1 in self._gen_dV_dPar(
                ex_r, solver, group_ix
            ):

                ul = _dot(viexog.T, matl1)
                ur = _dot(matr1.T, vir)
                hess_fere[jj1, :] += np.dot(ul, ur)
                if not sym1:
                    ul = _dot(viexog.T, matr1)
                    ur = _dot(matl1.T, vir)
                    hess_fere[jj1, :] += np.dot(ul, ur)

                if self.reml:
                    ul = _dot(viexog.T, matl1)
                    ur = ul if sym1 else np.dot(viexog.T, matr1)
                    ulr = _dot(ul, ur.T)
                    xtax[jj1] += ulr
                    if not sym1:
                        xtax[jj1] += ulr.T

                ul = _dot(vir, matl1)
                ur = ul if sym1 else _dot(vir, matr1)
                B[jj1] += np.dot(ul, ur) * (1 if sym1 else 2)

                # V^{-1} * dV/d_theta
                E = [(vsl1, matr1)]
                if not sym1:
                    E.append((vsr1, matl1))

                for jj2, matl2, matr2, vsl2, vsr2, sym2 in self._gen_dV_dPar(
                    ex_r, solver, group_ix, jj1
                ):

                    re = sum([_multi_dot_three(matr2.T, x[0], x[1].T) for x in E])
                    vt = 2 * _dot(
                        _multi_dot_three(vir[None, :], matl2, re), vir[:, None]
                    )

                    if not sym2:
                        le = sum([_multi_dot_three(matl2.T, x[0], x[1].T) for x in E])
                        vt += 2 * _dot(
                            _multi_dot_three(vir[None, :], matr2, le), vir[:, None]
                        )

                    D[jj1, jj2] += np.squeeze(vt)
                    if jj1 != jj2:
                        D[jj2, jj1] += np.squeeze(vt)

                    rt = _dotsum(vsl2, re.T) / 2
                    if not sym2:
                        rt += _dotsum(vsr2, le.T) / 2

                    hess_re[jj1, jj2] += rt
                    if jj1 != jj2:
                        hess_re[jj2, jj1] += rt

                    if self.reml:
                        ev = sum([_dot(x[0], _dot(x[1].T, viexog)) for x in E])
                        u1 = _dot(viexog.T, matl2)
                        u2 = _dot(matr2.T, ev)
                        um = np.dot(u1, u2)
                        F[jj1][jj2] += um + um.T
                        if not sym2:
                            u1 = np.dot(viexog.T, matr2)
                            u2 = np.dot(matl2.T, ev)
                            um = np.dot(u1, u2)
                            F[jj1][jj2] += um + um.T

        hess_fe -= fac * xtvix / rvir
        hess_re = hess_re - 0.5 * fac * (D / rvir - np.outer(B, B) / rvir**2)
        hess_fere = -fac * hess_fere / rvir

        if self.reml:
            QL = [np.linalg.solve(xtvix, x) for x in xtax]
            for j1 in range(self.k_re2 + self.k_vc):
                for j2 in range(j1 + 1):
                    a = _dotsum(QL[j1].T, QL[j2])
                    a -= np.trace(np.linalg.solve(xtvix, F[j1][j2]))
                    a *= 0.5
                    hess_re[j1, j2] += a
                    if j1 > j2:
                        hess_re[j2, j1] += a

        # Put the blocks together to get the Hessian.
        m = self.k_fe + self.k_re2 + self.k_vc
        hess = np.zeros((m, m))
        hess[0 : self.k_fe, 0 : self.k_fe] = hess_fe
        hess[0 : self.k_fe, self.k_fe :] = hess_fere.T
        hess[self.k_fe :, 0 : self.k_fe] = hess_fere
        hess[self.k_fe :, self.k_fe :] = hess_re

        # The profiled scale is rvir / fac and B is minus the derivative of
        # rvir with respect to the variance parameters
        scale_grad = -B / fac

        return hess, sing, scale_grad

    def _cov_vparams(self, pcov, vparams, scale, scale_grad):
        """
        Return the covariance of the variance parameters in their own units

        `pcov` is the inverse of the negative profile Hessian, in which the
        variance parameters `vparams` are divided by `scale`. The returned
        covariance is that of `scale * vparams`, the lower triangle of
        `cov_re` followed by `vcomp`, by the delta method. It includes the
        uncertainty of `scale`, which needs only the second derivative of the
        log-likelihood in `scale` and `scale_grad`.
        """
        fac = self.n_totobs
        if self.reml:
            fac -= self.k_fe
        cov_vv = pcov[self.k_fe :, self.k_fe :]
        # Given the variance parameters, the inverse information of scale is
        # 2 * scale**2 / fac; the profiled scale depends on them through
        # scale_grad.
        cov_vs = cov_vv @ scale_grad
        var_s = 2 * scale**2 / fac + scale_grad @ cov_vs
        cross = scale * np.outer(cov_vs, vparams)
        return scale**2 * cov_vv + cross + cross.T + var_s * np.outer(vparams, vparams)

    def get_scale(self, fe_params, cov_re, vcomp):
        """
        Return the estimated error variance based on given estimates
        of the slopes and random effects covariance matrix

        Parameters
        ----------
        fe_params : array_like
            The regression slope estimates
        cov_re : 2d array_like
            Estimate of the random effects covariance matrix
        vcomp : array_like
            Estimate of the variance components

        Returns
        -------
        scale : float
            The estimated error variance.

        Notes
        -----
        If the random effects covariance matrix is singular or a variance
        component is zero, then directions with a variance below 1e-10 are
        dropped from the covariance of the observations, which is the limit as
        these variances go to zero.

        """
        try:
            cov_re_inv = np.linalg.inv(cov_re)
        except np.linalg.LinAlgError:
            cov_re_inv = np.linalg.pinv(cov_re)
            warnings.warn(
                _warn_cov_sing,
                SingularMatrixWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        re_good = self._re_degenerate(cov_re)

        qf = 0.0
        for group_ix, _group in enumerate(self.group_labels):

            vc_var = self._expand_vcomp(vcomp, group_ix)

            exog = self.exog_li[group_ix]

            solver, _ = self._group_solver(group_ix, cov_re_inv, re_good, vc_var)

            # The residuals
            resid = self.endog_li[group_ix]
            if self.k_fe > 0:
                expval = np.dot(exog, fe_params)
                resid = resid - expval

            mat = solver(resid)
            qf += np.dot(resid, mat)

        if self.reml:
            qf /= self.n_totobs - self.k_fe
        else:
            qf /= self.n_totobs

        return float(qf)

    def fit(
        self,
        start_params=None,
        reml=True,
        niter_sa=0,
        do_cg=True,
        fe_pen=None,
        cov_pen=None,
        free=None,
        full_output=False,
        method=None,
        use_t=None,
        **fit_kwargs,
    ):
        """
        Fit a linear mixed model to the data

        Parameters
        ----------
        start_params : array_like or MixedLMParams, optional
            Starting values for the profile log-likelihood.  If not a
            `MixedLMParams` instance, this should be an array
            containing the packed parameters for the profile
            log-likelihood, with or without the fixed effects
            parameters in front, and with the random effects covariance
            and the variance components packed as determined by
            `use_sqrt` of the model.  The fixed effects parameters are
            not used, they are profiled out, except for those held fixed
            by `free`.
        reml : bool, optional
            If true, fit according to the REML likelihood, else
            fit the standard likelihood using ML.

            .. versionchanged:: 0.16.0

               `reml`, `cov_pen` and `free` are used by `loglike`, `score`
               and `hessian` of the model only during the fit, and `llf`
               of the results uses the ones of its fit.  They were kept on
               the model, so that later calls of these methods, and `llf`
               of the results of an earlier fit, used the ones of the last
               fit.  Use `llf` of the results for the log-likelihood of a
               fit.
        niter_sa : int, optional
            Currently this argument is ignored and has no effect
            on the results.  A value greater than 0 gives a
            ValueWarning.
        do_cg : bool, optional
            If False, the optimization is skipped and a results
            object at the given (or default) starting values is
            returned. The attribute ``converged`` of the results is
            False in this case.
        fe_pen : Penalty object, optional
            A penalty on the fixed effects.  The model is first fit without
            it.  Then, with the covariance `V` of the observations of that
            fit held fixed, the fixed effects `b` maximize
            ``-(y - X b)' V^{-1} (y - X b) / 2 - fe_pen.func(b)``.  The
            other results are those of `MixedLM.fit_regularized`.

            .. versionchanged:: 0.16.0

               The fixed effects are penalized with the variances held
               fixed.  The penalty only entered the profile likelihood,
               in which the fixed effects are the unpenalized GLS
               estimates, so the fixed effects were hardly changed.
        cov_pen : CovariancePenalty object, optional
            A penalty for the random effects covariance matrix
        free : MixedLMParams object, optional
            If not `None`, this is a mask that allows parameters to be
            held fixed at specified values.  A 1 indicates that the
            corresponding parameter is estimated, a 0 indicates that
            it is fixed at its starting value.  Setting the `cov_re`
            component to the identity matrix fits a model with
            independent random effects.  Note that some optimization
            methods do not respect this constraint (bfgs and lbfgs both
            work).

            Fixed effects with a 0 are held at their values in
            `start_params`, 0 if it has no fixed effects.  The model is
            then fit to `endog` minus their contribution, with the other
            columns of `exog`, as with an offset; with `reml` the
            restricted likelihood only accounts for the estimated fixed
            effects.  Parameters that are held fixed have a standard
            error of 0 (their rows and columns of `cov_params` are 0),
            and they are not counted in `aic` and `bic`.

            .. versionchanged:: 0.16.0

               Fixed effects with a 0 in `free` are held at their
               starting values.  They were estimated by GLS like the
               others, but got a standard error of 0 and were not counted
               in `aic` and `bic`.
        full_output : bool, optional
            If true, the attribute `hist` of the results is a list that
            holds the return values of the last optimization
            (`mle_retvals`), with the iteration history (``"allvecs"``)
            for the optimizers that provide it.  Otherwise `hist` is
            None.
        method : str or list of str, optional
            Optimization method.  Can be a scipy.optimize method name,
            or a list of such names to be tried in sequence.  The
            default is ``["bfgs", "lbfgs", "cg"]``.  "newton" and "ncg"
            are not available.
        use_t : bool, optional
            If False, the default, the p-values, confidence intervals, tests
            and summary of the results use the normal distribution for the
            fixed effects. If True, they use the t distribution, see Notes.
            The standard errors are the same.

            .. versionchanged:: 0.16.0

               `use_t` was ignored with a FutureWarning, the normal
               distribution was always used.

        **fit_kwargs
            Additional keyword arguments passed to the optimizer:
            "gtol", "maxiter", "eps", "maxcor", "ftol", "tol", "disp" and
            "maxls".  Other keyword arguments are ignored with a
            FutureWarning.

        Returns
        -------
        MixedLMResults
            The model instance containing the fitted results.  Its
            attributes `mle_retvals` and `mle_settings` hold the return
            values and the settings of the last optimization, or None if
            `do_cg` is False.

            .. versionchanged:: 0.16.0

               `mle_retvals` and `mle_settings` were added to the results.

        Notes
        -----
        With ``use_t=True`` the degrees of freedom of a fixed effect follow
        the rule of the R package nlme. For a covariate that is constant
        within every group, the intercept included, they are the number of
        groups minus the number of such covariates. For a covariate that
        varies within groups, they are the number of observations minus the
        number of groups and the number of such covariates. nlme gives the
        intercept the second number. Fixed effects held fixed by `free` are
        not counted. `df_resid_inference` of the results has one value for
        each parameter, infinite for the variance parameters. A test of
        several fixed effects uses the smallest value of those involved.

        The t distribution is not exact here. The rule was chosen by a
        simulation of the tests of one fixed effect with 6 to 50 groups. With
        few groups, the tests of a covariate that also has a random slope
        still reject too often.
        """
        use_t = _validate_use_t(use_t)
        _allowed_kwargs = [
            "gtol",
            "maxiter",
            "eps",
            "maxcor",
            "ftol",
            "tol",
            "disp",
            "maxls",
        ]
        disallowed_kwargs = sorted(set(fit_kwargs).difference(_allowed_kwargs))
        if disallowed_kwargs:
            disallowed = ", ".join(disallowed_kwargs)
            ending = "s" if len(disallowed_kwargs) > 1 else ""
            warnings.warn(
                f"Argument{ending} {disallowed} not used by MixedLM.fit. Future versions will raise "
                "on these arguments.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            fit_kwargs = {k: v for k, v in fit_kwargs.items()
                          if k in _allowed_kwargs}

        if method is None:
            method = ["bfgs", "lbfgs", "cg"]
        elif isinstance(method, str):
            method = [method]

        for meth in method:
            if meth.lower() in ["newton", "ncg"]:
                raise ValueError(f"method {meth} not available for MixedLM")

        if fe_pen is not None:
            # The variances of the unpenalized fit, as for the L1 penalty
            # in fit_regularized
            mdf = self.fit(
                start_params=start_params,
                reml=reml,
                niter_sa=niter_sa,
                do_cg=do_cg,
                cov_pen=cov_pen,
                free=free,
                full_output=full_output,
                method=method,
                **fit_kwargs,
            )._results
            fe_params, converged = self._penalized_fe_params(fe_pen, mdf)
            with self._fit_state(mdf.reml, mdf.cov_pen, mdf.freepat):
                results = self._penalized_results(
                    mdf, fe_params, mdf.converged and converged
                )
        else:
            # loglike, score and hessian use the settings of the fit only
            # during the fit
            with self._fit_state(reml, cov_pen, free):
                results = self._fit(
                    start_params,
                    reml,
                    niter_sa,
                    do_cg,
                    cov_pen,
                    free,
                    full_output,
                    method,
                    **fit_kwargs,
                )

        if use_t:
            self._set_use_t(results._results)
        return results

    def _set_use_t(self, results):
        """Use the t distribution for the fixed effects of `results`"""
        # the between-within rule, see the Notes of fit
        between = np.all([np.ptp(ex, axis=0) == 0 for ex in self.exog_li], axis=0)
        free = self._fe_free(results.freepat)
        df_between = self.n_groups - np.sum(between & free)
        df_within = self.nobs - self.n_groups - np.sum(~between & free)
        df = np.full(len(results.params), np.inf)
        df[: self.k_fe] = np.where(between, df_between, df_within)
        results.use_t = True
        results.df_resid_inference = df

    @contextlib.contextmanager
    def _fit_state(self, reml, cov_pen, free):
        """
        Set the settings of a fit that loglike, score and hessian use

        The settings before are restored afterwards, so that the settings of
        a fit are not used by later calls.
        """
        names = ("reml", "cov_pen", "fe_pen", "_freepat")
        before = [getattr(self, name, None) for name in names]
        self.reml = reml
        self.cov_pen = cov_pen
        # fit penalizes the fixed effects after the fit of the variances
        self.fe_pen = None
        self._freepat = free
        try:
            yield
        finally:
            for name, value in zip(names, before, strict=True):
                setattr(self, name, value)

    def _fit(
        self,
        start_params,
        reml,
        niter_sa,
        do_cg,
        cov_pen,
        free,
        full_output,
        method,
        **fit_kwargs,
    ):
        """The fit without a penalty on the fixed effects, see `fit`"""
        self._cov_sing = 0

        if full_output:
            hist = []
        else:
            hist = None

        if start_params is None:
            params = MixedLMParams(self.k_fe, self.k_re, self.k_vc)
            params.fe_params = np.zeros(self.k_fe)
            params.cov_re = np.eye(self.k_re)
            params.vcomp = np.ones(self.k_vc)
        elif isinstance(start_params, MixedLMParams):
            params = start_params
        # It's a packed array
        elif len(start_params) == self.k_fe + self.k_re2 + self.k_vc:
            params = MixedLMParams.from_packed(
                start_params, self.k_fe, self.k_re, self.use_sqrt, has_fe=True
            )
        elif len(start_params) == self.k_re2 + self.k_vc:
            params = MixedLMParams.from_packed(
                start_params, self.k_fe, self.k_re, self.use_sqrt, has_fe=False
            )
        else:
            raise ValueError("invalid start_params")

        fe_free = self._fe_free(free)
        if not fe_free.all():
            return self._fit_fe_fixed(
                params,
                fe_free,
                free,
                reml=reml,
                niter_sa=niter_sa,
                do_cg=do_cg,
                cov_pen=cov_pen,
                full_output=full_output,
                method=method,
                **fit_kwargs,
            )

        if do_cg:
            fit_kwargs["retall"] = hist is not None
            if "disp" not in fit_kwargs:
                fit_kwargs["disp"] = False
            packed = params.get_packed(use_sqrt=self.use_sqrt, has_fe=False)

            if niter_sa > 0:
                warnings.warn(
                    "niter_sa is currently ignored",
                    ValueWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

            # Try optimizing one or more times
            for j in range(len(method)):
                rslt = super().fit(
                    start_params=packed,
                    skip_hessian=True,
                    method=method[j],
                    **fit_kwargs,
                )
                if rslt.mle_retvals["converged"]:
                    break
                packed = rslt.params
                if j + 1 < len(method):
                    next_method = method[j + 1]
                    warnings.warn(
                        f"Retrying MixedLM optimization with {next_method}",
                        ConvergenceWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
                else:
                    msg = (
                        "MixedLM optimization failed, trying a different optimizer "
                        "may help."
                    )
                    warnings.warn(
                        msg,
                        ConvergenceWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )

            # The optimization succeeded
            params = np.atleast_1d(rslt.params)
            if hist is not None:
                hist.append(rslt.mle_retvals)

            converged = rslt.mle_retvals["converged"]
            # The return values and settings of the last optimization
            mle_retvals = rslt.mle_retvals
            mle_settings = rslt.mle_settings
            if not converged:
                gn = self.score(rslt.params)
                gn = np.sqrt(np.sum(gn**2))
                msg = f"Gradient optimization failed, |grad| = {gn:f}"
                warnings.warn(
                    msg,
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        else:
            # No optimization, use the starting values as the estimates
            params = params.get_packed(use_sqrt=self.use_sqrt, has_fe=False)
            converged = False
            mle_retvals = mle_settings = None

        # Convert to the final parameterization (i.e., undo the square
        # root transform of the covariance matrix, and the profiling
        # over the error variance).
        params = MixedLMParams.from_packed(
            params, self.k_fe, self.k_re, use_sqrt=self.use_sqrt, has_fe=False
        )
        cov_re_unscaled = params.cov_re
        vcomp_unscaled = params.vcomp
        fe_params, sing = self.get_fe_params(cov_re_unscaled, vcomp_unscaled)
        params.fe_params = fe_params
        scale = self.get_scale(fe_params, cov_re_unscaled, vcomp_unscaled)
        cov_re = scale * cov_re_unscaled
        vcomp = scale * vcomp_unscaled

        f1 = (self.k_re > 0) and (np.min(np.abs(np.diag(cov_re))) < 0.01)
        f2 = (self.k_vc > 0) and (np.min(np.abs(vcomp)) < 0.01)
        if f1 or f2:
            msg = "The MLE may be on the boundary of the parameter space."
            warnings.warn(
                msg, ConvergenceWarning, stacklevel=_stacklevel_outside_statsmodels()
            )

        # Compute the Hessian at the MLE.  Note that this is the
        # Hessian with respect to the random effects covariance matrix
        # (not its square root).  It is used for obtaining standard
        # errors, not for optimization.
        hess, sing, scale_grad = self._hessian(params)
        if sing:
            warnings.warn(
                _warn_cov_sing,
                SingularMatrixWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        hess_diag = np.diag(hess)
        if free is not None:
            pcov = np.zeros_like(hess)
            pat = self._freepat.get_packed(use_sqrt=False, has_fe=True)
            ii = np.flatnonzero(pat)
            hess_diag = hess_diag[ii]
            if len(ii) > 0:
                hess1 = hess[np.ix_(ii, ii)]
                pcov[np.ix_(ii, ii)] = np.linalg.inv(-hess1)
        else:
            pcov = np.linalg.inv(-hess)
        if np.any(hess_diag >= 0):
            msg = (
                "The Hessian matrix at the estimated parameter values is not "
                "positive definite."
            )
            warnings.warn(
                msg, ConvergenceWarning, stacklevel=_stacklevel_outside_statsmodels()
            )

        # Prepare a results class instance
        params_packed = params.get_packed(use_sqrt=False, has_fe=True)
        results = MixedLMResults(self, params_packed, pcov / scale)
        results._cov_vparams = self._cov_vparams(
            pcov, params_packed[self.k_fe :], scale, scale_grad
        )
        results.params_object = params
        results.fe_params = fe_params
        results.cov_re = cov_re
        results.vcomp = vcomp
        results.scale = scale
        results.cov_re_unscaled = cov_re_unscaled
        results.method = "REML" if self.reml else "ML"
        results.converged = converged
        results.hist = hist
        results.mle_retvals = mle_retvals
        results.mle_settings = mle_settings
        results.reml = self.reml
        results.cov_pen = self.cov_pen
        results.k_fe = self.k_fe
        results.k_re = self.k_re
        results.k_re2 = self.k_re2
        results.k_vc = self.k_vc
        results.use_sqrt = self.use_sqrt
        results.freepat = self._freepat

        return MixedLMResultsWrapper(results)

    def _fe_free(self, free):
        """
        Return a boolean array that is True for the estimated fixed effects

        A fixed effect with a 0 in `free.fe_params` is held fixed.
        """
        fe_free = np.ones(self.k_fe, dtype=bool)
        if free is not None and free.fe_params is not None:
            fe_free = np.asarray(free.fe_params).reshape(-1) != 0
        return fe_free

    def _fit_fe_fixed(self, params, fe_free, free, **kwargs):
        """
        Fit with the fixed effects where `fe_free` is False held fixed

        The fixed effects are held at their values in `params`, the starting
        values.  The model is fit to endog minus the contribution of these
        fixed effects, with the columns of exog of the other fixed effects,
        and the results are mapped back to this model.
        """
        fe_start = np.zeros(self.k_fe)
        if params.fe_params is not None:
            fe_start = np.asarray(params.fe_params, dtype=float).reshape(-1)
        fe_held = ~fe_free
        endog = self.endog - np.dot(self.exog[:, fe_held], fe_start[fe_held])

        # The group labels in the order of self.group_labels, so that the
        # variance component matrices, which are in that order, still match
        groups = np.empty(self.nobs, dtype=np.int64)
        for group_ix, group in enumerate(self.group_labels):
            groups[self.row_indices[group]] = group_ix
        model = MixedLM(
            endog,
            self.exog[:, fe_free],
            groups,
            exog_re=self.exog_re if self.k_re > 0 else None,
            exog_vc=self.exog_vc if self.k_vc > 0 else None,
            use_sqrt=self.use_sqrt,
        )
        start = MixedLMParams.from_components(
            fe_start[fe_free], cov_re=params.cov_re, vcomp=params.vcomp
        )
        free_sub = MixedLMParams.from_components(
            np.ones(int(fe_free.sum())), cov_re=free.cov_re, vcomp=free.vcomp
        )
        res_sub = model.fit(start_params=start, free=free_sub, **kwargs)._results

        fe_params = fe_start.copy()
        fe_params[fe_free] = res_sub.fe_params
        params_object = MixedLMParams.from_components(
            fe_params,
            cov_re=res_sub.params_object.cov_re,
            vcomp=res_sub.params_object.vcomp,
        )
        params_packed = params_object.get_packed(use_sqrt=False, has_fe=True)
        # The fixed effects held fixed have no variance
        ix = np.concatenate(
            (np.flatnonzero(fe_free), np.arange(self.k_fe, len(params_packed)))
        )
        cov_params = np.zeros((len(params_packed), len(params_packed)))
        cov_params[np.ix_(ix, ix)] = res_sub.normalized_cov_params

        results = MixedLMResults(self, params_packed, cov_params)
        # The other attributes of fit are the same as for the reduced model
        attrs = [
            "_cov_vparams",
            "cov_re",
            "vcomp",
            "scale",
            "cov_re_unscaled",
            "method",
            "converged",
            "hist",
            "reml",
            "cov_pen",
            "k_re",
            "k_re2",
            "k_vc",
            "use_sqrt",
            "mle_retvals",
            "mle_settings",
        ]
        for attr in attrs:
            if hasattr(res_sub, attr):
                setattr(results, attr, getattr(res_sub, attr))
        results.params_object = params_object
        results.fe_params = fe_params
        results.k_fe = self.k_fe
        results.freepat = free
        # The log-likelihood of the reduced model, the restricted one if
        # reml, which only accounts for the estimated fixed effects
        results._llf_fe_fixed = res_sub.llf

        return MixedLMResultsWrapper(results)

    def get_distribution(self, params, scale, exog):
        """
        Return a random number generator for the model's distribution

        Parameters
        ----------
        params : array_like
            A parameter vector defining a mixed linear model, as `params`
            of the results: the fixed effects parameters, the lower
            triangle of the random effects covariance matrix and the
            variance components, in that order.  The random effects and
            variance components parameters are divided by `scale`.
        scale : scalar
            The unexplained variance
        exog : None or array_like
            An array of fixed effect covariates.  If None, model.exog
            is used.

        Returns
        -------
        _mixedlm_distribution
            The distribution instance, which can be used to simulate
            data from the model via its `rvs` method.
        """
        return _mixedlm_distribution(self, params, scale, exog)


class _mixedlm_distribution:
    """
    A private class for simulating data from a given mixed linear model

    Parameters
    ----------
    model : MixedLM instance
        A mixed linear model
    params : array_like
        A parameter vector defining a mixed linear model.  See
        notes for more information.
    scale : scalar
        The unexplained variance
    exog : None or array_like
        An array of fixed effect covariates.  If None, model.exog
        is used.

    Notes
    -----
    The params array is a vector containing fixed effects parameters,
    random effects parameters, and variance component parameters, in
    that order.  The lower triangle of the random effects covariance
    matrix is stored.  The random effects and variance components
    parameters are divided by the scale parameter.

    This class is used in Mediation, and possibly elsewhere.

    """

    def __init__(self, model, params, scale, exog):

        self.model = model
        self.exog = _to_float(exog) if exog is not None else model.exog

        po = MixedLMParams.from_packed(params, model.k_fe, model.k_re, False, True)

        self.fe_params = po.fe_params
        self.cov_re = scale * po.cov_re
        self.vcomp = scale * po.vcomp
        self.scale = scale

        group_idx = np.zeros(model.nobs, dtype=int)
        for k, g in enumerate(model.group_labels):
            group_idx[model.row_indices[g]] = k
        self.group_idx = group_idx

    @deprecate_kwarg("random_state", "rng")
    def rvs(self, n, rng=None):
        """
        Return a vector of simulated values from a mixed linear
        model

        Parameters
        ----------
        n : int
            Ignored, but required by the interface.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used.
        random_state : {None, int, array_like of int, numpy.random.Generator, numpy.random.RandomState}, optional
            .. deprecated:: 0.15

               random_state has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.

        Returns
        -------
        ndarray
            The simulated endog values.
        """
        model = self.model

        # Fixed effects
        y = np.dot(self.exog, self.fe_params)

        # Random effects, a model with only variance components has none
        rng = check_random_state(rng)
        u = rng.normal(size=(model.n_groups, model.k_re))
        if model.k_re > 0:
            try:
                factor = _cholesky(self.cov_re)
            except np.linalg.LinAlgError:
                # A singular covariance matrix has no Cholesky factor
                w, v = np.linalg.eigh(self.cov_re)
                factor = v * np.sqrt(np.clip(w, 0, None))
            u = np.dot(u, factor.T)
            y += (u[self.group_idx, :] * model.exog_re).sum(1)

        # Variance components
        for j, _ in enumerate(model.exog_vc.names):
            ex = model.exog_vc.mats[j]
            v = self.vcomp[j]
            for i, g in enumerate(model.group_labels):
                exg = ex[i]
                ii = model.row_indices[g]
                u = rng.normal(size=exg.shape[1])
                y[ii] += np.sqrt(v) * _dot(exg, u)

        # Residual variance
        y += np.sqrt(self.scale) * rng.normal(size=len(y))

        return y


def _is_restriction_tuple(restrictions):
    # Whether restrictions is a tuple (R, q). A tuple of numbers is a single
    # restriction, and a tuple of rows of the same length is a matrix.
    if not isinstance(restrictions, tuple) or len(restrictions) != 2:
        return False
    r_matrix, q_matrix = restrictions
    ndim = np.ndim(r_matrix)
    return ndim == 2 or (
        ndim == 1 and (np.ndim(q_matrix) == 0 or len(q_matrix) != len(r_matrix))
    )


class MixedLMResults(base.LikelihoodModelResults, base.ResultMixin):
    """
    Class to contain results of fitting a linear mixed effects model

    MixedLMResults inherits from statsmodels.LikelihoodModelResults

    Parameters
    ----------
    model : MixedLM
        The fitted model.
    params : ndarray
        The packed parameter vector of the profile parameterization, see
        `params` below.
    cov_params : ndarray
        The covariance matrix of `params` divided by `scale`, which is
        stored as `normalized_cov_params`.

    Attributes
    ----------
    model : MixedLM
        Pointer to MixedLM model instance that called fit.
    normalized_cov_params : ndarray
        The sampling covariance matrix of the estimates
    params : ndarray
        A packed parameter vector for the profile parameterization.
        The first `k_fe` elements are the estimated fixed effects
        coefficients.  The remaining elements are the estimated
        variance parameters.  The variance parameters are all divided
        by `scale` and are not the variance parameters shown
        in the summary.
    fe_params : ndarray
        The fitted fixed-effects coefficients
    cov_re : ndarray
        The fitted random-effects covariance matrix
    bse_fe : ndarray
        The standard errors of the fitted fixed effects coefficients
    bse_re : ndarray
        The standard errors of the fitted random effects covariance
        matrix and variance components.  The first `k_re * (k_re + 1) / 2`
        parameters are the standard errors for the lower triangle of
        `cov_re`, the remaining elements are the standard errors for
        the variance components.  They are in the units of `cov_re` and
        `vcomp`, not of the variance parameters in `params`, and include
        the uncertainty of `scale`.
    mle_retvals : dict or None
        The return values of the last optimization of `MixedLM.fit`, for
        example ``"converged"`` and ``"iterations"``, as for other
        likelihood models.  None if no optimization was done.

        .. versionadded:: 0.16.0
    mle_settings : dict or None
        The settings of the last optimization of `MixedLM.fit`, for
        example ``"optimizer"`` and ``"maxiter"``.  None if no optimization
        was done.

        .. versionadded:: 0.16.0

    See Also
    --------
    statsmodels.LikelihoodModelResults

    """

    # the values for results pickled by statsmodels 0.15, which lack them
    _fe_nonzero = None
    _llf_fe_fixed = None

    def __init__(self, model, params, cov_params):

        super().__init__(model, params, normalized_cov_params=cov_params)
        self.nobs = self.model.nobs
        exog = self.model.exog
        rank = np_matrix_rank(exog)
        self.df_resid = self.nobs - rank
        # The fixed effects that are counted in aic and bic, all if None
        self._fe_nonzero = None
        # The log-likelihood if fixed effects are held fixed by free
        self._llf_fe_fixed = None

    @cache_readonly
    def fittedvalues(self):
        """
        Return the fitted values for the model

        The fitted values reflect the mean structure specified by the
        fixed effects and the predicted random effects.
        """
        fit = np.dot(self.model.exog, self.fe_params)
        re = self.random_effects
        for group_ix, group in enumerate(self.model.group_labels):
            ix = self.model.row_indices[group]

            # The columns of exog_re and of the variance components, a sparse
            # array if the variance components are sparse
            mat = self.model._aex_r[group_ix]

            fit[ix] += _dot(mat, re[group].to_numpy())

        return fit

    @cache_readonly
    def resid(self):
        """
        Return the residuals for the model

        The residuals reflect the mean structure specified by the
        fixed effects and the predicted random effects.
        """
        return self.model.endog - self.fittedvalues

    @cache_readonly
    def bse_fe(self):
        """Return the standard errors of the fixed effect regression coefficients."""
        p = self.model.exog.shape[1]
        return np.sqrt(np.diag(self.cov_params())[0:p])

    @cache_readonly
    def bse_re(self):
        """
        Return the standard errors of the variance parameters

        The first `k_re x (k_re + 1) / 2` elements of the returned array
        are the standard errors of the lower triangle of `cov_re`.
        The remaining elements are the standard errors of the variance
        components. They are in the units of `cov_re` and `vcomp`, unlike
        the variance parameters in `params`, and include the uncertainty
        of `scale`.

        Note that the sampling distribution of variance parameters is
        strongly skewed unless the sample size is large, so these
        standard errors may not give meaningful confidence intervals
        or p-values if used in the usual way.

        .. versionchanged:: 0.16.0

           The standard errors were off by about a factor of the square
           root of `scale` and did not include the uncertainty of `scale`.
        """
        cov_vparams = getattr(self, "_cov_vparams", None)
        if cov_vparams is None:
            cov_vparams = self._cov_vparams = self._cov_vparams_from_model()
        return np.sqrt(np.diag(cov_vparams))

    def _cov_vparams_from_model(self):
        """
        Return the covariance of the variance parameters for old results

        Results pickled by statsmodels 0.15.0 or earlier do not have it. It is
        computed as in fit, from the Hessian at the estimates, which needs the
        model's exog. After remove_data it is not available and is NaN.
        """
        model = self.model
        k_fe = model.k_fe
        k_vparams = len(self.params) - k_fe
        if model.exog is None:
            return np.full((k_vparams, k_vparams), np.nan)
        pcov = self.normalized_cov_params * self.scale
        with model._fit_state(self.reml, self.cov_pen, self.freepat):
            _, _, scale_grad = model._hessian(self.params_object)
            return model._cov_vparams(
                pcov, self.params[k_fe:], self.scale, scale_grad
            )

    def _expand_re_names(self, group_ix):
        names = list(self.model.data.exog_re_names)

        for j, v in enumerate(self.model.exog_vc.names):
            vg = self.model.exog_vc.colnames[j][group_ix]
            na = [f"{v}[{s}]" for s in vg]
            names.extend(na)

        return names

    @cache_readonly
    def random_effects(self):
        """
        The conditional means of random effects given the data

        Returns
        -------
        random_effects : dict of Series
            A dictionary mapping the distinct `group` values to the
            conditional means of the random effects for the group
            given the data.

        Notes
        -----
        If the random effects covariance matrix is singular or a variance
        component is zero, then directions with a variance below 1e-10
        relative to `scale` are dropped, as in the log-likelihood. Their
        conditional means are zero.

        .. versionchanged:: 0.16.0

           A singular random effects covariance matrix raised a ValueError,
           and a variance component of zero gave a RuntimeWarning.
        """
        k_re = self.k_re
        cov_re, vcomp, group_solver = self._unscaled_solver()
        ranef_dict = {}
        for group_ix, group in enumerate(self.model.group_labels):

            endog = self.model.endog_li[group_ix]
            exog = self.model.exog_li[group_ix]
            ex_r = self.model._aex_r[group_ix]
            vc_var = self.model._expand_vcomp(vcomp, group_ix)

            # Get the residuals relative to fixed effects
            resid = endog
            if self.k_fe > 0:
                expval = np.dot(exog, self.fe_params)
                resid = resid - expval

            # The covariance of the observations is scale times the one of
            # the solver, and the variances are scale times cov_re and vcomp
            vir = group_solver(group_ix, vc_var)(resid)

            xtvir = _dot(ex_r.T, vir)

            xtvir[0:k_re] = np.dot(cov_re, xtvir[0:k_re])
            xtvir[k_re:] *= vc_var
            ranef_dict[group] = pd.Series(xtvir, index=self._expand_re_names(group_ix))

        return ranef_dict

    def _unscaled_solver(self):
        """
        Return cov_re and vcomp divided by scale, and the solvers of the groups

        The third return value is a function that, given the index of a group
        and the expanded variance components divided by scale, returns a
        solver for the covariance of the observations of the group divided by
        scale, see `MixedLM._group_solver`. Directions of cov_re with an
        eigenvalue below 1e-10 and variance components below 1e-10 are
        dropped.
        """
        model = self.model
        cov_re = self.cov_re / self.scale
        re_good = model._re_degenerate(cov_re)
        cov_re_inv = np.empty((0, 0))
        if self.k_re > 0 and re_good is None:
            cov_re_inv = np.linalg.inv(cov_re)

        def group_solver(group_ix, vc_var):
            return model._group_solver(group_ix, cov_re_inv, re_good, vc_var)[0]

        return cov_re, self.vcomp / self.scale, group_solver

    @cache_readonly
    def random_effects_cov(self):
        """
        Return the conditional covariance matrix of the random
        effects for each group given the data

        Returns
        -------
        random_effects_cov : dict of DataFrame
            A dictionary mapping the distinct values of the `group`
            variable to the conditional covariance matrix of the
            random effects given the data.

        Notes
        -----
        If the random effects covariance matrix is singular or a variance
        component is zero, then directions with a variance below 1e-10
        relative to `scale` are dropped, as in the log-likelihood. Their
        conditional variances are zero.

        .. versionchanged:: 0.16.0

           A singular random effects covariance matrix raised an
           AttributeError, and a variance component of zero gave a
           RuntimeWarning.
        """
        cov_re, vcomp, group_solver = self._unscaled_solver()

        ranef_dict = {}
        for group_ix in range(self.model.n_groups):

            ex_r = self.model._aex_r[group_ix]
            label = self.model.group_labels[group_ix]
            vc_var = self.model._expand_vcomp(vcomp, group_ix)

            solver = group_solver(group_ix, vc_var)

            n = ex_r.shape[0]
            m = cov_re.shape[0]
            mat1 = np.empty((n, m + len(vc_var)))
            # ex_r is sparse if the variance components are
            mat1[:, 0:m] = _dot(ex_r[:, 0:m], cov_re)
            mat1[:, m:] = _dot(ex_r[:, m:], np.diag(vc_var))
            mat2 = solver(mat1)
            mat2 = np.dot(mat1.T, mat2)

            v = -mat2
            v[0:m, 0:m] += cov_re
            ix = np.arange(m, v.shape[0])
            v[ix, ix] += vc_var
            # The covariance of the solver and the variances are divided by
            # scale
            v *= self.scale
            na = self._expand_re_names(group_ix)
            v = pd.DataFrame(v, index=na, columns=na)
            ranef_dict[label] = v

        return ranef_dict

    # Need to override since t-tests are only used for fixed effects
    # parameters.
    def _pad_restrictions(self, r_matrix, func):
        """
        Add columns of zeros for the variance parameters to restrictions

        Parameters
        ----------
        r_matrix : array_like, str or tuple
            The restrictions as passed to `func`.
        func : str
            The name of the method that the user called, for the messages.

        Returns
        -------
        array_like, str or tuple
            The restrictions on all parameters if `r_matrix` has one column
            per fixed effect. Otherwise, `r_matrix` is returned unchanged.
        """
        if isinstance(r_matrix, (str, dict)) or (
            isinstance(r_matrix, (list, tuple))
            and any(isinstance(r, str) for r in r_matrix)
        ):
            return r_matrix
        is_tuple = _is_restriction_tuple(r_matrix)
        shape = np.shape(r_matrix[0] if is_tuple else r_matrix)
        if len(shape) not in (1, 2) or shape[-1] != self.k_fe:
            return r_matrix
        # the columns of a DataFrame are matched to the fixed effects
        r_matrix = _match_constraint_labels(
            r_matrix, self.model.exog_names, f"{type(self).__name__}.{func}"
        )
        r_matrix, q_matrix = r_matrix if is_tuple else (r_matrix, None)
        r_matrix = np.atleast_2d(array_like(r_matrix, "r_matrix", maxdim=2))
        r_matrix = np.pad(r_matrix, ((0, 0), (0, self.k_re2 + self.k_vc)))
        return (r_matrix, q_matrix) if is_tuple else r_matrix

    def t_test(self, r_matrix, use_t=None, *, future_shape=None):
        """
        Compute a t-test for each linear hypothesis of the form Rb = q

        Parameters
        ----------
        r_matrix : array_like, str, list of str or tuple
            A restriction matrix with one column per fixed effect, tested
            against zero, or linear restrictions on named fixed effects given
            as a comma-separated string or a list of strings. A
            one-dimensional array is a single restriction. A tuple of arrays
            in the form (R, q) tests ``R b = q``. The columns of a
            DataFrame, or the index of a Series, are matched to the names of
            the fixed effects, see :ref:`labelled_inputs`.

            .. versionchanged:: 0.16.0
               Accept string expressions for fixed-effect restrictions, and
               tuples (R, q).
        use_t : bool, optional
            If use_t is None, then the default of the model is used.
            If use_t is True, then the p-values are based on the t
            distribution.
            If use_t is False, then the p-values are based on the normal
            distribution.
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
        res : ContrastResults instance
            The results for the test are attributes of this results instance.
            The available results have the same elements as the parameter table
            in `summary()`.

        Raises
        ------
        TypeError
            If an element of a list or tuple of restrictions that contains a
            string is not a string.
        ValueError
            If `r_matrix` is empty, has more than two dimensions, or does not
            have one column per fixed effect.

        """
        q_matrix = None
        if isinstance(r_matrix, str):
            r_matrix = [r_matrix]
        if isinstance(r_matrix, (list, tuple)) and any(
            isinstance(r, str) for r in r_matrix
        ):
            restrictions = [
                string_like(r, f"r_matrix[{i}]", lower=False)
                for i, r in enumerate(r_matrix)
            ]
            if not all(r.strip() for r in restrictions):
                raise ValueError("r_matrix must not contain an empty restriction")
            constraints = FormulaManager().get_linear_constraints(
                ", ".join(restrictions), self.model.exog_names
            )
            r_matrix = constraints.constraint_matrix
            q_matrix = constraints.constraint_values
        else:
            # the columns of a DataFrame are matched to the fixed effects
            r_matrix = _match_constraint_labels(
                r_matrix, self.model.exog_names, f"{type(self).__name__}.t_test"
            )
            if _is_restriction_tuple(r_matrix):
                r_matrix, q_matrix = r_matrix
            r_matrix = np.atleast_2d(array_like(r_matrix, "r_matrix", maxdim=2))
            if r_matrix.size == 0:
                raise ValueError("r_matrix must not be empty")

        if r_matrix.shape[1] != self.k_fe:
            raise ValueError(f"r_matrix for t-test should have {self.k_fe:d} columns")

        d = self.k_re2 + self.k_vc
        z0 = np.zeros((r_matrix.shape[0], d))
        r_matrix = np.concatenate((r_matrix, z0), axis=1)
        constraints = r_matrix if q_matrix is None else (r_matrix, q_matrix)
        use_t = bool_like(use_t, "use_t", strict=True, optional=True)
        future_shape = bool_like(
            future_shape, "future_shape", strict=True, optional=True
        )
        use_t = self.use_t if use_t is None else use_t
        if not use_t or np.ndim(getattr(self, "df_resid_inference", None)) == 0:
            return super().t_test(constraints, use_t=use_t, future_shape=future_shape)

        # the degrees of freedom differ between the restrictions
        res = super().t_test(constraints, use_t=False, future_shape=True)
        df = self._df_restrictions(constraints, "t_test")
        res = ContrastResults(
            effect=res.effect,
            t=res.statistic,
            sd=res.sd,
            df_denom=df[0] if len(df) == 1 else df,
        )
        if len(df) == 1:
            res = _apply_future_shape(res, future_shape, "t_test")
        return res

    def _df_restrictions(self, r_matrix, func):
        """
        The degrees of freedom of each restriction of `r_matrix`

        The smallest of the degrees of freedom of the parameters that are
        part of the restriction.
        """
        lc = FormulaManager().get_linear_constraints(
            r_matrix, _constraint_names(self), func=f"{type(self).__name__}.{func}"
        )
        used = lc.constraint_matrix != 0
        return np.where(used, self.df_resid_inference, np.inf).min(axis=1)

    def f_test(self, r_matrix, cov_p=None, invcov=None):
        """
        Compute the F-test for a joint linear hypothesis

        This is a special case of `wald_test` that always uses the F
        distribution.

        Parameters
        ----------
        r_matrix : array_like, str, or tuple
            The restrictions, see `wald_test`.
        cov_p : array_like, optional
            An alternative estimate for the covariance matrix of all
            parameters. The default is the covariance of the results.
        invcov : array_like, optional
            A q x q array to specify an inverse covariance matrix based on a
            restrictions matrix.

        Returns
        -------
        ContrastResults
            The results for the test are attributes of this results instance.

        See Also
        --------
        wald_test : Perform a Wald-test using a quadratic form.
        t_test : Test each linear hypothesis separately.

        Notes
        -----
        .. versionchanged:: 0.16.0

           `r_matrix` can have one column per fixed effect.
        """
        r_matrix = self._pad_restrictions(r_matrix, "f_test")
        return super().f_test(r_matrix, cov_p=cov_p, invcov=invcov)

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
        """
        Compute a Wald-test for a joint linear hypothesis

        Parameters
        ----------
        r_matrix : array_like, str, or tuple
            One of:

            - array : A restriction matrix, tested against zero, with one
              column per fixed effect or one column per parameter. The
              variance parameters follow the fixed effects in ``params``.
            - str : The full hypotheses to test can be given as a string.
            - tuple : A tuple of arrays in the form (R, q), which tests
              ``R b = q``.

            The columns of a DataFrame, or the index of a Series, are matched
            to the names of the fixed effects or of all parameters, see
            :ref:`labelled_inputs`.
        cov_p : array_like, optional
            An alternative estimate for the covariance matrix of all
            parameters. The default is the covariance of the results.
        invcov : array_like, optional
            A q x q array to specify an inverse covariance matrix based on a
            restrictions matrix.
        use_f : bool, optional
            If True, then the F-distribution is used. If False, then the
            asymptotic distribution, chisquare is used. The default is the
            F-distribution if ``use_t`` of the results is True.
        df_constraints : int, optional
            The number of constraints. If not provided the number of
            constraints is determined from r_matrix.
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
        f_test : Perform an F tests on model parameters.
        t_test : Test each linear hypothesis separately.

        Notes
        -----
        A variance of zero is on the boundary of the parameter space, where
        the distribution of the Wald statistic is not chisquare. The p-value
        of a test that a variance is zero is not valid.

        .. versionchanged:: 0.16.0

           `r_matrix` can have one column per fixed effect.
        """
        r_matrix = self._pad_restrictions(r_matrix, "wald_test")
        use_f = self.use_t if use_f is None else use_f
        kwds = {
            "cov_p": cov_p,
            "invcov": invcov,
            "df_constraints": df_constraints,
            "scalar": scalar,
        }
        if not use_f or np.ndim(getattr(self, "df_resid_inference", None)) == 0:
            return super().wald_test(
                r_matrix, use_f=use_f, future_shape=future_shape, **kwds
            )

        # the degrees of freedom of the denominator depend on the restrictions
        scalar = bool_like(scalar, "scalar", strict=True)
        future_shape = bool_like(
            future_shape, "future_shape", strict=True, optional=True
        )
        res = super().wald_test(r_matrix, use_f=False, future_shape=True, **kwds)
        df = self._df_restrictions(r_matrix, "wald_test").min()
        df_num = res.df_denom
        res = ContrastResults(F=res.statistic / df_num, df_denom=df, df_num=df_num)
        if not scalar:
            res = _apply_future_shape(res, future_shape, "wald_test")
        return res

    def summary(self, yname=None, xname_fe=None, xname_re=None, title=None, alpha=0.05):
        """
        Summarize the mixed model regression results

        Parameters
        ----------
        yname : str, optional
            The name of the dependent variable. Default is the name of
            `endog` of the model.
        xname_fe : list of str, optional
            Fixed effects covariate names
        xname_re : list of str, optional
            The names of the variance parameters, the random effects
            covariance parameters followed by the variance components.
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

        info = {}
        info["Model:"] = "MixedLM"
        if yname is None:
            yname = self.model.endog_names

        param_names = self.model.data.param_names[:]
        k_fe_params = len(self.fe_params)
        k_re_params = len(param_names) - len(self.fe_params)

        if xname_fe is not None:
            if len(xname_fe) != k_fe_params:
                msg = f"xname_fe should be a list of length {k_fe_params:d}"
                raise ValueError(msg)
            param_names[:k_fe_params] = xname_fe

        if xname_re is not None:
            if len(xname_re) != k_re_params:
                msg = f"xname_re should be a list of length {k_re_params:d}"
                raise ValueError(msg)
            param_names[k_fe_params:] = xname_re

        info["No. Observations:"] = str(self.model.n_totobs)
        info["No. Groups:"] = str(self.model.n_groups)

        gs = np.array([len(x) for x in self.model.endog_li])
        info["Min. group size:"] = f"{min(gs):.0f}"
        info["Max. group size:"] = f"{max(gs):.0f}"
        info["Mean group size:"] = f"{np.mean(gs):.1f}"

        info["Dependent Variable:"] = yname
        info["Method:"] = self.method
        info["Scale:"] = self.scale
        # Cache llf as a plain (non-cache_readonly) attribute so summary()
        # keeps working after remove_data() has cleared model.exog.
        cache = self.__dict__.setdefault("_summary_cache", {})
        if "llf" not in cache:
            cache["llf"] = self.llf
        info["Log-Likelihood:"] = cache["llf"]
        info["Converged:"] = "Yes" if self.converged else "No"
        smry.add_dict(info)
        if title is None:
            title = "Mixed Linear Model Regression Results"
        smry.add_title(title)

        float_fmt = "%.3f"

        sdf = np.nan * np.ones((self.k_fe + self.k_re2 + self.k_vc, 6))

        # Coefficient estimates
        sdf[0 : self.k_fe, 0] = self.fe_params

        # Standard errors
        sdf[0 : self.k_fe, 1] = np.sqrt(np.diag(self.cov_params()[0 : self.k_fe]))

        # Z-scores, the fixed effects held fixed by free have a standard
        # error of 0 and get none
        held = sdf[0 : self.k_fe, 1] == 0
        with np.errstate(divide="ignore", invalid="ignore"):
            sdf[0 : self.k_fe, 2] = sdf[0 : self.k_fe, 0] / sdf[0 : self.k_fe, 1]

        # p-values, from the t distribution if use_t
        dist = norm
        if self.use_t:
            df = getattr(self, "df_resid_inference", self.df_resid)
            dist = student_t(np.broadcast_to(df, len(self.params))[: self.k_fe])
        sdf[0 : self.k_fe, 3] = 2 * dist.cdf(-np.abs(sdf[0 : self.k_fe, 2]))

        # Confidence intervals
        qm = -dist.ppf(alpha / 2)
        sdf[0 : self.k_fe, 4] = sdf[0 : self.k_fe, 0] - qm * sdf[0 : self.k_fe, 1]
        sdf[0 : self.k_fe, 5] = sdf[0 : self.k_fe, 0] + qm * sdf[0 : self.k_fe, 1]
        sdf[np.flatnonzero(held), 2:] = np.nan

        # All random effects variances and covariances
        jj = self.k_fe
        for i in range(self.k_re):
            for j in range(i + 1):
                sdf[jj, 0] = self.cov_re[i, j]
                jj += 1

        # Variance components
        for i in range(self.k_vc):
            sdf[jj, 0] = self.vcomp[i]
            jj += 1

        sdf[self.k_fe :, 1] = self.bse_re

        sdf = pd.DataFrame(index=param_names, data=sdf)
        stat = "t" if self.use_t else "z"
        sdf.columns = [
            "Coef.",
            "Std.Err.",
            stat,
            f"P>|{stat}|",
            "[" + str(alpha / 2),
            str(1 - alpha / 2) + "]",
        ]
        for col in sdf.columns:
            sdf[col] = [float_fmt % x if np.isfinite(x) else "" for x in sdf[col]]

        smry.add_df(sdf, align="r")

        return smry

    @cache_readonly
    def llf(self):
        """
        Log-likelihood at the estimates

        The restricted log-likelihood if the model was fit by REML.  If
        fixed effects are held fixed by `free`, it is the one of the model
        for `endog` minus their contribution, with the other fixed effects.
        """
        if self._llf_fe_fixed is not None:
            return self._llf_fe_fixed
        # The settings of the fit, which are not kept on the model
        with self.model._fit_state(self.reml, self.cov_pen, self.freepat):
            return self.model.loglike(self.params_object, profile_fe=False)

    def _df_llf(self):
        """
        The number of estimated parameters, including the scale

        Parameters held fixed by `freepat` are not counted, and neither are
        the fixed effects that `fit_regularized` with the L1 penalty set to
        zero.
        """
        if self.freepat is not None:
            pat = self.freepat.get_packed(use_sqrt=False, has_fe=True)
        else:
            pat = np.ones(self.params.size)
        if self._fe_nonzero is not None:
            pat = pat.copy()
            pat[: self.k_fe] *= self._fe_nonzero
        return pat.sum() + 1

    @cache_readonly
    def aic(self):
        """
        Akaike information criterion

        NaN if the model was fit by REML.

        Notes
        -----
        The number of parameters counts the scale and the parameters that
        were estimated. Parameters held fixed by `free` are not counted.
        For the results of `MixedLM.fit_regularized` with the L1 penalty,
        only the nonzero fixed effects are counted.

        .. versionchanged:: 0.16.0

           Available for the results of `MixedLM.fit_regularized`, where it
           raised an AttributeError.
        """
        if self.reml:
            return np.nan
        return -2 * (self.llf - self._df_llf())

    @cache_readonly
    def bic(self):
        """
        Bayesian information criterion

        NaN if the model was fit by REML. The parameters are counted as in
        `aic`.

        Notes
        -----
        .. versionchanged:: 0.16.0

           Available for the results of `MixedLM.fit_regularized`, where it
           raised an AttributeError.
        """
        if self.reml:
            return np.nan
        return -2 * self.llf + np.log(self.nobs) * self._df_llf()

    def profile_re(
        self,
        re_ix,
        vtype,
        num_low=5,
        dist_low=1.0,
        num_high=5,
        dist_high=1.0,
        **fit_kwargs,
    ):
        """
        Profile-likelihood inference for variance parameters

        Parameters
        ----------
        re_ix : int or str
            If vtype is `re`, this value is the index of the variance
            parameter for which to construct a profile likelihood.  If
            `vtype` is 'vc' then `re_ix` is the name of the variance
            parameter to be profiled.
        vtype : {"re", "vc"}
            Either "re" or "vc", depending on whether the profile
            analysis is for a random effect or a variance component.
        num_low : int, optional
            The number of points at which to calculate the likelihood
            below the MLE of the parameter of interest.
        dist_low : float, optional
            The distance below the MLE of the parameter of interest to
            begin calculating points on the profile likelihood.
        num_high : int, optional
            The number of points at which to calculate the likelihood
            above the MLE of the parameter of interest.
        dist_high : float, optional
            The distance above the MLE of the parameter of interest to
            begin calculating points on the profile likelihood.
        **fit_kwargs
            Additional keyword arguments passed to fit.

        Returns
        -------
        ndarray
            An array with two columns.  The first column contains the
            values to which the parameter of interest is constrained, in
            the units of `cov_re` and `vcomp`.  The parameter is
            constrained relative to the scale, so these are the grid
            values times the scale of each constrained fit.  The second
            column contains the corresponding likelihood values.

        Notes
        -----
        Only variance parameters can be profiled.

        The fixed effects are not penalized in the profile likelihood. For
        the results of `MixedLM.fit_regularized`, this is the profile of the
        unpenalized likelihood: at each value of the parameter of interest,
        the model is refit by `MixedLM.fit` without a penalty on the fixed
        effects, starting from the variances of the unpenalized fit.

        .. versionchanged:: 0.16.0

           Available for the results of `MixedLM.fit_regularized`, where it
           raised an AttributeError.
        """
        vtype = string_like(vtype, "vtype", options=("re", "vc"), lower=False)
        pmodel = self.model
        k_fe = pmodel.k_fe
        k_re = pmodel.k_re
        k_vc = pmodel.k_vc
        endog, exog = pmodel.endog, pmodel.exog

        # Need to permute the columns of the random effects design
        # matrix so that the profiled variable is in the first column.
        if vtype == "re":
            ix = np.arange(k_re)
            ix[0] = re_ix
            ix[re_ix] = 0
            exog_re = pmodel.exog_re.copy()[:, ix]

            # Permute the covariance structure to match the permuted
            # design matrix.
            params = self.params_object.copy()
            cov_re_unscaled = params.cov_re
            cov_re_unscaled = cov_re_unscaled[np.ix_(ix, ix)]
            params.cov_re = cov_re_unscaled
            ru0 = cov_re_unscaled[0, 0]

            # Convert dist_low and dist_high to the profile
            # parameterization
            cov_re = self.scale * cov_re_unscaled
            low = (cov_re[0, 0] - dist_low) / self.scale
            high = (cov_re[0, 0] + dist_high) / self.scale

        else:  # vtype == "vc"
            re_ix = self.model.exog_vc.names.index(re_ix)
            params = self.params_object.copy()
            vcomp = self.vcomp
            low = (vcomp[re_ix] - dist_low) / self.scale
            high = (vcomp[re_ix] + dist_high) / self.scale
            ru0 = vcomp[re_ix] / self.scale

        # Define the sequence of values to which the parameter of
        # interest will be constrained.
        if low <= 0:
            raise ValueError(
                "dist_low is too large and would result in a "
                "negative variance. Try a smaller value."
            )
        left = np.linspace(low, ru0, num_low + 1)
        right = np.linspace(ru0, high, num_high + 1)[1:]
        rvalues = np.concatenate((left, right))

        # Indicators of which parameters are free and fixed.
        free = MixedLMParams(k_fe, k_re, k_vc)
        if self.freepat is None:
            free.fe_params = np.ones(k_fe)
            vcomp = np.ones(k_vc)
            mat = np.ones((k_re, k_re))
        else:
            # If a freepat already has been specified, we add the
            # constraint to a copy of it (mat is changed only for "re",
            # after the indexing below copies it).
            free.fe_params = self.freepat.fe_params
            vcomp = np.array(self.freepat.vcomp, dtype=float)
            mat = self.freepat.cov_re
            if vtype == "re":
                mat = mat[np.ix_(ix, ix)]
        if vtype == "re":
            mat[0, 0] = 0
        else:
            vcomp[re_ix] = 0
        free.cov_re = mat
        free.vcomp = vcomp

        klass = self.model.__class__
        init_kwargs = pmodel._get_init_kwds()
        if vtype == "re":
            init_kwargs["exog_re"] = exog_re

        likev = []
        for x in rvalues:

            model = klass(endog, exog, **init_kwargs)

            if vtype == "re":
                cov_re = params.cov_re.copy()
                cov_re[0, 0] = x
                params.cov_re = cov_re
            else:
                params.vcomp[re_ix] = x

            rslt = model.fit(
                start_params=params,
                free=free,
                reml=self.reml,
                cov_pen=self.cov_pen,
                **fit_kwargs,
            )._results
            likev.append([x * rslt.scale, rslt.llf])

        likev = np.asarray(likev)

        return likev


class MixedLMResultsWrapper(base.LikelihoodResultsWrapper):
    _attrs = {
        "bse_re": ("generic_columns", "variance_param_names"),
        "fe_params": ("generic_columns", "xnames"),
        "bse_fe": ("generic_columns", "xnames"),
        "cov_re": ("generic_columns_2d", "exog_re_names"),
        "cov_re_unscaled": ("generic_columns_2d", "exog_re_names"),
    }
    _upstream_attrs = base.LikelihoodResultsWrapper._wrap_attrs
    _wrap_attrs = base.wrap.union_dicts(_attrs, _upstream_attrs)

    _methods = {}
    _upstream_methods = base.LikelihoodResultsWrapper._wrap_methods
    _wrap_methods = base.wrap.union_dicts(_methods, _upstream_methods)


def _handle_missing(data, groups, formula, re_formula, vc_formula):

    tokens = set()

    forms = [formula]
    if re_formula is not None:
        forms.append(re_formula)
    if vc_formula is not None:
        forms.extend(vc_formula.values())

    for fml in forms:
        # Unicode conversion is for Py2 compatability
        def _line_reader(_fml):
            rl = StringIO(_fml)

            def rlu():
                return rl.readline()

            return rlu

        lr = _line_reader(fml)
        g = tokenize.generate_tokens(lr)
        # The tokens that are not variables are removed below
        for tok in g:
            tokens.add(tok.string)
    tokens = sorted(tokens & set(data.columns))

    data = data[tokens]
    # groups is an array
    ii = pd.notna(data).all(axis=1) & pd.notna(groups)

    return data.loc[ii, :], groups[np.asarray(ii)]


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "SP_LT_2": (
            "statsmodels.compat.scipy:SP_LT_2",
            VERSION_FLAG,
        ),
    },
)
