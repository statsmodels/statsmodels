r"""
Bayesian inference for generalized linear mixed models.

Currently only families without additional scale or shape parameters
are supported (binomial and Poisson).

Two estimation approaches are supported: Laplace approximation
('maximum a posteriori'), and variational Bayes (mean field
approximation to the posterior distribution).

All realizations of random effects are modeled to be mutually
independent in this implementation.

The `exog_vc` matrix is the design matrix for the random effects.
Every column of `exog_vc` corresponds to an independent realization of
a random effect.  These random effects have mean zero and an unknown
standard deviation.  The standard deviation parameters are constrained
to be equal within subsets of the columns. When not using formulas,
these subsets are specified through the parameter `ident`.  `ident`
must have the same length as the number of columns of `exog_vc`, and
two columns whose `ident` values are equal have the same standard
deviation.  When formulas are used, the columns of `exog_vc` derived
from a common formula are constrained to have the same standard
deviation.

In many applications, `exog_vc` will be sparse.  A sparse matrix may
be passed when constructing a model class.  If a dense matrix is
passed, it will be converted internally to a sparse matrix.  There
currently is no way to avoid creating a temporary dense version of
`exog_vc` when using formulas.

Model and parameterization
--------------------------
The joint density of data and parameters factors as:

.. math::

    p(y | vc, fep) p(vc | vcp) p(vcp) p(fe)

The terms :math:`p(vcp)` and :math:`p(fe)` are prior distributions
that are taken to be Gaussian (the :math:`vcp` parameters are log
standard deviations so the standard deviations have log-normal
distributions).  The random effects distribution :math:`p(vc | vcp)`
is independent Gaussian (random effect realizations are independent
within and between values of the `ident` array).  The model
:math:`p(y | vc, fep)` depends on the specific GLM being fit.
"""


from collections.abc import Mapping
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize

import statsmodels.base.model as base
from statsmodels.formula._manager import FormulaManager
from statsmodels.formula.formulatools import advance_eval_env, get_matrices_eval_env
from statsmodels.genmod import families
from statsmodels.iolib import summary2
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    dict_like,
    float_like,
    int_like,
    is_bool_like,
    string_like,
)
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    _stacklevel_outside_statsmodels,
)

# Gauss-Legendre weights
glw = [
    [0.2955242247147529, -0.1488743389816312],
    [0.2955242247147529, 0.1488743389816312],
    [0.2692667193099963, -0.4333953941292472],
    [0.2692667193099963, 0.4333953941292472],
    [0.2190863625159820, -0.6794095682990244],
    [0.2190863625159820, 0.6794095682990244],
    [0.1494513491505806, -0.8650633666889845],
    [0.1494513491505806, 0.8650633666889845],
    [0.0666713443086881, -0.9739065285171717],
    [0.0666713443086881, 0.9739065285171717],
]

_init_doc = r"""
    Generalized Linear Mixed Model with Bayesian estimation

    The class implements the Laplace approximation to the posterior
    distribution (`fit_map`) and a variational Bayes approximation to
    the posterior (`fit_vb`).  See the two fit method docstrings for
    more information about the fitting approaches.

    Parameters
    ----------
    endog : array_like
        Vector of response values: 0 and 1 for the binomial model, counts
        for the Poisson model.
    exog : array_like
        Array of covariates for the fixed effects part of the mean
        structure.
    exog_vc : array_like or scipy.sparse array
        Array of covariates for the random part of the model.  A
        scipy.sparse array may be provided, or else the passed
        array will be converted to sparse internally.

        .. deprecated:: 0.16.0

           A one-dimensional sparse array, for a single random effect, is
           deprecated and will raise a ValueError in 0.18.
    ident : array_like of int
        Array of integer labels showing which random terms (columns
        of `exog_vc`) have a common variance.  The variance components
        are the distinct labels in sorted order: the model relabels them
        0, 1, ..., k - 1 (its `ident` attribute), and the variance
        parameters and `vcp_names` follow this order.

        .. versionchanged:: 0.16.0

           Labels other than 0, 1, ..., k - 1, such as 1-based labels or
           labels with gaps, are relabelled.  Before, every integer from
           0 to the largest label had a variance parameter, also those
           that no random effect used, and `summary` raised for custom
           `vcp_names`.
    vcp_p : float, optional
        Prior standard deviation for variance component parameters
        (the prior standard deviation of log(s) is vcp_p, where s is
        the standard deviation of a random effect).  Default is 1.
        Must be positive.

        .. versionchanged:: 0.16.0

           0 and NaN raise a ValueError; before, they gave NaN results.

        .. deprecated:: 0.16.0

           A negative value (which acted as its absolute value), a str
           and a bool are deprecated and will raise after statsmodels
           0.18 is released.
    fe_p : float, optional
        Prior standard deviation for fixed effects parameters.  Default
        is 2.  Must be positive.

        .. versionchanged:: 0.16.0

           0 and NaN raise a ValueError; before, they gave NaN results.

        .. deprecated:: 0.16.0

           A negative value (which acted as its absolute value), a str
           and a bool are deprecated and will raise after statsmodels
           0.18 is released.
    fep_names : list of str, optional
        The names of the fixed effects parameters (corresponding to
        columns of exog).  If None, the column names of `exog` are used
        if it is a DataFrame or a Series, and FE_1, FE_2, ... otherwise.
    vcp_names : list of str, optional
        The names of the variance component parameters (corresponding
        to distinct labels in ident).  If None, VC_1, VC_2, ... are
        used.
    vc_names : list of str, optional
        The names of the random effect realizations.  If None, the
        random effects have no names.

    Notes
    -----
    There are three types of values in the posterior distribution:
    fixed effects parameters (fep), corresponding to the columns of
    `exog`, random effects realizations (vc), corresponding to the
    columns of `exog_vc`, and the standard deviations of the random
    effects realizations (vcp), corresponding to the unique integer
    labels in `ident`.

    All random effects are modeled as being independent Gaussian
    values (given the variance structure parameters).  Every column of
    `exog_vc` has a distinct realized random effect that is used to
    form the linear predictors.  The elements of `ident` determine the
    distinct variance structure parameters.  Two random effect
    realizations that have the same value in `ident` have the same
    variance.  When fitting with a formula, `ident` is constructed
    internally (each element of `vc_formulas` yields a distinct label
    in `ident`).

    The random effect standard deviation parameters (`vcp`) have
    log-normal prior distributions with mean 0 and standard deviation
    `vcp_p`.

    Note that for some families, e.g., Binomial, the posterior mode may
    be difficult to find numerically if `vcp_p` is set to too large of
    a value.  Setting `vcp_p` to 0.5 seems to work well.

    The prior for the fixed effects parameters is Gaussian with mean 0
    and standard deviation `fe_p`.  It is recommended that quantitative
    covariates be standardized.

    References
    ----------
    Introduction to generalized linear mixed models:
    https://stats.idre.ucla.edu/other/mult-pkg/introduction-to-generalized-linear-mixed-models

    SAS documentation:
    https://support.sas.com/documentation/cdl/en/statug/63033/HTML/default/viewer.htm#statug_intromix_a0000000215.htm

    An assessment of estimation methods for generalized linear mixed
    models with binary outcomes
    https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3866838/

    Examples
    --------{example}
    """

# The code in the example should be identical to what appears in
# the test_doc_examples unit test
_logit_example = """
    A binomial (logistic) random effects model with random intercepts
    for villages and random slopes for each year within each village:

    >>> import numpy as np
    >>> import pandas as pd
    >>> from statsmodels.genmod.api import BinomialBayesMixedGLM
    >>> rng = np.random.default_rng(12345)
    >>> village = rng.integers(0, 20, 200)
    >>> year_cen = rng.uniform(-0.5, 0.5, 200)
    >>> lpr = rng.normal(size=20)[village] + rng.normal(size=20)[village] * year_cen
    >>> y = rng.binomial(1, 1 / (1 + np.exp(-lpr)))
    >>> data = pd.DataFrame({"y": y, "year_cen": year_cen, "Village": village})
    >>> random = {"a": '0 + C(Village)', "b": '0 + C(Village)*year_cen'}
    >>> model = BinomialBayesMixedGLM.from_formula(
    ...     'y ~ year_cen', random, data)
    >>> result = model.fit_vb(rng=rng)
"""

# The code in the example should be identical to what appears in
# the test_doc_examples unit test
_poisson_example = """
    A Poisson random effects model with random intercepts for villages
    and random slopes for each year within each village:

    >>> import numpy as np
    >>> import pandas as pd
    >>> from statsmodels.genmod.api import PoissonBayesMixedGLM
    >>> rng = np.random.default_rng(12345)
    >>> village = rng.integers(0, 20, 200)
    >>> year_cen = rng.uniform(-0.5, 0.5, 200)
    >>> lpr = rng.normal(size=20)[village] + rng.normal(size=20)[village] * year_cen
    >>> y = rng.poisson(np.exp(lpr))
    >>> data = pd.DataFrame({"y": y, "year_cen": year_cen, "Village": village})
    >>> random = {"a": '0 + C(Village)', "b": '0 + C(Village)*year_cen'}
    >>> model = PoissonBayesMixedGLM.from_formula(
    ...     'y ~ year_cen', random, data)
    >>> result = model.fit_vb(rng=rng)
"""


def _check_which(which, linear):
    """
    Validate ``which`` and translate the deprecated ``linear`` keyword.
    """
    which = string_like(which, "which", options=("mean", "linear"), lower=False)
    if linear is not None:
        warnings.warn(
            "The linear keyword is deprecated and will be removed in "
            "statsmodels 0.18.0. Use which='linear' instead of linear=True "
            "and which='mean' instead of linear=False.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        if which != "mean":
            raise ValueError("linear and which cannot both be set")
        which = "linear" if linear else "mean"
    return which


def _check_prior_sd(value, name):
    """
    Validate the prior standard deviation ``vcp_p`` or ``fe_p``.

    Only the square of the value is used, so a negative value acted as its
    absolute value; it and a str or a bool are deprecated.
    """
    if isinstance(value, str) or is_bool_like(value, strict=True):
        value = float(value)
        warnings.warn(
            f"{name} must be a float. A str or a bool is deprecated and will "
            "raise a TypeError after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    value = float_like(value, name)
    if value == 0 or np.isnan(value):
        raise ValueError(f"{name} must be positive, got {value}")
    if value < 0:
        warnings.warn(
            f"{name} must be positive. A negative {name} is used as its "
            "absolute value, which is deprecated and will raise a ValueError "
            "after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        value = -value
    return value


def _scale_exog(exog):
    """
    Scale the fixed effects design matrix for ``scale_fe=True``.

    The non-constant columns are scaled to unit variance.  They are also
    centered if `exog` has a nonzero constant column, which absorbs the
    shift.  Returns the scaled design matrix and the matrix ``tmat`` that
    maps its coefficients to those of `exog`, so that
    ``exog @ (tmat @ b) == exog_scaled @ b``.
    """
    mn = exog.mean(0)
    sc = exog.std(0)
    ixs = np.flatnonzero(sc > 1e-8)
    icon = np.flatnonzero((sc <= 1e-8) & (mn != 0))
    shift = np.zeros(exog.shape[1])
    scale = np.ones(exog.shape[1])
    scale[ixs] = sc[ixs]
    tmat = np.diag(1 / scale)
    if len(icon) > 0:
        shift[ixs] = mn[ixs]
        tmat[icon[0]] -= shift / scale / mn[icon[0]]
    return (exog - shift) / scale, tmat


def _deprecated_minim_opts(minim_opts):
    """
    A dict of options that have keys, but that are not a Mapping

    Such options, for example a Series, were passed to scipy. Other values
    are returned unchanged.
    """
    if isinstance(minim_opts, Mapping) or not hasattr(minim_opts, "keys"):
        return minim_opts
    warnings.warn(
        "minim_opts that are not a dict or a Mapping are deprecated and will "
        "raise a TypeError in statsmodels 0.18. They are converted to a dict. "
        "Pass a dict.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return {**minim_opts}


class _BayesMixedGLM(base.Model):
    def __init__(
        self,
        endog,
        exog,
        exog_vc=None,
        ident=None,
        family=None,
        vcp_p=1,
        fe_p=2,
        fep_names=None,
        vcp_names=None,
        vc_names=None,
        **kwargs,
    ):

        if isinstance(exog, pd.Series):
            exog = pd.DataFrame(exog)
        elif not isinstance(exog, pd.DataFrame):
            exog = array_like(exog, "exog", ndim=2)

        if exog_vc is None:
            raise ValueError(
                "exog_vc is required: the design matrix of the random effects, "
                "one column per random effect"
            )
        if (
            sparse.issparse(exog_vc)
            and exog_vc.ndim == 1
            and ident is not None
            and np.shape(ident) == (1,)
        ):
            warnings.warn(
                "A 1-dim sparse exog_vc is deprecated and will raise a "
                "ValueError in statsmodels 0.18. It is used as one column. Pass "
                "a 2-dim array with one column.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            exog_vc = sparse.csr_array(exog_vc.toarray()[:, None])
        if not sparse.issparse(exog_vc):
            exog_vc = sparse.csr_array(array_like(exog_vc, "exog_vc", ndim=2))
        elif exog_vc.ndim != 2:
            raise ValueError(
                "A sparse exog_vc must be two-dimensional, with one column per "
                f"random effect, but has shape {exog_vc.shape}"
            )

        if ident is None:
            raise ValueError(
                "ident is required: a one-dimensional array of integer labels, "
                "one per column of exog_vc"
            )
        ident = array_like(ident, "ident", dtype=None, mindim=0, shape=(None,))

        if len(ident) != exog_vc.shape[1]:
            msg = "len(ident) should match the number of columns of exog_vc"
            raise ValueError(msg)

        if not np.issubdtype(ident.dtype, np.integer):
            msg = "ident must have an integer dtype"
            raise ValueError(msg)

        # The variance components are the distinct labels in sorted order:
        # relabel them 0, 1, ..., k_vcp - 1
        ident = np.unique(ident, return_inverse=True)[1]

        # Get the fixed effects parameter names
        if fep_names is None:
            if hasattr(exog, "columns"):
                fep_names = exog.columns.tolist()
            else:
                fep_names = [f"FE_{k + 1:d}" for k in range(exog.shape[1])]

        # Get the variance parameter names
        if vcp_names is None:
            vcp_names = [f"VC_{k + 1:d}" for k in range(int(max(ident)) + 1)]
        elif len(vcp_names) != len(set(ident)):
            msg = "The lengths of vcp_names and ident should be the same"
            raise ValueError(msg)

        ident = ident.astype(int)
        vcp_p = _check_prior_sd(vcp_p, "vcp_p")
        fe_p = _check_prior_sd(fe_p, "fe_p")

        # Number of fixed effects parameters
        k_fep = exog.shape[1]

        # Number of variance component structure parameters and
        # variance component realizations.
        k_vc = exog_vc.shape[1]
        k_vcp = max(ident) + 1

        # power might be better but not available in older scipy
        exog_vc2 = exog_vc.multiply(exog_vc)

        super().__init__(endog, exog, **kwargs)

        self.exog_vc = exog_vc
        self.exog_vc2 = exog_vc2
        self.ident = ident
        self.family = family
        self.k_fep = k_fep
        self.k_vc = k_vc
        self.k_vcp = k_vcp
        self.fep_names = fep_names
        self.vcp_names = vcp_names
        self.vc_names = vc_names
        self.fe_p = fe_p
        self.vcp_p = vcp_p
        self.names = fep_names + vcp_names
        if vc_names is not None:
            self.names += vc_names

    def _unpack(self, vec):

        ii = 0

        # Fixed effects parameters
        fep = vec[: ii + self.k_fep]
        ii += self.k_fep

        # Variance component structure parameters (standard
        # deviations).  These are on the log scale.  The standard
        # deviation for random effect j is exp(vcp[ident[j]]).
        vcp = vec[ii : ii + self.k_vcp]
        ii += self.k_vcp

        # Random effect realizations
        vc = vec[ii:]

        return fep, vcp, vc

    def logposterior(self, params):
        """
        The overall log-density: log p(y, fe, vc, vcp).

        This differs by an additive constant from the log posterior
        log p(fe, vc, vcp | y).

        Parameters
        ----------
        params : ndarray
            The fixed effects parameters, the variance component
            parameters (log standard deviations) and the random effect
            realizations, in that order.

        Returns
        -------
        float
            The log density, without the normalizing constants of the
            normal densities of the parameters.
        """

        fep, vcp, vc = self._unpack(params)

        # Contributions from p(y | x, vc)
        lp = 0
        if self.k_fep > 0:
            lp += np.dot(self.exog, fep)
        lp += self.exog_vc.dot(vc)

        mu = self.family.link.inverse(lp)
        ll = self.family.loglike(self.endog, mu)

        # Contributions from p(vc | vcp)
        vcp0 = vcp[self.ident]
        s = np.exp(vcp0)
        ll -= 0.5 * np.sum(vc**2 / s**2) + np.sum(vcp0)

        # Contributions from p(vc)
        ll -= 0.5 * np.sum(vcp**2 / self.vcp_p**2)

        # Contributions from p(fep)
        if self.k_fep > 0:
            ll -= 0.5 * np.sum(fep**2 / self.fe_p**2)

        return ll

    def logposterior_grad(self, params):
        """
        The gradient of the log posterior.

        Parameters
        ----------
        params : ndarray
            The fixed effects parameters, the variance component
            parameters (log standard deviations) and the random effect
            realizations, in that order.

        Returns
        -------
        ndarray
            The gradient of `logposterior` with respect to `params`.
        """

        fep, vcp, vc = self._unpack(params)

        lp = 0
        if self.k_fep > 0:
            lp += np.dot(self.exog, fep)
        lp += self.exog_vc.dot(vc)

        mu = self.family.link.inverse(lp)

        score_factor = (self.endog - mu) / self.family.link.deriv(mu)
        score_factor /= self.family.variance(mu)

        te = [None, None, None]

        # Contributions from p(y | x, z, vc)
        if self.k_fep > 0:
            te[0] = np.dot(score_factor, self.exog)
        te[2] = self.exog_vc.transpose().dot(score_factor)

        # Contributions from p(vc | vcp)
        # vcp0 = vcp[self.ident]
        # s = np.exp(vcp0)
        # ll -= 0.5 * np.sum(vc**2 / s**2) + np.sum(vcp0)
        vcp0 = vcp[self.ident]
        s = np.exp(vcp0)
        u = vc**2 / s**2 - 1
        te[1] = np.bincount(self.ident, weights=u)
        te[2] -= vc / s**2

        # Contributions from p(vcp)
        # ll -= 0.5 * np.sum(vcp**2 / self.vcp_p**2)
        te[1] -= vcp / self.vcp_p**2

        # Contributions from p(fep)
        if self.k_fep > 0:
            te[0] -= fep / self.fe_p**2

        te = [x for x in te if x is not None]

        return np.concatenate(te)

    def _get_start(self, rng):
        start_fep = np.zeros(self.k_fep)
        start_vcp = np.ones(self.k_vcp)
        start_vc = rng.normal(size=self.k_vc)
        start = np.concatenate((start_fep, start_vcp, start_vc))
        return start

    @classmethod
    def from_formula(
        cls, formula, vc_formulas, data, family=None, vcp_p=1, fe_p=2, eval_env=None
    ):
        """
        Create a BayesMixedGLM from a formula and a DataFrame.

        Parameters
        ----------
        formula : str
            Formula for the endog and fixed effects terms (use ~ to
            separate dependent and independent expressions).
        vc_formulas : dict of str to str
            vc_formulas[name] is a one-sided formula that creates one
            collection of random effects with a common variance
            parameter.  If using categorical (factor) variables to
            produce variance components, note that generally `0 + ...`
            should be used so that an intercept is not included.

            .. deprecated:: 0.16.0

               A Series, or another object with ``items`` that is not a
               Mapping, is deprecated and will raise a TypeError in 0.18.
        data : DataFrame
            The data to which the formulas are applied.  Rows with a
            missing value in a variable of `formula` or of a formula in
            `vc_formulas` are dropped.

            .. versionchanged:: 0.16.0

               The rows are dropped from all formulas.  Before, each
               formula dropped its own rows, so the rows of the random
               effects design matrix did not match those of `endog` and
               `exog`: fitting raised an error, or the random effects
               were assigned to the wrong observations.
        family : statsmodels.genmod.families instance, optional
            A GLM family.
        vcp_p : float, optional
            The prior standard deviation for the logarithms of the standard
            deviations of the random effects.
        fe_p : float, optional
            The prior standard deviation for the fixed effects parameters.
        eval_env : int or dict, optional
            The namespace in which variables of the formulas that are not in
            ``data`` are looked up. None (the default) or 1 is the namespace
            that calls ``from_formula``, an integer k the namespace k stack
            frames above it, -1 an empty namespace, and a dict maps names to
            values.

            .. versionadded:: 0.16.0

        Returns
        -------
        _BayesMixedGLM
            The model, with the given family.
        """

        ident = []
        exog_vc = []
        vcp_names = []
        j = 0
        vc_eval_env = get_matrices_eval_env(eval_env)
        if not isinstance(vc_formulas, Mapping) and hasattr(vc_formulas, "items"):
            # for example a Series, names that repeat cannot be in a dict
            items = list(vc_formulas.items())
            if len(dict(items)) == len(items):
                warnings.warn(
                    "vc_formulas that are not a dict or a Mapping are deprecated "
                    "and will raise a TypeError in statsmodels 0.18. They are "
                    "converted to a dict. Pass a dict.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                vc_formulas = dict(items)
        vc_formulas = dict_like(vc_formulas, "vc_formulas", strict=False)
        if isinstance(data, pd.DataFrame):
            # Drop the rows with a missing value in any formula from all of
            # them, so that the rows of exog_vc match those of endog and exog
            mgr = FormulaManager()
            pos = data.set_axis(pd.RangeIndex(data.shape[0]), axis=0)
            mats = mgr.get_matrices(formula, pos, eval_env=vc_eval_env, pandas=True)
            keep = mats[0].index
            for fml in vc_formulas.values():
                mat = mgr.get_matrices(fml, pos, eval_env=vc_eval_env, pandas=True)
                keep = keep.intersection(mat.index)
            if len(keep) < data.shape[0]:
                data = data.iloc[keep]
        for na, fml in vc_formulas.items():
            mgr = FormulaManager()
            mat = mgr.get_matrices(fml, data, eval_env=vc_eval_env, pandas=True)
            exog_vc.append(mat)
            vcp_names.append(na)
            ident.append(j * np.ones(mat.shape[1], dtype=np.int_))
            j += 1
        exog_vc = pd.concat(exog_vc, axis=1)
        vc_names = exog_vc.columns.tolist()

        ident = np.concatenate(ident)

        kwargs = {"eval_env": eval_env}
        advance_eval_env(kwargs)
        model = super().from_formula(
            formula,
            data=data,
            family=family,
            subset=None,
            exog_vc=exog_vc,
            ident=ident,
            vc_names=vc_names,
            vcp_names=vcp_names,
            fe_p=fe_p,
            vcp_p=vcp_p,
            **kwargs,
        )

        return model

    def fit(self, method="BFGS", minim_opts=None):
        """
        Fit the model using the Laplace approximation, as fit_map does.

        Use `fit_vb` to fit the model using variational Bayes.

        Parameters
        ----------
        method : str, optional
            Optimization method for finding the posterior mode, passed to
            scipy.optimize.minimize.
        minim_opts : dict, optional
            Options passed to scipy.optimize.minimize.

            .. deprecated:: 0.16.0

               Options with keys that are not a Mapping, such as a Series,
               are deprecated and will raise a TypeError in 0.18.

        Returns
        -------
        BayesMixedGLMResults
            The posterior mode and the Laplace approximation to the
            posterior covariance.

        See Also
        --------
        fit_map
            The same fit, with more options.
        """
        return self.fit_map(method, minim_opts)

    def fit_map(self, method="BFGS", minim_opts=None, scale_fe=False, rng=None):
        """
        Construct the Laplace approximation to the posterior distribution.

        Parameters
        ----------
        method : str, optional
            Optimization method for finding the posterior mode.
        minim_opts : dict, optional
            Options passed to scipy.minimize.

            .. deprecated:: 0.16.0

               Options with keys that are not a Mapping, such as a Series,
               are deprecated and will raise a TypeError in 0.18.
        scale_fe : bool, optional
            If True, the non-constant columns of the fixed effects design
            matrix are scaled to unit variance, and centered if the design
            matrix has a constant column, before fitting the model.  The
            prior of the fixed effects parameters applies to the
            coefficients of the scaled columns.  The posterior mode and
            covariance are transformed back to the coefficients of the
            original design matrix.

            .. versionchanged:: 0.16.0

               The intercept and the covariance of the fixed effects
               parameters are transformed back to the original design
               matrix, and the columns are centered only if there is a
               constant column.  Before, the intercept was that of the
               centered covariates, the covariance was that of the scaled
               coefficients, and centering without a constant column
               changed the model.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used.

        Returns
        -------
        BayesMixedGLMResults
            The posterior mode and the Laplace approximation to the
            posterior covariance (the inverse of the Hessian of the
            negative log posterior at the mode).
        """

        minim_opts = _deprecated_minim_opts(minim_opts)
        minim_opts = dict_like(minim_opts, "minim_opts", optional=True, strict=False)
        scale_fe = bool_like(scale_fe, "scale_fe")

        def fun(params):
            return -self.logposterior(params)

        def grad(params):
            return -self.logposterior_grad(params)

        rng = check_random_state(rng)
        start = self._get_start(rng)

        from statsmodels.tools.numdiff import _loglike_epsilon, approx_fprime

        # Fit with the scaled design matrix, and restore the original one
        # also if the fit raises
        if scale_fe:
            exog_save = self.exog
            self.exog, tmat = _scale_exog(exog_save)
        try:
            r = minimize(fun, start, method=method, jac=grad, options=minim_opts)
            if not r.success:
                gnorm = np.sqrt(np.sum(r.jac**2))
                msg = f"Laplace fitting did not converge, |gradient|={gnorm:.6f}"
                warnings.warn(
                    msg,
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

            epsilon = _loglike_epsilon(r.x, 2, self.logposterior, self.exog)
            hess = approx_fprime(r.x, grad, epsilon=epsilon)
            cov = np.linalg.inv(hess)
        finally:
            if scale_fe:
                self.exog = exog_save

        params = r.x

        if scale_fe:
            k = self.k_fep
            params[:k] = tmat @ params[:k]
            cov[:k] = tmat @ cov[:k]
            cov[:, :k] = cov[:, :k] @ tmat.T

        return BayesMixedGLMResults(self, params, cov, optim_retvals=r)

    def predict(self, params, exog=None, linear=None, which="mean"):
        """
        Return the fitted mean structure.

        Parameters
        ----------
        params : array_like
            The parameter vector, may be the full parameter vector, or may
            be truncated to include only the mean parameters.
        exog : array_like, optional
            The design matrix for the mean structure.  If omitted, use the
            model's design matrix.
        linear : bool, optional
            If True, return the linear predictor without passing through the
            link function.

            .. deprecated:: 0.16.0

                Use ``which="linear"`` instead of ``linear=True`` and
                ``which="mean"`` instead of ``linear=False``. ``linear`` will
                be removed in statsmodels 0.18.0.
        which : {"mean", "linear"}, optional
            Statistic to predict. Default is "mean".

            - "mean" returns the inverse link function applied to the linear
              predictor, ``exog @ params[:k_exog]``.
            - "linear" returns the linear predictor, ``exog @ params[:k_exog]``,
              without passing through the link function.

            .. versionadded:: 0.16.0

        Returns
        -------
        ndarray
            A 1-dimensional array of predicted values.

        Notes
        -----
        Only the fixed effects part of ``params`` is used. "mean" is therefore
        the conditional mean given that all random effects are zero, which is
        not the marginal mean, E(y | x), of a mixed model with a non-identity
        link. Use ``params`` from ``fit_map`` (posterior mode) or from
        ``fit_vb`` (variational posterior mean).
        """
        which = _check_which(which, linear)

        if exog is None:
            exog = self.exog
        else:
            exog = array_like(exog, "exog")
            if exog.ndim != 2:
                raise ValueError("exog must be a two-dimensional array")

        q = exog.shape[1]
        pr = np.dot(exog, params[0:q])

        if which == "mean":
            pr = self.family.link.inverse(pr)

        return pr


class _VariationalBayesMixedGLM:
    """
    A mixin providing generic (not family-specific) methods for
    variational Bayes mean field fitting.
    """

    # Integration range (from -rng to +rng).  The integrals are with
    # respect to a standard Gaussian distribution so (-5, 5) will be
    # sufficient in many cases.
    rng = 5

    verbose = False

    # Returns the mean and variance of the linear predictor under the
    # given distribution parameters.
    def _lp_stats(self, fep_mean, fep_sd, vc_mean, vc_sd):

        tm = np.dot(self.exog, fep_mean)
        tv = np.dot(self.exog**2, fep_sd**2)
        tm += self.exog_vc.dot(vc_mean)
        tv += self.exog_vc2.dot(vc_sd**2)

        return tm, tv

    def vb_elbo_base(self, h, tm, fep_mean, vcp_mean, vc_mean, fep_sd, vcp_sd, vc_sd):
        """
        Returns the evidence lower bound (ELBO) for the model.

        This function calculates the family-specific ELBO function
        based on information provided from a subclass.

        Parameters
        ----------
        h : callable
            A function mapping a scalar z to a 1d vector with one value
            for each observation.  The contribution of the model to the
            ELBO function can be expressed as y_i*lp_i + Eh_i(z), where
            y_i and lp_i are the response and linear predictor for
            observation i, and z is a standard normal random variable.
            This formulation can be achieved for any GLM with a canonical
            link function.
        tm : ndarray
            Mean of the linear predictor.
        fep_mean : ndarray
            Mean of the fixed effects parameters.
        vcp_mean : ndarray
            Mean of the variance component parameters.
        vc_mean : ndarray
            Mean of the random effects realizations.
        fep_sd : ndarray
            Standard deviation of the fixed effects parameters.
        vcp_sd : ndarray
            Standard deviation of the variance component parameters.
        vc_sd : ndarray
            Standard deviation of the random effects realizations.

        Returns
        -------
        float
            The evidence lower bound value.
        """

        # p(y | vc) contributions
        iv = 0
        for w in glw:
            z = self.rng * w[1]
            iv += w[0] * h(z) * np.exp(-(z**2) / 2)
        iv /= np.sqrt(2 * np.pi)
        iv *= self.rng
        iv += self.endog * tm
        iv = iv.sum()

        # p(vc | vcp) * p(vcp) * p(fep) contributions
        iv += self._elbo_common(fep_mean, fep_sd, vcp_mean, vcp_sd, vc_mean, vc_sd)

        r = iv + np.sum(np.log(fep_sd)) + np.sum(np.log(vcp_sd)) + np.sum(np.log(vc_sd))

        return r

    def vb_elbo_grad_base(
        self, h, tm, tv, fep_mean, vcp_mean, vc_mean, fep_sd, vcp_sd, vc_sd
    ):
        """
        Return the gradient of the ELBO function.

        Parameters
        ----------
        h : callable
            A function mapping a scalar z to a 1d vector with one value
            for each observation: the derivative of the h function of
            `vb_elbo_base` with respect to the linear predictor.
        tm : ndarray
            Mean of the linear predictor.
        tv : ndarray
            Variance of the linear predictor.
        fep_mean : ndarray
            Mean of the fixed effects parameters.
        vcp_mean : ndarray
            Mean of the variance component parameters.
        vc_mean : ndarray
            Mean of the random effects realizations.
        fep_sd : ndarray
            Standard deviation of the fixed effects parameters.
        vcp_sd : ndarray
            Standard deviation of the variance component parameters.
        vc_sd : ndarray
            Standard deviation of the random effects realizations.

        Returns
        -------
        mean_grad : ndarray
            The gradient of the ELBO with respect to the means.
        sd_grad : ndarray
            The gradient of the ELBO with respect to the standard
            deviations.
        """

        fep_mean_grad = 0.0
        fep_sd_grad = 0.0
        vcp_mean_grad = 0.0
        vcp_sd_grad = 0.0
        vc_mean_grad = 0.0
        vc_sd_grad = 0.0

        # p(y | vc) contributions
        for w in glw:
            z = self.rng * w[1]
            u = h(z) * np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)
            r = u / np.sqrt(tv)
            fep_mean_grad += w[0] * np.dot(u, self.exog)
            vc_mean_grad += w[0] * self.exog_vc.transpose().dot(u)
            fep_sd_grad += w[0] * z * np.dot(r, self.exog**2 * fep_sd)
            v = self.exog_vc2.multiply(vc_sd).transpose().dot(r)
            v = np.squeeze(np.asarray(v))
            vc_sd_grad += w[0] * z * v

        fep_mean_grad *= self.rng
        vc_mean_grad *= self.rng
        fep_sd_grad *= self.rng
        vc_sd_grad *= self.rng
        fep_mean_grad += np.dot(self.endog, self.exog)
        vc_mean_grad += self.exog_vc.transpose().dot(self.endog)

        grads = (
            fep_mean_grad,
            fep_sd_grad,
            vcp_mean_grad,
            vcp_sd_grad,
            vc_mean_grad,
            vc_sd_grad,
        )
        return self._vb_elbo_grad_finish(
            grads, fep_mean, vcp_mean, vc_mean, fep_sd, vcp_sd, vc_sd
        )

    def _vb_elbo_grad_finish(
        self, grads, fep_mean, vcp_mean, vc_mean, fep_sd, vcp_sd, vc_sd
    ):
        # Add the gradients of the prior terms and of the entropy to the
        # gradients of the expected log-likelihood, `grads`, with respect to
        # fep_mean, fep_sd, vcp_mean, vcp_sd, vc_mean and vc_sd.  Returns the
        # gradients with respect to the means and to the standard deviations.
        (
            fep_mean_grad,
            fep_sd_grad,
            vcp_mean_grad,
            vcp_sd_grad,
            vc_mean_grad,
            vc_sd_grad,
        ) = grads

        (
            fep_mean_grad_i,
            fep_sd_grad_i,
            vcp_mean_grad_i,
            vcp_sd_grad_i,
            vc_mean_grad_i,
            vc_sd_grad_i,
        ) = self._elbo_grad_common(fep_mean, fep_sd, vcp_mean, vcp_sd, vc_mean, vc_sd)

        fep_mean_grad += fep_mean_grad_i
        fep_sd_grad += fep_sd_grad_i
        vcp_mean_grad += vcp_mean_grad_i
        vcp_sd_grad += vcp_sd_grad_i
        vc_mean_grad += vc_mean_grad_i
        vc_sd_grad += vc_sd_grad_i

        fep_sd_grad += 1 / fep_sd
        vcp_sd_grad += 1 / vcp_sd
        vc_sd_grad += 1 / vc_sd

        mean_grad = np.concatenate((fep_mean_grad, vcp_mean_grad, vc_mean_grad))
        sd_grad = np.concatenate((fep_sd_grad, vcp_sd_grad, vc_sd_grad))

        if self.verbose:
            print(f"|G|={np.sqrt(np.sum(mean_grad**2) + np.sum(sd_grad**2)):f}")

        return mean_grad, sd_grad

    def fit_vb(
        self,
        mean=None,
        sd=None,
        fit_method="BFGS",
        minim_opts=None,
        scale_fe=False,
        verbose=False,
        rng=None,
    ):
        """
        Fit a model using the variational Bayes mean field approximation.

        Parameters
        ----------
        mean : array_like, optional
            Starting value for VB mean vector
        sd : array_like, optional
            Starting value for VB standard deviation vector
        fit_method : str, optional
            Algorithm for scipy.minimize
        minim_opts : dict, optional
            Options passed to scipy.minimize

            .. deprecated:: 0.16.0

               Options with keys that are not a Mapping, such as a Series,
               are deprecated and will raise a TypeError in 0.18.
        scale_fe : bool, optional
            If True, the non-constant columns of the fixed effects design
            matrix are scaled to unit variance, and centered if the design
            matrix has a constant column, before fitting the model.  The
            prior of the fixed effects parameters applies to the
            coefficients of the scaled columns.  The posterior means and
            variances are transformed back to the coefficients of the
            original design matrix.

            .. versionchanged:: 0.16.0

               The mean and the variance of the intercept are transformed
               back to the original design matrix, and the columns are
               centered only if there is a constant column.  Before, the
               intercept was that of the centered covariates, and
               centering without a constant column changed the model.
        verbose : bool, optional
            If True, print the gradient norm to the screen each time
            it is calculated.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used. Only used if sd is None.

        Returns
        -------
        BayesMixedGLMResults
            The means and the variances of the variational approximation
            to the posterior.

        Notes
        -----
        The goal is to find a factored Gaussian approximation
        q1*q2*...  to the posterior distribution, approximately
        minimizing the KL divergence from the factored approximation
        to the actual posterior.  The KL divergence, or ELBO function
        has the form

            E* log p(y, fe, vcp, vc) - E* log q

        where E* is expectation with respect to the product of qj.

        .. versionchanged:: 0.16.0

           ``PoissonBayesMixedGLM`` computes the expected log-likelihood
           in the ELBO in closed form instead of with a 10-point
           quadrature rule, so its results change slightly.

        References
        ----------
        Blei, Kucukelbir, McAuliffe (2017).  Variational Inference: A
        review for Statisticians
        https://arxiv.org/pdf/1601.00670.pdf
        """

        mean = array_like(mean, "mean", ndim=1, optional=True)
        sd = array_like(sd, "sd", ndim=1, optional=True)
        minim_opts = _deprecated_minim_opts(minim_opts)
        minim_opts = dict_like(minim_opts, "minim_opts", optional=True, strict=False)
        scale_fe = bool_like(scale_fe, "scale_fe")
        verbose = bool_like(verbose, "verbose")

        n = self.k_fep + self.k_vcp + self.k_vc
        ml = self.k_fep + self.k_vcp + self.k_vc
        if mean is None:
            m = np.zeros(n)
        else:
            if len(mean) != ml:
                raise ValueError(
                    f"mean has incorrect length, {len(mean):d} != {ml:d}"
                )
            m = mean.copy()
        if sd is None:
            rng = check_random_state(rng)
            s = -0.5 + 0.1 * rng.normal(size=n)
        else:
            if len(sd) != ml:
                raise ValueError(f"sd has incorrect length, {len(sd):d} != {ml:d}")

            # s is parametrized on the log-scale internally when
            # optimizing the ELBO function (this is transparent to the
            # caller)
            s = np.log(sd)

        # Do not allow the variance parameter starting mean values to
        # be too small.
        i1, i2 = self.k_fep, self.k_fep + self.k_vcp
        m[i1:i2] = np.where(m[i1:i2] < -1, -1, m[i1:i2])

        # Do not allow the posterior standard deviation starting values
        # to be too small.
        s = np.where(s < -1, -1, s)

        def elbo(x):
            n = len(x) // 2
            return -self.vb_elbo(x[:n], np.exp(x[n:]))

        def elbo_grad(x):
            n = len(x) // 2
            gm, gs = self.vb_elbo_grad(x[:n], np.exp(x[n:]))
            gs *= np.exp(x[n:])
            return -np.concatenate((gm, gs))

        start = np.concatenate((m, s))

        # Fit with the scaled design matrix and the verbose setting of this
        # fit, and restore the model's also if the fit raises
        if scale_fe:
            exog_save = self.exog
            self.exog, tmat = _scale_exog(exog_save)
        verbose_save = self.verbose
        self.verbose = verbose
        try:
            mm = minimize(
                elbo, start, jac=elbo_grad, method=fit_method, options=minim_opts
            )
            if not mm.success:
                warnings.warn(
                    "VB fitting did not converge",
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        finally:
            self.verbose = verbose_save
            if scale_fe:
                self.exog = exog_save

        n = len(mm.x) // 2
        params = mm.x[0:n]
        va = np.exp(2 * mm.x[n:])

        if scale_fe:
            k = self.k_fep
            params[:k] = tmat @ params[:k]
            va[:k] = tmat**2 @ va[:k]

        return BayesMixedGLMResults(self, params, va, mm)

    # Handle terms in the ELBO that are common to all models.
    def _elbo_common(self, fep_mean, fep_sd, vcp_mean, vcp_sd, vc_mean, vc_sd):

        iv = 0

        # p(vc | vcp) contributions
        m = vcp_mean[self.ident]
        s = vcp_sd[self.ident]
        iv -= np.sum((vc_mean**2 + vc_sd**2) * np.exp(2 * (s**2 - m))) / 2
        iv -= np.sum(m)

        # p(vcp) contributions
        iv -= 0.5 * (vcp_mean**2 + vcp_sd**2).sum() / self.vcp_p**2

        # p(b) contributions
        iv -= 0.5 * (fep_mean**2 + fep_sd**2).sum() / self.fe_p**2

        return iv

    def _elbo_grad_common(self, fep_mean, fep_sd, vcp_mean, vcp_sd, vc_mean, vc_sd):

        # p(vc | vcp) contributions
        m = vcp_mean[self.ident]
        s = vcp_sd[self.ident]
        u = vc_mean**2 + vc_sd**2
        ve = np.exp(2 * (s**2 - m))
        dm = u * ve - 1
        ds = -2 * u * ve * s
        vcp_mean_grad = np.bincount(self.ident, weights=dm)
        vcp_sd_grad = np.bincount(self.ident, weights=ds)

        vc_mean_grad = -vc_mean.copy() * ve
        vc_sd_grad = -vc_sd.copy() * ve

        # p(vcp) contributions
        vcp_mean_grad -= vcp_mean / self.vcp_p**2
        vcp_sd_grad -= vcp_sd / self.vcp_p**2

        # p(b) contributions
        fep_mean_grad = -fep_mean.copy() / self.fe_p**2
        fep_sd_grad = -fep_sd.copy() / self.fe_p**2

        return (
            fep_mean_grad,
            fep_sd_grad,
            vcp_mean_grad,
            vcp_sd_grad,
            vc_mean_grad,
            vc_sd_grad,
        )


class BayesMixedGLMResults:
    """
    Class to hold results from a Bayesian estimation of a Mixed GLM model.

    Parameters
    ----------
    model : BinomialBayesMixedGLM or PoissonBayesMixedGLM
        The model instance used to obtain this result.
    params : ndarray
        The full vector of posterior parameter estimates (fixed
        effects, variance component parameters, and random effect
        realizations, in that order).
    cov_params : ndarray
        The 2-dimensional posterior covariance matrix of `params`
        (Laplace approximation) or the 1-dimensional posterior variances
        (variational Bayes).
    optim_retvals : OptimizeResult, optional
        The return value of the numerical optimization routine used
        to obtain the fit.

    Attributes
    ----------
    model : BinomialBayesMixedGLM or PoissonBayesMixedGLM
        The model instance used to obtain this result.
    params : ndarray
        The full vector of posterior parameter estimates (fixed
        effects, variance component parameters, and random effect
        realizations, in that order): the posterior mode for `fit_map`
        and the posterior mean of the variational approximation for
        `fit_vb`.
    fe_mean : ndarray
        Posterior mean (mode for `fit_map`) of the fixed effects
        coefficients.
    fe_sd : ndarray
        Posterior standard deviation of the fixed effects coefficients
    vcp_mean : ndarray
        Posterior mean (mode for `fit_map`) of the logged variance
        component standard deviations.
    vcp_sd : ndarray
        Posterior standard deviation of the logged variance component
        standard deviations.
    vc_mean : ndarray
        Posterior mean (mode for `fit_map`) of the random coefficients
    vc_sd : ndarray
        Posterior standard deviation of the random coefficients
    optim_retvals : OptimizeResult or None
        The return value of the numerical optimization routine used
        to obtain the fit (e.g. the ``OptimizeResult`` from
        ``scipy.optimize.minimize``), if available.
    """

    def __init__(self, model, params, cov_params, optim_retvals=None):

        self.model = model
        self.params = params
        self._cov_params = cov_params
        self.optim_retvals = optim_retvals

        self.fe_mean, self.vcp_mean, self.vc_mean = model._unpack(params)

        if cov_params.ndim == 2:
            cp = np.diag(cov_params)
        else:
            cp = cov_params
        self.fe_sd, self.vcp_sd, self.vc_sd = model._unpack(cp)
        self.fe_sd = np.sqrt(self.fe_sd)
        self.vcp_sd = np.sqrt(self.vcp_sd)
        self.vc_sd = np.sqrt(self.vc_sd)

    def cov_params(self):
        """
        Return the covariance matrix of the posterior parameter estimates.

        Returns
        -------
        DataFrame, Series, or ndarray
            If the model was created using `from_formula`, a DataFrame
            (2-dimensional covariance matrix, as produced by `fit_map`)
            or Series (1-dimensional variances only, as produced by
            variational Bayes fitting) is returned, with index and, if
            applicable, columns given by the parameter names.
            Otherwise, the covariance matrix or variance vector is
            returned as an ndarray.
        """

        if hasattr(self.model.data, "frame"):
            # Return the covariance matrix as a dataframe or series
            na = self.model.fep_names + self.model.vcp_names + self.model.vc_names
            if self._cov_params.ndim == 2:
                return pd.DataFrame(self._cov_params, index=na, columns=na)
            else:
                return pd.Series(self._cov_params, index=na)

        # Return the covariance matrix as a ndarray
        return self._cov_params

    def summary(self):
        """
        Summarize the posterior parameter estimates.

        Returns
        -------
        Summary
            A summary instance with tables of the mean structure and
            variance structure parameter estimates, which can be
            printed or converted to various output formats.
        """

        df = pd.DataFrame()
        m = self.model.k_fep + self.model.k_vcp
        df["Type"] = ["M" for k in range(self.model.k_fep)] + [
            "V" for k in range(self.model.k_vcp)
        ]

        df["Post. Mean"] = self.params[0:m]

        if self._cov_params.ndim == 2:
            v = np.diag(self._cov_params)[0:m]
            df["Post. SD"] = np.sqrt(v)
        else:
            df["Post. SD"] = np.sqrt(self._cov_params[0:m])

        # Convert variance parameters to natural scale
        df["SD"] = np.exp(df["Post. Mean"])
        df["SD (LB)"] = np.exp(df["Post. Mean"] - 2 * df["Post. SD"])
        df["SD (UB)"] = np.exp(df["Post. Mean"] + 2 * df["Post. SD"])
        df["SD"] = [f"{x:.3f}" for x in df.SD]
        df["SD (LB)"] = [f"{x:.3f}" for x in df["SD (LB)"]]
        df["SD (UB)"] = [f"{x:.3f}" for x in df["SD (UB)"]]
        df.loc[df.index < self.model.k_fep, "SD"] = ""
        df.loc[df.index < self.model.k_fep, "SD (LB)"] = ""
        df.loc[df.index < self.model.k_fep, "SD (UB)"] = ""

        df.index = self.model.fep_names + self.model.vcp_names

        summ = summary2.Summary()
        summ.add_title(self.model.family.__class__.__name__ + " Mixed GLM Results")
        summ.add_df(df)

        summ.add_text(
            "Parameter types are mean structure (M) and variance structure (V)"
        )
        summ.add_text("Variance parameters are modeled as log standard deviations")

        return summ

    def random_effects(self, term=None):
        """
        Posterior mean and standard deviation of random effects.

        Parameters
        ----------
        term : int or str, optional
            If None, results for all random effects are returned.
            Otherwise, results for the random effects of one variance
            component are returned.  An int refers to an element of the
            model's `ident` attribute (the labels of `ident` relabelled
            0, 1, ..., k - 1 in sorted order), or to a position in the
            `vc_formulas` dict.
            A str is the name of the variance component, an element of
            `vcp_names` (a key of `vc_formulas`).

            .. versionchanged:: 0.16.0

               An int selects the variance component as documented, and a
               term can be selected for a model without `vc_names`.
               Before, an int raised ValueError, and a model without
               `vc_names` raised TypeError.

        Returns
        -------
        DataFrame
            The posterior means ("Mean") and posterior standard
            deviations ("SD") of the random effects, indexed by
            `vc_names`, or by the positions of the random effects
            (columns of `exog_vc`) for a model without `vc_names`.
        """

        z = self.vc_mean
        s = self.vc_sd
        na = self.model.vc_names

        if term is not None:
            if isinstance(term, str):
                options = tuple(self.model.vcp_names)
                term = string_like(term, "term", options=options, lower=False)
                termix = self.model.vcp_names.index(term)
            else:
                termix = int_like(term, "term", strict=True)
                if not 0 <= termix < self.model.k_vcp:
                    raise ValueError(
                        f"term must be between 0 and {self.model.k_vcp - 1}"
                    )
            ii = np.flatnonzero(self.model.ident == termix)
            z = z[ii]
            s = s[ii]
            na = ii if na is None else [na[i] for i in ii]

        x = pd.DataFrame({"Mean": z, "SD": s})

        if na is not None:
            x.index = na

        return x

    def predict(self, exog=None, linear=None, which="mean"):
        """
        Return predicted values for the mean structure.

        Parameters
        ----------
        exog : array_like, optional
            The design matrix for the mean structure.  If None,
            use the model's design matrix.
        linear : bool, optional
            If True, returns the linear predictor, otherwise
            transform the linear predictor using the link function.

            .. deprecated:: 0.16.0

                Use ``which="linear"`` instead of ``linear=True`` and
                ``which="mean"`` instead of ``linear=False``. ``linear`` will
                be removed in statsmodels 0.18.0.
        which : {"mean", "linear"}, optional
            Statistic to predict. Default is "mean".

            - "mean" returns the inverse link function applied to the linear
              predictor, ``exog @ params[:k_exog]``.
            - "linear" returns the linear predictor, ``exog @ params[:k_exog]``,
              without passing through the link function.

            .. versionadded:: 0.16.0

        Returns
        -------
        ndarray
            A one-dimensional array of fitted values.

        Notes
        -----
        Only the fixed effects part of the parameters is used, ``fe_mean``.
        "mean" is therefore the conditional mean given that all random effects
        are zero, which is not the marginal mean, E(y | x), of a mixed model
        with a non-identity link. The fixed effects are the posterior mode if
        the model was fit using ``fit_map`` and the variational posterior mean
        if it was fit using ``fit_vb``.
        """
        which = _check_which(which, linear)

        return self.model.predict(self.params, exog, which=which)


class BinomialBayesMixedGLM(_VariationalBayesMixedGLM, _BayesMixedGLM):

    __doc__ = _init_doc.format(example=_logit_example)

    def __init__(
        self,
        endog,
        exog,
        exog_vc,
        ident,
        vcp_p=1,
        fe_p=2,
        fep_names=None,
        vcp_names=None,
        vc_names=None,
    ):

        super().__init__(
            endog,
            exog,
            exog_vc=exog_vc,
            ident=ident,
            vcp_p=vcp_p,
            fe_p=fe_p,
            family=families.Binomial(),
            fep_names=fep_names,
            vcp_names=vcp_names,
            vc_names=vc_names,
        )

        if not np.array_equal(np.unique(endog), [0, 1]):
            msg = "endog values must be 0 and 1, and not all identical"
            raise ValueError(msg)

    @classmethod
    def from_formula(
        cls,
        formula,
        vc_formulas,
        data,
        vcp_p=1,
        fe_p=2,
        vcp_names=None,
        vc_names=None,
        eval_env=None,
    ):
        """
        Create a BinomialBayesMixedGLM from a formula and a DataFrame.

        Parameters
        ----------
        formula : str
            Formula for the endog and fixed effects terms (use ~ to
            separate dependent and independent expressions).
        vc_formulas : dict of str to str
            vc_formulas[name] is a one-sided formula that creates one
            collection of random effects with a common variance
            parameter.  If using categorical (factor) variables to
            produce variance components, note that generally `0 + ...`
            should be used so that an intercept is not included.

            .. deprecated:: 0.16.0

               A Series, or another object with ``items`` that is not a
               Mapping, is deprecated and will raise a TypeError in 0.18.
        data : DataFrame
            The data to which the formulas are applied.  Rows with a
            missing value in a variable of `formula` or of a formula in
            `vc_formulas` are dropped.

            .. versionchanged:: 0.16.0

               The rows are dropped from all formulas.  Before, each
               formula dropped its own rows, so the rows of the random
               effects design matrix did not match those of `endog` and
               `exog`: fitting raised an error, or the random effects
               were assigned to the wrong observations.
        vcp_p : float, optional
            The prior standard deviation for the logarithms of the standard
            deviations of the random effects.
        fe_p : float, optional
            The prior standard deviation for the fixed effects parameters.
        vcp_names : list of str, optional
            The names of the variance component parameters, one for each
            item of `vc_formulas`.  If None, the keys of `vc_formulas`.

            .. versionadded:: 0.16.0
        vc_names : list of str, optional
            The names of the random effect realizations, one for each
            column of the random effects design matrix.  If None, the
            column names that the formulas in `vc_formulas` create.

            .. versionadded:: 0.16.0
        eval_env : int or dict, optional
            The namespace in which variables of the formulas that are not in
            ``data`` are looked up. None (the default) or 1 is the namespace
            that calls ``from_formula``, an integer k the namespace k stack
            frames above it, -1 an empty namespace, and a dict maps names to
            values.

            .. versionadded:: 0.16.0

        Returns
        -------
        BinomialBayesMixedGLM
            The model.
        """

        fam = families.Binomial()
        kwargs = {"eval_env": eval_env}
        advance_eval_env(kwargs)
        x = _BayesMixedGLM.from_formula(
            formula, vc_formulas, data, family=fam, vcp_p=vcp_p, fe_p=fe_p, **kwargs
        )

        # Copy over to the intended class structure
        mod = BinomialBayesMixedGLM(
            x.endog,
            x.exog,
            exog_vc=x.exog_vc,
            ident=x.ident,
            vcp_p=x.vcp_p,
            fe_p=x.fe_p,
            fep_names=x.fep_names,
            vcp_names=vcp_names if vcp_names is not None else x.vcp_names,
            vc_names=vc_names if vc_names is not None else x.vc_names,
        )
        mod.data = x.data

        return mod

    def vb_elbo(self, vb_mean, vb_sd):
        """
        Returns the evidence lower bound (ELBO) for the model.

        Parameters
        ----------
        vb_mean : ndarray
            The mean vector of the variational approximation, packed
            as fixed effects parameters, then variance component
            parameters, then random effect realizations.
        vb_sd : ndarray
            The standard deviation vector of the variational
            approximation, packed in the same order as `vb_mean`.

        Returns
        -------
        float
            The evidence lower bound value.
        """

        fep_mean, vcp_mean, vc_mean = self._unpack(vb_mean)
        fep_sd, vcp_sd, vc_sd = self._unpack(vb_sd)
        tm, tv = self._lp_stats(fep_mean, fep_sd, vc_mean, vc_sd)

        def h(z):
            return -np.log(1 + np.exp(tm + np.sqrt(tv) * z))

        return self.vb_elbo_base(
            h, tm, fep_mean, vcp_mean, vc_mean, fep_sd, vcp_sd, vc_sd
        )

    def vb_elbo_grad(self, vb_mean, vb_sd):
        """
        Returns the gradient of the model's evidence lower bound (ELBO).

        Parameters
        ----------
        vb_mean : ndarray
            The mean vector of the variational approximation, packed
            as fixed effects parameters, then variance component
            parameters, then random effect realizations.
        vb_sd : ndarray
            The standard deviation vector of the variational
            approximation, packed in the same order as `vb_mean`.

        Returns
        -------
        mean_grad : ndarray
            The gradient of the ELBO with respect to `vb_mean`.
        sd_grad : ndarray
            The gradient of the ELBO with respect to `vb_sd`.
        """

        fep_mean, vcp_mean, vc_mean = self._unpack(vb_mean)
        fep_sd, vcp_sd, vc_sd = self._unpack(vb_sd)
        tm, tv = self._lp_stats(fep_mean, fep_sd, vc_mean, vc_sd)

        def h(z):
            u = tm + np.sqrt(tv) * z
            x = np.zeros_like(u)
            ii = np.flatnonzero(u > 0)
            uu = u[ii]
            x[ii] = 1 / (1 + np.exp(-uu))
            ii = np.flatnonzero(u <= 0)
            uu = u[ii]
            x[ii] = np.exp(uu) / (1 + np.exp(uu))
            return -x

        return self.vb_elbo_grad_base(
            h, tm, tv, fep_mean, vcp_mean, vc_mean, fep_sd, vcp_sd, vc_sd
        )


class PoissonBayesMixedGLM(_VariationalBayesMixedGLM, _BayesMixedGLM):

    __doc__ = _init_doc.format(example=_poisson_example)

    def __init__(
        self,
        endog,
        exog,
        exog_vc,
        ident,
        vcp_p=1,
        fe_p=2,
        fep_names=None,
        vcp_names=None,
        vc_names=None,
    ):

        super().__init__(
            endog=endog,
            exog=exog,
            exog_vc=exog_vc,
            ident=ident,
            vcp_p=vcp_p,
            fe_p=fe_p,
            family=families.Poisson(),
            fep_names=fep_names,
            vcp_names=vcp_names,
            vc_names=vc_names,
        )

    @classmethod
    def from_formula(
        cls,
        formula,
        vc_formulas,
        data,
        vcp_p=1,
        fe_p=2,
        vcp_names=None,
        vc_names=None,
        eval_env=None,
    ):
        """
        Create a PoissonBayesMixedGLM from a formula and a DataFrame.

        Parameters
        ----------
        formula : str
            Formula for the endog and fixed effects terms (use ~ to
            separate dependent and independent expressions).
        vc_formulas : dict of str to str
            vc_formulas[name] is a one-sided formula that creates one
            collection of random effects with a common variance
            parameter.  If using categorical (factor) variables to
            produce variance components, note that generally `0 + ...`
            should be used so that an intercept is not included.

            .. deprecated:: 0.16.0

               A Series, or another object with ``items`` that is not a
               Mapping, is deprecated and will raise a TypeError in 0.18.
        data : DataFrame
            The data to which the formulas are applied.  Rows with a
            missing value in a variable of `formula` or of a formula in
            `vc_formulas` are dropped.

            .. versionchanged:: 0.16.0

               The rows are dropped from all formulas.  Before, each
               formula dropped its own rows, so the rows of the random
               effects design matrix did not match those of `endog` and
               `exog`: fitting raised an error, or the random effects
               were assigned to the wrong observations.
        vcp_p : float, optional
            The prior standard deviation for the logarithms of the standard
            deviations of the random effects.
        fe_p : float, optional
            The prior standard deviation for the fixed effects parameters.
        vcp_names : list of str, optional
            The names of the variance component parameters.
        vc_names : list of str, optional
            The names of the random effect realizations.
        eval_env : int or dict, optional
            The namespace in which variables of the formulas that are not in
            ``data`` are looked up. None (the default) or 1 is the namespace
            that calls ``from_formula``, an integer k the namespace k stack
            frames above it, -1 an empty namespace, and a dict maps names to
            values.

            .. versionadded:: 0.16.0

        Returns
        -------
        PoissonBayesMixedGLM
            The model.
        """

        fam = families.Poisson()
        kwargs = {"eval_env": eval_env}
        advance_eval_env(kwargs)
        x = _BayesMixedGLM.from_formula(
            formula, vc_formulas, data, family=fam, vcp_p=vcp_p, fe_p=fe_p, **kwargs
        )

        # Copy over to the intended class structure
        mod = PoissonBayesMixedGLM(
            endog=x.endog,
            exog=x.exog,
            exog_vc=x.exog_vc,
            ident=x.ident,
            vcp_p=x.vcp_p,
            fe_p=x.fe_p,
            fep_names=x.fep_names,
            vcp_names=vcp_names if vcp_names is not None else x.vcp_names,
            vc_names=vc_names if vc_names is not None else x.vc_names,
        )
        mod.data = x.data

        return mod

    def vb_elbo(self, vb_mean, vb_sd):
        """
        Returns the evidence lower bound (ELBO) for the model.

        Parameters
        ----------
        vb_mean : ndarray
            The mean vector of the variational approximation, packed
            as fixed effects parameters, then variance component
            parameters, then random effect realizations.
        vb_sd : ndarray
            The standard deviation vector of the variational
            approximation, packed in the same order as `vb_mean`.

        Returns
        -------
        float
            The evidence lower bound value.

        Notes
        -----
        The expected log-likelihood is computed in closed form: for a
        linear predictor lp with a normal distribution with mean m and
        variance v, E exp(lp) = exp(m + v / 2).

        .. versionchanged:: 0.16.0

           Computed in closed form.  Before, the expectation used a
           10-point Gauss-Legendre rule, with a relative error of about
           1e-3.
        """

        fep_mean, vcp_mean, vc_mean = self._unpack(vb_mean)
        fep_sd, vcp_sd, vc_sd = self._unpack(vb_sd)
        tm, tv = self._lp_stats(fep_mean, fep_sd, vc_mean, vc_sd)

        # E[y * lp - exp(lp)] for the linear predictor lp ~ N(tm, tv)
        iv = np.sum(self.endog * tm - np.exp(tm + tv / 2))
        iv += self._elbo_common(fep_mean, fep_sd, vcp_mean, vcp_sd, vc_mean, vc_sd)

        # The entropy of the variational distribution, without its constant
        return iv + np.sum(np.log(vb_sd))

    def vb_elbo_grad(self, vb_mean, vb_sd):
        """
        Returns the gradient of the model's evidence lower bound (ELBO).

        Parameters
        ----------
        vb_mean : ndarray
            The mean vector of the variational approximation, packed
            as fixed effects parameters, then variance component
            parameters, then random effect realizations.
        vb_sd : ndarray
            The standard deviation vector of the variational
            approximation, packed in the same order as `vb_mean`.

        Returns
        -------
        mean_grad : ndarray
            The gradient of the ELBO with respect to `vb_mean`.
        sd_grad : ndarray
            The gradient of the ELBO with respect to `vb_sd`.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The gradient of the closed-form ELBO, see `vb_elbo`.  Before,
           the gradient of the ELBO computed with a 10-point
           Gauss-Legendre rule.
        """

        fep_mean, vcp_mean, vc_mean = self._unpack(vb_mean)
        fep_sd, vcp_sd, vc_sd = self._unpack(vb_sd)
        tm, tv = self._lp_stats(fep_mean, fep_sd, vc_mean, vc_sd)

        # The derivatives of E[y * lp - exp(lp)] = y * tm - exp(tm + tv / 2)
        # with respect to tm and tv.  tm is linear in the means, and tv in the
        # variances, of the fixed and random effects; the variance
        # parameters do not enter.
        ex = np.exp(tm + tv / 2)
        d_tm = self.endog - ex
        d_tv = -ex / 2
        grads = (
            np.dot(d_tm, self.exog),
            2 * fep_sd * np.dot(d_tv, self.exog**2),
            0.0,
            0.0,
            self.exog_vc.transpose().dot(d_tm),
            2 * vc_sd * self.exog_vc2.transpose().dot(d_tv),
        )
        return self._vb_elbo_grad_finish(
            grads, fep_mean, vcp_mean, vc_mean, fep_sd, vcp_sd, vc_sd
        )
