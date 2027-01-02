"""
This module implements maximum likelihood-based estimation (MLE) of
Gaussian regression models for finite-dimensional observations made on
infinite-dimensional processes.

The ProcessMLE class supports regression analyses on grouped data,
where the observations within a group are dependent (they are made on
the same underlying process).  One use-case is repeated measures
regression for temporal (longitudinal) data, in which the repeated
measures occur at arbitrary real-valued time points.

The mean structure is specified as a linear model.  The covariance
parameters depend on covariates via a link function.
"""

import collections
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import statsmodels.base.model as base
from statsmodels.formula._manager import FormulaManager
from statsmodels.formula.formulatools import advance_eval_env, get_matrices_eval_env
from statsmodels.iolib import summary2
from statsmodels.regression.linear_model import OLS
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    int_like,
    match_by_labels,
)
from statsmodels.tools._validation.validation import _check_complex, _to_float
from statsmodels.tools.numdiff import approx_fprime
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    MissingDataError,
    ValueWarning,
    _stacklevel_outside_statsmodels,
)


class ProcessCovariance:
    r"""
    A covariance model for a process indexed by a real parameter

    An implementation of this class is based on a positive definite
    correlation function h that maps real numbers to the interval [0,
    1], such as the Gaussian (squared exponential) correlation
    function :math:`\exp(-x^2)`.  It also depends on a positive
    scaling function `s` and a positive smoothness function `u`.
    """

    def get_cov(self, time, sc, sm):
        """
        Returns the covariance matrix for given time values

        Parameters
        ----------
        time : array_like
            The time points for the observations.  If len(time) = p,
            a pxp covariance matrix is returned.
        sc : array_like
            The scaling parameters for the observations.
        sm : array_like
            The smoothness parameters for the observation.  See class
            docstring for details.

        Returns
        -------
        ndarray
            The pxp covariance matrix for the given time values.
        """
        raise NotImplementedError

    def jac(self, time, sc, sm):
        """
        The Jacobian of the covariance with respect to the parameters

        Parameters
        ----------
        time : array_like
            The time points for the observations.  If len(time) = p,
            a pxp covariance matrix is returned.
        sc : array_like
            The scaling parameters for the observations.
        sm : array_like
            The smoothness parameters for the observation.  See class
            docstring for details.

        Returns
        -------
        jsc : list-like
            jsc[i] is the derivative of the covariance matrix
            with respect to the i^th scaling parameter.
        jsm : list-like
            jsm[i] is the derivative of the covariance matrix
            with respect to the i^th smoothness parameter.
        """
        raise NotImplementedError


class GaussianCovariance(ProcessCovariance):
    r"""
    An implementation of ProcessCovariance using the Gaussian kernel

    This class represents a parametric covariance model for a Gaussian
    process as described in the work of Paciorek et al. cited below.

    Following Paciorek et al [1]_, the covariance between observations with
    index `i` and `j` is given by:

    .. math::

      s[i] \cdot s[j] \cdot h(|time[i] - time[j]| / \sqrt{(u[i] + u[j]) /
      2}) \cdot \frac{u[i]^{1/4}u[j]^{1/4}}{\sqrt{(u[i] + u[j])/2}}

    The ProcessMLE class allows linear models with this covariance
    structure to be fit using maximum likelihood (ML). The mean and
    covariance parameters of the model are fit jointly.

    The mean, scaling, and smoothing parameters can be linked to
    covariates.  The mean parameters are linked linearly, and the
    scaling and smoothing parameters use an log link function to
    preserve positivity.

    The reference of Paciorek et al. below provides more details.
    Note that here we only implement the 1-dimensional version of
    their approach.

    References
    ----------
    .. [1] Paciorek, C. J. and Schervish, M. J. (2006). Spatial modeling using
        a new class of nonstationary covariance functions. Environmetrics,
        17:483-506.
        https://papers.nips.cc/paper/2350-nonstationary-covariance-functions-for-gaussian-process-regression.pdf

    """

    def get_cov(self, time, sc, sm):
        # ufunc.outer does not take pandas objects
        time = np.asarray(time, dtype=float)
        sc = np.asarray(sc, dtype=float)
        sm = np.asarray(sm, dtype=float)

        da = np.subtract.outer(time, time)
        ds = np.add.outer(sm, sm) / 2

        qmat = da * da / ds
        cm = np.exp(-qmat / 2) / np.sqrt(ds)
        cm *= np.outer(sm, sm) ** 0.25
        cm *= np.outer(sc, sc)

        return cm

    def jac(self, time, sc, sm):
        # Positional indexing and powers below need arrays
        time = np.asarray(time, dtype=float)
        sm = np.asarray(sm, dtype=float)

        da = np.subtract.outer(time, time)
        ds = np.add.outer(sm, sm) / 2
        sds = np.sqrt(ds)
        daa = da * da
        qmat = daa / ds
        p = len(time)
        eqm = np.exp(-qmat / 2)
        sm4 = np.outer(sm, sm) ** 0.25
        cmx = eqm * sm4 / sds
        dq0 = -daa / ds**2
        di = np.zeros((p, p))
        fi = np.zeros((p, p))
        scc = np.outer(sc, sc)

        # Derivatives with respect to the smoothing parameters.
        jsm = []
        for i, _ in enumerate(sm):
            di *= 0
            di[i, :] += 0.5
            di[:, i] += 0.5
            dbottom = 0.5 * di / sds
            dtop = -0.5 * eqm * dq0 * di
            b = dtop / sds - eqm * dbottom / ds
            c = eqm / sds
            v = 0.25 * sm**0.25 / sm[i] ** 0.75
            fi *= 0
            fi[i, :] = v
            fi[:, i] = v
            fi[i, i] = 0.5 / sm[i] ** 0.5
            b = c * fi + b * sm4
            b *= scc
            jsm.append(b)

        # Derivatives with respect to the scaling parameters.
        jsc = []
        for i in range(len(sc)):
            b = np.zeros((p, p))
            b[i, :] = cmx[i, :] * sc
            b[:, i] += cmx[:, i] * sc
            jsc.append(b)

        return jsc, jsm


def _check_args(endog, exog, exog_scale, exog_smooth, exog_noise, time, groups):

    v = [
        len(endog),
        exog.shape[0],
        exog_scale.shape[0],
        exog_smooth.shape[0],
        len(time),
        len(groups),
    ]

    if exog_noise is not None:
        v.append(exog_noise.shape[0])

    if min(v) != max(v):
        msg = "The leading dimensions of all array arguments " + "must be equal."
        raise ValueError(msg)


def _null_rows(x):
    # True for the rows of x that have a missing value
    if not hasattr(x, "dtype"):
        x = np.asarray(x, dtype=object)
    mask = pd.isna(np.asarray(x))
    if mask.ndim > 1:
        mask = mask.reshape(mask.shape[0], -1).any(axis=1)
    return mask


def _take_rows(x, keep):
    if hasattr(x, "iloc"):
        return x.iloc[keep]
    return np.asarray(x)[keep]


def _handle_missing(endog, exog, extra, missing, missing_idx):
    """
    Drop the rows with missing values from all the array arguments.

    `extra` maps the names of the other array arguments (exog_scale,
    exog_smooth, exog_noise, time and groups) to their values.  The
    base class assumes that two-dimensional extra arrays are square, so
    ProcessMLE handles missing values itself.  `missing_idx` marks the
    rows that a formula already dropped from endog and exog; the extra
    arrays still have these rows.
    """
    # lazy import, as for _match_extra_rows
    from statsmodels.base.data import _missing_option

    missing = _missing_option(missing)
    if missing == "none":
        return endog, exog, extra

    present = [v for v in extra.values() if v is not None]
    if missing_idx is None:
        nobs = len(endog)
        dropped = np.zeros(nobs, dtype=bool)
        lengths = [len(v) for v in present]
        if exog is not None:
            lengths.append(len(exog))
    else:
        dropped = np.asarray(missing_idx, dtype=bool)
        nobs = len(dropped)
        lengths = [len(v) for v in present]
    if any(n != nobs for n in lengths):
        # The base class and _check_args report the mismatch
        return endog, exog, extra

    null = np.zeros(nobs, dtype=bool)
    for v in present:
        null |= _null_rows(v)
    if missing_idx is None:
        null |= _null_rows(endog)
        if exog is not None:
            null |= _null_rows(exog)

    if not (null.any() or dropped.any()):
        return endog, exog, extra
    if missing == "raise" and null.any():
        raise MissingDataError("NaNs were encountered in the data")

    keep = ~(null | dropped)
    if not keep.any():
        raise MissingDataError(
            "All observations were dropped because of missing values"
        )
    extra = {k: None if v is None else _take_rows(v, keep) for k, v in extra.items()}
    keep_mean = keep[~dropped]
    endog = _take_rows(endog, keep_mean)
    if exog is not None:
        exog = _take_rows(exog, keep_mean)
    return endog, exog, extra


def _restore_missing_rows(mat, missing_mask):
    # Put back the rows of a formula's design matrix that were dropped for
    # missing values, as rows of NaN, so that they line up with the data
    mat = np.asarray(mat, dtype=float)
    if missing_mask is None:
        return mat
    missing_mask = np.asarray(missing_mask, dtype=bool)
    if not missing_mask.any():
        return mat
    out = np.full((len(missing_mask),) + mat.shape[1:], np.nan)
    out[~missing_mask] = mat
    return out


class ProcessMLE(base.LikelihoodModel):
    """
    Fit a Gaussian mean/variance regression model

    This class fits a one-dimensional Gaussian process model with
    parametrized mean and covariance structures to grouped data.  For
    each group, there is an independent realization of a latent
    Gaussian process indexed by an observed real-valued time
    variable.  The data consist of the Gaussian process observed at a
    finite number of `time` values.

    The process mean and variance can be linked to covariates.  The
    mean structure is linear in the covariates.  The covariance
    structure is non-stationary, and is defined parametrically through
    'scaling', and 'smoothing' parameters.  The covariance of the
    process between two observations in the same group is a function
    of the distance between the time values of the two observations.
    The scaling and smoothing parameters can be linked to covariates.

    The observed data are modeled as the sum of the Gaussian process
    realization and (optionally) independent white noise.  The standard
    deviation of the white noise can be linked to covariates.

    The data should be provided in 'long form', with a group label to
    indicate which observations belong to the same group.
    Observations in different groups are always independent.

    Parameters
    ----------
    endog : array_like
        The dependent variable.
    exog : array_like
        The design matrix for the mean structure
    exog_scale : array_like
        The design matrix for the scaling structure
    exog_smooth : array_like
        The design matrix for the smoothness structure
    exog_noise : None or array_like
        The design matrix for the additive white noise. The
        linear predictor is the log of the white noise standard
        deviation.  If None, there is no additive noise (the
        process is observed directly).
    time : array_like, 1d
        The univariate index values, used to calculate distances
        between observations in the same group, which determines
        their correlations.
    groups : array_like, 1d
        The group values.
    cov : ProcessCovariance instance, optional
        Defaults to GaussianCovariance.
    missing : {"none", "drop", "raise"}, optional
        Available options are ``"none"``, ``"drop"``, and ``"raise"``. If
        ``"none"``, no NaN checking is done. If ``"drop"``, any
        observations with missing values in `endog`, `exog`, `exog_scale`,
        `exog_smooth`, `exog_noise`, `time`, or `groups` are dropped. If
        ``"raise"``, an error is raised. Default is ``"none"``.

        .. versionchanged:: 0.16.0

           Rows with missing values in any of the model's arrays are
           dropped together; previously an error was raised whenever a
           value was missing.
    **kwargs
        Additional keyword arguments passed to the model constructor.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``exog_scale``, ``exog_smooth``, ``exog_noise`` or ``time`` with a
       nonzero imaginary part is deprecated and gives a ``FutureWarning``. It will
       raise a ``TypeError`` after statsmodels 0.18 is released.

    .. deprecated:: 0.16.0

       A Series or DataFrame for ``exog_scale``, ``exog_smooth``, ``exog_noise``,
       ``time`` or ``groups`` is paired with endog by position, with a
       ``LabelMatchingWarning`` where matching by label would change the
       result. After statsmodels 0.18 is released, it is matched by label,
       as now with the option ``future.match_labels``, see
       :ref:`labelled_inputs`.

    """

    # inputs with one row for each observation, see Model._row_inputs; the
    # other design matrices of from_formula have the rows of the data
    _row_inputs = ("time", "groups")

    def __init__(
        self,
        endog,
        exog,
        exog_scale,
        exog_smooth,
        exog_noise,
        time,
        groups,
        cov=None,
        **kwargs,
    ):
        from statsmodels.base.data import _match_extra_rows

        exog_scale = _check_complex(exog_scale, "exog_scale")
        exog_smooth = _check_complex(exog_smooth, "exog_smooth")
        exog_noise = _check_complex(exog_noise, "exog_noise")
        missing = kwargs.get("missing", "none")
        # Model.from_formula sets missing_idx for rows already dropped from endog/exog
        missing_idx = kwargs.pop("missing_idx", None)
        extra = {
            "exog_scale": exog_scale,
            "exog_smooth": exog_smooth,
            "exog_noise": exog_noise,
            "time": time,
            "groups": groups,
        }
        extra = _match_extra_rows(type(self).__name__, endog, extra, kwargs)
        endog, exog, extra = _handle_missing(endog, exog, extra, missing, missing_idx)
        exog_scale = extra["exog_scale"]
        exog_smooth = extra["exog_smooth"]
        exog_noise = extra["exog_noise"]
        time = extra["time"]
        time = _check_complex(time, "time")
        groups = extra["groups"]
        # The rows with missing values are already dropped
        kwargs["missing"] = "none"

        super().__init__(
            endog,
            exog,
            exog_scale=exog_scale,
            exog_smooth=exog_smooth,
            exog_noise=exog_noise,
            time=time,
            groups=groups,
            **kwargs,
        )

        self._has_noise = exog_noise is not None

        # The model keeps these as given; they are indexed by position below,
        # so pandas objects are converted
        self.time = np.asarray(self.time)
        self.exog_scale = array_like(self.exog_scale, "exog_scale", dtype=np.floating)
        self.exog_smooth = array_like(
            self.exog_smooth, "exog_smooth", dtype=np.floating
        )
        if self._has_noise:
            self.exog_noise = array_like(
                self.exog_noise, "exog_noise", dtype=np.floating
            )

        # Create parameter names
        xnames = []
        if hasattr(exog, "columns"):
            xnames = list(exog.columns)
        else:
            xnames = [f"Mean{j:d}" for j in range(self.exog.shape[1])]

        if hasattr(exog_scale, "columns"):
            xnames += list(exog_scale.columns)
        else:
            xnames += [f"Scale{j:d}" for j in range(self.exog_scale.shape[1])]

        if hasattr(exog_smooth, "columns"):
            xnames += list(exog_smooth.columns)
        else:
            xnames += [f"Smooth{j:d}" for j in range(self.exog_smooth.shape[1])]

        if self._has_noise:
            if hasattr(exog_noise, "columns"):
                # If pandas-like, get the actual column names
                xnames += list(exog_noise.columns)
            else:
                # If numpy-like, create default names
                xnames += [f"Noise{j:d}" for j in range(self.exog_noise.shape[1])]

        self.data.param_names = xnames
        # The labels that covariance matches the columns of its data to
        self._extra_columns = {
            "scale": getattr(exog_scale, "columns", None),
            "smooth": getattr(exog_smooth, "columns", None),
        }

        if cov is None:
            cov = GaussianCovariance()
        self.cov = cov

        _check_args(
            self.endog,
            self.exog,
            self.exog_scale,
            self.exog_smooth,
            self.exog_noise,
            self.time,
            self.groups,
        )

        groups_ix = collections.defaultdict(list)
        for i, g in enumerate(self.groups):
            groups_ix[g].append(i)
        self._groups_ix = groups_ix

        # Default, can be set in call to fit.
        self.verbose = False

        self.k_exog = self.exog.shape[1]
        self.k_scale = self.exog_scale.shape[1]
        self.k_smooth = self.exog_smooth.shape[1]
        if self._has_noise:
            self.k_noise = self.exog_noise.shape[1]

        # All parameters are estimated: mean, scaling, smoothness and noise.
        # Set here, since the results class would otherwise derive df_resid
        # from df_model without subtracting the constant and warn
        k_params = self.k_exog + self.k_scale + self.k_smooth
        if self._has_noise:
            k_params += self.k_noise
        self.df_model = float(k_params - self.k_constant)
        self.df_resid = float(self.endog.shape[0] - k_params)

    def _split_param_names(self):
        xnames = self.data.param_names
        q = 0
        mean_names = xnames[q : q + self.k_exog]
        q += self.k_exog
        scale_names = xnames[q : q + self.k_scale]
        q += self.k_scale
        smooth_names = xnames[q : q + self.k_smooth]

        if self._has_noise:
            q += self.k_smooth
            noise_names = xnames[q : q + self.k_noise]
        else:
            noise_names = []

        return mean_names, scale_names, smooth_names, noise_names

    @classmethod
    def from_formula(
        cls,
        formula,
        data,
        subset=None,
        drop_cols=None,
        *,
        scale_formula,
        smooth_formula,
        time,
        groups,
        noise_formula=None,
        cov=None,
        eval_env=None,
        **kwargs,
    ):
        """
        Create a ProcessMLE model instance using a formula.

        Parameters
        ----------
        formula : str
            The formula for the mean structure, used to construct
            `exog`.
        data : array_like
            The data to which the formulas are applied.
        subset : array_like, optional
            Not currently supported, must be None if provided.
        drop_cols : array_like, optional
            Not currently supported, must be None if provided.
        scale_formula : str
            The formula for the scaling structure.
        smooth_formula : str
            The formula for the smoothness structure.
        time : array_like or str
            The univariate index values used to calculate distances
            between observations in the same group. If a string, this is
            the name of a column in `data`.
        groups : array_like or str
            The group values. If a string, this is the name of a column in
            `data`.
        noise_formula : str, optional
            The formula for the (log) standard deviation of the
            additive white noise. If not provided, the model does not
            include additive white noise.
        cov : ProcessCovariance, optional
            The covariance model of the process. Defaults to
            GaussianCovariance.

            .. versionchanged:: 0.16.0

               It is used. Before, it was ignored and GaussianCovariance
               was always used.
        eval_env : int or dict, optional
            The namespace in which variables of the formulas that are not
            in `data` are looked up. None (the default) or 1 is the
            namespace that calls ``from_formula``, an integer k the
            namespace k stack frames above it, -1 an empty namespace, and a
            dict maps names to values.

            .. versionadded:: 0.16.0

               It was ignored, and only variables in `data` were found.
        **kwargs
            Other keyword arguments, for example `hasconst` and `missing`,
            are passed to the model. By default, ``from_formula`` uses
            ``missing="drop"``.

            .. versionchanged:: 0.16.0

               They were ignored. ``missing`` now handles missing values
               across all formulas, `time`, and `groups` instead of raising
               an error.

        Returns
        -------
        ProcessMLE
            The model instance.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The arguments after `drop_cols` are keyword-only and part of the
           signature. A missing required argument raises a TypeError
           (before, a ValueError), and further positional arguments, which
           were ignored, raise a TypeError.
        """
        if subset is not None:
            warnings.warn(
                "'subset' is ignored",
                ValueWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if drop_cols is not None:
            warnings.warn(
                "'drop_cols' is ignored",
                ValueWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if isinstance(time, str):
            time = np.asarray(data[time])

        if isinstance(groups, str):
            groups = np.asarray(data[groups])
        mgr = FormulaManager()
        formula_env = get_matrices_eval_env(eval_env)
        # Drop the rows with missing values, and record which they are
        na_action = mgr.get_na_action(action="drop")
        exog_scale = mgr.get_matrices(
            scale_formula, data, eval_env=formula_env, na_action=na_action
        )
        scale_model_spec = mgr.spec
        scale_names = list(scale_model_spec.column_names)
        exog_scale = _restore_missing_rows(exog_scale, mgr.missing_mask)

        exog_smooth = mgr.get_matrices(
            smooth_formula, data, eval_env=formula_env, na_action=na_action
        )
        smooth_model_spec = mgr.spec
        smooth_names = list(smooth_model_spec.column_names)
        exog_smooth = _restore_missing_rows(exog_smooth, mgr.missing_mask)

        if noise_formula is not None:
            exog_noise = mgr.get_matrices(
                noise_formula, data, eval_env=formula_env, na_action=na_action
            )
            noise_model_spec = mgr.spec
            noise_names = list(noise_model_spec.column_names)
            exog_noise = _restore_missing_rows(exog_noise, mgr.missing_mask)
        else:
            exog_noise, noise_model_spec, noise_names = None, None, []

        # The formula is evaluated one stack frame further down
        kwargs["eval_env"] = eval_env
        advance_eval_env(kwargs)
        mod = super().from_formula(
            formula,
            data=data,
            subset=None,
            exog_scale=exog_scale,
            exog_smooth=exog_smooth,
            exog_noise=exog_noise,
            time=time,
            groups=groups,
            cov=cov,
            **kwargs,
        )

        mod.data.scale_model_spec = scale_model_spec
        mod.data.smooth_model_spec = smooth_model_spec

        if mod._has_noise:
            mod.data.noise_model_spec = noise_model_spec

        mod.data.param_names = mod.exog_names + scale_names + smooth_names + noise_names

        return mod

    def unpack(self, z):
        """
        Split the packed parameter vector into blocks

        Parameters
        ----------
        z : array_like
            The packed parameter vector.

        Returns
        -------
        mnpar : ndarray
            The mean parameters.
        scpar : ndarray
            The scaling parameters.
        smpar : ndarray
            The smoothness parameters.
        nopar : ndarray
            The white noise standard deviation parameters. Empty if the
            model does not include additive white noise.
        """
        # Mean parameters
        pm = self.exog.shape[1]
        mnpar = z[0:pm]

        # Standard deviation parameters
        pv = self.exog_scale.shape[1]
        scpar = z[pm : pm + pv]

        # Smoothness parameters
        ps = self.exog_smooth.shape[1]
        smpar = z[pm + pv : pm + pv + ps]

        # Observation white noise standard deviation.
        # Empty if has_noise = False.
        nopar = z[pm + pv + ps :]

        return mnpar, scpar, smpar, nopar

    def _get_start(self):

        # Use OLS to get starting values for mean structure parameters
        model = OLS(self.endog, self.exog)
        result = model.fit()

        m = self.exog_scale.shape[1] + self.exog_smooth.shape[1]

        if self._has_noise:
            m += self.exog_noise.shape[1]

        return np.concatenate((result.params, np.zeros(m)))

    def loglike(self, params):
        """
        Calculate the log-likelihood function for the model

        Parameters
        ----------
        params : array_like
            The packed parameters for the model.

        Returns
        -------
        float
            The log-likelihood value at the given parameter point.

        Notes
        -----
        The mean, scaling, and smoothing parameters are packed into
        a vector.  Use `unpack` to access the component vectors.

        """
        mnpar, scpar, smpar, nopar = self.unpack(params)

        # Residuals
        resid = self.endog - np.dot(self.exog, mnpar)

        # Scaling parameters
        sc = np.exp(np.dot(self.exog_scale, scpar))

        # Smoothness parameters
        sm = np.exp(np.dot(self.exog_smooth, smpar))

        # White noise standard deviation
        if self._has_noise:
            no = np.exp(np.dot(self.exog_noise, nopar))

        # Get the log-likelihood
        ll = 0.0
        for _, ix in self._groups_ix.items():

            # Get the covariance matrix for this person.
            cm = self.cov.get_cov(self.time[ix], sc[ix], sm[ix])

            # The variance of the additive noise, if present.
            if self._has_noise:
                cm.flat[:: cm.shape[0] + 1] += no[ix] ** 2

            re = resid[ix]
            ll -= 0.5 * np.linalg.slogdet(cm)[1]
            ll -= 0.5 * np.dot(re, np.linalg.solve(cm, re))

        if self.verbose:
            print("L=", ll)

        return ll

    def score(self, params):
        """
        Calculate the score function for the model

        Parameters
        ----------
        params : array_like
            The packed parameters for the model.

        Returns
        -------
        ndarray
            The score vector at the given parameter point.

        Notes
        -----
        The mean, scaling, and smoothing parameters are packed into
        a vector.  Use `unpack` to access the component vectors.

        """
        mnpar, scpar, smpar, nopar = self.unpack(params)
        pm, pv, ps = len(mnpar), len(scpar), len(smpar)

        # Residuals
        resid = self.endog - np.dot(self.exog, mnpar)

        # Scaling
        sc = np.exp(np.dot(self.exog_scale, scpar))

        # Smoothness
        sm = np.exp(np.dot(self.exog_smooth, smpar))

        # White noise standard deviation
        if self._has_noise:
            no = np.exp(np.dot(self.exog_noise, nopar))

        # Get the log-likelihood
        score = np.zeros(len(mnpar) + len(scpar) + len(smpar) + len(nopar))
        for _, ix in self._groups_ix.items():

            sc_i = sc[ix]
            sm_i = sm[ix]
            resid_i = resid[ix]
            time_i = self.time[ix]
            exog_i = self.exog[ix, :]
            exog_scale_i = self.exog_scale[ix, :]
            exog_smooth_i = self.exog_smooth[ix, :]

            # Get the covariance matrix for this person.
            cm = self.cov.get_cov(time_i, sc_i, sm_i)

            if self._has_noise:
                no_i = no[ix]
                exog_noise_i = self.exog_noise[ix, :]
                cm.flat[:: cm.shape[0] + 1] += no[ix] ** 2

            cmi = np.linalg.inv(cm)

            jacv, jacs = self.cov.jac(time_i, sc_i, sm_i)

            # The derivatives for the mean parameters.
            dcr = np.linalg.solve(cm, resid_i)
            score[0:pm] += np.dot(exog_i.T, dcr)

            # The derivatives for the scaling parameters.
            rx = np.outer(resid_i, resid_i)
            qm = np.linalg.solve(cm, rx)
            qm = 0.5 * np.linalg.solve(cm, qm.T)
            scx = sc_i[:, None] * exog_scale_i
            for i, _ in enumerate(ix):
                jq = np.sum(jacv[i] * qm)
                score[pm : pm + pv] += jq * scx[i, :]
                score[pm : pm + pv] -= 0.5 * np.sum(jacv[i] * cmi) * scx[i, :]

            # The derivatives for the smoothness parameters.
            smx = sm_i[:, None] * exog_smooth_i
            for i, _ in enumerate(ix):
                jq = np.sum(jacs[i] * qm)
                score[pm + pv : pm + pv + ps] += jq * smx[i, :]
                score[pm + pv : pm + pv + ps] -= 0.5 * np.sum(jacs[i] * cmi) * smx[i, :]

            # The derivatives with respect to the standard deviation parameters
            if self._has_noise:
                sno = no_i[:, None] ** 2 * exog_noise_i
                score[pm + pv + ps :] -= np.dot(cmi.flat[:: cm.shape[0] + 1], sno)
                bm = np.dot(cmi, np.dot(rx, cmi))
                score[pm + pv + ps :] += np.dot(bm.flat[:: bm.shape[0] + 1], sno)

        if self.verbose:
            print("|G|=", np.sqrt(np.sum(score * score)))

        return score

    def hessian(self, params):
        """
        Calculate the Hessian matrix of the log-likelihood

        Parameters
        ----------
        params : array_like
            The packed parameters for the model.

        Returns
        -------
        ndarray
            The Hessian matrix at the given parameter point, the numerical
            (central difference) derivative of `score`, symmetrized.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The derivative is a central difference, and the result is
           symmetric. It was a forward difference, which is less accurate
           and not symmetric.
        """
        hess = approx_fprime(params, self.score, centered=True)
        return (hess + hess.T) / 2

    def fit(self, start_params=None, method=None, maxiter=None, **kwargs):
        """
        Fit a grouped Gaussian process regression using MLE

        Parameters
        ----------
        start_params : array_like, optional
            Optional starting values.
        method : str or list of str, optional
            Method or sequence of methods for scipy optimize. Each method
            starts from the estimates of the previous one. The default is
            ``["powell", "bfgs"]``.
        maxiter : int or array_like, optional
            The maximum number of iterations in the optimization. A sequence
            gives the maximum for each method in `method`, in turn.
        **kwargs
            The keywords ``verbose`` (bool, print the log-likelihood and the
            norm of the score at each evaluation) and ``minim_opts`` (dict,
            the `options` of :func:`scipy.optimize.minimize`) are used. Other
            keyword arguments are ignored and warn.

            .. deprecated:: 0.16.0

               Keyword arguments other than ``verbose`` and ``minim_opts``
               are deprecated and will raise a TypeError after statsmodels
               0.18 is released. They were silently ignored.

        Returns
        -------
        ProcessMLEResults
            The fitted results instance.
        """
        unknown = sorted(set(kwargs) - {"verbose", "minim_opts"})
        if unknown:
            warnings.warn(
                "ProcessMLE.fit does not use the keyword arguments "
                f"{', '.join(unknown)}, which are ignored. Unknown keyword "
                "arguments are deprecated and will raise a TypeError after "
                "statsmodels 0.18 is released.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if "verbose" in kwargs:
            self.verbose = kwargs["verbose"]

        minim_opts = {}
        if "minim_opts" in kwargs:
            # A copy: maxiter is added below
            minim_opts = dict(kwargs["minim_opts"])

        if start_params is None:
            start_params = self._get_start()

        if isinstance(method, str):
            method = [method]
        elif method is None:
            method = ["powell", "bfgs"]

        for j, meth in enumerate(method):

            if meth.lower() not in ("powell", "nelder-mead", "cobyla", "cobyqa"):

                def jac(x):
                    return -self.score(x)

            else:
                jac = None

            if maxiter is not None:
                if np.isscalar(maxiter):
                    minim_opts["maxiter"] = maxiter
                else:
                    minim_opts["maxiter"] = maxiter[j % len(maxiter)]

            f = minimize(
                lambda x: -self.loglike(x),
                method=meth,
                x0=start_params,
                jac=jac,
                options=minim_opts,
            )

            if not f.success:
                msg = "Fitting did not converge"
                if getattr(f, "jac", None) is not None:
                    msg += f", |gradient|={np.sqrt(np.sum(f.jac**2)):.6f}"
                if j < len(method) - 1:
                    msg += f", trying {method[j + 1]} next..."
                warnings.warn(
                    msg,
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

            if np.isfinite(f.x).all():
                start_params = f.x

        hess = self.hessian(f.x)
        try:
            cov_params = -np.linalg.inv(hess)
        except np.linalg.LinAlgError:
            cov_params = None

        class rslt:
            pass

        r = rslt()
        r.params = f.x
        r.normalized_cov_params = cov_params
        r.optim_retvals = f
        r.scale = 1

        rslt = ProcessMLEResults(self, r)

        return rslt

    def covariance(self, time, scale_params, smooth_params, scale_data, smooth_data):
        """
        Returns a Gaussian process covariance matrix

        Parameters
        ----------
        time : array_like
            The time points at which the fitted covariance matrix is
            calculated.
        scale_params : array_like
            The regression parameters for the scaling part
            of the covariance structure.
        smooth_params : array_like
            The regression parameters for the smoothing part
            of the covariance structure.
        scale_data : array_like
            The data used to determine the scale parameter,
            must have len(time) rows.
        smooth_data : array_like
            The data used to determine the smoothness parameter,
            must have len(time) rows.

        Returns
        -------
        ndarray
            The covariance matrix.

        Notes
        -----
        If the model was fit using formulas, `scale` and `smooth` should
        be Dataframes, containing all variables that were present in the
        respective scaling and smoothing formulas used to fit the model.
        Otherwise, `scale` and `smooth` should contain data arrays whose
        columns align with the fitted scaling and smoothing parameters.

        .. deprecated:: 0.16.0

           The rows of pandas inputs are paired by position, and so are the
           columns of the scale and smooth data with those of `exog_scale` and
           `exog_smooth` of a model without formulas, with a
           ``LabelMatchingWarning`` where matching by label would change the
           result. After statsmodels 0.18 is released, they are matched by
           label, as now with the option ``future.match_labels``, see
           :ref:`labelled_inputs`.

        The covariance is only for the Gaussian process and does not include
        the white noise variance.

        """
        from statsmodels.base.data import _match_extra_rows

        rows = {"time": time, "scale": scale_data, "smooth": smooth_data}
        if not hasattr(self.data, "scale_model_spec"):
            # a formula takes the columns by name
            for name, columns in getattr(self, "_extra_columns", {}).items():
                if columns is not None:
                    rows[name] = match_by_labels(
                        rows[name],
                        names=[name],
                        func=f"{type(self).__name__}.covariance",
                        reference=columns,
                        reference_name=f"the columns of exog_{name} of the model",
                        axis=1,
                    ).arrays[0]
        # the first pandas input has the reference labels
        labelled = (
            name
            for name, value in rows.items()
            if isinstance(value, (pd.Series, pd.DataFrame))
        )
        reference = next(labelled, None)
        if reference is not None:
            rows = _match_extra_rows(
                f"{type(self).__name__}.covariance",
                rows[reference],
                rows,
                reference_name=f"{reference}.index",
            )
        time, scale_data, smooth_data = rows.values()

        if not hasattr(self.data, "scale_model_spec"):
            # scale and smooth use a log link to preserve positivity (see
            # class docstring), matching loglike/score's sc = exp(exog_scale
            # @ scpar) and sm = exp(exog_smooth @ smpar) and the formula
            # branch just below -- this branch previously omitted the
            # exp(), so it silently returned wrong (and sometimes
            # NaN-producing, via a negative "ds" in GaussianCovariance.
            # get_cov) results for any non-formula-constructed model.
            sca = np.exp(np.dot(_to_float(scale_data), scale_params))
            smo = np.exp(np.dot(_to_float(smooth_data), smooth_params))
        else:
            mgr = FormulaManager()
            sc = mgr.get_matrices(self.data.scale_model_spec, scale_data, pandas=False)
            sm = mgr.get_matrices(
                self.data.smooth_model_spec, smooth_data, pandas=False
            )
            sca = np.exp(np.dot(sc, scale_params))
            smo = np.exp(np.dot(sm, smooth_params))

        return self.cov.get_cov(time, sca, smo)

    def predict(self, params, exog=None, *args, **kwargs):
        """
        Obtain predictions of the mean structure

        Parameters
        ----------
        params : array_like
            The model parameters, may be truncated to include only mean
            parameters.
        exog : array_like, optional
            The design matrix for the mean structure.  If not provided,
            the model's design matrix is used.

            .. versionchanged:: 0.16.0

               A 2d exog whose number of columns is not that of the model's
               design matrix raises a ValueError. The predictions were
               computed from some of the parameters, including those of the
               covariance.
        *args
            Additional positional arguments, accepted for API compatibility.
        **kwargs
            Additional keyword arguments, accepted for API compatibility.

        Returns
        -------
        ndarray
            The predicted values of the mean structure.
        """
        if exog is None:
            exog = self.exog
        elif hasattr(self.data, "model_spec"):
            # Run the provided data through the formula if present
            mgr = FormulaManager()
            exog = mgr.get_matrices(self.data.model_spec, exog)
        elif np.ndim(exog) == 2 and np.shape(exog)[1] != self.exog.shape[1]:
            raise ValueError(
                f"exog must have {self.exog.shape[1]} columns, as the design "
                f"matrix of the model, got {np.shape(exog)[1]}"
            )

        if len(params) > exog.shape[1]:
            params = params[0 : exog.shape[1]]

        return np.dot(_to_float(exog), params)


class ProcessMLEResults(base.GenericLikelihoodModelResults):
    """Results class for Gaussian process regression models"""

    def __init__(self, model, mlefit):

        super().__init__(model, mlefit)
        # not set by the base class; the estimates are asymptotically normal
        self.use_t = False

        pa = model.unpack(mlefit.params)

        self.mean_params = pa[0]
        self.scale_params = pa[1]
        self.smooth_params = pa[2]
        self.no_params = pa[3]

        self.df_resid = model.endog.shape[0] - len(mlefit.params)

        self.k_exog = self.model.exog.shape[1]
        self.k_scale = self.model.exog_scale.shape[1]
        self.k_smooth = self.model.exog_smooth.shape[1]

        self._has_noise = model._has_noise
        if model._has_noise:
            self.k_noise = self.model.exog_noise.shape[1]

    def predict(self, exog=None, transform=True, *args, **kwargs):
        """
        Return predicted values for the mean structure.

        Parameters
        ----------
        exog : array_like, optional
            The design matrix for the mean structure. If None, the
            model's design matrix is used.

            .. deprecated:: 0.16.0

               The columns of a DataFrame are paired by position with those of
               the design matrix of a model without a formula, with a
               ``LabelMatchingWarning`` where matching them by label would
               change the result. After statsmodels 0.18 is released, they are
               matched by label, as now with the option
               ``future.match_labels``, see :ref:`labelled_inputs`.
        transform : bool, optional
            Not used, retained for compatibility with the parent
            class. A warning is issued if set to False.
        *args
            Additional positional arguments, accepted for API
            compatibility, but ignored.
        **kwargs
            Additional keyword arguments, accepted for API
            compatibility, but ignored.

        Returns
        -------
        ndarray
            The predicted values of the mean structure.
        """
        if not transform:
            warnings.warn(
                "'transform=False' is ignored in predict",
                ValueWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if len(args) > 0 or len(kwargs) > 0:
            warnings.warn(
                "extra arguments ignored in 'predict'",
                ValueWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if not hasattr(self.model.data, "model_spec"):
            exog = base._match_predict_exog(
                self.model, exog, "ProcessMLEResults.predict"
            )
        return self.model.predict(self.params, exog)

    def covariance(self, time, scale, smooth):
        """
        Returns a fitted covariance matrix

        Parameters
        ----------
        time : array_like
            The time points at which the fitted covariance
            matrix is calculated.
        scale : array_like
            The data used to determine the scale parameter,
            must have len(time) rows.
        smooth : array_like
            The data used to determine the smoothness parameter,
            must have len(time) rows.

        Returns
        -------
        ndarray
            The covariance matrix.

        Notes
        -----
        If the model was fit using formulas, `scale` and `smooth` should
        be Dataframes, containing all variables that were present in the
        respective scaling and smoothing formulas used to fit the model.
        Otherwise, `scale` and `smooth` should be data arrays whose
        columns align with the fitted scaling and smoothing parameters.

        .. deprecated:: 0.16.0

           The rows of pandas inputs are paired by position, and so are the
           columns of the scale and smooth data with those of `exog_scale` and
           `exog_smooth` of a model without formulas, with a
           ``LabelMatchingWarning`` where matching by label would change the
           result. After statsmodels 0.18 is released, they are matched by
           label, as now with the option ``future.match_labels``, see
           :ref:`labelled_inputs`.

        """
        return self.model.covariance(
            time, self.scale_params, self.smooth_params, scale, smooth
        )

    def covariance_group(self, group):
        """
        Returns the fitted covariance matrix for a group.

        Parameters
        ----------
        group : object
            The group label, as it appears in the `groups` array or
            column that was used to fit the model.

        Returns
        -------
        ndarray
            The fitted covariance matrix for the observations
            belonging to `group`.

        Raises
        ------
        ValueError
            If `group` is not one of the group labels used to fit the
            model.
        """
        # Check if the group exists, since _groups_ix is a
        # DefaultDict use len instead of catching a KeyError.
        ix = self.model._groups_ix[group]
        if len(ix) == 0:
            msg = f"Group '{group!s}' does not exist"
            raise ValueError(msg)

        scale_data = self.model.exog_scale[ix, :]
        smooth_data = self.model.exog_smooth[ix, :]

        _, scale_names, smooth_names, _ = self.model._split_param_names()

        scale_data = pd.DataFrame(scale_data, columns=scale_names)
        smooth_data = pd.DataFrame(smooth_data, columns=smooth_names)
        time = self.model.time[ix]

        return self.model.covariance(
            time, self.scale_params, self.smooth_params, scale_data, smooth_data
        )

    def bootstrap(self, nrep=100, method=None, disp=False, store=True, rng=None):
        """
        Group bootstrap to get mean and variance of the estimator

        Parameters
        ----------
        nrep : int, optional
            Number of bootstrap replications.
        method : str or list of str, optional
            The optimization method or methods of ``ProcessMLE.fit`` for the
            replications. The default is the default of ``fit``.
        disp : bool, optional
            If true, then the log-likelihood and the norm of the score are
            printed at each evaluation of the optimizations (``verbose`` in
            ``fit``).
        store : bool, optional
            If true, then parameter estimates for all bootstrap iterations
            are attached in self.bootstrap_results.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used.

        Returns
        -------
        mean : ndarray
            Mean of parameter estimates over bootstrap replications.
        std : ndarray
            Standard deviation of parameter estimates over bootstrap
            replications.
        results : ndarray
            Parameter estimates for each bootstrap replication, one row per
            replication.

        Notes
        -----
        The observations of a group are dependent and the groups are
        independent, so each replication resamples whole groups: it draws as
        many groups as the model has, with replacement, and fits the model
        to the observations of the drawn groups. A group that is drawn more
        than once enters as that many groups. The replications use the
        covariance model of this model and the default start values of
        ``fit``.

        .. versionchanged:: 0.16.0

           The groups are resampled. Before, the observations were resampled
           as if they were independent, which repeats time points within a
           group, and the default method ``"nm"`` is not a method of ``fit``,
           so that the bootstrap raised an exception.
        """
        nrep = int_like(nrep, "nrep")
        if nrep < 1:
            raise ValueError("nrep must be a positive integer")
        disp = bool_like(disp, "disp")
        store = bool_like(store, "store")
        rng = check_random_state(rng)
        model = self.model
        codes, labels = pd.factorize(np.asarray(model.groups))
        n_groups = len(labels)
        group_rows = [np.flatnonzero(codes == k) for k in range(n_groups)]
        results = []
        for _ in range(nrep):
            rows = [group_rows[k] for k in rng.choice(n_groups, size=n_groups)]
            idx = np.concatenate(rows)
            groups = np.repeat(np.arange(n_groups), [len(ix) for ix in rows])
            exog_noise = model.exog_noise[idx] if model._has_noise else None
            mod = type(model)(
                model.endog[idx],
                model.exog[idx],
                model.exog_scale[idx],
                model.exog_smooth[idx],
                exog_noise,
                model.time[idx],
                groups,
                cov=model.cov,
            )
            results.append(mod.fit(method=method, verbose=disp).params)
        results = np.array(results)
        if store:
            self.bootstrap_results = results
        return results.mean(0), results.std(0), results

    def summary(self, yname=None, xname=None, title=None, alpha=0.05):
        """
        Summarize the fitted Gaussian process regression model.

        Parameters
        ----------
        yname : str, optional
            Not used, retained for compatibility with other summary
            methods.
        xname : list of str, optional
            Not used, retained for compatibility with other summary
            methods.
        title : str, optional
            Title for the summary. If not None, this replaces the
            default title.
        alpha : float, optional
            Significance level for the confidence intervals.

        Returns
        -------
        Summary
            A summary instance that holds the summary tables and
            text, which can be printed or converted to various output
            formats.

        Notes
        -----
        The z statistics, p-values and confidence intervals use the normal
        distribution.

        .. versionchanged:: 0.16.0

           The columns of the z statistics and p-values are labelled "z" and
           "P>|z|". They were labelled "tvalues" and "P>|t|", although they
           use the normal distribution.
        """
        df = pd.DataFrame()

        typ = (
            ["Mean"] * self.k_exog
            + ["Scale"] * self.k_scale
            + ["Smooth"] * self.k_smooth
        )
        if self._has_noise:
            typ += ["SD"] * self.k_noise
        df["Type"] = typ

        df["coef"] = self.params

        try:
            df["std err"] = np.sqrt(np.diag(self.cov_params()))
        except (AttributeError, TypeError, ValueError, np.linalg.LinAlgError):
            df["std err"] = np.nan

        from scipy.stats.distributions import norm

        # The parameters are asymptotically normal
        df["z"] = df.coef / df["std err"]
        df["P>|z|"] = 2 * norm.sf(np.abs(df["z"]))

        f = norm.ppf(1 - alpha / 2)
        df[f"[{alpha / 2:.3f}"] = df.coef - f * df["std err"]
        df[f"{1 - alpha / 2:.3f}]"] = df.coef + f * df["std err"]

        df.index = self.model.data.param_names

        summ = summary2.Summary()
        if title is None:
            title = "Gaussian process regression results"
        summ.add_title(title)
        summ.add_df(df)

        return summ
