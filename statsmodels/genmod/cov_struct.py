"""
Covariance models and estimators for GEE.

Some details for the covariance calculations can be found in the Stata
docs:

http://www.stata.com/manuals13/xtxtgee.pdf
"""

from collections import defaultdict
from datetime import date, timedelta
import warnings

import numpy as np
import pandas as pd
from scipy import linalg as spl

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.stats.correlation_tools import cov_nearest
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, bool_like, string_like
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    NotImplementedWarning,
    OutputWarning,
    SingularMatrixWarning,
    _stacklevel_outside_statsmodels,
)


class CovStruct:
    """
    Base class for correlation and covariance structures.

    An implementation of this class takes the residuals from a
    regression model that has been fit to grouped data, and uses
    them to estimate the within-group dependence structure of the
    random errors in the model.

    The current state of the covariance structure is represented
    through the value of the `dep_params` attribute.

    The default state of a newly-created instance should always be
    the identity correlation matrix.

    Parameters
    ----------
    cov_nearest_method : {"clipped", "nearest"}, optional
        Method for projecting a covariance matrix that is not positive
        semidefinite to the nearest such matrix. See `cov_nearest` in
        statsmodels.stats.correlation_tools for more information.
    """

    def __init__(self, cov_nearest_method="clipped"):

        # Parameters describing the dependency structure
        self.dep_params = None

        # Keep track of the number of times that the covariance was
        # adjusted.
        self.cov_adjust = []

        # Method for projecting the covariance matrix if it is not
        # PSD.
        self.cov_nearest_method = cov_nearest_method

    def initialize(self, model):
        """
        Called by GEE, used by implementations that need additional
        setup prior to running `fit`.

        Parameters
        ----------
        model : GEE
            The parent GEE model.
        """
        self.model = model

    def update(self, params):
        """
        Update the association parameter values based on the current
        regression coefficients.

        Parameters
        ----------
        params : sequence of float
            Working values for the regression parameters.
        """
        raise NotImplementedError

    def _dep_stats(self):
        """Additive cluster sums behind `update`, or None if not poolable."""

    def _dep_params_from_stats(self, stats):
        """Set `dep_params` from (possibly pooled) `_dep_stats` sums."""
        raise NotImplementedError

    def covariance_matrix(self, endog_expval, index):
        """
        Returns the working covariance or correlation matrix for a
        given cluster of data.

        Parameters
        ----------
        endog_expval : array_like
           The expected values of endog for the cluster for which the
           covariance or correlation matrix will be returned
        index : int
           The index of the cluster for which the covariance or
           correlation matrix will be returned

        Returns
        -------
        M : ndarray
            The covariance or correlation matrix of endog
        is_cor : bool
            True if M is a correlation matrix, False if M is a
            covariance matrix
        """
        raise NotImplementedError

    def covariance_matrix_solve(self, expval, index, stdev, rhs):
        """
        Solves matrix equations of the form `covmat * soln = rhs` and
        returns the values of `soln`, where `covmat` is the covariance
        matrix represented by this class.

        Parameters
        ----------
        expval : array_like
           The expected value of endog for each observed value in the
           group.
        index : int
           The group index.
        stdev : array_like
            The standard deviation of endog for each observation in
            the group.
        rhs : sequence of ndarray
            A set of right-hand sides; each defines a matrix equation
            to be solved.

        Returns
        -------
        soln : list of ndarray
            The solutions to the matrix equations.

        Notes
        -----
        Returns None if the solver fails.

        Some dependence structures do not use `expval` and/or `index`
        to determine the correlation matrix.  Some families
        (e.g., binomial) do not use the `stdev` parameter when forming
        the covariance matrix.

        If the covariance matrix is singular or not SPD, it is
        projected to the nearest such matrix.  These projection events
        are recorded in the fit_history attribute of the GEE model.

        Systems of linear equations with the covariance matrix as the
        left hand side (LHS) are solved for different right hand sides
        (RHS); the LHS is only factorized once to save time.

        This is a default implementation, it can be reimplemented in
        subclasses to optimize the linear algebra according to the
        structure of the covariance matrix.
        """

        vmat, is_cor = self.covariance_matrix(expval, index)
        if is_cor:
            vmat *= np.outer(stdev, stdev)

        # Factor the covariance matrix.  If the factorization fails,
        # attempt to condition it into a factorizable matrix.
        threshold = 1e-2
        success = False
        cov_adjust = 0
        for _ in range(20):
            try:
                vco = spl.cho_factor(vmat)
                success = True
                break
            except np.linalg.LinAlgError:
                vmat = cov_nearest(
                    vmat, method=self.cov_nearest_method, threshold=threshold
                )
                threshold *= 2
                cov_adjust += 1
                msg = "At least one covariance matrix was not PSD "
                msg += "and required projection."
                warnings.warn(
                    msg,
                    SingularMatrixWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

        self.cov_adjust.append(cov_adjust)

        # Last resort if we still cannot factor the covariance matrix.
        if not success:
            warnings.warn(
                "Unable to condition covariance matrix to an SPD "
                "matrix using cov_nearest",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            vmat = np.diag(np.diag(vmat))
            vco = spl.cho_factor(vmat)

        soln = [spl.cho_solve(vco, x) for x in rhs]
        return soln

    def summary(self):
        """
        Returns a summary of the current estimate of the dependence
        structure.

        Returns
        -------
        str or DataFrame
            A text summary, or for some structures a DataFrame with the
            estimated dependence parameters.
        """
        raise NotImplementedError


class Independence(CovStruct):
    """
    An independence working dependence structure.

    Parameters
    ----------
    cov_nearest_method : {"clipped", "nearest"}, optional
        Not used. The working covariance matrix is diagonal and is never
        projected.
    """

    @Appender(CovStruct.update.__doc__)
    def update(self, params):
        # Nothing to update
        return

    @Appender(CovStruct.covariance_matrix.__doc__)
    def covariance_matrix(self, expval, index):
        dim = len(expval)
        return np.eye(dim, dtype=np.float64), True

    @Appender(CovStruct.covariance_matrix_solve.__doc__)
    def covariance_matrix_solve(self, expval, index, stdev, rhs):
        v = stdev**2
        rslt = []
        for x in rhs:
            if x.ndim == 1:
                rslt.append(x / v)
            else:
                rslt.append(x / v[:, None])
        return rslt

    def summary(self):
        """
        Returns a text summary of the dependence structure.

        Returns
        -------
        str
            A description of the independence structure.
        """
        return "Observations within a cluster are modeled as being independent."


class Unstructured(CovStruct):
    """
    An unstructured dependence structure.

    To use the unstructured dependence structure, a `time`
    argument must be provided when creating the GEE.  The
    time argument must be of integer dtype, and indicates
    which position in a complete data vector is occupied
    by each observed value.

    Parameters
    ----------
    cov_nearest_method : {"clipped", "nearest"}, optional
        Method for projecting a covariance matrix that is not positive
        semidefinite to the nearest such matrix. See `cov_nearest` in
        statsmodels.stats.correlation_tools for more information.

    Notes
    -----
    With GEE weights, the product of the Pearson residuals of two
    observations with weights w_j and w_k has the weight
    sqrt(w_j * w_k) in the estimate of the correlation.

    .. versionchanged:: 0.16.0

       The correlation used the weights of the wrong observations: the
       weight of the i'th observation of the data for the i'th group.
    """

    def __init__(self, cov_nearest_method="clipped"):

        super().__init__(cov_nearest_method)

    @Appender(CovStruct.initialize.__doc__)
    def initialize(self, model):

        self.model = model

        import numbers

        if not issubclass(self.model.time.dtype.type, numbers.Integral):
            msg = "time must be provided and must have integer dtype"
            raise ValueError(msg)

        q = self.model.time[:, 0].max() + 1

        self.dep_params = np.eye(q)

    @Appender(CovStruct.covariance_matrix.__doc__)
    def covariance_matrix(self, endog_expval, index):

        ix = self.model.time_li[index][:, 0]
        return self.dep_params[np.ix_(ix, ix)], True

    @Appender(CovStruct.update.__doc__)
    def update(self, params):
        self._dep_params_from_stats(self._dep_stats())

    def _dep_stats(self):
        endog = self.model.endog_li
        varfunc = self.model.family.variance
        cached_means = self.model.cached_means
        has_weights = self.model.weights is not None

        time_li = self.model.time_li
        q = self.model.time.max() + 1
        csum = np.zeros((q, q))
        cov = np.zeros((q, q))

        for i in range(self.model.num_group):

            # Get the Pearson residuals
            expval, _ = cached_means[i]
            stdev = np.sqrt(varfunc(expval))
            resid = (endog[i] - expval) / stdev

            ix = time_li[i][:, 0]

            # A pair of observations has the weight sqrt(w_j * w_k)
            if has_weights:
                sw = np.sqrt(self.model.weights_li[i])
            else:
                sw = np.ones(len(resid))
            csum[np.ix_(ix, ix)] += np.outer(sw, sw)
            cov[np.ix_(ix, ix)] += np.outer(sw * resid, sw * resid)
        return csum, cov

    def _dep_params_from_stats(self, stats):
        csum, cov = stats
        ddof = self.model.ddof_scale
        cov = cov / (csum - ddof)

        sd = np.sqrt(np.diag(cov))
        cov /= np.outer(sd, sd)

        self.dep_params = cov

    def summary(self):
        """
        Returns a text summary of the estimated correlation matrix.

        Returns
        -------
        str
            The estimated correlation matrix of the observations at all
            time positions.
        """
        return f"Estimated covariance structure:\n{self.dep_params}"


class Fixed(Unstructured):
    """
    A fixed working correlation matrix given by the user.

    As for `Unstructured`, a `time` argument of integer dtype must be
    provided when creating the GEE. It gives the row and column of the
    correlation matrix that belong to each observation. The correlation
    matrix is not estimated.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    corr : array_like
        The working correlation matrix of the observations at all time
        positions. It must be symmetric and positive definite, with ones on
        the diagonal.

    See Also
    --------
    Unstructured
        Estimates the correlation matrix instead.

    Examples
    --------
    Three observations per group, with correlation 0.5 between neighbors
    and 0.25 between the first and the last

    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> rng = np.random.default_rng(1234)
    >>> groups = np.repeat(np.arange(100), 3)
    >>> time = np.tile(np.arange(3), 100)
    >>> exog = sm.add_constant(rng.standard_normal(300))
    >>> endog = exog @ [1.0, 2.0] + rng.standard_normal(300)
    >>> corr = [[1.0, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 1.0]]
    >>> mod = sm.GEE(
    ...     endog,
    ...     exog,
    ...     groups=groups,
    ...     time=time,
    ...     cov_struct=sm.cov_struct.Fixed(corr),
    ... )
    >>> res = mod.fit()
    >>> res.params.round(2)
    array([1.06, 1.98])
    """

    def __init__(self, corr):

        super().__init__()
        corr = array_like(corr, "corr", ndim=2)
        if corr.shape[0] != corr.shape[1]:
            raise ValueError("corr must be a square matrix")
        if not np.allclose(corr, corr.T) or not np.allclose(np.diag(corr), 1):
            raise ValueError("corr must be symmetric with ones on the diagonal")
        # relative to rounding error, so that singular matrices are rejected
        eigs = np.linalg.eigvalsh(corr)
        if eigs[0] <= len(corr) * np.finfo(float).eps * eigs[-1]:
            raise ValueError("corr must be positive definite")
        self._corr = corr

    @Appender(CovStruct.initialize.__doc__)
    def initialize(self, model):

        super().initialize(model)
        time = self.model.time[:, 0]
        if time.min() < 0 or time.max() >= self._corr.shape[0]:
            raise ValueError(
                f"time has a value outside 0, ..., {self._corr.shape[0] - 1}"
            )
        self.dep_params = self._corr.copy()

    @Appender(CovStruct.update.__doc__)
    def update(self, params):
        # the correlation is fixed
        pass

    def summary(self):
        """
        Return a text summary of the fixed correlation matrix.

        Returns
        -------
        str
            The fixed correlation matrix of the observations at all time
            positions.
        """
        return f"Fixed correlation structure:\n{self.dep_params}"


class Exchangeable(CovStruct):
    """
    An exchangeable working dependence structure.

    Parameters
    ----------
    bias_correction : bool, default False
        If True, estimate the correlation by matrix-adjusted estimating
        equations (MAEE), which multiply the residual cross-products of
        each group by ``(I - H)^{-1}``, where ``H`` is the leverage matrix
        of the group. This reduces the bias of the correlation when there
        are few groups. Not available with GEE weights.

        .. versionadded:: 0.16.0

    Notes
    -----
    With GEE weights, the squared Pearson residual of an observation with
    weight w_j has the weight w_j, and the product of the Pearson residuals
    of two observations with weights w_j and w_k has the weight
    sqrt(w_j * w_k) in the estimate of the correlation.

    .. versionchanged:: 0.16.0

       The correlation used the weights of the wrong observations: the
       weight of the i'th observation of the data for the i'th group.
    """

    # the value for objects pickled by statsmodels 0.15, which lack it
    bias_correction = False

    def __init__(self, bias_correction=False):

        super().__init__()

        # The correlation between any two values in the same cluster
        self.dep_params = 0.0
        self.bias_correction = bool_like(bias_correction, "bias_correction")

    @Appender(CovStruct.update.__doc__)
    def update(self, params):
        if self.bias_correction:
            self._update_maee()
            return

        self._dep_params_from_stats(self._dep_stats())

    def _dep_stats(self):
        if self.bias_correction:
            # MAEE is not additive across clusters
            return None

        endog = self.model.endog_li

        varfunc = self.model.family.variance

        cached_means = self.model.cached_means

        has_weights = self.model.weights is not None

        residsq_sum, scale = 0, 0
        fsum1, fsum2, n_pairs = 0.0, 0.0, 0.0
        for i in range(self.model.num_group):
            expval, _ = cached_means[i]
            stdev = np.sqrt(varfunc(expval))
            resid = (endog[i] - expval) / stdev

            # An observation has the weight w_j, and a pair of observations
            # the weight sqrt(w_j * w_k)
            if has_weights:
                sw = np.sqrt(self.model.weights_li[i])
            else:
                sw = np.ones(len(resid))
            wresid = sw * resid
            ssr = np.sum(wresid * wresid)
            scale += ssr
            fsum1 += np.sum(sw * sw)

            residsq_sum += (wresid.sum() ** 2 - ssr) / 2
            fsum2 += (sw.sum() ** 2 - np.sum(sw * sw)) / 2
            ngrp = len(resid)
            n_pairs += 0.5 * ngrp * (ngrp - 1)
        return scale, fsum1, residsq_sum, fsum2, n_pairs, self.model.nobs

    def _dep_params_from_stats(self, stats):
        scale, fsum1, residsq_sum, fsum2, n_pairs, nobs = stats
        ddof = self.model.ddof_scale
        scale /= fsum1 * (nobs - ddof) / float(nobs)
        residsq_sum /= scale
        self.dep_params = float(
            residsq_sum / (fsum2 * (n_pairs - ddof) / float(n_pairs))
        )

    def _update_maee(self):
        """Leverage-adjusted (MAEE) update."""
        model = self.model
        if model.weights is not None:
            raise NotImplementedError(
                "bias_correction is not available with GEE weights"
            )
        varfunc = model.family.variance

        # leverage H = D B^{-1} D' V^{-1} at the current dep_params
        dmats, vinv_ds, bmat = [], [], 0
        for i in range(model.num_group):
            expval, lpr = model.cached_means[i]
            dmat = model.mean_deriv(model.exog_li[i], lpr)
            sdev = np.sqrt(varfunc(expval))
            vinv_d = self.covariance_matrix_solve(expval, i, sdev, (dmat,))[0]
            dmats.append(dmat)
            vinv_ds.append(vinv_d)
            bmat += dmat.T @ vinv_d
        bmati = np.linalg.inv(bmat)

        diag_sum, pair_sum, n_pairs = 0.0, 0.0, 0.0
        for i in range(model.num_group):
            expval, _ = model.cached_means[i]
            sdev = np.sqrt(varfunc(expval))
            resid = model.endog_li[i] - expval
            hmat = dmats[i] @ bmati @ vinv_ds[i].T
            aresid = np.linalg.solve(np.eye(len(resid)) - hmat, resid)
            # adjusted products, (I - H)^{-1} e e', for Pearson residuals
            amat = np.outer(aresid / sdev, resid / sdev)
            diag_sum += np.trace(amat)
            # amat is not symmetric: add both products of a pair, so that
            # the estimate does not depend on the order within a group
            pair_sum += 0.5 * (amat.sum() - np.trace(amat))
            n_pairs += 0.5 * len(resid) * (len(resid) - 1)

        scale = diag_sum / (model.nobs - model.ddof_scale)
        self.dep_params = float(pair_sum / (scale * n_pairs))

    @Appender(CovStruct.covariance_matrix.__doc__)
    def covariance_matrix(self, expval, index):
        dim = len(expval)
        dp = self.dep_params * np.ones((dim, dim), dtype=np.float64)
        np.fill_diagonal(dp, 1)
        return dp, True

    @Appender(CovStruct.covariance_matrix_solve.__doc__)
    def covariance_matrix_solve(self, expval, index, stdev, rhs):

        k = len(expval)
        c = self.dep_params / (1.0 - self.dep_params)
        c /= 1.0 + self.dep_params * (k - 1)

        rslt = []
        for x in rhs:
            if x.ndim == 1:
                x1 = x / stdev
                y = x1 / (1.0 - self.dep_params)
                y -= c * sum(x1)
                y /= stdev
            else:
                x1 = x / stdev[:, None]
                y = x1 / (1.0 - self.dep_params)
                y -= c * x1.sum(0)
                y /= stdev[:, None]
            rslt.append(y)

        return rslt

    def summary(self):
        """
        Returns a text summary of the estimated correlation.

        Returns
        -------
        str
            The estimated correlation between two observations in the
            same cluster.
        """
        return (
            "The correlation between two observations in the "
            f"same cluster is {self.dep_params:.3f}"
        )


class Nested(CovStruct):
    """
    A nested working dependence structure.

    A nested working dependence structure captures unique variance
    associated with each level in a hierarchy of partitions of the
    cases.  For each level of the hierarchy, there is a set of iid
    random effects with mean zero, and with variance that is specific
    to the level.  These variance parameters are estimated from the
    data using the method of moments.

    The top level of the hierarchy is always defined by the required
    `groups` argument to GEE.

    The `dep_data` argument used to create the GEE defines the
    remaining levels of the hierarchy.  it should be either an array,
    or if using the formula interface, a string that contains a
    formula.  If an array, it should contain a `n_obs x k` matrix of
    labels, corresponding to the k levels of partitioning that are
    nested under the top-level `groups` of the GEE instance.  These
    subgroups should be nested from left to right, so that two
    observations with the same label for column j of `dep_data` should
    also have the same label for all columns j' < j (this only applies
    to observations in the same top-level cluster given by the
    `groups` argument to GEE).

    If `dep_data` is a formula, it should usually be of the form `0 +
    a + b + ...`, where `a`, `b`, etc. contain labels defining group
    membership.  The `0 + ` should be included to prevent creation of
    an intercept.  The variable values are interpreted as labels for
    group membership, but the variables should not be explicitly coded
    as categorical, i.e., use `0 + a` not `0 + C(a)`.

    Parameters
    ----------
    cov_nearest_method : {"clipped", "nearest"}, optional
        Method for projecting a covariance matrix that is not positive
        semidefinite to the nearest such matrix. See `cov_nearest` in
        statsmodels.stats.correlation_tools for more information.

    Notes
    -----
    The calculations for the nested structure involve all pairs of
    observations within the top level `group` passed to GEE.  Large
    group sizes will result in slow iterations.
    """

    def initialize(self, model):
        """
        Called on the first call to update

        `ilabels` is a list of n_i x n_i matrices containing integer
        labels that correspond to specific correlation parameters.
        Two elements of ilabels[i] with the same label share identical
        variance components.

        `designx` is a matrix, with each row containing dummy
        variables indicating which variance components are associated
        with the corresponding element of QY.

        Parameters
        ----------
        model : GEE
            The parent GEE model.
        """

        super().initialize(model)

        if self.model.weights is not None:
            warnings.warn(
                "weights not implemented for nested cov_struct, "
                "using unweighted covariance estimate",
                NotImplementedWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        # A bit of processing of the nest data
        self.id_matrix = array_like(
            self.model.dep_data, "dep_data", dtype=None, mindim=2
        )

        endog = self.model.endog_li
        designx, ilabels = [], []

        # The number of layers of nesting
        n_nest = self.id_matrix.shape[1]

        for i in range(self.model.num_group):
            ngrp = len(endog[i])
            glab = self.model.group_labels[i]
            rix = self.model.group_indices[glab]

            # Determine the number of common variance components
            # shared by each pair of observations.
            ix1, ix2 = np.tril_indices(ngrp, -1)
            ncm = (self.id_matrix[rix[ix1], :] == self.id_matrix[rix[ix2], :]).sum(1)

            # This is used to construct the working correlation
            # matrix.
            ilabel = np.zeros((ngrp, ngrp), dtype=np.int32)
            ilabel[(ix1, ix2)] = ncm + 1
            ilabel[(ix2, ix1)] = ncm + 1
            ilabels.append(ilabel)

            # This is used to estimate the variance components.
            dsx = np.zeros((len(ix1), n_nest + 1), dtype=np.float64)
            dsx[:, 0] = 1
            for k in np.unique(ncm):
                ii = np.flatnonzero(ncm == k)
                dsx[ii, 1 : k + 1] = 1
            designx.append(dsx)

        self.designx = np.concatenate(designx, axis=0)
        self.ilabels = ilabels

        svd = np.linalg.svd(self.designx, 0)
        self.designx_u = svd[0]
        self.designx_s = svd[1]
        self.designx_v = svd[2].T

    @Appender(CovStruct.update.__doc__)
    def update(self, params):

        endog = self.model.endog_li

        nobs = self.model.nobs
        dim = len(params)

        cached_means = self.model.cached_means

        varfunc = self.model.family.variance

        dvmat = []
        scale = 0.0
        for i in range(self.model.num_group):

            expval, _ = cached_means[i]

            stdev = np.sqrt(varfunc(expval))
            resid = (endog[i] - expval) / stdev

            ix1, ix2 = np.tril_indices(len(resid), -1)
            dvmat.append(resid[ix1] * resid[ix2])

            scale += np.sum(resid**2)

        dvmat = np.concatenate(dvmat)
        scale /= nobs - dim

        # Use least squares regression to estimate the variance
        # components
        vcomp_coeff = np.dot(
            self.designx_v, np.dot(self.designx_u.T, dvmat) / self.designx_s
        )

        self.vcomp_coeff = np.clip(vcomp_coeff, 0, np.inf)
        self.scale = float(scale)

        self.dep_params = self.vcomp_coeff.copy()

    @Appender(CovStruct.covariance_matrix.__doc__)
    def covariance_matrix(self, expval, index):

        dim = len(expval)

        # First iteration
        if self.dep_params is None:
            return np.eye(dim, dtype=np.float64), True

        ilabel = self.ilabels[index]

        c = np.r_[self.scale, np.cumsum(self.vcomp_coeff)]
        vmat = c[ilabel]
        vmat /= self.scale
        return vmat, True

    def summary(self):
        """
        Returns a summary of the state of the dependence structure.

        Returns
        -------
        DataFrame
            A DataFrame with one row per variance component
            (including the residual), containing the estimated
            variance of each component.
        """

        dep_names = ["Groups"]
        if hasattr(self.model, "_dep_data_names"):
            dep_names.extend(self.model._dep_data_names)
        else:
            dep_names.extend(
                [f"Component {k + 1:d}:" for k in range(len(self.vcomp_coeff) - 1)]
            )
        if hasattr(self.model, "_groups_name"):
            dep_names[0] = self.model._groups_name
        dep_names.append("Residual")

        vc = self.vcomp_coeff.tolist()
        vc.append(self.scale - np.sum(vc))

        smry = pd.DataFrame({"Variance": vc}, index=dep_names)

        return smry


class Stationary(CovStruct):
    """
    A stationary covariance structure.

    The correlation between two observations is an arbitrary function
    of the distance between them.  Distances up to a given maximum
    value are included in the covariance model.

    Parameters
    ----------
    max_lag : int, optional
        The largest distance that is included in the covariance model.
    grid : None or bool, optional
        If True, the index positions in the data (after dropping missing
        values) are used to define distances, and the `time` variable is
        ignored. If False, the `time` variable is used to determine
        distances. If None (the default), behaves as False and a
        ``FutureWarning`` is issued because the default will change to
        True in a future version.

    Notes
    -----
    With ``grid=True``, the autocorrelation at each lag is estimated from
    the groups that have a pair of observations at that lag, and it is 0
    at a lag that no group has.

    .. versionchanged:: 0.16.0

       With ``grid=True``, a group with `max_lag` observations made the
       dependence parameters and the estimates NaN, and a group with fewer
       observations raised ValueError.
    """

    def __init__(self, max_lag=1, grid=None):

        super().__init__()
        grid = bool_like(grid, "grid", optional=True)
        if grid is None:
            warnings.warn(
                "grid=True will become default in a future version",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        self.max_lag = max_lag
        self.grid = bool(grid)
        self.dep_params = np.zeros(max_lag + 1)

    @Appender(CovStruct.initialize.__doc__)
    def initialize(self, model):

        super().initialize(model)

        # Time used as an index needs to be integer type.
        if not self.grid:
            time = self.model.time[:, 0].astype(np.int32)
            self.time = self.model.cluster_list(time)

    @Appender(CovStruct.update.__doc__)
    def update(self, params):

        if self.grid:
            self.update_grid(params)
        else:
            self.update_nogrid(params)

    def _dep_stats(self):
        if self.grid:
            return self._dep_stats_grid()
        return self._dep_stats_nogrid()

    def _dep_params_from_stats(self, stats):
        if self.grid:
            self._dep_params_from_stats_grid(stats)
        else:
            self._dep_params_from_stats_nogrid(stats)

    def _dep_params_from_stats_grid(self, stats):
        dep_params, ngrp = stats
        # A lag without pairs has no information; it is not used by any group.
        dep_params = dep_params / np.maximum(ngrp, 1)
        dep_params /= dep_params[0]
        self.dep_params = dep_params

    def _dep_params_from_stats_nogrid(self, stats):
        dep_params, dn, resid_ssq, resid_ssq_n = stats
        dep_params = dep_params.copy()
        i0 = np.flatnonzero(dn > 0)
        dep_params[i0] /= dn[i0]
        resid_msq = resid_ssq / resid_ssq_n
        dep_params /= resid_msq
        self.dep_params = dep_params

    def update_grid(self, params):
        """
        Update the dependence parameters for equally spaced data.

        The autocovariance at each lag is the mean of the products of the
        Pearson residuals at that lag within each cluster, averaged over
        the clusters that have a pair at that lag, and divided by the
        value at lag 0.

        Parameters
        ----------
        params : sequence of float
            Working values for the regression parameters.
        """
        self._dep_params_from_stats_grid(self._dep_stats_grid())

    def _dep_stats_grid(self):
        endog = self.model.endog_li
        cached_means = self.model.cached_means
        varfunc = self.model.family.variance

        dep_params = np.zeros(self.max_lag + 1)
        ngrp = np.zeros(self.max_lag + 1)
        for i in range(self.model.num_group):

            expval, _ = cached_means[i]
            stdev = np.sqrt(varfunc(expval))
            resid = (endog[i] - expval) / stdev

            dep_params[0] += np.sum(resid * resid) / len(resid)
            ngrp[0] += 1
            for j in range(1, min(self.max_lag + 1, len(resid))):
                v = resid[j:]
                dep_params[j] += np.sum(resid[0:-j] * v) / len(v)
                ngrp[j] += 1
        return dep_params, ngrp

    def update_nogrid(self, params):
        """
        Update the dependence parameters using the `time` distances.

        For each distance up to `max_lag`, the products of the Pearson
        residuals of the pairs at that distance are averaged within each
        cluster that has such a pair, then over these clusters, and
        divided by the mean squared Pearson residual.

        Parameters
        ----------
        params : sequence of float
            Working values for the regression parameters.
        """
        self._dep_params_from_stats_nogrid(self._dep_stats_nogrid())

    def _dep_stats_nogrid(self):
        endog = self.model.endog_li
        cached_means = self.model.cached_means
        varfunc = self.model.family.variance

        dep_params = np.zeros(self.max_lag + 1)
        dn = np.zeros(self.max_lag + 1)
        resid_ssq = 0
        resid_ssq_n = 0
        for i in range(self.model.num_group):

            expval, _ = cached_means[i]
            stdev = np.sqrt(varfunc(expval))
            resid = (endog[i] - expval) / stdev

            j1, j2 = np.tril_indices(len(expval), -1)
            dx = np.abs(self.time[i][j1] - self.time[i][j2])
            ii = np.flatnonzero(dx <= self.max_lag)
            j1 = j1[ii]
            j2 = j2[ii]
            dx = dx[ii]

            vs = np.bincount(
                dx, weights=resid[j1] * resid[j2], minlength=self.max_lag + 1
            )
            vd = np.bincount(dx, minlength=self.max_lag + 1)

            resid_ssq += np.sum(resid**2)
            resid_ssq_n += len(resid)

            ii = np.flatnonzero(vd > 0)
            if len(ii) > 0:
                dn[ii] += 1
                dep_params[ii] += vs[ii] / vd[ii]
        return dep_params, dn, resid_ssq, resid_ssq_n

    @Appender(CovStruct.covariance_matrix.__doc__)
    def covariance_matrix(self, endog_expval, index):

        if self.grid:
            return self.covariance_matrix_grid(endog_expval, index)

        j1, j2 = np.tril_indices(len(endog_expval), -1)
        dx = np.abs(self.time[index][j1] - self.time[index][j2])
        ii = np.flatnonzero(dx <= self.max_lag)
        j1 = j1[ii]
        j2 = j2[ii]
        dx = dx[ii]

        cmat = np.eye(len(endog_expval))
        cmat[j1, j2] = self.dep_params[dx]
        cmat[j2, j1] = self.dep_params[dx]

        return cmat, True

    def covariance_matrix_grid(self, endog_expval, index):
        """
        Returns the working correlation matrix for equally spaced data.

        Parameters
        ----------
        endog_expval : array_like
            The expected values of endog for the cluster.
        index : int
            The index of the cluster.

        Returns
        -------
        M : ndarray
            The Toeplitz correlation matrix of the cluster.
        is_cor : bool
            Always True, `M` is a correlation matrix.
        """

        from scipy.linalg import toeplitz

        r = np.zeros(len(endog_expval))
        r[0] = 1
        k = min(self.max_lag + 1, len(r))
        r[1:k] = self.dep_params[1:k]
        return toeplitz(r), True

    @Appender(CovStruct.covariance_matrix_solve.__doc__)
    def covariance_matrix_solve(self, expval, index, stdev, rhs):

        if not self.grid:
            return super().covariance_matrix_solve(expval, index, stdev, rhs)

        from statsmodels.tools.linalg import stationary_solve

        r = np.zeros(len(expval))
        k = min(self.max_lag, len(r))
        r[0:k] = self.dep_params[1 : k + 1]

        rslt = []
        for x in rhs:
            if x.ndim == 1:
                y = x / stdev
                rslt.append(stationary_solve(r, y) / stdev)
            else:
                y = x / stdev[:, None]
                rslt.append(stationary_solve(r, y) / stdev[:, None])

        return rslt

    def summary(self):
        """
        Returns the estimated dependence parameters.

        Returns
        -------
        DataFrame
            A DataFrame with columns "Lag", the distances from 0 to
            `max_lag`, and "Cov", the dependence parameter at each
            distance.
        """

        lag = np.arange(self.max_lag + 1)
        return pd.DataFrame({"Lag": lag, "Cov": self.dep_params})


def _is_dates(time):
    """
    Whether every time is a date or a duration that is not missing

    The order of these is the order in time, unlike that of strings.
    """
    time = np.asarray(time)
    if time.dtype.kind == "O":
        dates = all(isinstance(t, (date, timedelta)) for t in time.flat)
    else:
        dates = time.dtype.kind in "mM"
    return dates and not pd.isna(time).any()


class Autoregressive(CovStruct):
    """
    A first-order autoregressive working dependence structure.

    The dependence is defined in terms of the `time` component of the
    parent GEE class, which defaults to the index position of each
    value within its cluster, based on the order of values in the
    input data set.  Time represents a potentially multidimensional
    index from which distances between pairs of observations can be
    determined.

    The correlation between two observations in the same cluster is
    dep_params^distance, where `dep_params` contains the (scalar)
    autocorrelation parameter to be estimated, and `distance` is the
    distance between the two observations, calculated from their
    corresponding time values.  `time` is stored as an n_obs x k
    matrix, where `k` represents the number of dimensions in the time
    index.

    The autocorrelation parameter is estimated using weighted
    nonlinear least squares, regressing each value within a cluster on
    each value that precedes it in time in the same cluster.  With
    ``grid=False``, the observations of a cluster are ordered by their
    `time` values (lexicographically for several columns), not by the
    order of the rows.

    With ``grid=False``, the observations of a cluster must have distinct
    times, that is, a positive distance between each pair.  Two
    observations at distance 0 have a working correlation of
    ``dep_params ** 0 = 1``, so that the working correlation matrix is
    singular, and `dep_params` cannot be estimated.  If there are tied
    times, combine the tied observations (for example by averaging them),
    use times or a `dist_func` that distinguish them, or use a structure
    that does not use the times, such as ``grid=True`` or
    `Exchangeable`.

    Parameters
    ----------
    dist_func : callable, optional
        A function that computes the distance between the two
        observations based on their `time` values. Takes two
        array_like arguments of length `k` and returns a
        non-negative float.

        .. deprecated:: 0.16.0

           Dates and durations that cannot be used as floats are passed to
           `dist_func` as they are. This is deprecated and will raise in 0.18,
           pass numeric `time` to the model.
    grid : None or bool, optional
        If True, use the grid-based implementation for equally spaced data.
        If False, estimate the dependence parameter using all available
        pairs of observations. If None (the default), behaves as False
        and a ``FutureWarning`` is issued because the default will
        change to True in a future version.

    Notes
    -----
    .. versionchanged:: 0.16.0

       With ``grid=False``, the working correlation of two observations
       is ``dep_params ** distance``, with the distance between their
       `time` values, the distance that `dep_params` is estimated for.
       Before, the distance was the difference of the positions of the
       observations within their cluster, so that the estimates change
       when the times are not equally spaced or not in the order of the
       rows.

       The search for `dep_params` is for the correlation of the two
       closest observations, so that it does not depend on the unit of
       time, and the estimate is zero if that correlation is below 1e-8.
       Before, the estimate was zero if `dep_params` was below 1e-8, which
       for times less than one unit apart can be a large correlation of
       the closest observations, and the fit could alternate between the
       two estimates.

       With ``grid=False``, the estimator of `dep_params` pairs the
       observations in the order of their times.  It used the order of
       the rows, so that its estimate depended on the order of the rows
       within a cluster and changes when the rows are not sorted by time.

    References
    ----------
    B Rosner, A Munoz.  Autoregressive modeling for the analysis of
    longitudinal data with unequally spaced examinations.  Statistics
    in medicine. Vol 7, 59-71, 1988.
    """

    def __init__(self, dist_func=None, grid=None):

        super().__init__()
        grid = bool_like(grid, "grid", optional=True)
        # The function for determining distances based on time
        self._custom_dist = dist_func is not None
        if dist_func is None:

            def _dist_func(x, y):
                return np.abs(x - y).sum()

            self.dist_func = _dist_func
        else:
            self.dist_func = dist_func

        if grid is None:
            warnings.warn(
                "grid=True will become default in a future version",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        self.grid = bool(grid)
        if not self.grid:
            self.designx = None

        # The autocorrelation parameter
        self.dep_params = 0.0

    @Appender(CovStruct.initialize.__doc__)
    def initialize(self, model):

        super().initialize(model)

        if self.grid:
            return

        # The distances between the observations of each cluster.  If they
        # are a positive multiple `spacing` of the differences of the
        # positions (equally spaced times in order), the correlation matrix
        # is that of the positions with dep_params ** spacing, which has a
        # tridiagonal inverse.  rtol allows for rounding in the times; the
        # zero diagonal is exact, so atol=0.
        self._dist = []
        self._spacing = []
        self._order = []
        designx = []
        as_float = True
        for time in model.time_li:
            if as_float:
                try:
                    # differences of unsigned integer times wrap around
                    converted = array_like(time, "time", dtype=np.floating)
                    dist = self._pair_distances(converted)
                    time = converted
                except (TypeError, ValueError) as err:
                    # dates for a dist_func that reads them
                    if not (self._custom_dist and _is_dates(time)):
                        raise
                    as_float = False
                    error = "TypeError" if isinstance(err, TypeError) else "ValueError"
                    warnings.warn(
                        "Dates that dist_func cannot use as floats are "
                        f"deprecated and will raise a {error} in statsmodels "
                        "0.18. The times are passed to dist_func as they are. "
                        "Pass numeric time.",
                        FutureWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
            if not as_float:
                dist = self._pair_distances(time)
            n = time.shape[0]
            self._dist.append(dist)
            # The estimator regresses each observation on those before it in
            # time (the rows of time in lexicographic order), so that it does
            # not depend on the order of the rows.  The distances of these
            # pairs (j1, j2), j2 < j1 in that order.
            order = np.lexsort(time.T[::-1])
            self._order.append(order)
            designx.append(dist[np.ix_(order, order)][np.tril_indices(n, -1)])
            lag = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
            spacing = dist[-1, 0] / (n - 1) if n > 1 else 1.0
            if spacing > 0 and np.allclose(dist, spacing * lag, rtol=1e-12, atol=0):
                self._spacing.append(spacing)
            else:
                self._spacing.append(None)
        self.designx = np.concatenate(designx)

    def _pair_distances(self, time):
        """
        The matrix of the distances between the times of one cluster
        """
        n = time.shape[0]
        dist = np.zeros((n, n))
        for j1 in range(n):
            for j2 in range(j1):
                dist[j1, j2] = self.dist_func(time[j1, :], time[j2, :])
        return dist + dist.T

    @Appender(CovStruct.update.__doc__)
    def update(self, params):

        if self.model.weights is not None:
            warnings.warn(
                "weights not implemented for autoregressive "
                "cov_struct, using unweighted covariance estimate",
                NotImplementedWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if self.grid:
            self._update_grid(params)
        else:
            self._update_nogrid(params)

    def _update_grid(self, params):
        self._dep_params_from_stats(self._dep_stats())

    def _dep_stats(self):
        # only the grid estimator is a ratio of sums
        if not self.grid:
            return None

        cached_means = self.model.cached_means
        varfunc = self.model.family.variance
        endog = self.model.endog_li

        # the scale cancels in the ratio
        lag0, lag1 = 0.0, 0.0
        for i in range(self.model.num_group):

            expval, _ = cached_means[i]
            stdev = np.sqrt(varfunc(expval))
            resid = (endog[i] - expval) / stdev

            n = len(resid)
            if n > 1:
                lag1 += np.sum(resid[0:-1] * resid[1:]) / (n - 1)
                lag0 += np.sum(resid**2) / n
        return lag0, lag1

    def _dep_params_from_stats(self, stats):
        lag0, lag1 = stats
        self.dep_params = float(lag1 / lag0)

    def _update_nogrid(self, params):

        endog = self.model.endog_li
        designx = self.designx

        # The distance of the closest pair, see the search below
        dmin = designx.min()
        if dmin == 0:
            # A working correlation of dep_params ** 0 = 1 is singular
            tied = [
                label
                for label, dist in zip(
                    self.model.group_labels, self._dist, strict=True
                )
                if np.any(dist[np.tril_indices_from(dist, -1)] == 0)
            ]
            raise ValueError(
                "Autoregressive(grid=False) requires distinct times within each "
                f"group, but {len(tied)} group(s), for example group {tied[0]}, "
                "have observations at distance 0. Their working correlation is "
                "dep_params ** 0 = 1, so the working correlation matrix is "
                "singular. Combine the tied observations, use times or a "
                "dist_func that distinguish them, or use a structure that does "
                "not use the times, such as Autoregressive(grid=True), which "
                "takes the rows of a group as equally spaced in their order, "
                "or Exchangeable."
            )

        scale = self.model.estimate_scale()
        varfunc = self.model.family.variance
        cached_means = self.model.cached_means

        # Weights
        var = 1.0 - self.dep_params ** (2 * designx)
        var /= 1.0 - self.dep_params**2
        wts = 1.0 / var
        wts /= wts.sum()

        residmat = []
        for i in range(self.model.num_group):

            expval, _ = cached_means[i]
            stdev = np.sqrt(scale * varfunc(expval))
            resid = (endog[i] - expval) / stdev
            resid = resid[self._order[i]]

            ngrp = len(resid)
            for j1 in range(ngrp):
                for j2 in range(j1):
                    residmat.append([resid[j1], resid[j2]])

        residmat = np.array(residmat)

        # Search for rho = dep_params ** dmin, the correlation of the closest
        # pair, so that the search and its rules (a correlation below 1e-8
        # is zero, the right bracket ends below 1 - 1e-6) do not depend on
        # the unit of time, and zero means that no working correlation is
        # above 1e-8.  For distances below one, a dep_params below 1e-8 can
        # be a correlation near one of the closest pairs, and the fit could
        # alternate between zero and such an estimate.  With the closest
        # pairs one unit apart, as for integer times, nothing changes.
        expo = designx / dmin

        # Need to minimize this
        def fitfunc(rho):
            dif = residmat[:, 0] - (rho**expo) * residmat[:, 1]
            return np.dot(dif**2, wts)

        # Left bracket point
        b_lft, f_lft = 0.0, fitfunc(0.0)

        # Center bracket point
        b_ctr, f_ctr = 0.5, fitfunc(0.5)
        while f_ctr >= f_lft:
            b_ctr /= 2
            f_ctr = fitfunc(b_ctr)
            if b_ctr < 1e-8:
                self.dep_params = 0.0
                return

        # Right bracket point
        b_rgt, f_rgt = 0.75, fitfunc(0.75)
        while f_rgt <= f_ctr:
            # Only a lower right end point becomes the new center. If equal,
            # keep the center and extend the right end point.
            if f_rgt < f_ctr:
                b_lft, b_ctr, f_ctr = b_ctr, b_rgt, f_rgt
            b_rgt = b_rgt + (1.0 - b_rgt) / 2
            f_rgt = fitfunc(b_rgt)
            if b_rgt > 1.0 - 1e-6:
                raise ValueError("Autoregressive: unable to find right bracket")

        from scipy.optimize import brent

        rho = brent(fitfunc, brack=[b_lft, b_ctr, b_rgt])
        # dep_params underflows to zero, the independence structure, for a
        # decay of the correlation faster than about exp(-745) per unit of
        # time.
        self.dep_params = float(rho ** (1 / dmin))

    @Appender(CovStruct.covariance_matrix.__doc__)
    def covariance_matrix(self, endog_expval, index):
        ngrp = len(endog_expval)
        if self.dep_params == 0:
            return np.eye(ngrp, dtype=np.float64), True
        if self.grid:
            idx = np.arange(ngrp)
            dist = np.abs(idx[:, None] - idx[None, :])
        else:
            dist = self._dist[index]
        cmat = self.dep_params**dist
        return cmat, True

    @Appender(CovStruct.covariance_matrix_solve.__doc__)
    def covariance_matrix_solve(self, expval, index, stdev, rhs):
        # The inverse of an AR(1) covariance matrix is tri-diagonal.

        k = len(expval)
        r = self.dep_params
        if not self.grid:
            spacing = self._spacing[index]
            if spacing is None:
                return super().covariance_matrix_solve(expval, index, stdev, rhs)
            r = r**spacing
        soln = []

        # RHS has 1 row
        if k == 1:
            return [x / stdev**2 for x in rhs]

        # RHS has 2 rows
        if k == 2:
            mat = np.array([[1, -r], [-r, 1]])
            mat /= 1.0 - r**2
            for x in rhs:
                if x.ndim == 1:
                    x1 = x / stdev
                else:
                    x1 = x / stdev[:, None]
                x1 = np.dot(mat, x1)
                if x.ndim == 1:
                    x1 /= stdev
                else:
                    x1 /= stdev[:, None]
                soln.append(x1)
            return soln

        # RHS has >= 3 rows: values c0, c1, c2 defined below give
        # the inverse.  c0 is on the diagonal, except for the first
        # and last position.  c1 is on the first and last position of
        # the diagonal.  c2 is on the sub/super diagonal.
        c0 = (1.0 + r**2) / (1.0 - r**2)
        c1 = 1.0 / (1.0 - r**2)
        c2 = -r / (1.0 - r**2)
        soln = []
        for x in rhs:
            flatten = False
            if x.ndim == 1:
                x = x[:, None]
                flatten = True
            x1 = x / stdev[:, None]

            z0 = np.zeros((1, x1.shape[1]))
            rhs1 = np.concatenate((x1[1:, :], z0), axis=0)
            rhs2 = np.concatenate((z0, x1[0:-1, :]), axis=0)

            y = c0 * x1 + c2 * rhs1 + c2 * rhs2
            y[0, :] = c1 * x1[0, :] + c2 * x1[1, :]
            y[-1, :] = c1 * x1[-1, :] + c2 * x1[-2, :]

            y /= stdev[:, None]

            if flatten:
                y = np.squeeze(y)

            soln.append(y)

        return soln

    def summary(self):
        """
        Returns a text summary of the estimated autocorrelation.

        Returns
        -------
        str
            The estimated autocorrelation parameter.
        """

        return f"Autoregressive(1) dependence parameter: {self.dep_params:.3f}\n"


class CategoricalCovStruct(CovStruct):
    """
    Parent class for covariance structure for categorical data models.

    Parameters
    ----------
    cov_nearest_method : {"clipped", "nearest"}, optional
        Method for projecting a covariance matrix that is not positive
        semidefinite to the nearest such matrix. See `cov_nearest` in
        statsmodels.stats.correlation_tools for more information.

    Attributes
    ----------
    nlevel : int
        The number of distinct levels for the outcome variable.
    ibd : list of ndarray
        A list whose i^th element ibd[i] is an array whose rows
        contain integer pairs (a,b), where endog_li[i][a:b] is the
        subvector of binary indicators derived from the same ordinal
        value.
    """

    @Appender(CovStruct.initialize.__doc__)
    def initialize(self, model):

        super().initialize(model)

        self.nlevel = len(model.endog_values)
        self._ncut = self.nlevel - 1

        from numpy.lib.stride_tricks import as_strided

        b = np.dtype(np.int64).itemsize

        ibd = []
        for v in model.endog_li:
            jj = np.arange(0, len(v) + 1, self._ncut, dtype=np.int64)
            jj = as_strided(jj, shape=(len(jj) - 1, 2), strides=(b, b))
            ibd.append(jj)

        self.ibd = ibd


class GlobalOddsRatio(CategoricalCovStruct):
    """
    Estimate the global odds ratio for a GEE with ordinal or nominal
    data.

    Parameters
    ----------
    endog_type : {"ordinal", "nominal"}
        Whether the endog variable is ordinal or nominal. Not case
        sensitive.

        .. versionchanged:: 0.16.0

           Other values raise.  Before, any value other than "ordinal",
           including "Ordinal", was used as "nominal".

        .. deprecated:: 0.16.0

           "nominal" is deprecated and will raise a ValueError after
           statsmodels 0.18 is released.  Use NominalIndependence for a
           nominal response (see Notes).

    Notes
    -----
    The global odds ratio is generally not a valid working dependence
    structure for a nominal response.  A single odds ratio for every pair
    of categories of two subjects in a cluster gives a working covariance
    matrix that is often not positive semidefinite, and the fit then often
    stops at the iteration limit or raises.  For a nominal response, use
    NominalIndependence, the default of NominalGEE, with the robust
    covariance of the estimates, the default of ``fit``, which is valid
    under any dependence within the clusters.

    The following data structures are calculated in the class:

    'ibd' is a list whose i^th element ibd[i] is a sequence of integer
    pairs (a,b), where endog_li[i][a:b] is the subvector of binary
    indicators derived from the same ordinal value.

    `cpp` is a dictionary where cpp[group] is a map from cut-point
    pairs (c,c') to the indices of all between-subject pairs derived
    from the given cut points.  Each pair of subjects enters in both
    orders: the indicator of c' of either subject with the indicator of
    c of the other.

    A pair of cut points whose observed 2x2 table has a zero cell has no
    finite odds ratio.  Its inverse variance weight goes to zero with the
    cell count, and it is left out of both the crude and the fitted pooled
    odds ratios.  If all tables have a zero cell, the crude odds ratio is
    1.

    .. versionchanged:: 0.16.0

       A zero cell in an observed table made the crude odds ratio NaN,
       and the fit raised ValueError.

    .. versionchanged:: 0.16.0

       The tables pool each pair of subjects in both orders.  Before, a
       pair entered in the order of its rows only, so that the odds ratio
       and the estimates depended on the order of the rows within a
       cluster.

    References
    ----------
    PJ Heagerty and S Zeger. "Marginal Regression Models for Clustered
    Ordinal Measurements". Journal of the American Statistical
    Association Vol. 91, Issue 435 (1996).

    Thomas Lumley. Generalized Estimating Equations for Ordinal Data:
    A Note on Working Correlation Structures. Biometrics Vol. 52,
    No. 1 (Mar., 1996), pp. 354-361
    http://www.jstor.org/stable/2533173
    """

    def __init__(self, endog_type):
        super().__init__()
        self.endog_type = string_like(
            endog_type, "endog_type", options=("ordinal", "nominal")
        )
        if self.endog_type == "nominal":
            warnings.warn(
                'GlobalOddsRatio("nominal") is deprecated and will raise a '
                "ValueError after statsmodels 0.18 is released. The global odds "
                "ratio is generally not a valid working covariance for nominal "
                "data. Use NominalIndependence with the robust covariance (the "
                "default cov_type) instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        self.dep_params = 0.0

    @Appender(CovStruct.initialize.__doc__)
    def initialize(self, model):

        super().initialize(model)

        if self.model.weights is not None:
            warnings.warn(
                "weights not implemented for GlobalOddsRatio "
                "cov_struct, using unweighted covariance estimate",
                NotImplementedWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        # Need to restrict to between-subject pairs
        cpp = []
        for v in model.endog_li:

            # Number of subjects in this group
            m = int(len(v) / self._ncut)
            i1, i2 = np.tril_indices(m, -1)
            # Both orders of each pair of subjects, so that the tables do
            # not depend on the order of the rows within the cluster
            i1, i2 = np.r_[i1, i2], np.r_[i2, i1]

            cpp1 = {}
            for k1 in range(self._ncut):
                for k2 in range(k1 + 1):
                    jj = np.zeros((len(i1), 2), dtype=np.int64)
                    jj[:, 0] = i1 * self._ncut + k1
                    jj[:, 1] = i2 * self._ncut + k2
                    cpp1[(k2, k1)] = jj

            cpp.append(cpp1)

        self.cpp = cpp

        # Initialize the dependence parameters
        self.crude_or = self.observed_crude_oddsratio()
        if self.model.update_dep:
            self.dep_params = self.crude_or

    @_returns_python_scalars
    def pooled_odds_ratio(self, tables):
        """
        Returns the pooled odds ratio for a list of 2x2 tables.

        The pooled odds ratio is the inverse variance weighted average
        of the sample odds ratios of the tables.

        Parameters
        ----------
        tables : sequence of ndarray
            The 2x2 tables.

        Returns
        -------
        float
            The pooled odds ratio, or 1 if `tables` is empty.
        """

        if len(tables) == 0:
            return 1.0

        # Get the sampled odds ratios and variances
        log_oddsratio, var = [], []
        for table in tables:
            lor = (
                np.log(table[1, 1])
                + np.log(table[0, 0])
                - np.log(table[0, 1])
                - np.log(table[1, 0])
            )
            log_oddsratio.append(lor)
            var.append((1 / table.astype(np.float64)).sum())

        # Calculate the inverse variance weighted average
        wts = [1 / v for v in var]
        wtsum = sum(wts)
        wts = [w / wtsum for w in wts]
        log_pooled_or = sum([w * e for w, e in zip(wts, log_oddsratio, strict=True)])

        return np.exp(log_pooled_or)

    @Appender(CovStruct.covariance_matrix.__doc__)
    def covariance_matrix(self, expected_value, index):

        vmat = self.get_eyy(expected_value, index)
        vmat -= np.outer(expected_value, expected_value)
        return vmat, False

    def observed_crude_oddsratio(self):
        """
        To obtain the crude (global) odds ratio, first pool all binary
        indicators corresponding to a given pair of cut points (c,c'),
        then calculate the odds ratio for this 2x2 table.  The crude
        odds ratio is the inverse variance weighted average of these
        odds ratios.  Since the covariate effects are ignored, this OR
        will generally be greater than the stratified OR.

        Returns
        -------
        float
            The crude global odds ratio.
        """

        cpp = self.cpp
        endog = self.model.endog_li

        # Storage for the contingency tables for each (c,c')
        tables = {}
        for ii in cpp[0].keys():
            tables[ii] = np.zeros((2, 2), dtype=np.float64)

        # Get the observed crude OR
        for i in range(len(endog)):

            # The observed joint values for the current cluster
            yvec = endog[i]
            endog_11 = np.outer(yvec, yvec)
            endog_10 = np.outer(yvec, 1.0 - yvec)
            endog_01 = np.outer(1.0 - yvec, yvec)
            endog_00 = np.outer(1.0 - yvec, 1.0 - yvec)

            cpp1 = cpp[i]
            for ky in cpp1.keys():
                ix = cpp1[ky]
                tables[ky][1, 1] += endog_11[ix[:, 0], ix[:, 1]].sum()
                tables[ky][1, 0] += endog_10[ix[:, 0], ix[:, 1]].sum()
                tables[ky][0, 1] += endog_01[ix[:, 0], ix[:, 1]].sum()
                tables[ky][0, 0] += endog_00[ix[:, 0], ix[:, 1]].sum()

        # A table with a zero cell has no finite odds ratio.  Its weight goes
        # to zero with the cell count, and its weighted log odds ratio too,
        # so it is left out here and in update.
        self._or_keys = [ky for ky, tab in tables.items() if np.all(tab > 0)]
        return self.pooled_odds_ratio([tables[ky] for ky in self._or_keys])

    def get_eyy(self, endog_expval, index):
        """
        Returns a matrix V such that V[i,j] is the joint probability
        that endog[i] = 1 and endog[j] = 1, based on the marginal
        probabilities of endog and the current global odds ratio
        `dep_params`.

        Parameters
        ----------
        endog_expval : ndarray
            The marginal probabilities of the binary indicators of the
            cluster.
        index : int
            The index of the cluster.

        Returns
        -------
        ndarray
            The matrix of joint probabilities.
        """

        current_or = self.dep_params
        ibd = self.ibd[index]

        # The between-observation joint probabilities
        if current_or == 1.0:
            vmat = np.outer(endog_expval, endog_expval)
        else:
            psum = endog_expval[:, None] + endog_expval[None, :]
            pprod = endog_expval[:, None] * endog_expval[None, :]
            pfac = np.sqrt(
                (1.0 + psum * (current_or - 1.0)) ** 2
                + 4 * current_or * (1.0 - current_or) * pprod
            )
            vmat = 1.0 + psum * (current_or - 1.0) - pfac
            vmat /= 2.0 * (current_or - 1)

        # Fix E[YY'] for elements that belong to same observation
        for bdl in ibd:
            evy = endog_expval[bdl[0] : bdl[1]]
            if self.endog_type == "ordinal":
                vmat[bdl[0] : bdl[1], bdl[0] : bdl[1]] = np.minimum.outer(evy, evy)
            else:
                vmat[bdl[0] : bdl[1], bdl[0] : bdl[1]] = np.diag(evy)

        return vmat

    @Appender(CovStruct.update.__doc__)
    def update(self, params):
        """
        Update the global odds ratio based on the current value of
        params.
        """

        cpp = self.cpp
        cached_means = self.model.cached_means

        # This will happen if all the clusters have only
        # one observation
        if len(cpp[0]) == 0:
            return

        tables = {}
        for ii in self._or_keys:
            tables[ii] = np.zeros((2, 2), dtype=np.float64)

        for i in range(self.model.num_group):

            endog_expval, _ = cached_means[i]

            emat_11 = self.get_eyy(endog_expval, i)
            emat_10 = endog_expval[:, None] - emat_11
            emat_01 = -emat_11 + endog_expval
            emat_00 = 1.0 - (emat_11 + emat_10 + emat_01)

            cpp1 = cpp[i]
            for ky in self._or_keys:
                ix = cpp1[ky]
                tables[ky][1, 1] += emat_11[ix[:, 0], ix[:, 1]].sum()
                tables[ky][1, 0] += emat_10[ix[:, 0], ix[:, 1]].sum()
                tables[ky][0, 1] += emat_01[ix[:, 0], ix[:, 1]].sum()
                tables[ky][0, 0] += emat_00[ix[:, 0], ix[:, 1]].sum()

        cor_expval = self.pooled_odds_ratio(list(tables.values()))

        self.dep_params *= np.divide(self.crude_or, cor_expval).item()
        if not np.isfinite(self.dep_params):
            self.dep_params = 1.0
            warnings.warn(
                "dep_params became inf, resetting to 1",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

    def summary(self):
        """
        Returns a text summary of the estimated global odds ratio.

        Returns
        -------
        str
            The estimated global odds ratio.
        """
        return f"Global odds ratio: {self.dep_params:.3f}\n"


class OrdinalIndependence(CategoricalCovStruct):
    """
    An independence covariance structure for ordinal models.

    The working covariance between indicators derived from different
    observations is zero.  The working covariance between indicators
    derived form a common observation is determined from their current
    mean values.

    There are no parameters to estimate in this covariance structure.

    Parameters
    ----------
    cov_nearest_method : {"clipped", "nearest"}, optional
        Method for projecting a covariance matrix that is not positive
        semidefinite to the nearest such matrix. See `cov_nearest` in
        statsmodels.stats.correlation_tools for more information.
    """

    @Appender(CovStruct.covariance_matrix.__doc__)
    def covariance_matrix(self, expected_value, index):

        ibd = self.ibd[index]
        n = len(expected_value)
        vmat = np.zeros((n, n))

        for bdl in ibd:
            ev = expected_value[bdl[0] : bdl[1]]
            vmat[bdl[0] : bdl[1], bdl[0] : bdl[1]] = np.minimum.outer(
                ev, ev
            ) - np.outer(ev, ev)

        return vmat, False

    @Appender(CovStruct.update.__doc__)
    def update(self, params):
        # Nothing to update
        pass


class NominalIndependence(CategoricalCovStruct):
    """
    An independence covariance structure for nominal models.

    The working covariance between indicators derived from different
    observations is zero.  The working covariance between indicators
    derived form a common observation is determined from their current
    mean values.

    There are no parameters to estimate in this covariance structure.

    Parameters
    ----------
    cov_nearest_method : {"clipped", "nearest"}, optional
        Method for projecting a covariance matrix that is not positive
        semidefinite to the nearest such matrix. See `cov_nearest` in
        statsmodels.stats.correlation_tools for more information.
    """

    @Appender(CovStruct.covariance_matrix.__doc__)
    def covariance_matrix(self, expected_value, index):

        ibd = self.ibd[index]
        n = len(expected_value)
        vmat = np.zeros((n, n))

        for bdl in ibd:
            ev = expected_value[bdl[0] : bdl[1]]
            vmat[bdl[0] : bdl[1], bdl[0] : bdl[1]] = np.diag(ev) - np.outer(ev, ev)

        return vmat, False

    @Appender(CovStruct.update.__doc__)
    def update(self, params):
        # Nothing to update
        pass


class Equivalence(CovStruct):
    """
    A covariance structure defined in terms of equivalence classes.

    An 'equivalence class' is a set of pairs of observations such that
    the covariance of every pair within the equivalence class has a
    common value.

    Parameters
    ----------
    pairs : dict, optional
      A dictionary of dictionaries, where `pairs[group][label]`
      provides the indices of all pairs of observations in the group
      that have the same covariance value.  Specifically,
      `pairs[group][label]` is a tuple `(j1, j2)`, where `j1` and `j2`
      are integer arrays of the same length.  `j1[i], j2[i]` is one
      index pair that belongs to the `label` equivalence class.  Only
      one triangle of each covariance matrix should be included.
      Positions where j1 and j2 have the same value are variance
      parameters.
    labels : array_like, optional
      An array of labels such that every distinct pair of labels
      defines an equivalence class.  Either `labels` or `pairs` must
      be provided.  When the two labels in a pair are equal two
      equivalence classes are defined: one for the diagonal elements
      (corresponding to variances) and one for the off-diagonal
      elements (corresponding to covariances).
    return_cov : bool, optional
      If True, `covariance_matrix` returns an estimate of the
      covariance matrix of the response, otherwise returns an estimate
      of the correlation matrix.  `dep_params` are then the covariances
      of the Pearson residuals.

      .. versionchanged:: 0.16.0

         The covariance matrix includes the variance function of the
         family, and the naive covariance of the parameters does not
         multiply it by the scale.  Before, the estimates of families
         with a non-constant variance function ignored it in the working
         covariance, and the naive standard errors were too large or too
         small by the square root of the scale.

    Notes
    -----
    Using `labels` to define the class is much easier than using
    `pairs`, but is less general.

    Any pair of values not contained in `pairs` will be assigned zero
    covariance.

    The index values in `pairs` are row indices into the `exog`
    matrix.  They are not updated if missing data are present.  When
    using this covariance structure, missing data should be removed
    before constructing the model.

    If using `labels`, after a model is defined using the covariance
    structure it is possible to remove a label pair from the second
    level of the `pairs` dictionary to force the corresponding
    covariance to be zero.

    Examples
    --------
    The following sets up the `pairs` dictionary for a model with two
    groups, equal variance for all observations, and constant
    covariance for all pairs of observations within each group.

    >>> import numpy as np
    >>> pairs = {0: {}, 1: {}}
    >>> pairs[0][0] = (np.r_[0, 1, 2], np.r_[0, 1, 2])
    >>> pairs[0][1] = np.tril_indices(3, -1)
    >>> pairs[1][0] = (np.r_[3, 4, 5], np.r_[3, 4, 5])
    >>> pairs[1][2] = tuple(3 + j for j in np.tril_indices(3, -1))
    """

    def __init__(self, pairs=None, labels=None, return_cov=False):

        super().__init__()

        if (pairs is None) and (labels is None):
            raise ValueError(
                "Equivalence cov_struct requires either `pairs` or `labels`"
            )

        if (pairs is not None) and (labels is not None):
            raise ValueError(
                "Equivalence cov_struct accepts only one of `pairs` and `labels`"
            )

        if pairs is not None:
            import copy

            self.pairs = copy.deepcopy(pairs)

        if labels is not None:
            self.labels = np.asarray(labels)

        self.return_cov = return_cov
        # the cached means of the model and the scale estimated from them
        self._scale_cache = (None, None)

    def _make_pairs(self, i, j):
        """
        Create arrays containing all unique ordered pairs of i, j.

        The arrays i and j must be one-dimensional containing non-negative
        integers.
        """

        mat = np.zeros((len(i) * len(j), 2), dtype=np.int32)

        # Create the pairs and order them
        f = np.ones(len(j))
        mat[:, 0] = np.kron(f, i).astype(np.int32)
        f = np.ones(len(i))
        mat[:, 1] = np.kron(j, f).astype(np.int32)
        mat.sort(1)

        # Remove repeated rows
        dtype = np.dtype((np.void, mat.dtype.itemsize * mat.shape[1]))
        bmat = np.ascontiguousarray(mat).view(dtype)
        _, idx = np.unique(bmat, return_index=True)
        mat = mat[idx, :]

        return mat[:, 0], mat[:, 1]

    def _pairs_from_labels(self, rng=None):
        # rng is not used.  It is accepted until the deprecated rng of
        # initialize is removed.

        from collections import defaultdict

        pairs = defaultdict(lambda: defaultdict(lambda: None))

        model = self.model

        df = pd.DataFrame({"labels": self.labels, "groups": model.groups})
        gb = df.groupby(["groups", "labels"])

        ulabels = np.unique(self.labels)

        for _, g_lb in enumerate(model.group_labels):

            # Loop over label pairs
            for lx1 in range(len(ulabels)):
                for lx2 in range(lx1 + 1):

                    lb1 = ulabels[lx1]
                    lb2 = ulabels[lx2]

                    try:
                        i1 = gb.groups[(g_lb, lb1)]
                        i2 = gb.groups[(g_lb, lb2)]
                    except KeyError:
                        continue

                    i1, i2 = self._make_pairs(i1, i2)

                    clabel = str(lb1) + "/" + str(lb2)

                    # Variance parameters belong in their own equiv class.
                    jj = np.flatnonzero(i1 == i2)
                    if len(jj) > 0:
                        clabelv = clabel + "/v"
                        pairs[g_lb][clabelv] = (i1[jj], i2[jj])

                    # Covariance parameters
                    jj = np.flatnonzero(i1 != i2)
                    if len(jj) > 0:
                        i1 = i1[jj]
                        i2 = i2[jj]
                        pairs[g_lb][clabel] = (i1, i2)

        self.pairs = pairs

    def initialize(self, model, rng=None):
        """
        Called by GEE, used by implementations that need additional
        setup prior to running `fit`.

        Parameters
        ----------
        model : GEE
            The parent GEE model.
        rng : object, optional
            Not used.

            .. deprecated:: 0.16.0

               `rng` is not used and will be removed after statsmodels
               0.18 is released.
        """
        if rng is not None:
            warnings.warn(
                "rng is not used and will be removed after statsmodels 0.18 "
                "is released.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        super().initialize(model)

        if self.model.weights is not None:
            warnings.warn(
                "weights not implemented for equalence cov_struct, "
                "using unweighted covariance estimate",
                NotImplementedWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if not hasattr(self, "pairs"):
            self._pairs_from_labels()

        # Initialize so that any equivalence class containing a
        # variance parameter has value 1.
        self.dep_params = defaultdict(float)
        self._var_classes = set()
        for gp in self.model.group_labels:
            for lb in self.pairs[gp]:
                j1, j2 = self.pairs[gp][lb]
                if np.any(j1 == j2):
                    if not np.all(j1 == j2):
                        warnings.warn(
                            "equivalence class contains both variance "
                            "and covariance parameters",
                            OutputWarning,
                            stacklevel=_stacklevel_outside_statsmodels(),
                        )
                    self._var_classes.add(lb)
                    self.dep_params[lb] = 1

        # Need to start indexing at 0 within each group.
        # rx maps olds indices to new indices
        rx = -1 * np.ones(len(self.model.endog), dtype=np.int32)
        for _, g_lb in enumerate(self.model.group_labels):
            ii = self.model.group_indices[g_lb]
            rx[ii] = np.arange(len(ii), dtype=np.int32)

        # Reindex
        for gp in self.model.group_labels:
            for lb in self.pairs[gp].keys():
                a, b = self.pairs[gp][lb]
                self.pairs[gp][lb] = (rx[a], rx[b])

    @Appender(CovStruct.update.__doc__)
    def update(self, params):

        endog = self.model.endog_li
        varfunc = self.model.family.variance
        cached_means = self.model.cached_means
        dep_params = defaultdict(lambda: [0.0, 0.0, 0.0])
        n_pairs = defaultdict(int)
        dim = len(params)

        for k, gp in enumerate(self.model.group_labels):
            expval, _ = cached_means[k]
            stdev = np.sqrt(varfunc(expval))
            resid = (endog[k] - expval) / stdev
            for lb in self.pairs[gp].keys():
                if (not self.return_cov) and lb in self._var_classes:
                    continue
                jj = self.pairs[gp][lb]
                dep_params[lb][0] += np.sum(resid[jj[0]] * resid[jj[1]])
                if not self.return_cov:
                    dep_params[lb][1] += np.sum(resid[jj[0]] ** 2)
                    dep_params[lb][2] += np.sum(resid[jj[1]] ** 2)
                n_pairs[lb] += len(jj[0])

        if self.return_cov:
            for lb in dep_params.keys():
                dep_params[lb] = dep_params[lb][0] / (n_pairs[lb] - dim)
        else:
            for lb in dep_params.keys():
                den = np.sqrt(dep_params[lb][1] * dep_params[lb][2])
                dep_params[lb] = dep_params[lb][0] / den
            for lb in self._var_classes:
                dep_params[lb] = 1.0

        self.dep_params = dep_params
        self.n_pairs = n_pairs

    @Appender(CovStruct.covariance_matrix.__doc__)
    def covariance_matrix(self, expval, index):
        dim = len(expval)
        cmat = np.zeros((dim, dim))
        g_lb = self.model.group_labels[index]

        for lb in self.pairs[g_lb].keys():
            j1, j2 = self.pairs[g_lb][lb]
            cmat[j1, j2] = self.dep_params[lb]

        cmat = cmat + cmat.T
        np.fill_diagonal(cmat, cmat.diagonal() / 2)

        if self.return_cov:
            # dep_params are covariances of the Pearson residuals
            stdev = np.sqrt(self.model.family.variance(expval))
            cmat *= np.outer(stdev, stdev)

        return cmat, not self.return_cov

    @Appender(CovStruct.covariance_matrix_solve.__doc__)
    def covariance_matrix_solve(self, expval, index, stdev, rhs):
        soln = super().covariance_matrix_solve(expval, index, stdev, rhs)
        if self.return_cov:
            # GEE multiplies its working covariance by the scale, which a
            # covariance matrix already includes, so use the covariance
            # divided by the scale.  The scale is computed once for each
            # update of the means.
            means, scale = self._scale_cache
            if means is not self.model.cached_means:
                scale = self.model.estimate_scale()
                self._scale_cache = (self.model.cached_means, scale)
            soln = [x * scale for x in soln]
        return soln


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "check_random_state": "statsmodels.tools.rng_qrng:check_random_state",
    },
)
