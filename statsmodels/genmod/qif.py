from collections import defaultdict
from contextlib import suppress
import warnings

import numpy as np

import statsmodels.base.model as base
import statsmodels.base.wrapper as wrap
from statsmodels.formula.formulatools import advance_eval_env
from statsmodels.genmod import families
from statsmodels.genmod.families import links, varfuncs
from statsmodels.genmod.generalized_linear_model import GLM
import statsmodels.regression.linear_model as lm
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import array_like, float_like, int_like
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    _stacklevel_outside_statsmodels,
)


class QIFCovariance:
    """
    A covariance model for quadratic inference function regression.

    The mat method returns a basis matrix B such that the inverse
    of the working covariance lies in the linear span of the
    basis matrices.

    Subclasses should set the number of basis matrices `num_terms`,
    so that `mat(d, j)` for j=0, ..., num_terms-1 gives the basis
    of dimension d.
    """

    def mat(self, dim, term):
        """
        Returns the term'th basis matrix, which is a dim x dim
        matrix.

        Parameters
        ----------
        dim : int
            The dimension of the basis matrix.
        term : int
            The index of the basis matrix to return, ranging from 0
            to `num_terms` - 1.

        Returns
        -------
        ndarray or None
            The dim x dim basis matrix for `term`, or None if `term`
            is greater than or equal to `num_terms`.
        """
        raise NotImplementedError


class QIFIndependence(QIFCovariance):
    """
    Independent working covariance for QIF regression.  This covariance
    model gives identical results to GEE with the independence working
    covariance.  When using QIFIndependence as the working covariance,
    the QIF value will be zero, and cannot be used for chi^2 testing, or
    for model selection using AIC, BIC, etc.
    """

    def __init__(self):
        self.num_terms = 1

    def mat(self, dim, term):
        """
        Returns the term'th basis matrix, which is a dim x dim
        matrix.

        The only basis matrix (term 0) is the identity matrix.

        Parameters
        ----------
        dim : int
            The dimension of the basis matrix.
        term : int
            The index of the basis matrix to return.

        Returns
        -------
        ndarray or None
            The dim x dim basis matrix for `term`, or None if `term`
            is not 0.
        """
        if term == 0:
            return np.eye(dim)
        else:
            return None


class QIFExchangeable(QIFCovariance):
    """
    Exchangeable working covariance for QIF regression.
    """

    def __init__(self):
        self.num_terms = 2

    def mat(self, dim, term):
        """
        Returns the term'th basis matrix, which is a dim x dim
        matrix.

        The basis matrices are the identity matrix (term 0) and the
        matrix of ones (term 1).

        Parameters
        ----------
        dim : int
            The dimension of the basis matrix.
        term : int
            The index of the basis matrix to return, 0 or 1.

        Returns
        -------
        ndarray or None
            The dim x dim basis matrix for `term`, or None if `term`
            is greater than 1.
        """
        if term == 0:
            return np.eye(dim)
        elif term == 1:
            return np.ones((dim, dim))
        else:
            return None


class QIFAutoregressive(QIFCovariance):
    """
    Autoregressive working covariance for QIF regression.
    """

    def __init__(self):
        self.num_terms = 3

    def mat(self, dim, term):
        """
        Returns the term'th basis matrix, which is a dim x dim
        matrix.

        The basis matrices are the identity matrix (term 0), the matrix
        with ones on the first sub- and superdiagonal (term 1), and the
        matrix with ones in the first and last positions of the
        diagonal (term 2).

        Parameters
        ----------
        dim : int
            The dimension of the basis matrix, at least 3.
        term : int
            The index of the basis matrix to return, 0, 1 or 2.

        Returns
        -------
        ndarray or None
            The dim x dim basis matrix for `term`, or None if `term`
            is greater than 2.

        Raises
        ------
        ValueError
            If `dim` is less than 3.
        """

        if dim < 3:
            msg = ("Groups must have size at least 3 for "
                   "autoregressive covariance.")
            raise ValueError(msg)

        if term == 0:
            return np.eye(dim)
        elif term == 1:
            mat = np.zeros((dim, dim))
            mat.flat[1::(dim+1)] = 1
            mat += mat.T
            return mat
        elif term == 2:
            mat = np.zeros((dim, dim))
            mat[0, 0] = 1
            mat[dim-1, dim-1] = 1
            return mat
        else:
            return None


def _ginv(cmat):
    """
    Generalized inverse of the covariance of the estimating equations.

    The estimating equations of the basis matrices can be linearly
    dependent, and then `cmat` is singular.  The QIF statistic and its
    derivatives do not depend on the choice of the generalized inverse,
    since the mean of the estimating equations is in the column space of
    `cmat`.  The rank is decided on the correlation matrix, so that it
    does not depend on the scale of the estimating equations.
    """
    sd = np.sqrt(np.diag(cmat))
    evals, evecs = np.linalg.eigh(cmat / np.outer(sd, sd))
    keep = evals > 1e-10 * evals[-1]
    evecs = evecs[:, keep] / sd[:, None]
    return np.dot(evecs / evals[keep], evecs.T)


class QIF(base.Model):
    """
    Fit a regression model using quadratic inference functions (QIF).

    QIF is an alternative to GEE that can be more efficient, and that
    offers different approaches for model selection and inference.

    Parameters
    ----------
    endog : array_like
        The dependent variables of the regression.
    exog : array_like
        The independent variables of the regression.
    groups : array_like
        Labels indicating which group each observation belongs to.
        Observations in different groups should be independent.

        .. deprecated:: 0.16.0

           A Series is paired
           with endog by position, with a
           ``LabelMatchingWarning`` where matching by label would change the
           result. After statsmodels 0.18 is released, it is matched by label,
           as now with the option ``future.match_labels``, see
           :ref:`labelled_inputs`.
    family : Family, optional
        An instance of a GLM family. The default is Gaussian.
    cov_struct : QIFCovariance, optional
        An instance of a QIFCovariance. The default is
        QIFIndependence.
    missing : {"none", "drop", "raise"}, optional
        If 'none', no nan checking is done. If 'drop', any observations
        with nans are dropped. If 'raise', an error is raised.
    **kwargs
        Extra arguments that are passed to the base model.

    References
    ----------
    A. Qu, B. Lindsay, B. Li (2000).  Improving Generalized Estimating
    Equations using Quadratic Inference Functions, Biometrika 87:4.
    www.jstor.org/stable/2673612
    """

    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("groups",)

    def __init__(self, endog, exog, groups, family=None,
                 cov_struct=None, missing="none", **kwargs):
        from statsmodels.base.data import _match_extra_rows

        # Handle the family argument
        if family is None:
            family = families.Gaussian()
        elif not issubclass(family.__class__, families.Family):
            raise ValueError("QIF: `family` must be a genmod "
                             "family instance")
        self.family = family

        self._fit_history = defaultdict(list)

        # Handle the cov_struct argument
        if cov_struct is None:
            cov_struct = QIFIndependence()
        elif not isinstance(cov_struct, QIFCovariance):
            raise ValueError(
                "QIF: `cov_struct` must be a QIFCovariance instance")
        self.cov_struct = cov_struct

        groups = _match_extra_rows(
            type(self).__name__, endog, {"groups": groups}, kwargs
        )["groups"]
        groups = np.asarray(groups)

        super().__init__(endog, exog, groups=groups,
                         missing=missing, **kwargs)

        # The base model drops the rows with missing values from groups
        groups = np.asarray(self.groups)
        self.group_names = list(set(groups))
        self.nobs = len(self.endog)

        groups_ix = defaultdict(list)
        for i, g in enumerate(groups):
            groups_ix[g].append(i)
        self.groups_ix = [groups_ix[na] for na in self.group_names]

        self._check_args(groups)

    def _check_args(self, groups):

        if len(groups) != len(self.endog):
            msg = "QIF: groups and endog should have the same length"
            raise ValueError(msg)

    def objective(self, params):
        """
        Calculate the QIF objective function and its gradient.

        Parameters
        ----------
        params : array_like
            The model parameters at which the objective function and
            its gradient are evaluated.

        Returns
        -------
        qif : float
            The value of the QIF objective function.
        grad : ndarray
            The gradient vector of the QIF objective function.
        cmat : ndarray
            The estimated covariance matrix of the estimating
            equations.
        gn : ndarray
            The moment vector, i.e., the average of the estimating
            equations over the groups.
        gn_deriv : ndarray
            The gradients of each estimating equation with
            respect to the parameter.

        Raises
        ------
        ValueError
            If there are not more groups than estimating equations.

        Notes
        -----
        When the estimating equations are linearly dependent, `cmat` is
        singular and a generalized inverse of `cmat` is used.  This
        happens for example in a linear model with an intercept and the
        QIFAutoregressive covariance, or the QIFExchangeable covariance
        with equal group sizes.

        .. versionchanged:: 0.16.0

           A singular `cmat` raised LinAlgError or gave meaningless
           values; a generalized inverse is now used.  With no more
           groups than estimating equations the QIF statistic is
           constant, which now raises ValueError.
        """

        endog = self.endog
        exog = self.exog
        lpr = np.dot(exog, params)
        mean = self.family.link.inverse(lpr)
        va = self.family.variance(mean)

        # Mean derivative
        idl = self.family.link.inverse_deriv(lpr)
        idl2 = self.family.link.inverse_deriv2(lpr)
        vd = self.family.variance.deriv(mean)

        m = self.cov_struct.num_terms
        p = exog.shape[1]

        d = p * m
        if len(self.groups_ix) <= d:
            raise ValueError(
                "QIF needs more groups than estimating equations, there are "
                f"{len(self.groups_ix)} groups and {d} estimating equations"
            )
        gn = np.zeros(d)
        gi = np.zeros(d)
        gi_deriv = np.zeros((d, p))
        gn_deriv = np.zeros((d, p))
        cn_deriv = [0] * p
        cmat = np.zeros((d, d))

        fastvar = self.family.variance is varfuncs.constant
        fastlink = isinstance(self.family.link, links.Identity)

        for ix in self.groups_ix:
            sd = np.sqrt(va[ix])
            resid = endog[ix] - mean[ix]
            sresid = resid / sd
            deriv = exog[ix, :] * idl[ix, None]

            jj = 0
            for j in range(m):
                # The derivative of each term in (5) of Qu et al.
                # There are four terms involving beta in a product.
                # Iterated application of the product rule gives
                # the gradient as a sum of four terms.
                c = self.cov_struct.mat(len(ix), j)
                crs1 = np.dot(c, sresid) / sd
                gi[jj:jj+p] = np.dot(deriv.T, crs1)
                crs2 = np.dot(c, -deriv / sd[:, None]) / sd[:, None]
                gi_deriv[jj:jj+p, :] = np.dot(deriv.T, crs2)
                if not (fastlink and fastvar):
                    for k in range(p):
                        m1 = np.dot(exog[ix, :].T,
                                    idl2[ix] * exog[ix, k] * crs1)
                        if not fastvar:
                            vx = -0.5 * vd[ix] * deriv[:, k] / va[ix]**1.5
                            m2 = np.dot(deriv.T, vx * np.dot(c, sresid))
                            m3 = np.dot(deriv.T, np.dot(c, vx * resid) / sd)
                        else:
                            m2, m3 = 0, 0
                        gi_deriv[jj:jj+p, k] += m1 + m2 + m3
                jj += p

            for j in range(p):
                u = np.outer(gi, gi_deriv[:, j])
                cn_deriv[j] += u + u.T

            gn += gi
            gn_deriv += gi_deriv

            cmat += np.outer(gi, gi)

        ngrp = len(self.groups_ix)
        gn /= ngrp
        gn_deriv /= ngrp
        cmat /= ngrp**2

        cinv = _ginv(cmat)
        qif = np.dot(gn, np.dot(cinv, gn))

        gcg = np.zeros(p)
        for j in range(p):
            cn_deriv[j] /= len(self.groups_ix)**2
            u = np.dot(cinv, np.dot(cn_deriv[j], cinv))
            gcg[j] = np.dot(gn, np.dot(u, gn))

        grad = 2 * np.dot(gn_deriv.T, np.dot(cinv, gn)) - gcg

        return qif, grad, cmat, gn, gn_deriv

    def estimate_scale(self, params):
        """
        Estimate the dispersion/scale.

        The scale parameter for binomial, Poisson and negative binomial
        families is fixed at 1, otherwise it is the sum of the squared Pearson
        residuals divided by ``nobs - ddof_scale``, with `ddof_scale` from
        the last call of `fit`, or the number of columns of exog.

        .. versionchanged:: 0.16.0

           The Pearson residuals replace the residuals, which gave a
           scale that is not the dispersion of families other than
           Gaussian.  Before `fit`, a row of exog was used as
           `ddof_scale`.  The scale of the negative binomial family is
           fixed at 1, as in GLM and GEE; it was estimated.

        Parameters
        ----------
        params : array_like
            The regression coefficients at which the scale is
            estimated.

        Returns
        -------
        float
            The estimated scale parameter.
        """

        if isinstance(
            self.family,
            (families.Binomial, families.Poisson, families.NegativeBinomial),
        ):
            return 1.

        if hasattr(self, "ddof_scale"):
            ddof_scale = self.ddof_scale
        else:
            ddof_scale = self.exog.shape[1]

        lpr = np.dot(self.exog, params)
        mean = self.family.link.inverse(lpr)
        resid = (self.endog - mean) / np.sqrt(self.family.variance(mean))
        scale = np.sum(resid**2) / (self.nobs - ddof_scale)

        return float(scale)

    @classmethod
    def from_formula(cls, formula, groups, data, subset=None,
                     *args, **kwargs):
        """
        Create a QIF model instance from a formula and dataframe.

        Parameters
        ----------
        formula : str or generic Formula object
            The formula specifying the model
        groups : array_like or str
            Array of grouping labels.  If a string, this is the name
            of a variable in `data` that contains the grouping labels.
        data : array_like
            The data for the model.
        subset : array_like, optional
            An array_like object of booleans, integers, or index
            values that indicate the subset of the data to use when
            fitting the model.
        *args
            Additional positional arguments that are passed to the model.
        **kwargs
            Additional keyword arguments that are passed to the model.

        Returns
        -------
        QIF
            The model instance.
        """

        if isinstance(groups, str):
            groups = data[groups]
        advance_eval_env(kwargs)
        model = super().from_formula(
            formula, data, *args,  subset=subset, groups=groups, **kwargs
        )

        return model

    def fit(self, maxiter=100, start_params=None, tol=1e-6, gtol=1e-4,
            ddof_scale=None):
        """
        Fit a GLM to correlated data using QIF.

        Parameters
        ----------
        maxiter : int, optional
            Maximum number of iterations.

            .. versionchanged:: 0.16.0

               A ``ConvergenceWarning`` is issued when the fit stops at
               `maxiter` iterations before the gradient norm is below
               `gtol` or the norm of the step is below `tol`, and the
               results have a `converged` attribute.
        start_params : array_like, optional
            Starting values

            .. versionchanged:: 0.16.0

               `start_params` is copied and no longer updated in place to
               the estimate, and integer starting values are accepted.
        tol : float, optional
            Convergence threshold for difference of successive
            estimates.

            .. deprecated:: 0.16.0

               None, which is replaced by the default, and a number in a str
               give a ``FutureWarning``. They will raise a ``TypeError`` after
               statsmodels 0.18 is released.
        gtol : float, optional
            Convergence threshold for gradient.
        ddof_scale : int, optional
            Degrees of freedom for the scale parameter. Except for the
            binomial, Poisson and negative binomial families, for which the
            scale is 1, the scale is the sum of squared Pearson residuals
            divided by `nobs - ddof_scale`. The default is the number of
            columns of exog.

            .. versionchanged:: 0.16.0

               The scale uses the Pearson residuals instead of the
               residuals, which changes it for families other than
               Gaussian.  The scale of the negative binomial family is 1.

        Returns
        -------
        QIFResults
            The results instance.
        """

        maxiter = int_like(maxiter, "maxiter", bool_deprecated=True)
        if maxiter < 1:
            raise ValueError("maxiter must be at least 1")
        # tol is only compared with the length of a step, so that None and a
        # number in a str were accepted if the fit stopped before one
        number = tol
        if tol is None:
            number = 1e-6
        elif isinstance(tol, str):
            with suppress(ValueError):
                number = float(tol)
        if number is not tol:
            warnings.warn(
                f"Passing tol of type {type(tol).__name__} is deprecated and "
                "will raise a TypeError in statsmodels 0.18. It is replaced by "
                f"{number}. Pass tol as a float.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            tol = number
        tol = float_like(tol, "tol")
        gtol = float_like(gtol, "gtol")
        ddof_scale = float_like(ddof_scale, "ddof_scale", optional=True)

        if ddof_scale is None:
            self.ddof_scale = self.exog.shape[1]
        else:
            self.ddof_scale = ddof_scale

        if start_params is None:
            model = GLM(self.endog, self.exog, family=self.family)
            # only starting values, QIF reports its own convergence
            result = model.fit(warn_convergence=False)
            params = result.params
        else:
            # A copy, since the iterations update params in place
            params = array_like(
                start_params, "start_params", shape=(self.exog.shape[1],)
            ).copy()

        converged = False
        for _ in range(maxiter):

            qif, grad, cmat, _, gn_deriv = self.objective(params)

            gnorm = np.sqrt(np.sum(grad * grad))
            self._fit_history["qif"].append(qif)
            self._fit_history["gradnorm"].append(gnorm)

            if gnorm < gtol:
                converged = True
                break

            cjac = 2 * np.dot(gn_deriv.T, np.dot(_ginv(cmat), gn_deriv))
            step = np.linalg.solve(cjac, grad)

            snorm = np.sqrt(np.sum(step * step))
            self._fit_history["stepnorm"].append(snorm)
            if snorm < tol:
                converged = True
                break
            params -= step

        if not converged:
            warnings.warn(
                f"QIF did not converge in maxiter={maxiter} iterations",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        vcov = np.dot(gn_deriv.T, np.dot(_ginv(cmat), gn_deriv))
        vcov = np.linalg.inv(vcov)
        scale = self.estimate_scale(params)

        rslt = QIFResults(self, params, vcov / scale, scale)
        rslt.converged = converged
        rslt.fit_history = self._fit_history
        self._fit_history = defaultdict(list)

        return QIFResultsWrapper(rslt)


class QIFResults(base.LikelihoodModelResults):
    """
    Results class for QIF Regression

    Attributes
    ----------
    qif : float
        The value of the QIF objective function at the estimated
        parameters.
    converged : bool
        True if the fit stopped because the gradient norm or the norm of
        the step was below its threshold, False if it stopped at the
        maximum number of iterations.

        .. versionadded:: 0.16.0
    """
    def __init__(self, model, params, cov_params, scale,
                 use_t=False, **kwds):

        super().__init__(
            model, params, normalized_cov_params=cov_params,
            scale=scale)

        self.qif, _, _, _, _ = self.model.objective(params)

    @cache_readonly
    def aic(self):
        """
        An AIC-like statistic for models fit using QIF.

        The QIF statistic plus twice the number of parameters.  Not
        available with the QIFIndependence covariance, for which the QIF
        statistic is zero.
        """
        if isinstance(self.model.cov_struct, QIFIndependence):
            msg = "AIC not available with QIFIndependence covariance"
            raise ValueError(msg)
        df = self.model.exog.shape[1]
        return self.qif + 2*df

    @cache_readonly
    def bic(self):
        """
        A BIC-like statistic for models fit using QIF.

        The QIF statistic plus the log of the number of groups times the
        number of parameters.  As for the QIF statistic, the sample size is
        the number of independent groups (subjects), see Song et al.
        (2009), Section 2.4.  Not available with the QIFIndependence
        covariance, for which the QIF statistic is zero.

        .. versionchanged:: 0.16.0

           The log of the number of groups replaces the log of the number
           of observations.

        References
        ----------
        P. X.-K. Song, Z. Jiang, E. Park, A. Qu (2009).  Quadratic
        inference functions in marginal models for longitudinal data.
        Statistics in Medicine 28:29, 3683-3696.

        L. Wang, A. Qu (2009).  Consistent model selection and data-driven
        smooth tests for longitudinal data in the estimating equations
        approach.  Journal of the Royal Statistical Society, Series B
        71:1, 177-190.
        """
        if isinstance(self.model.cov_struct, QIFIndependence):
            msg = "BIC not available with QIFIndependence covariance"
            raise ValueError(msg)
        df = self.model.exog.shape[1]
        return self.qif + np.log(len(self.model.groups_ix)) * df

    @cache_readonly
    def fittedvalues(self):
        """
        Returns the fitted values from the model.
        """
        return self.model.family.link.inverse(
                np.dot(self.model.exog, self.params))

    def summary(self, yname=None, xname=None, title=None, alpha=.05):
        """
        Summarize the QIF regression results

        Parameters
        ----------
        yname : str, optional
            Name of the endogenous variable. The default is the name of
            the model's endog.
        xname : list of str, optional
            Names for the exogenous variables. The default is the names
            of the model's exog. Must match the number of parameters in
            the model.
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
        statsmodels.iolib.summary.Summary : class to hold summary results
        """

        top_left = [("Dep. Variable:", None),
                    ("Method:", ["QIF"]),
                    ("Family:", [self.model.family.__class__.__name__]),
                    ("Covariance structure:",
                     [self.model.cov_struct.__class__.__name__]),
                    ("Date:", None),
                    ("Time:", None),
                    ]

        NY = [len(y) for y in self.model.groups_ix]

        top_right = [("No. Observations:", [sum(NY)]),
                     ("No. clusters:", [len(NY)]),
                     ("Min. cluster size:", [min(NY)]),
                     ("Max. cluster size:", [max(NY)]),
                     ("Mean cluster size:", [f"{np.mean(NY):.1f}"]),
                     ("Scale:", [f"{self.scale:.3f}"]),
                     ]

        if title is None:
            title = self.model.__class__.__name__ + " " +\
                "Regression Results"

        # Override the exog variable names if xname is provided as an
        # argument.
        if xname is None:
            xname = self.model.exog_names

        if yname is None:
            yname = self.model.endog_names

        # Create summary table instance
        from statsmodels.iolib.summary import Summary
        smry = Summary()
        smry.add_table_2cols(self, gleft=top_left, gright=top_right,
                             yname=yname, title=title)
        smry.add_table_params(self, yname=yname, xname=xname,
                              alpha=alpha, use_t=False)

        return smry


class QIFResultsWrapper(lm.RegressionResultsWrapper):
    pass


wrap.populate_wrapper(QIFResultsWrapper, QIFResults)
