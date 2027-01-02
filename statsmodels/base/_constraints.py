"""
Created on Thu May 15 16:36:05 2014

Author: Josef Perktold
License: BSD-3

"""

import numpy as np


class LinearConstraints:
    """Class to hold linear constraints information

    Affine constraints are defined as ``R b = q`` where `R` is the constraints
    matrix and `q` are the constraints values and `b` are the parameters.

    This is in analogy to patsy's LinearConstraints class but can be pickled.

    Parameters
    ----------
    constraint_matrix : ndarray
        R matrix, 2-dim with number of columns equal to the number of
        parameters. Each row defines one constraint.
    constraint_values : ndarray
        Values of the constraints, 1-dim or 2-dim with one column. The
        constraints attached to the results of ``fit_constrained`` have one
        column.
    variable_names : list of str
        Parameter names, used only for display.
    **kwds
        Keywords are attached to the instance.
    """

    def __init__(self, constraint_matrix, constraint_values,
                 variable_names, **kwds):

        self.constraint_matrix = constraint_matrix
        self.constraint_values = constraint_values
        self.variable_names = variable_names

        # alias for patsy compatibility
        self.coefs = constraint_matrix
        self.constants = constraint_values

        self.__dict__.update(kwds)
        self.tuple = (self.constraint_matrix, self.constraint_values)

    def __iter__(self):
        yield from self.tuple

    def __getitem__(self, idx):
        return self.tuple[idx]

    def __str__(self):
        def prod_string(v, name):
            v = np.abs(v)
            if v != 1:
                ss = str(v) + " * " + name
            else:
                ss = name
            return ss

        constraints_strings = []
        for r, q in zip(*self, strict=True):
            ss = []
            for v, name in zip(r, self.variable_names, strict=True):
                if v != 0 and ss == []:
                    ss += ("-" if v < 0 else "") + prod_string(v, name)
                elif v > 0:
                    ss += " + " + prod_string(v, name)
                elif v < 0:
                    ss += " - " + prod_string(np.abs(v), name)
            ss += " = " + str(q.item())
            constraints_strings.append("".join(ss))

        return "\n".join(constraints_strings)

    @classmethod
    def from_formula_parser(cls, lc):
        """Create an instance from a parsed linear constraint

        Parameters
        ----------
        lc : LinearConstraintValues
            The parsed constraints, as returned by
            ``FormulaManager.get_linear_constraints``, with the attributes
            ``constraint_matrix``, ``constraint_values`` and
            ``variable_names``.

        Returns
        -------
        LinearConstraints
            Instance of this class.
        """
        return cls(lc.constraint_matrix, lc.constraint_values, lc.variable_names)


class TransformRestriction:
    """Transformation for linear constraints `R params = q`

    Note, the transformation from the reduced to the full parameters is an
    affine and not a linear transformation if q is not zero.

    Parameters
    ----------
    R : array_like
        Linear restriction matrix.
    q : array_like, optional
        Values of the linear restrictions. The default is zero for each
        restriction.

    Notes
    -----
    The reduced parameters are not sorted with respect to constraints.

    Redundant constraints, which are implied by the others, do not reduce the
    number of parameters further. The attribute `k_constr` is the number of
    linearly independent constraints. Inconsistent constraints raise a
    ValueError. However, homogeneous constraints, where q=0, can
    have a solution where the relevant parameters are constraint to be
    zero, as in the following example::

        b1 + b2 = 0 and b1 + 2*b2 = 0, implies that b2 = 0.

    The transformation applied from full to reduced parameter space does not
    raise an exception if the constraint does not hold.
    TODO: maybe change this, what's the behavior in this case?

    The `reduce` transform is applied to the array of explanatory variables,
    `exog`, when transforming a linear model to impose the constraints.
    """

    def __init__(self, R, q=None):

        # The calculations are based on Stata manual for makecns
        R = self.R = np.atleast_2d(R)
        if q is not None:
            q = self.q = np.asarray(q)

        k_constr, k_vars = R.shape
        rank = np.linalg.matrix_rank(R)
        if rank < k_constr:
            # replace the constraints by `rank` independent combinations
            u = np.linalg.svd(R)[0][:, :rank]
            if q is not None:
                # atol relative to the largest value, single values can be 0
                atol = 1e-10 * np.max(np.abs(q))
                if len(q) != len(R) or not np.allclose(
                    u.dot(u.T.dot(q)), q, rtol=0, atol=atol
                ):
                    raise ValueError("possibly inconsistent constraints, no "
                                     "parameters satisfy all of them")
                q = u.T.dot(q)
            R = u.T.dot(R)
            k_constr = rank
        self.k_constr, self.k_vars = k_constr, k_vars
        self.k_unconstr = k_vars - k_constr

        m = np.eye(k_vars) - R.T.dot(np.linalg.pinv(R).T)
        evals, evecs = np.linalg.eigh(m)

        # This normalizes the transformation so the larges element is 1.
        # It makes it easier to interpret simple restrictions, e.g., b1 + b2 = 0
        # TODO: make this work, there is something wrong, does not round-trip
        #       need to adjust constant
        # evecs_maxabs = np.max(np.abs(evecs), 0)
        # evecs = evecs / evecs_maxabs

        self.evals = evals
        self.evecs = evecs  # temporarily attach as attribute
        L = self.L = evecs[:, :k_constr]
        self.transf_mat = evecs[:, k_constr:]

        if q is not None:
            # use solve instead of inv
            # self.constant = q.T.dot(np.linalg.inv(L.T.dot(R.T)).dot(L.T))
            try:
                self.constant = q.T.dot(np.linalg.solve(L.T.dot(R.T), L.T))
            except (np.linalg.LinAlgError, ValueError) as e:
                # ValueError on WASM
                raise ValueError("possibly inconsistent constraints. error "
                                 f"generated by\n{e!r}") from e
        else:
            self.constant = 0

    def expand(self, params_reduced):
        """Transform from the reduced to the full parameter space

        Parameters
        ----------
        params_reduced : array_like
            Parameters in the transformed space.

        Returns
        -------
        params : ndarray
            Parameters in the original space.

        Notes
        -----
        If the restriction is not homogeneous, i.e., q is not equal to zero,
        then this is an affine transform.
        """
        params_reduced = np.asarray(params_reduced)
        return self.transf_mat.dot(params_reduced.T).T + self.constant

    def reduce(self, params):
        """Transform from the full to the reduced parameter space

        This transform can be applied to the original parameters as well
        as to the data. If params is 2-d, then each row is transformed.

        Parameters
        ----------
        params : array_like
            Parameters or data in the original space.

        Returns
        -------
        params_reduced : ndarray
            Parameters in the transformed space.
        """
        params = np.asarray(params)
        return params.dot(self.transf_mat)


def fit_constrained(model, constraint_matrix, constraint_values,
                    start_params=None, fit_kwds=None):
    # note: self is model instance
    """Fit model subject to linear equality constraints

    The constraints are of the form   `R params = q`
    where R is the constraint_matrix and q is the vector of constraint_values.

    The estimation creates a new model with transformed design matrix,
    exog, and converts the results back to the original parameterization.

    Parameters
    ----------
    model : model instance
        An instance of a model, see limitations in Notes section.
    constraint_matrix : array_like, 2D
        This is R in the linear equality constraint `R params = q`.
        The number of columns needs to be the same as the number of columns
        in exog.
    constraint_values : array_like
        This is `q` in the linear equality constraint `R params = q`.
    start_params : array_like, optional
        Starting values for the optimization. `start_params` needs to be
        given in the original parameter space and are internally
        transformed.
    fit_kwds : dict, optional
        fit_kwds are used in the optimization of the transformed model.

    Returns
    -------
    params : ndarray
        Estimated parameters (in the original parameterization).
    cov_params : ndarray
        Covariance matrix of the parameter estimates. This is a reverse
        transformation of the covariance matrix of the transformed model given
        by `cov_params()`.
        Note: `fit_kwds` can affect the choice of covariance, e.g., by
        specifying `cov_type`, which will be reflected in the returned
        covariance.
    res_constr : results instance
        This is the results instance for the created transformed model.

    Notes
    -----
    Limitations:

    Models where the number of parameters is different from the number of
    columns of exog are not yet supported.

    Requires a model that implement an offset option.
    """
    self = model   # internal alias, used for methods
    if fit_kwds is None:
        fit_kwds = {}

    R, q = constraint_matrix, constraint_values
    endog, exog = self.endog, self.exog

    transf = TransformRestriction(R, q)

    exogp_st = transf.reduce(exog)

    # atleast_1d: squeeze returns a 0-d array if there is only one parameter
    offset = exog.dot(np.atleast_1d(transf.constant.squeeze()))
    if getattr(self, "offset", None) is not None:
        offset += self.offset

    if start_params is not None:
        start_params = transf.reduce(start_params)

    if transf.k_unconstr == 0:
        # All parameters are fixed. The scipy optimizers do not support an
        # empty params, in contrast to the default methods of the models.
        fit_kwds = {k: v for k, v in fit_kwds.items() if k != "method"}

    # need copy, because we do not want to change it, we do not need deepcopy
    import copy
    init_kwds = copy.copy(self._get_init_kwds())

    # TODO: refactor to combine with above or offset_all
    if "offset" in init_kwds:
        del init_kwds["offset"]
    # the formula describes the original design, not the transformed exog,
    # and a formula without its data breaks pickling of the results
    init_kwds.pop("formula", None)
    init_kwds.pop("model_spec", None)

    # using offset as keywords is not supported in all modules
    mod_constr = self.__class__(endog, exogp_st, offset=offset, **init_kwds)
    res_constr = mod_constr.fit(start_params=start_params, **fit_kwds)
    params_orig = np.atleast_1d(transf.expand(res_constr.params).squeeze())
    cov_params = transf.transf_mat.dot(res_constr.cov_params()).dot(transf.transf_mat.T)

    return params_orig, cov_params, res_constr


def fit_constrained_wrap(model, constraints, start_params=None, **fit_kwds):
    """Fit a constrained model and return a results instance

    This is a development version for fit_constrained methods or
    fit_constrained as standalone function.

    It will not work correctly for all models because creating a new
    results instance is not standardized for use outside the `fit` methods,
    and might need adjustments for this.

    This is the prototype for the fit_constrained method that has been added
    to Poisson and GLM.

    Parameters
    ----------
    model : model instance
        An instance of a model that supports `fit_constrained`.
    constraints : str, tuple or array_like
        Constraints as accepted by
        ``FormulaManager.get_linear_constraints``, e.g., a string, a
        sequence of strings, or a tuple (R, q).
    start_params : array_like, optional
        Starting values for the optimization, in the original parameter
        space.
    **fit_kwds : keyword arguments
        Keyword arguments used in the optimization of the transformed
        model.

    Returns
    -------
    Results
        A results wrapper instance with the constrained parameter
        estimates and covariance.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Redundant constraints, which are implied by the others, do not
       change the results. Before, the parameters could be wrong, for
       example zero, or a ValueError was raised.
    """

    self = model  # alias for use as method

    # constraints = (R, q)
    # TODO: temporary trailing underscore to not overwrite the monkey
    #       patched version
    # TODO: decide whether to move the imports
    from statsmodels.formula._manager import FormulaManager

    # we need this import if we copy it to a different module
    # from statsmodels.base._constraints import fit_constrained
    # same pattern as in base.LikelihoodModel.t_test
    mgr = FormulaManager()
    lc = mgr.get_linear_constraints(
        constraints,
        self.exog_names,
        func=f"{type(self).__name__}.fit_constrained",
        names="constraints",
    )
    R, q = lc.constraint_matrix, lc.constraint_values

    # TODO: add start_params option, need access to tranformation
    #       fit_constrained needs to do the transformation
    params, cov, res_constr = fit_constrained(self, R, q,
                                              start_params=start_params,
                                              fit_kwds=fit_kwds)
    # create dummy results Instance, TODO: wire up properly
    res = self.fit(start_params=params, maxiter=0, disp=0,
                   warn_convergence=False)  # we get a wrapper back
    # report the optimization of the constrained model, not of the dummy fit
    # (GLM fit by IRLS has no mle_retvals)
    status = ("converged", "iterations", "warnflag", "fcalls", "gcalls", "hcalls")
    if hasattr(res, "mle_retvals") and hasattr(res_constr, "mle_retvals"):
        for key in status:
            if key in res_constr.mle_retvals:
                res.mle_retvals[key] = res_constr.mle_retvals[key]
            else:
                res.mle_retvals.pop(key, None)
    res._results.params = params
    res._results.cov_params_default = cov
    cov_type = fit_kwds.get("cov_type", "nonrobust")
    if cov_type == "nonrobust":
        res._results.normalized_cov_params = cov / res_constr.scale
    else:
        res._results.normalized_cov_params = None

    k_constr = int(np.linalg.matrix_rank(R))  # without redundant constraints
    # not those of the unconstrained model adjusted by k_constr, whose exog
    # can be collinear or have more columns than observations
    res._results.df_resid = res_constr.df_resid
    res._results.df_model = res_constr.df_model
    res._results.constraints = LinearConstraints.from_formula_parser(lc)
    res._results.k_constr = k_constr
    res._results.results_constrained = res_constr
    return res
