"""
Generalized Method of Moments (GMM) estimation

Models are defined by their moment conditions: subclasses of `GMM` define
``momcond``, the generic estimation, weight matrix and results statistics
are in `GMM` and `GMMResults`.

Author: josef-pktd
License: BSD (3-clause)
"""

import warnings

import numpy as np
from scipy import optimize, stats

from statsmodels.base.data import _match_extra_rows
from statsmodels.base.model import LikelihoodModelResults, Model
import statsmodels.stats.sandwich_covariance as smcov
from statsmodels.tools._decorators import _returns_python_scalars, cache_readonly
from statsmodels.tools._validation import array_like
from statsmodels.tools.numdiff import approx_fprime
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    _stacklevel_outside_statsmodels,
)

__all__ = ["GMM", "GMMResults"]

# position of the convergence flag in the full output of the optimizers
_OPTIM_FLAG_INDEX = {"nm": 4, "bfgs": 6, "ncg": 5, "cg": 4, "powell": 5, "slsqp": 3}
# gradient-based optimizers whose stopping rules do not bound the gradient
_OPTIM_GRADIENT_METHODS = ("ncg", "slsqp", "fmin_l_bfgs_b")


def _maxabs(x):
    """just a shortcut to np.abs(x).max()"""
    return np.abs(x).max()


def _warn_not_converged(flag, params, optim_method, optim_args, score, args):
    """
    Issue a ConvergenceWarning if a GMM optimization did not converge

    Parameters
    ----------
    flag : int
        The convergence flag of the optimizer, 0 if it converged.
    params : ndarray
        The estimate of the optimizer.
    optim_method : str
        The name of the optimizer.
    optim_args : dict
        The keyword arguments of the optimizer.
    score : callable
        The derivative of the objective, called as ``score(params, *args)``.
    args : tuple
        The additional arguments of `score`.
    """
    msg = None
    if flag != 0:
        msg = f"the optimizer returned the flag {flag}"
    elif optim_method in _OPTIM_GRADIENT_METHODS:
        # fmin_ncg stops when the Newton step is small, fmin_slsqp and
        # fmin_l_bfgs_b also when the objective changes little; on a
        # badly scaled objective, all can stop far from the optimum
        gtol = optim_args.get("pgtol", 1e-5)
        grad_max = np.max(np.abs(score(params, *args)))
        if grad_max > gtol:
            msg = (
                f"the largest absolute value of the gradient of the "
                f"objective is {grad_max:.3g}, larger than {gtol:.3g}"
            )
    if msg is not None:
        warnings.warn(
            f"GMM optimization with optim_method={optim_method!r} did not "
            f"converge: {msg}. The parameter estimates are not reliable; "
            "use other optim_args, start values or optim_method.",
            ConvergenceWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )


_gmm_options = """\

Options for GMM
---------------

Type of GMM
~~~~~~~~~~~

 - one-step
 - iterated
 - CUE : not tested yet

weight matrix
~~~~~~~~~~~~~

 - `weights_method` : str, defines method for robust
   Options here are similar to :mod:`statsmodels.stats.robust_covariance`
   default is heteroscedasticity consistent, HC0

   currently available methods are

   - `cov` : HC0, optionally with degrees of freedom correction
   - `hac` :
   - `iid` : untested, only for Z*u case, IV cases with u as error indep of Z
   - `ac` : not available yet
   - `cluster` : not connected yet
   - others from robust_covariance

other arguments:

 - `wargs` : tuple or dict, required arguments for weights_method

   - `centered` : bool,
     indicates whether moments are centered for the calculation of the weights
     and covariance matrix, applies to all weight_methods
   - `ddof` : int
     degrees of freedom correction, applies currently only to `cov`
   - maxlag : int
     number of lags to include in HAC calculation , applies only to `hac`
   - others not yet, e.g., groups for cluster robust

covariance matrix
~~~~~~~~~~~~~~~~~

The same options as for weight matrix also apply to the calculation of the
estimate of the covariance matrix of the parameter estimates.
The additional option is

 - `has_optimal_weights`: If true, then the calculation of the covariance
   matrix assumes that we have optimal GMM with :math:`W = S^{-1}`.
   Default is True.
   TODO: do we want to have a different default after `onestep`?


"""


class GMM(Model):
    """
    Class for estimation by Generalized Method of Moments

    needs to be subclassed, where the subclass defined the moment conditions
    `momcond`

    Parameters
    ----------
    endog : array_like
        endogenous variable, see notes
    exog : array_like or None
        array of exogenous variables, see notes
    instrument : array_like or None
        array of instruments, see notes

        .. deprecated:: 0.16.0

           A Series or DataFrame is paired with endog by position, with a
           ``LabelMatchingWarning`` where matching by label would change the
           result. After statsmodels 0.18 is released, it is matched by label,
           as now with the option ``future.match_labels``, see
           :ref:`labelled_inputs`.

        .. versionchanged:: 0.16.0

           With `from_formula`, an instrument with a row for each row of the
           data is accepted if the data have missing values: the rows that the
           formula drops are dropped from it. It raised a ValueError.
    k_moms : int, optional
        number of moment conditions. If None, then it is set equal to the
        number of columns of instruments. Needed to determine the shape of
        the starting weighting matrix.
    k_params : int, optional
        number of parameters. If None, then it is set equal to the number of
        columns of exog.
    missing : str, optional
        Missing value handling of endog, exog and instrument: "none" (the
        default), "drop" or "raise".
    **kwds
        additional variables that are attached to the model, e.g. to be
        used in the moment conditions

    Attributes
    ----------
    results : GMMResults
        The results of the last call to `fit`.
    nmoms : int
        The number of moment conditions.
    k_params : int
        The number of parameters.

    Notes
    -----
    The GMM class only uses the moment conditions and does not use any data
    directly. endog, exog, instrument and kwds in the creation of the class
    instance are only used to store them for access in the moment conditions.
    Which of this are required and how they are used depends on the moment
    conditions of the subclass.

    The default covariance of the parameter estimates assumes optimal
    weights, also after one step (``maxiter=0``); see the
    `has_optimal_weights` option of `fit` and `GMMResults.calc_cov_params`
    for alternatives.

    The covariance uses the numerical derivative of the moment conditions,
    `gradient_momcond`. A subclass can override this method, for example with
    the analytic derivative. This is recommended if a parameter needs a step
    much smaller than 1e-4 and is not the coefficient of a column of `exog`.

    .. versionchanged:: 0.16.0

       The standard errors of models with nonlinear moment conditions are
       corrected for regressors with large values, if the parameters are the
       coefficients of the columns of `exog`. The step size of the numerical
       derivative was too large, see `gradient_momcond`.

    .. versionchanged:: 0.16.0

       Integer and boolean instruments are converted to double. The cross
       products of small integer instruments, such as int8 dummies,
       overflowed, and those of boolean instruments were boolean.

       Complex instruments with a nonzero imaginary part are deprecated and give a
       ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """

    results_class = "GMMResults"
    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("instrument",)

    def __init__(
        self,
        endog,
        exog,
        instrument,
        k_moms=None,
        k_params=None,
        missing="none",
        **kwds,
    ):
        """
        maybe drop and use mixin instead

        TODO: GMM does not really care about the data, just the moment conditions
        """
        instrument = _match_extra_rows(
            type(self).__name__, endog, {"instrument": instrument}, kwargs=kwds
        )["instrument"]
        # from_formula has dropped the rows with missing values from endog and
        # exog, the same rows are dropped from an instrument with all the rows
        dropped = kwds.get("missing_idx")
        if dropped is not None and instrument is not None:
            if np.shape(instrument)[:1] == np.shape(dropped):
                keep = ~np.asarray(dropped)
                if hasattr(instrument, "iloc"):
                    instrument = instrument.iloc[keep]
                else:
                    instrument = np.asarray(instrument)[keep]
        instrument = self._check_inputs(instrument, endog)  # attaches if needed
        super().__init__(endog, exog, missing=missing, instrument=instrument)
        #         self.endog = endog
        #         self.exog = exog
        #         self.instrument = instrument
        # number of observations after missing value handling
        self.nobs = self.endog.shape[0]
        if k_moms is not None:
            self.nmoms = k_moms
        elif instrument is not None:
            self.nmoms = instrument.shape[1]
        else:
            self.nmoms = np.nan

        if k_params is not None:
            self.k_params = k_params
        elif self.exog is not None:
            self.k_params = self.exog.shape[1]
        else:
            self.k_params = np.nan

        self.__dict__.update(kwds)
        if self.instrument is not None:
            # pandas instruments would make the moment conditions pandas
            # objects, with results that depend on the container
            self.instrument = array_like(
                self.instrument,
                "instrument",
                dtype=np.floating,
                mindim=None,
                allow_complex=False,
            )
        self.epsilon_iter = 1e-6

    def _check_inputs(self, instrument, endog):
        if instrument is not None:
            offset = np.asarray(instrument)
            if offset.shape[0] != len(endog):
                raise ValueError("instrument is not the same length as endog")
        return instrument

    def _fix_param_names(self, params):
        # TODO: this is a temporary fix, need
        xnames = self.data.xnames
        if xnames is None:
            # without exog, e.g. GMM(endog, None, None), use generic names
            xnames = []

        if len(params) < len(xnames):
            # cut in front for poisson multiplicative
            self.data.xnames = xnames[-len(params) :]
        elif len(params) > len(xnames):
            # use generic names
            self.data.xnames = [f"p{i:2d}" for i in range(len(params))]

    def set_param_names(self, param_names, k_params=None):
        """set the parameter names in the model

        Parameters
        ----------
        param_names : list[str]
            param_names should have the same length as the number of params
        k_params : None or int
            If k_params is None, then the k_params attribute is used, unless
            it is None.
            If k_params is not None, then it will also set the k_params
            attribute.
        """
        if k_params is not None:
            self.k_params = k_params
        else:
            k_params = self.k_params

        if k_params == len(param_names):
            self.data.xnames = param_names
        else:
            raise ValueError("param_names has the wrong length")

    def fit(
        self,
        start_params=None,
        maxiter=10,
        inv_weights=None,
        weights_method="cov",
        wargs=(),
        has_optimal_weights=True,
        optim_method="bfgs",
        optim_args=None,
    ):
        """
        Estimate parameters using GMM and return GMMResults

        TODO: weight and covariance arguments still need to be made consistent
        with similar options in other models,
        see RegressionResult.get_robustcov_results

        Parameters
        ----------
        start_params : array (optional)
            starting value for parameters for minimization. If None then
            fitstart method is called for the starting values.
        maxiter : int or 'cue'
            Number of iterations in iterated GMM. The onestep estimate can be
            obtained with maxiter=0 or 1. If maxiter is large, then the
            iteration will stop either at maxiter or on convergence of the
            parameters, when the largest absolute change is smaller than the
            model attribute `epsilon_iter`, by default 1e-6. This is checked
            from the fourth iteration on.
            If `maxiter == 'cue'`, the continuously updated GMM is
            calculated which updates the weight matrix during the minimization
            of the GMM objective function. The CUE estimation uses the onestep
            parameters as starting values. The weight matrix is computed with
            `weights_method` and `wargs` at each evaluation of the objective,
            and `optim_method` is one of "bfgs", "nm", "ncg" or "cg".
        inv_weights : None or ndarray
            inverse of the starting weighting matrix. If inv_weights are not
            given then the method `start_weights` is used which depends on
            the subclass, for IV subclasses `inv_weights = z'z` where `z` are
            the instruments, otherwise an identity matrix is used.
        weights_method : {"cov", "hac", "iid", "flatkernel"}, optional
            The estimator of the covariance of the moment conditions, used
            for the weight matrix of the next step and for the covariance of
            the parameter estimates:

            - "cov" (the default): heteroscedasticity robust, the covariance
              of the moment conditions (HC0), optionally with a degrees of
              freedom correction
            - "hac": heteroscedasticity and autocorrelation robust (HAC),
              requires `maxlag` in `wargs`
            - "iid": homoscedastic, for moment conditions ``z * u`` where the
              error ``u`` is independent of the instruments ``z``, IV models
              only
            - "flatkernel": HAC with the truncated (flat) kernel, requires
              `maxlag` in `wargs`

        wargs : dict, optional
            options of `weights_method`

            - "centered" : bool, whether the moment conditions are centered
              on their means, all weights methods. Default is True.
            - "ddof" : int or "k_params", degrees of freedom correction,
              "cov" and "iid" only. The divisor is ``nobs - ddof``.
            - "maxlag" : int, number of lags, "hac" and "flatkernel" only
            - "kernel" : callable, the kernel of "hac", a function of
              `maxlag` that returns the weights of lags 0 to `maxlag`. The
              default is the Bartlett kernel,
              `statsmodels.stats.sandwich_covariance.weights_bartlett`.

        has_optimal_weights : bool, optional
            If True (the default), then the calculation of the covariance
            matrix assumes that we have optimal GMM with :math:`W = S^{-1}`.
            If False, the sandwich covariance with the weight matrix of the
            last step is used. Both are the same in an exactly identified
            model, see `GMMResults.calc_cov_params`.
        optim_method : str, optional
            numerical optimizer, see `fitgmm`. The default is "bfgs".
        optim_args : dict, optional
            keyword arguments for the numerical optimizer. ``disp`` is 1 if
            it is not given.

        Returns
        -------
        results : instance of GMMResults
            this is also attached as attribute results

        Notes
        -----
        By default the covariance of the parameter estimates is
        heteroscedasticity robust and assumes that the weight matrix is
        optimal, also after one step. Stata's default after one step is the
        sandwich covariance, ``has_optimal_weights=False``.

        The same options as for weight matrix also apply to the calculation of
        the estimate of the covariance matrix of the parameter estimates.

        """
        # TODO: add check for correct wargs keys
        #       currently a misspelled key is not detected,
        #       because I'm still adding options

        # bug: where does start come from ???
        start = start_params  # alias for renaming
        if start is None:
            start = self.fitstart()  # TODO: temporary hack

        # copy, the caller's dict is not changed
        optim_args = {} if optim_args is None else dict(optim_args)
        if "disp" not in optim_args:
            optim_args["disp"] = 1

        if maxiter in {0, "cue"}:
            if inv_weights is not None:
                weights = np.linalg.pinv(inv_weights)
            else:
                # let start_weights handle the inv=False for maxiter=0
                weights = self.start_weights(inv=False)

            params = self.fitgmm(
                start, weights=weights, optim_method=optim_method, optim_args=optim_args
            )
        else:
            params, weights = self.fititer(
                start,
                maxiter=maxiter,
                start_invweights=inv_weights,
                weights_method=weights_method,
                wargs=wargs,
                optim_method=optim_method,
                optim_args=optim_args,
            )

        if maxiter == "cue":
            # we have params from maxiter= 0 as starting value
            params = self.fitgmm_cu(
                params,
                optim_method=optim_method,
                optim_args=optim_args,
                weights_method=weights_method,
                wargs=wargs,
            )
            # weight matrix at the CUE estimate
            inv_weights = self.calc_weightmatrix(
                self.momcond(params),
                weights_method=weights_method,
                wargs=wargs,
                params=params,
            )
            weights = np.linalg.pinv(inv_weights)

        # TODO: use Bunch instead ?
        options_other = {
            "weights_method": weights_method,
            "has_optimal_weights": has_optimal_weights,
            "optim_method": optim_method,
        }

        # check that we have the right number of xnames
        self._fix_param_names(params)
        results = _results_class_dict[self.results_class](
            model=self,
            params=params,
            weights=weights,
            wargs=wargs,
            options_other=options_other,
            optim_args=optim_args,
        )

        self.results = results  # FIXME: remove, still keeping it temporarily
        return results

    def fitgmm(self, start, weights=None, optim_method="bfgs", optim_args=None):
        """estimate parameters using GMM

        Parameters
        ----------
        start : array_like
            starting values for minimization
        weights : ndarray, optional
            weighting matrix for moment conditions. If weights is None, then
            ``start_weights(inv=False)`` is used, the identity matrix in
            `GMM` and the inverse of ``instrument.T @ instrument / nobs`` in
            the IV classes.
        optim_method : {"bfgs", "nm", "ncg", "cg", "fmin_l_bfgs_b", "powell", "slsqp"}, optional
            The optimizer from ``scipy.optimize``: ``fmin_bfgs`` (the
            default), ``fmin`` (Nelder-Mead), ``fmin_ncg``, ``fmin_cg``,
            ``fmin_l_bfgs_b``, ``fmin_powell`` or ``fmin_slsqp``. All but
            "nm", "powell" and "slsqp" use the numerical derivative `score`
            of the objective.
        optim_args : dict, optional
            keyword arguments for the numerical optimizer. ``disp`` is not
            passed to ``fmin_l_bfgs_b``.

        Returns
        -------
        paramest : ndarray
            estimated parameters

        Warns
        -----
        ConvergenceWarning
            If the optimizer reports that it did not converge. "ncg",
            "slsqp" and "fmin_l_bfgs_b" can stop before the optimum on a
            badly scaled objective without reporting it, so for them the
            warning is also issued when the largest absolute value of the
            gradient of the objective at the estimate is larger than 1e-5, or
            than the ``pgtol`` entry of `optim_args` for "fmin_l_bfgs_b".

        Notes
        -----
        .. versionchanged:: 0.16.0

           A ConvergenceWarning is issued when the optimizer did not
           converge.
        """
        #        if not fixed is None:  # fixed not defined in this version
        #            raise NotImplementedError

        # TODO: should start_weights only be in `fit`
        if weights is None:
            weights = self.start_weights(inv=False)

        # copy, fprime is added below
        optim_args = {} if optim_args is None else dict(optim_args)

        if optim_method == "nm":
            optimizer = optimize.fmin
        elif optim_method == "bfgs":
            optimizer = optimize.fmin_bfgs
            optim_args["fprime"] = (
                self.score
            )  # lambda params: self.score(params, weights)
        elif optim_method == "ncg":
            optimizer = optimize.fmin_ncg
            optim_args["fprime"] = self.score
        elif optim_method == "cg":
            optimizer = optimize.fmin_cg
            optim_args["fprime"] = self.score
        elif optim_method == "fmin_l_bfgs_b":
            optimizer = optimize.fmin_l_bfgs_b
            optim_args["fprime"] = self.score
        elif optim_method == "powell":
            optimizer = optimize.fmin_powell
        elif optim_method == "slsqp":
            optimizer = optimize.fmin_slsqp
        else:
            raise ValueError("optimizer method not available")

        # TODO: add other optimization options and results
        kwds = dict(optim_args)
        if optim_method == "fmin_l_bfgs_b":
            # fmin_l_bfgs_b returns (x, f, info), and SciPy 1.18 removed its
            # `disp` option (deprecated since SciPy 1.16)
            kwds.pop("disp", None)
            params, _, info = optimizer(
                self.gmmobjective, start, args=(weights,), **kwds
            )
            flag = info["warnflag"]
        else:
            kwds["full_output"] = True
            res = optimizer(self.gmmobjective, start, args=(weights,), **kwds)
            params = res[0]
            flag = res[_OPTIM_FLAG_INDEX[optim_method]]

        _warn_not_converged(
            flag, params, optim_method, optim_args, self.score, (weights,)
        )
        return params

    def fitgmm_cu(
        self,
        start,
        optim_method="bfgs",
        optim_args=None,
        weights_method="cov",
        wargs=(),
    ):
        """estimate parameters using continuously updating GMM

        Parameters
        ----------
        start : array_like
            starting values for minimization
        optim_method : {"bfgs", "nm", "ncg", "cg"}, optional
            The optimizer from ``scipy.optimize``: ``fmin_bfgs`` (the
            default), ``fmin`` (Nelder-Mead), ``fmin_ncg`` or ``fmin_cg``.
            "bfgs" and "ncg" use the numerical derivative `score_cu` of the
            objective.
        optim_args : dict, optional
            keyword arguments for the numerical optimizer.
        weights_method : str, optional
            The method for the weight matrix, see `calc_weightmatrix`. The
            default is "cov".
        wargs : dict, optional
            The options of `weights_method`, see `calc_weightmatrix`.

        Returns
        -------
        paramest : ndarray
            estimated parameters

        Warns
        -----
        ConvergenceWarning
            If the optimizer reports that it did not converge. "ncg" can stop
            before the optimum without reporting it, so for it the warning is
            also issued when the largest absolute value of the gradient of the
            objective at the estimate is larger than 1e-5.

        Notes
        -----
        .. versionchanged:: 0.16.0

           `weights_method` and `wargs` were added, "ncg" and "cg" work, and
           `optim_args` is not changed.

        .. versionchanged:: 0.16.0

           A ConvergenceWarning is issued when the optimizer did not
           converge.
        """
        #        if not fixed is None:  # fixed not defined in this version
        #            raise NotImplementedError

        # copy, fprime is added below
        optim_args = {} if optim_args is None else dict(optim_args)

        def score_cu(params, weights_method, wargs):
            # the optimizers pass args positionally, after params
            return self.score_cu(params, weights_method=weights_method, wargs=wargs)

        if optim_method == "nm":
            optimizer = optimize.fmin
        elif optim_method == "bfgs":
            optimizer = optimize.fmin_bfgs
            optim_args["fprime"] = score_cu
        elif optim_method == "ncg":
            optimizer = optimize.fmin_ncg
            optim_args["fprime"] = score_cu
        elif optim_method == "cg":
            optimizer = optimize.fmin_cg
        else:
            raise ValueError("optimizer method not available")

        # TODO: add other optimization options and results
        kwds = dict(optim_args, full_output=True)
        args = (weights_method, wargs)
        res = optimizer(self.gmmobjective_cu, start, args=args, **kwds)
        params = res[0]
        flag = res[_OPTIM_FLAG_INDEX[optim_method]]
        _warn_not_converged(flag, params, optim_method, optim_args, score_cu, args)
        return params

    def start_weights(self, inv=True):
        """Create identity matrix for starting weights"""
        return np.eye(self.nmoms)

    def gmmobjective(self, params, weights):
        """
        objective function for GMM minimization

        Parameters
        ----------
        params : ndarray
            parameter values at which objective is evaluated
        weights : ndarray
            weighting matrix

        Returns
        -------
        jval : float
            value of objective function

        """
        moms = self.momcond_mean(params)
        return np.dot(np.dot(moms, weights), moms)
        # moms = self.momcond(params)
        # return np.dot(np.dot(moms.mean(0),weights), moms.mean(0))

    def gmmobjective_cu(self, params, weights_method="cov", wargs=()):
        """
        objective function for continuously updating  GMM minimization

        Parameters
        ----------
        params : ndarray
            parameter values at which objective is evaluated
        weights_method : str, optional
            The method for the weight matrix, see `fit` for the options. The
            default is "cov".
        wargs : dict, optional
            options of `weights_method`, see `fit`.

        Returns
        -------
        jval : float
            value of objective function

        """
        moms = self.momcond(params)
        inv_weights = self.calc_weightmatrix(
            moms, weights_method=weights_method, wargs=wargs, params=params
        )
        weights = np.linalg.pinv(inv_weights)
        return np.dot(np.dot(moms.mean(0), weights), moms.mean(0))

    def fititer(
        self,
        start,
        maxiter=2,
        start_invweights=None,
        weights_method="cov",
        wargs=(),
        optim_method="bfgs",
        optim_args=None,
    ):
        """iterative estimation with updating of optimal weighting matrix

        stopping criteria are maxiter or change in parameter estimate less
        than self.epsilon_iter, with default 1e-6.

        Parameters
        ----------
        start : ndarray
            starting value for parameters
        maxiter : int
            maximum number of iterations
        start_invweights : array (nmoms, nmoms), optional
            initial inverse weighting matrix; if None, then
            ``start_weights(inv=True)`` is used, the identity matrix in
            `GMM`, ``instrument.T @ instrument / nobs`` in the IV classes.
        weights_method : str, optional
            method to use to estimate the optimal weighting matrix, see
            `fit` for the options. The default is "cov".
        wargs : dict, optional
            options of `weights_method`, see `fit`.
        optim_method : str, optional
            numerical optimization method used in `fitgmm` for each
            iteration. The default is "bfgs".
        optim_args : dict, optional
            keyword arguments for the numerical optimizer.

        Returns
        -------
        params : ndarray
            estimated parameters
        weights : ndarray
            the weighting matrix of the last iteration, with which `params`
            were estimated: the inverse of `start_invweights` after one
            iteration, otherwise the inverse of the covariance of the moment
            conditions at the estimate of the previous iteration.
        """
        self.history = []
        momcond = self.momcond

        if start_invweights is None:
            w = self.start_weights(inv=True)
        else:
            w = start_invweights

        # call fitgmm function
        # args = (self.endog, self.exog, self.instrument)
        # args is not used in the method version
        winv_new = w
        for it in range(maxiter):
            winv = winv_new
            w = np.linalg.pinv(winv)
            # this is still calling function not method
            #            resgmm = fitgmm(momcond, (), start, weights=winv, fixed=None,
            #                            weightsoptimal=False)
            resgmm = self.fitgmm(
                start, weights=w, optim_method=optim_method, optim_args=optim_args
            )

            moms = momcond(resgmm)
            # the following is S = cov_moments
            winv_new = self.calc_weightmatrix(
                moms, weights_method=weights_method, wargs=wargs, params=resgmm
            )

            if it > 2 and _maxabs(resgmm - start) < self.epsilon_iter:
                # check rule for early stopping
                # TODO: set has_optimal_weights = True
                break

            start = resgmm
        return resgmm, w

    def calc_weightmatrix(self, moms, weights_method="cov", wargs=(), params=None):
        """
        calculate omega or the weighting matrix

        Parameters
        ----------
        moms : ndarray
            moment conditions (nobs x nmoms) for all observations evaluated at
            a parameter value
        weights_method : str, optional
            The estimator of the covariance of the moment conditions, see
            `fit` for the options. The default, "cov", is the covariance of
            the moment conditions.
        wargs : dict, optional
            options of `weights_method`, see `fit`: "centered", "ddof",
            "maxlag" and "kernel".
        params : ndarray, optional
            parameter values at which the moment conditions were evaluated.
            Required for `weights_method='iid'` where the error term needs
            to be recomputed.

        Returns
        -------
        w : array (nmoms, nmoms)
            estimate for the weighting matrix or covariance of the moment
            condition


        Notes
        -----
        With ``centered=True`` in ``wargs``, the default, each moment
        condition is centered on its own mean before the weight matrix is
        computed.

        .. versionchanged:: 0.16.0

           Each moment condition is centered on its own mean. Before, the
           mean of all moment conditions together was subtracted, so that
           the default weight matrix, the parameter estimates after the
           first step and the standard errors were wrong.

        .. versionchanged:: 0.16.0

           ``weights_method="flatkernel"`` adds each lagged autocovariance
           and its transpose. Before, the transpose was missing, and the
           weight matrix was not symmetric.

        References
        ----------
        Greene
        Hansen, Bruce

        """
        nobs, k_moms = moms.shape
        centered = not ("centered" in wargs and not wargs["centered"])
        if not centered:
            # caller does not want centered moment conditions
            moms_ = moms
        else:
            moms_ = moms - moms.mean(axis=0)

        # TODO: store this outside to avoid doing this inside optimization loop
        # TODO: subclasses need to be able to add weights_methods, and remove
        #       IVGMM can have homoscedastic (OLS),
        #       some options will not make sense in some cases
        #       possible add all here and allow subclasses to define a list
        # TODO: should other weights_methods also have `ddof`
        if weights_method == "cov":
            w = np.dot(moms_.T, moms_)
            if "ddof" in wargs:
                # caller requests degrees of freedom correction
                if wargs["ddof"] == "k_params":
                    w /= nobs - self.k_params
                else:
                    w /= nobs - wargs["ddof"]
            else:
                # default: divide by nobs
                w /= nobs

        elif weights_method == "flatkernel":
            # uniform cut-off window
            # This was a trial version, can use HAC with flatkernel
            if "maxlag" not in wargs:
                raise ValueError("flatkernel requires maxlag")

            maxlag = wargs["maxlag"]
            h = np.ones(maxlag + 1)
            w = np.dot(moms_.T, moms_) / nobs
            for i in range(1, maxlag + 1):
                # autocovariance at lag i and its transpose
                cov_lag = np.dot(moms_[i:].T, moms_[:-i]) / (nobs - i)
                w += h[i] * (cov_lag + cov_lag.T)

        elif weights_method == "hac":
            if "maxlag" not in wargs:
                raise ValueError("hac requires maxlag")
            maxlag = wargs["maxlag"]
            # wargs of the caller are not changed
            weights_func = wargs.get("kernel", smcov.weights_bartlett)

            w = smcov.S_hac_simple(moms_, nlags=maxlag, weights_func=weights_func)
            w /= nobs  # (nobs - self.k_params)

        elif weights_method == "iid":
            # only when we have instruments and residual mom = Z * u
            u = self.get_error(params)

            if centered:
                # Note: I'm not centering instruments,
                #    should not we always center u? Ok, with centered as default
                u -= u.mean(0)  # demean inplace, we do not need original u

            instrument = self.instrument
            w = np.dot(instrument.T, instrument).dot(np.dot(u.T, u)) / nobs
            if "ddof" in wargs:
                # caller requests degrees of freedom correction
                if wargs["ddof"] == "k_params":
                    w /= nobs - self.k_params
                else:
                    # assume ddof is a number
                    w /= nobs - wargs["ddof"]
            else:
                # default: divide by nobs
                w /= nobs

        else:
            raise ValueError("weight method not available")

        return w

    def momcond_mean(self, params):
        """
        mean of moment conditions,

        """

        momcond = self.momcond(params)
        self.nobs_moms, self.k_moms = momcond.shape
        return momcond.mean(0)

    def _gradient_step(self, params):
        """Step sizes of the numerical derivative in `gradient_momcond`"""
        step = 1e-4
        exog = self.exog
        params = np.abs(np.asarray(params))
        if exog is None or exog.ndim != 2 or exog.shape[1] != params.shape[0]:
            return step
        # If the parameters are coefficients, a step of 1e-4 / exog_max changes
        # the linear predictor by 1e-4 in any units of exog. The change needs
        # to be larger if the linear predictor is large, so that it is not lost
        # in rounding. This also applies to parameters that are not
        # coefficients of exog. The step is never larger than 1e-4.
        exog_max = np.abs(exog).max(axis=0)
        linpred_max = np.max(params * exog_max)
        return step * np.minimum(1, np.maximum(1, step * linpred_max) / exog_max)

    def gradient_momcond(self, params, epsilon=None, centered=True):
        """gradient of moment conditions

        Parameters
        ----------
        params : ndarray
            parameter at which the moment conditions are evaluated
        epsilon : float or ndarray, optional
            stepsize for finite difference calculation, one for all parameters
            or one for each parameter. The default is 1e-4. If `exog` has one
            column for each parameter, then the default is smaller for the
            parameters of columns with values larger than 1.

            .. versionchanged:: 0.16.0

               The default was 1e-4 for all parameters.
        centered : bool, optional
            This refers to the finite difference calculation. If `centered`
            is true, then the centered finite difference calculation is
            used. Otherwise the one-sided forward differences are used.

        Returns
        -------
        ndarray
            The derivative of the mean of the moment conditions with respect
            to the parameters, (k_moms, k_params). It is used for the
            covariance of the parameter estimates.
        """

        momcond = self.momcond_mean
        if epsilon is None:
            epsilon = self._gradient_step(params)

        # TODO: approx_fprime has centered keyword
        if centered:
            gradmoms = (
                approx_fprime(params, momcond, epsilon=epsilon)
                + approx_fprime(params, momcond, epsilon=-epsilon)
            ) / 2
        else:
            gradmoms = approx_fprime(params, momcond, epsilon=epsilon)

        return gradmoms

    def score(self, params, weights, epsilon=None, centered=True):
        """
        Numerical derivative of the GMM objective

        Parameters
        ----------
        params : ndarray
            parameter values at which the derivative is evaluated
        weights : ndarray
            The weight matrix of the objective, (k_moms, k_moms).
        epsilon : float or array_like, optional
            The step size of the finite differences, one for all parameters
            or one for each parameter.
        centered : bool, optional
            Whether to use central (the default) or forward differences.

        Returns
        -------
        ndarray
            The derivative of `gmmobjective` at `params`, (k_params,).

        Notes
        -----
        .. versionchanged:: 0.16.0

           With one parameter, the derivative has shape (1,). Before, it had
           shape (1, 1), and `fit` failed with the optimizers that use it.
        """
        deriv = approx_fprime(
            params,
            self.gmmobjective,
            args=(weights,),
            centered=centered,
            epsilon=epsilon,
        )
        # approx_fprime returns a (1, 1) array for one parameter; the
        # optimizers need a 1-dim gradient
        return deriv.ravel()

    def score_cu(
        self, params, epsilon=None, centered=True, weights_method="cov", wargs=()
    ):
        """
        Numerical derivative of the continuously updating GMM objective

        Parameters
        ----------
        params : ndarray
            parameter values at which the derivative is evaluated
        epsilon : float, optional
            The step size of the finite differences.
        centered : bool, optional
            Whether to use central (the default) or forward differences.
        weights_method : str, optional
            The method for the weight matrix, see `calc_weightmatrix`.
        wargs : dict, optional
            The options of `weights_method`, see `calc_weightmatrix`.

        Returns
        -------
        ndarray
            The derivative of `gmmobjective_cu` at `params`, (k_params,).

        Notes
        -----
        .. versionchanged:: 0.16.0

           `weights_method` and `wargs` were added, after `centered`.

        .. versionchanged:: 0.16.0

           With one parameter, the derivative has shape (1,). Before, it had
           shape (1, 1), and `fit` with ``maxiter="cue"`` failed with the
           optimizers that use it.
        """
        deriv = approx_fprime(
            params,
            self.gmmobjective_cu,
            args=(weights_method, wargs),
            centered=centered,
            epsilon=epsilon,
        )
        # approx_fprime returns a (1, 1) array for one parameter; the
        # optimizers need a 1-dim gradient
        return deriv.ravel()


# TODO: wrong superclass, I want tvalues, ... right now
class GMMResults(LikelihoodModelResults):
    """
    Results of GMM estimation

    Attributes
    ----------
    params : ndarray
        The parameter estimates.
    weights : ndarray
        The weight matrix of the last estimation step.
    wargs : dict
        The options of the weight matrix used in `fit`.
    options_other : dict
        Other options used in `fit`: "weights_method",
        "has_optimal_weights" and "optim_method".
    q : float
        The GMM objective function at the estimate.
    jval : float
        Hansen's J statistic, ``nobs * q``.
    """

    use_t = False

    def __init__(self, *args, **kwds):
        self.__dict__.update(kwds)

        self.nobs = self.model.nobs
        self.df_resid = np.inf
        # Does not call Results.__init__, so set these directly; needed for
        # remove_data() to work (it assumes both attributes exist).
        self._data_attr = []
        self._data_in_cache = ["fittedvalues", "resid", "wresid"]

        self.cov_params_default = self._cov_params()

    @cache_readonly
    def q(self):
        """Objective function at params"""
        return self.model.gmmobjective(self.params, self.weights)

    @cache_readonly
    def jval(self):
        """Hansen's J statistic, nobs times the objective function"""
        return self.q * self.model.nobs_moms

    def _cov_params(self, **kwds):
        # set defaults based on fit arguments
        if "wargs" not in kwds:
            # Note: we do not check the keys in wargs, use either all or nothing
            kwds["wargs"] = self.wargs
        if "weights_method" not in kwds:
            kwds["weights_method"] = self.options_other["weights_method"]
        if "has_optimal_weights" not in kwds:
            kwds["has_optimal_weights"] = self.options_other["has_optimal_weights"]

        gradmoms = self.model.gradient_momcond(self.params)
        moms = self.model.momcond(self.params)
        covparams = self.calc_cov_params(moms, gradmoms, **kwds)

        return covparams

    def calc_cov_params(
        self,
        moms,
        gradmoms,
        weights=None,
        use_weights=False,
        has_optimal_weights=True,
        weights_method="cov",
        wargs=(),
    ):
        """calculate covariance of parameter estimates

        Parameters
        ----------
        moms : ndarray
            The moment conditions, (nobs, k_moms), at the parameter
            estimates.
        gradmoms : ndarray
            The derivative of the mean of the moment conditions with respect
            to the parameters, (k_moms, k_params).
        weights : ndarray, optional
            The weight matrix, (k_moms, k_moms). The default is the weight
            matrix `weights` of the results, used in the last estimation
            step.
        use_weights : bool, optional
            If True, the inverse of `weights` is used as the covariance of
            the moment conditions. If False (the default), the covariance
            of the moment conditions is computed with `weights_method` and
            `wargs` at the parameter estimates.
        has_optimal_weights : bool, optional
            If True (the default), the weight matrix is assumed to be the
            inverse of the covariance of the moment conditions, and the
            covariance of the parameters is ``inv(G' S^-1 G) / nobs``, where
            ``G`` is `gradmoms` and ``S`` the covariance of the moment
            conditions. If False, the sandwich ``inv(G' W G) G' W S W G
            inv(G' W G) / nobs`` with the weight matrix ``W`` is used.
            In an exactly identified model, with as many moment conditions
            as parameters, both are ``inv(G) S inv(G)' / nobs``, which is
            used whatever the value of `has_optimal_weights`.
        weights_method : str, optional
            The method for the covariance of the moment conditions, see
            `GMM.calc_weightmatrix`.
        wargs : dict, optional
            The options of `weights_method`, see `GMM.calc_weightmatrix`.

        Returns
        -------
        ndarray
            The covariance of the parameter estimates.

        Notes
        -----
        .. versionchanged:: 0.16.0

           With ``use_weights=True``, the inverse of the weight matrix is the
           covariance of the moment conditions. Before, the weight matrix
           itself was used, which gave wrong standard errors.

        .. versionchanged:: 0.16.0

           An exactly identified model uses ``inv(G) S inv(G)' / nobs``,
           which does not invert ``S``. Before, ``S`` was inverted, which
           raised an error or gave NaN or wrong standard errors when ``S`` is
           singular, for example in the ``ra`` and ``ipw_ra`` methods of
           `statsmodels.treatment.treatment_effects.TreatmentEffect` when the
           outcome model has at most one explanatory variable besides the
           constant.
        """

        nobs = moms.shape[0]

        if weights is None:
            # omegahat = self.model.calc_weightmatrix(moms, method=method, wargs=wargs)
            # has_optimal_weights = True
            # add other options, Barzen, ...  longrun var estimators
            weights = self.weights
        else:
            pass

        if use_weights:
            # the weight matrix is the inverse of the covariance of moments
            omegahat = np.linalg.pinv(weights)
        else:
            omegahat = self.model.calc_weightmatrix(
                moms, weights_method=weights_method, wargs=wargs, params=self.params
            )

        if gradmoms.shape[0] == gradmoms.shape[1]:
            # exactly identified: the covariance does not depend on the
            # weights, inv(G) S inv(G)', which does not need the inverse of
            # S, so it also holds when S is singular
            a = np.linalg.solve(gradmoms, omegahat)
            cov = np.linalg.solve(gradmoms, a.T).T
        elif has_optimal_weights:
            # TOD0 make has_optimal_weights depend on convergence or iter >2
            cov = np.linalg.inv(
                np.dot(gradmoms.T, np.dot(np.linalg.inv(omegahat), gradmoms))
            )
        else:
            gw = np.dot(gradmoms.T, weights)
            gwginv = np.linalg.inv(np.dot(gw, gradmoms))
            cov = np.dot(np.dot(gwginv, np.dot(np.dot(gw, omegahat), gw.T)), gwginv)
            # cov /= nobs

        return cov / nobs

    @property
    def bse_(self):
        """standard error of the parameter estimates"""
        return self.get_bse()

    def get_bse(self, **kwds):
        """standard error of the parameter estimates with options

        Parameters
        ----------
        **kwds
            Options for the covariance of the parameter estimates:
            `weights`, `use_weights`, `has_optimal_weights`,
            `weights_method` and `wargs`, see `calc_cov_params`. Options
            that are not given are those used in `fit`.

        Returns
        -------
        bse : ndarray
            estimated standard error of parameter estimates

        Notes
        -----
        .. versionchanged:: 0.16.0

           The options are used. Before, any option raised a TypeError.
        """
        return np.sqrt(np.diag(self._cov_params(**kwds)))

    @_returns_python_scalars
    def jtest(self):
        """overidentification test

        Hansen's J test that the moment conditions hold, with the weight
        matrix of the estimate.

        Returns
        -------
        jstat : float
            The J statistic, `jval`.
        pvalue : float
            The p-value of the chi-square distribution with ``df`` degrees of
            freedom.
        df : int
            The number of moment conditions minus the number of parameters.
        """

        jstat = self.jval
        nparams = self.params.size  # self.nparams
        df = self.model.nmoms - nparams
        return jstat, stats.chi2.sf(jstat, df), df

    @_returns_python_scalars
    def compare_j(self, other):
        """overidentification test for comparing two nested gmm estimates

        This assumes that some moment restrictions have been dropped in one
        of the GMM estimates relative to the other.

        We are comparing two separately estimated models, that use different
        weighting matrices. It is not guaranteed that the resulting
        difference is positive.

        Parameters
        ----------
        other : GMMResults
            The results of the model with a subset (or superset) of the
            moment conditions of this model.

        Returns
        -------
        jdiff : float
            The difference of the J statistics of the larger and the smaller
            model.
        pvalue : float
            The p-value of the chi-square distribution with ``df`` degrees of
            freedom.
        df : int
            The difference of the number of moment conditions.
        """
        jstat1 = self.jval
        k_moms1 = self.model.nmoms
        jstat2 = other.jval
        k_moms2 = other.model.nmoms
        jdiff = jstat1 - jstat2
        df = k_moms1 - k_moms2
        if df < 0:
            # possible nested in other way
            # flip sign instead of absolute
            df = -df
            jdiff = -jdiff
        return jdiff, stats.chi2.sf(jdiff, df), df

    def summary(self, yname=None, xname=None, title=None, alpha=0.05):
        """Summarize the Regression Results

        Parameters
        ----------
        yname : str, optional
            Default is `y`
        xname : list[str], optional
            Default is `var_##` for ## in p the number of regressors
        title : str, optional
            Title for the top table. If not None, then this replaces the
            default title
        alpha : float
            significance level for the confidence intervals

        Returns
        -------
        smry : Summary instance
            this holds the summary tables and text, which can be printed or
            converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary : class to hold summary
            results
        """
        # TODO: add a summary text for options that have been used

        jvalue, jpvalue, jdf = self.jtest()

        top_left = [
            ("Dep. Variable:", None),
            ("Model:", None),
            ("Method:", ["GMM"]),
            ("Date:", None),
            ("Time:", None),
            ("No. Observations:", None),
            # ('Df Residuals:', None), #[self.df_resid]), # TODO: spelling
            # ('Df Model:', None), #[self.df_model])
        ]

        top_right = [  # ('R-squared:', ["%#8.3f" % self.rsquared]),
            # ('Adj. R-squared:', ["%#8.3f" % self.rsquared_adj]),
            ("Hansen J:", [f"{jvalue:#8.4g}"]),
            ("Prob (Hansen J):", [f"{jpvalue:#6.3g}"]),
            # ('F-statistic:', ["%#8.4g" % self.fvalue] ),
            # ('Prob (F-statistic):', ["%#6.3g" % self.f_pvalue]),
            # ('Log-Likelihood:', None), #["%#6.4g" % self.llf]),
            # ('AIC:', ["%#8.4g" % self.aic]),
            # ('BIC:', ["%#8.4g" % self.bic])
        ]

        if title is None:
            title = self.model.__class__.__name__ + " " + "Results"

        # create summary table instance
        from statsmodels.iolib.summary import Summary

        smry = Summary()
        smry.add_table_2cols(
            self,
            gleft=top_left,
            gright=top_right,
            yname=yname,
            title=title,
        )
        smry.add_table_params(
            self, yname=yname, xname=xname, alpha=alpha, use_t=self.use_t
        )

        return smry


# results classes by the name in the results_class attribute of the models;
# statsmodels.regression.gmm adds IVGMMResults
_results_class_dict = {"GMMResults": GMMResults}
