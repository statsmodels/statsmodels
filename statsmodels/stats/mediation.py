"""
Mediation analysis

Implements algorithm 1 ('parametric inference') and algorithm 2
('nonparametric inference') from:

Imai, Keele, Tingley (2010).  A general approach to causal mediation
analysis. Psychological Methods 15:4, 309-334.

http://imai.princeton.edu/research/files/BaronKenny.pdf

The algorithms are described on page 317 of the paper.

In the case of linear models with no interactions involving the
mediator, the results should be similar or identical to the earlier
Baron-Kenny approach.
"""

import inspect

import numpy as np
import pandas as pd
from scipy import sparse

from statsmodels.graphics.utils import maybe_name_or_idx
from statsmodels.regression.mixed_linear_model import VCSpec
from statsmodels.tools.rng_qrng import check_random_state


def _resample_exog_vc(model, rows):
    """
    Variance components of a MixedLM for the resampled rows

    The design matrices are split by group, with the rows of a group in the
    order of the data.
    """
    exog_vc = model.exog_vc
    groups = np.asarray(model.groups)[rows]
    position = np.empty(len(groups), dtype=int)
    for ix in model.row_indices.values():
        position[ix] = np.arange(len(ix))
    drawn = [position[rows[groups == group]] for group in model.group_labels]
    # a group without any resampled row is not part of the new model
    keep = [i for i, ix in enumerate(drawn) if len(ix) > 0]
    mats = [
        [(m[i].tocsr() if sparse.issparse(m[i]) else m[i])[drawn[i]] for i in keep]
        for m in exog_vc.mats
    ]
    colnames = [[names[i] for i in keep] for names in exog_vc.colnames]
    return VCSpec(exog_vc.names, colnames, mats)


def _data_column(key, models, what, *, in_any=False):
    """
    The column of the data of the formula models that `key` selects

    The design of a formula model is built again from its data with new values
    in this column.

    Parameters
    ----------
    key : str, int or pair of int
        A name, a position, or the positions in the models of `models`.
    models : tuple of Model
        The models that use the variable, the outcome model first.
    what : str
        The kind of variable, for the error message.
    in_any : bool, optional
        Whether it is enough that one of the models has the column.

    Returns
    -------
    object
        The column name, or `key` if no model in `models` has a formula.
    """
    formula = [(i, m) for i, m in enumerate(models) if hasattr(m, "formula")]
    if not formula:
        return key
    if isinstance(key, str):
        names = {key}
    else:
        names = {
            maybe_name_or_idx(key[i] if np.iterable(key) else key, m)[0]
            for i, m in formula
        }
    if len(names) > 1:
        raise ValueError(
            f"the positions {key} of the {what} select different variables in "
            f"the two models, {sorted(names)}"
        )
    name = names.pop()
    found = [name in m.data.frame.columns for _, m in formula]
    if not (any(found) if in_any else all(found)):
        raise ValueError(
            f"{what} {name!r} is not a column of the data of the formula model. "
            "Its values are set in the data and the formula is applied again, "
            "which is not possible for a term such as np.log(x) or C(x)[T.1]. "
            "Add the variable to the data as a column."
        )
    return name


class Mediation:
    """
    Conduct a mediation analysis

    Parameters
    ----------
    outcome_model : statsmodels model
        Regression model for the outcome.  Predictor variables include
        the treatment/exposure, the mediator, and any other variables
        of interest.
    mediator_model : statsmodels model
        Regression model for the mediator variable.  Predictor
        variables include the treatment/exposure and any other
        variables of interest.
    exposure : str or sequence of int
        The name or column position of the treatment/exposure
        variable.  Positions are given as a pair of integers, a tuple
        or a list ``(i, j)``.  If positions are given, the first integer is the
        column position of the exposure variable in the outcome model
        and the second integer is the position of the exposure variable
        in the mediator model.  If a string is given, it must be the name
        of the exposure variable in both regression models.

        For a model with a formula, the exposure, the mediator and the
        moderators must be columns of the data of the model, since the formula
        is applied again to the data with new values.

        .. versionchanged:: 0.16.0

           With formula models, a variable that is not a column of the data
           raises ``ValueError`` and positions select the column. Before, a new
           column was added to the data, so that the effects were zero or the
           moderator was ignored.
    mediator : {None, str, int}, optional
        The name or column position of the mediator variable in the
        outcome regression model.  If None, infer the name from the
        mediator model formula (if present).
    moderators : dict, optional
        Map from variable names or index positions to values of
        moderator variables that are held fixed when calculating
        mediation effects.  If the keys are index position they must
        be tuples `(i, j)` where `i` is the index in the outcome model
        and `j` is the index in the mediator model.  Otherwise the
        keys must be variable names.
    outcome_fit_kwargs : dict-like, optional
        Keyword arguments to use when fitting the outcome model.
    mediator_fit_kwargs : dict-like, optional
        Keyword arguments to use when fitting the mediator model.
    outcome_predict_kwargs : dict-like, optional
        Keyword arguments to use when calling predict on the outcome
        model.

    Notes
    -----
    The mediator model class must implement ``get_distribution``. The scale
    of the fitted mediator model is passed to it if it has a ``scale``
    parameter, so that discrete models such as Logit and Poisson can be used.

    Examples
    --------
    A basic mediation analysis using formulas:

    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> import statsmodels.genmod.families.links as links
    >>> from statsmodels.stats.mediation import Mediation
    >>> data = sm.datasets.get_rdataset("framing", "mediation").data
    >>> rng = np.random.default_rng(12345)
    >>> probit = links.Probit()
    >>> outcome_model = sm.GLM.from_formula("cong_mesg ~ emo + treat + age + educ + gender + income",
    ...                                     data, family=sm.families.Binomial(link=probit))
    >>> mediator_model = sm.OLS.from_formula("emo ~ treat + age + educ + gender + income", data)
    >>> med = Mediation(outcome_model, mediator_model, "treat", "emo").fit(
    ...     n_rep=50, rng=rng)
    >>> summary = med.summary()

    The examples use few replications to run quickly; the default is 1000.

    A basic mediation analysis without formulas.  This may be slightly
    faster than the approach using formulas.  If there are any
    interactions involving the treatment or mediator variables this
    approach will not work, you must use formulas.

    >>> import patsy
    >>> outcome = np.asarray(data["cong_mesg"])
    >>> outcome_exog = patsy.dmatrix("emo + treat + age + educ + gender + income", data,
    ...                              return_type='dataframe')
    >>> probit = sm.families.links.Probit()
    >>> outcome_model = sm.GLM(outcome, outcome_exog, family=sm.families.Binomial(link=probit))
    >>> mediator = np.asarray(data["emo"])
    >>> mediator_exog = patsy.dmatrix("treat + age + educ + gender + income", data,
    ...                               return_type='dataframe')
    >>> mediator_model = sm.OLS(mediator, mediator_exog)
    >>> tx_pos = [outcome_exog.columns.tolist().index("treat"),
    ...           mediator_exog.columns.tolist().index("treat")]
    >>> med_pos = outcome_exog.columns.tolist().index("emo")
    >>> med = Mediation(outcome_model, mediator_model, tx_pos, med_pos).fit(
    ...     n_rep=50, rng=rng)
    >>> summary = med.summary()

    A moderated mediation analysis.  The mediation effect is computed
    for people of age 20.

    >>> fml = "cong_mesg ~ emo + treat*age + emo*age + educ + gender + income"
    >>> outcome_model = sm.GLM.from_formula(fml, data,
    ...                                      family=sm.families.Binomial())
    >>> mediator_model = sm.OLS.from_formula("emo ~ treat*age + educ + gender + income", data)
    >>> moderators = {"age" : 20}
    >>> med = Mediation(outcome_model, mediator_model, "treat", "emo",
    ...                 moderators=moderators).fit(n_rep=50, rng=rng)

    References
    ----------
    Imai, Keele, Tingley (2010).  A general approach to causal mediation
    analysis. Psychological Methods 15:4, 309-334.
    http://imai.princeton.edu/research/files/BaronKenny.pdf

    Tingley, Yamamoto, Hirose, Keele, Imai (2014).  mediation : R
    package for causal mediation analysis.  Journal of Statistical
    Software 59:5.  http://www.jstatsoft.org/v59/i05/paper
    """

    def __init__(
        self,
        outcome_model,
        mediator_model,
        exposure,
        mediator=None,
        moderators=None,
        outcome_fit_kwargs=None,
        mediator_fit_kwargs=None,
        outcome_predict_kwargs=None,
    ):

        self.outcome_model = outcome_model
        self.mediator_model = mediator_model
        self.exposure = exposure
        self.moderators = moderators if moderators is not None else {}

        if mediator is None:
            self.mediator = self._guess_endog_name(mediator_model, "mediator")
        else:
            self.mediator = mediator

        self._outcome_fit_kwargs = (
            outcome_fit_kwargs if outcome_fit_kwargs is not None else {}
        )
        self._mediator_fit_kwargs = (
            mediator_fit_kwargs if mediator_fit_kwargs is not None else {}
        )
        self._outcome_predict_kwargs = (
            outcome_predict_kwargs if outcome_predict_kwargs is not None else {}
        )

        # We will be changing these so need to copy.
        self._outcome_exog = outcome_model.exog.copy()
        self._mediator_exog = mediator_model.exog.copy()

        # Position of the exposure variable in the mediator model.
        self._exp_pos_mediator = self._variable_pos("exposure", "mediator")

        # Position of the exposure variable in the outcome model.
        self._exp_pos_outcome = self._variable_pos("exposure", "outcome")

        # Position of the mediator variable in the outcome model.
        self._med_pos_outcome = self._variable_pos("mediator", "outcome")

        # Formula models use the names of the columns of their data
        both = (outcome_model, mediator_model)
        self.exposure = _data_column(self.exposure, both, "exposure")
        self.mediator = _data_column(self.mediator, both[:1], "mediator")
        self.moderators = {
            _data_column(key, both, "moderator", in_any=True): value
            for key, value in self.moderators.items()
        }

        # Populated by `fit`; declared here so they exist (as None) even
        # before `fit` has been called.
        self.indirect_effects = None
        self.direct_effects = None

    def _variable_pos(self, var, model):
        if model == "mediator":
            mod = self.mediator_model
        else:
            mod = self.outcome_model

        if var == "mediator":
            return maybe_name_or_idx(self.mediator, mod)[1]

        exp = self.exposure
        exp_is_2 = (len(exp) == 2) and not isinstance(exp, str)

        if exp_is_2:
            if model == "outcome":
                return exp[0]
            else:  # model == "mediator"
                return exp[1]
        else:
            return maybe_name_or_idx(exp, mod)[1]

    def _guess_endog_name(self, model, typ):
        if hasattr(model, "formula"):
            return model.formula.split("~")[0].strip()
        else:
            raise ValueError(f"cannot infer {typ} name without formula")

    def _simulate_params(self, result, rng):
        """
        Simulate model parameters from fitted sampling distribution

        Parameters
        ----------
        result : Results
            The fitted model results instance whose parameter sampling
            distribution is used.
        rng : RandomState or Generator
            Random number generator used to draw the simulated
            parameters.

        Returns
        -------
        ndarray
            A draw of model parameters from the multivariate normal
            approximation to the sampling distribution.
        """
        mn = result.params
        cov = result.cov_params()
        return rng.multivariate_normal(mn, cov)

    def _get_mediator_exog(self, exposure):
        """
        Return the mediator exog matrix with exposure set to the given
        value.  Set values of moderated variables as needed.

        Parameters
        ----------
        exposure : array_like
            The value of the exposure variable to substitute into the
            mediator model's exog matrix.

        Returns
        -------
        ndarray
            The mediator model exog matrix with the exposure column set
            to `exposure` and moderator values fixed.
        """
        mediator_exog = self._mediator_exog
        if not hasattr(self.mediator_model, "formula"):
            mediator_exog[:, self._exp_pos_mediator] = exposure
            for ix in self.moderators:
                v = self.moderators[ix]
                mediator_exog[:, ix[1]] = v
        else:
            # Need to regenerate the model exog
            df = self.mediator_model.data.frame.copy()
            df[self.exposure] = exposure
            for vname in self.moderators:
                v = self.moderators[vname]
                df.loc[:, vname] = v
            klass = self.mediator_model.__class__
            init_kwargs = self.mediator_model._get_init_kwds()
            model = klass.from_formula(data=df, **init_kwargs)
            mediator_exog = model.exog

        return mediator_exog

    def _get_outcome_exog(self, exposure, mediator):
        """
        Return the exog design matrix with mediator and exposure set to
        the given values.  Set values of moderated variables as
        needed.

        Parameters
        ----------
        exposure : array_like
            The value of the exposure variable to substitute into the
            outcome model's exog matrix.
        mediator : array_like
            The value of the mediator variable to substitute into the
            outcome model's exog matrix.

        Returns
        -------
        ndarray
            The outcome model exog matrix with the exposure and
            mediator columns set to the given values and moderator
            values fixed.
        """
        outcome_exog = self._outcome_exog
        if not hasattr(self.outcome_model, "formula"):
            outcome_exog[:, self._med_pos_outcome] = mediator
            outcome_exog[:, self._exp_pos_outcome] = exposure
            for ix in self.moderators:
                v = self.moderators[ix]
                outcome_exog[:, ix[0]] = v
        else:
            # Need to regenerate the model exog
            df = self.outcome_model.data.frame.copy()
            df[self.exposure] = exposure
            df[self.mediator] = mediator
            for vname in self.moderators:
                v = self.moderators[vname]
                df[vname] = v
            klass = self.outcome_model.__class__
            init_kwargs = self.outcome_model._get_init_kwds()
            model = klass.from_formula(data=df, **init_kwargs)
            outcome_exog = model.exog

        return outcome_exog

    def _fit_model(self, model, fit_kwargs, rng, *, boot=False):
        klass = model.__class__
        init_kwargs = model._get_init_kwds()
        endog = model.endog
        exog = model.exog
        if boot:
            if isinstance(rng, np.random.RandomState):
                ii = rng.randint(0, len(endog), len(endog))
            else:
                ii = rng.integers(0, len(endog), len(endog))
            endog = endog[ii]
            exog = exog[ii, :]
            # The other inputs by observation follow the resampled rows. Those
            # of GLM, GEE and ProcessMLE are not all listed in _row_inputs.
            extra = ("n_trials", "dep_data", "exog_scale", "exog_smooth", "exog_noise")
            for key in (*model._row_inputs, *extra):
                value = init_kwargs.get(key)
                if np.ndim(value) > 0:
                    init_kwargs[key] = np.asarray(value)[ii]
            if "exog_vc" in init_kwargs and model.exog_vc.names:
                init_kwargs["exog_vc"] = _resample_exog_vc(model, ii)
        outcome_model = klass(endog, exog, **init_kwargs)
        return outcome_model.fit(**fit_kwargs)

    def fit(self, method="parametric", n_rep=1000, *, rng=None):
        """
        Fit a regression model to assess mediation

        Parameters
        ----------
        method : str, optional
            Either 'parametric' or 'bootstrap'. Abbreviations starting with
            'para' or 'boot' are accepted.

            .. versionchanged:: 0.16.0

                An abbreviation of 'parametric' such as 'para' used the
                bootstrap.

            .. versionchanged:: 0.16.0

                For WLS models, the bootstrap now resamples the weights
                with the observations. Previously the weights stayed in
                their original order. The same applies to the other inputs
                with one row for each observation, such as the offset,
                exposure and weights of a GLM, a discrete model or a GEE,
                the number of trials of a GLM, and the groups, ``exog_re``
                and variance components of a MixedLM. The bootstrap of a
                PHReg or GEE model without weights no longer raises a
                ``TypeError``.
        n_rep : int, optional
            The number of simulation replications.
        rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used.

        Returns
        -------
        MediationResults
            Results of the mediation analysis.

        Notes
        -----
        The bootstrap draws single observations, also if the model has groups.
        They are drawn from all groups together: each drawn observation keeps
        its group, and a group without any drawn observation is left out.
        Whole groups are not resampled. The intervals do not contain the
        variation between the groups, so they can be far too narrow if the
        exposure is constant within the groups. The parametric method takes
        this variation from the covariance of the estimated parameters.

        An observation can be drawn more than once, and then the times within
        its group are not distinct. The bootstrap therefore raises an error for
        ``GEE`` with ``Autoregressive(grid=False)``, the default of
        ``Autoregressive``, and often for ``ProcessMLE``. It also raises an
        error for ``GEE`` with ``Equivalence``.
        ``GLS``, ``GLSAR``, ``OrdinalGEE``, ``NominalGEE`` and ``GEE`` with a
        `constraint` raise an error with both methods.
        """

        rng = check_random_state(rng)

        parametric = method.startswith("para")
        if parametric:
            # Initial fit to unperturbed data.
            outcome_result = self._fit_model(
                self.outcome_model, self._outcome_fit_kwargs, rng
            )
            mediator_result = self._fit_model(
                self.mediator_model, self._mediator_fit_kwargs, rng
            )
        elif not method.startswith("boot"):
            raise ValueError("method must be either 'parametric' or 'bootstrap'")
        # the distributions of discrete models have no scale parameter
        dist_kwds = inspect.signature(self.mediator_model.get_distribution).parameters
        dist_scale = "scale" in dist_kwds

        indirect_effects = [[], []]
        direct_effects = [[], []]

        for _ in range(n_rep):

            if parametric:
                # Realization of outcome model parameters from sampling distribution
                outcome_params = self._simulate_params(outcome_result, rng)

                # Realization of mediation model parameters from sampling distribution
                mediation_params = self._simulate_params(mediator_result, rng)
            else:  # method == "bootstrap"
                outcome_result = self._fit_model(
                    self.outcome_model, self._outcome_fit_kwargs, rng, boot=True
                )
                outcome_params = outcome_result.params
                mediator_result = self._fit_model(
                    self.mediator_model, self._mediator_fit_kwargs, rng, boot=True
                )
                mediation_params = mediator_result.params

            # predicted outcomes[tm][te] is the outcome when the
            # mediator is set to tm and the outcome/exposure is set to
            # te.
            predicted_outcomes = [[None, None], [None, None]]
            for tm in 0, 1:
                mex = self._get_mediator_exog(tm)
                kwargs = {"exog": mex}
                if dist_scale and hasattr(mediator_result, "scale"):
                    kwargs["scale"] = mediator_result.scale
                gen = self.mediator_model.get_distribution(mediation_params, **kwargs)
                try:
                    potential_mediator = gen.rvs(mex.shape[0], rng=rng)
                except TypeError:
                    potential_mediator = gen.rvs(mex.shape[0], random_state=rng)

                for te in 0, 1:
                    oex = self._get_outcome_exog(te, potential_mediator)
                    po = self.outcome_model.predict(
                        outcome_params, oex, **self._outcome_predict_kwargs
                    )
                    predicted_outcomes[tm][te] = po

            for t in 0, 1:
                indirect_effects[t].append(
                    predicted_outcomes[1][t] - predicted_outcomes[0][t]
                )
                direct_effects[t].append(
                    predicted_outcomes[t][1] - predicted_outcomes[t][0]
                )

        for t in 0, 1:
            indirect_effects[t] = np.asarray(indirect_effects[t]).T
            direct_effects[t] = np.asarray(direct_effects[t]).T

        self.indirect_effects = indirect_effects
        self.direct_effects = direct_effects

        rslt = MediationResults(self.indirect_effects, self.direct_effects)
        rslt.method = method
        return rslt


def _pvalue(vec):
    return 2 * min(sum(vec > 0), sum(vec < 0)) / float(len(vec))


class MediationResults:
    """
    A class for holding the results of a mediation analysis

    The following terms are used in the summary output:

    ACME : average causal mediated effect
    ADE : average direct effect

    Parameters
    ----------
    indirect_effects : list of ndarray
        Indirect (mediated) effect estimates for the control and
        treatment conditions, as produced by `Mediation.fit`.
    direct_effects : list of ndarray
        Direct effect estimates for the control and treatment
        conditions, as produced by `Mediation.fit`.
    """

    def __init__(self, indirect_effects, direct_effects):

        self.indirect_effects = indirect_effects
        self.direct_effects = direct_effects

        indirect_effects_avg = [None, None]
        direct_effects_avg = [None, None]
        for t in 0, 1:
            indirect_effects_avg[t] = indirect_effects[t].mean(0)
            direct_effects_avg[t] = direct_effects[t].mean(0)

        self.ACME_ctrl = indirect_effects_avg[0]
        self.ACME_tx = indirect_effects_avg[1]
        self.ADE_ctrl = direct_effects_avg[0]
        self.ADE_tx = direct_effects_avg[1]
        self.total_effect = (
            self.ACME_ctrl + self.ACME_tx + self.ADE_ctrl + self.ADE_tx
        ) / 2

        self.prop_med_ctrl = self.ACME_ctrl / self.total_effect
        self.prop_med_tx = self.ACME_tx / self.total_effect
        self.prop_med_avg = (self.prop_med_ctrl + self.prop_med_tx) / 2

        self.ACME_avg = (self.ACME_ctrl + self.ACME_tx) / 2
        self.ADE_avg = (self.ADE_ctrl + self.ADE_tx) / 2

    def summary(self, alpha=0.05):
        """
        Provide a summary of a mediation analysis

        Parameters
        ----------
        alpha : float, optional
            Significance level for the confidence intervals in the
            summary table. The default produces (1 - alpha) confidence
            intervals.

        Returns
        -------
        DataFrame
            Summary table containing point estimates, confidence
            intervals, and p-values for each mediation effect measure.
        """

        columns = ["Estimate", "Lower CI bound", "Upper CI bound", "P-value"]
        index = [
            "ACME (control)",
            "ACME (treated)",
            "ADE (control)",
            "ADE (treated)",
            "Total effect",
            "Prop. mediated (control)",
            "Prop. mediated (treated)",
            "ACME (average)",
            "ADE (average)",
            "Prop. mediated (average)",
        ]
        smry = pd.DataFrame(columns=columns, index=index)

        for i, vec in enumerate(
            [
                self.ACME_ctrl,
                self.ACME_tx,
                self.ADE_ctrl,
                self.ADE_tx,
                self.total_effect,
                self.prop_med_ctrl,
                self.prop_med_tx,
                self.ACME_avg,
                self.ADE_avg,
                self.prop_med_avg,
            ]
        ):

            if (
                (vec is self.prop_med_ctrl)
                or (vec is self.prop_med_tx)
                or (vec is self.prop_med_avg)
            ):
                smry.iloc[i, 0] = np.median(vec)
            else:
                smry.iloc[i, 0] = vec.mean()
            smry.iloc[i, 1] = np.percentile(vec, 100 * alpha / 2)
            smry.iloc[i, 2] = np.percentile(vec, 100 * (1 - alpha / 2))
            smry.iloc[i, 3] = _pvalue(vec)

        smry = smry.apply(pd.to_numeric, errors="coerce")

        return smry
