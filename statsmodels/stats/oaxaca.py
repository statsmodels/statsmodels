# TODO Non-Linear Regressions can be used
# TODO Further decomposition of the two_fold parameters i.e.
# the delta method for further two_fold detail
"""
Author: Austin Adams

This class implements Oaxaca-Blinder Decomposition. It returns
an OaxacaResults Class:

OaxacaBlinder:
Two-Fold (two_fold)
Three-Fold (three_fold)

OaxacaResults:
Table Summary (summary)

Oaxaca-Blinder is a statistical method that is used to explain
the differences between two mean values. The idea is to show
from two mean values what can be explained by the data and
what cannot by using OLS regression frameworks.

"The original use by Oaxaca's was to explain the wage
differential between two different groups of workers,
but the method has since been applied to numerous other
topics." (Wikipedia)

The model is designed to accept two endogenous response variables
and two exogenous explanatory variables. They are then fit using
the specific type of decomposition that you want.

The method was famously used in Card and Krueger's paper
"School Quality and Black-White Relative Earnings: A Direct Assessment" (1992)

General reference for Oaxaca-Blinder:

B. Jann "The Blinder-Oaxaca decomposition for linear
regression models," The Stata Journal, 2008.

Econometrics references for regression models:

E. M. Kitagawa  "Components of a Difference Between Two Rates"
Journal of the American Statistical Association, 1955.

A. S. Blinder "Wage Discrimination: Reduced Form and Structural
Estimates," The Journal of Human Resources, 1973.
"""

from textwrap import dedent
import warnings

import numpy as np
from scipy import stats

from statsmodels.regression.linear_model import OLS
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, float_like, match_by_labels
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels
from statsmodels.tools.tools import add_constant


class OaxacaBlinder:
    """
    Class to perform Oaxaca-Blinder Decomposition

    Parameters
    ----------
    endog : array_like
        The endogenous variable or the dependent variable that you are trying
        to explain.
    exog : array_like
        The exogenous variable(s) or the independent variable(s) that you are
        using to explain the endogenous variable.

        .. versionchanged:: 0.16.0

            A pandas `endog` and `exog` are matched by their index, see
            :ref:`labelled_inputs`. The rows were paired by position.
    bifurcate : int or str
        The column of the exogenous variable(s) on which to split. This would
        generally be the group that you wish to explain the two means for.
        Int of the column for a NumPy array or int/string for the name of
        the column in Pandas. The column must have exactly two distinct
        values.

        .. versionchanged:: 0.16.0

            A column with another number of distinct values raises
            ValueError. Previously a column with more than two values gave
            a decomposition of the first two groups that used all groups in
            the pooled regression.

        .. deprecated:: 0.16.0

            Rows with nan in this column are dropped with a ``FutureWarning``.
            They will raise a ``ValueError`` in statsmodels 0.18.
    hasconst : bool, optional
        Indicates whether the two exogenous variables include a user-supplied
        constant. If True, a constant is assumed. If False, a constant is added
        as the last column. If nothing is supplied, then True is assumed.

        .. versionchanged:: 0.16.0

            Other false values than False, such as 0 or ``numpy.False_``, add a
            constant. They were treated like True. None is still treated
            like True.
    swap : bool, optional
        Imitates the STATA Oaxaca command by allowing users to choose to swap
        groups. Unlike STATA, this is assumed to be True instead of False.
    cov_type : str, optional
        See regression.linear_model.RegressionResults for a description of the
        available covariance estimators.
    cov_kwds : dict, optional
        See linear_model.RegressionResults.get_robustcov_results for a
        description of the required keywords for alternative covariance
        estimators.
    rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
        If `rng` is None, a new ``Generator`` is created using fresh
        entropy from the operating system. If `rng` is an int or array
        of ints, a new ``Generator`` is created, seeded with `rng`. If
        `rng` is already a ``Generator`` or ``RandomState`` instance,
        that instance is used.

    Notes
    -----
    Please check if your data includes a constant. This will still run, but
    will return incorrect values if set incorrectly.

    You can access the models by using their code as an attribute, e.g.,
    _t_model for the total model, _f_model for the first model, _s_model for
    the second model.

    Examples
    --------
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.ccard.load_pandas()

    The 'OWNRENT' column indicates the two groups: homeowners and renters.

    >>> model = sm.stats.OaxacaBlinder(data.endog, data.exog, "OWNRENT", hasconst=False)
    >>> print(model.two_fold().summary())
    Oaxaca-Blinder Two-fold Effects
    Unexplained Effect: 27.94091
    Explained Effect: 130.80954
    Gap: 158.75044

    >>> print(model.three_fold().summary())
    Oaxaca-Blinder Three-fold Effects
    Endowment Effect: 321.74824
    Coefficient Effect: 75.45371
    Interaction Effect: -238.45151
    Gap: 158.75044
    """

    def __init__(
        self,
        endog,
        exog,
        bifurcate,
        hasconst=True,
        swap=True,
        cov_type="nonrobust",
        cov_kwds=None,
        rng=None,
    ):
        endog, exog = match_by_labels(
            endog, exog, names=["endog", "exog"], func="OaxacaBlinder"
        ).arrays
        if str(type(exog)).find("pandas") != -1:
            bifurcate = exog.columns.get_loc(bifurcate)
            endog, exog = np.array(endog), array_like(exog, "exog")
        else:
            exog = array_like(exog, "exog", ndim=2)

        bi_col = exog[:, bifurcate]
        missing = np.isnan(bi_col)
        if missing.any() and len(np.unique(bi_col[~missing])) == 2:
            warnings.warn(
                "nan in the bifurcate column is deprecated and will raise a "
                "ValueError in statsmodels 0.18. The rows with nan are dropped. "
                "Drop them before calling OaxacaBlinder.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            exog = exog[~missing]
            endog = np.asarray(endog)[~missing]

        self.two_fold_type = None
        self.bifurcate = bifurcate
        self.cov_type = cov_type
        self.cov_kwds = cov_kwds
        self.neumark = np.delete(exog, bifurcate, axis=1)
        self.exog = exog
        self.hasconst = hasconst
        bi_col = exog[:, bifurcate]
        endog = np.column_stack((bi_col, endog))
        bi = np.unique(bi_col)
        if len(bi) != 2:
            raise ValueError(
                "The bifurcate column must have exactly two distinct values, "
                f"found {len(bi)}"
            )
        self.bi_col = bi_col
        self.rng = check_random_state(rng)

        # split the data along the bifurcate axis, the issue is you need to
        # delete it after you fit the model for the total model.
        exog_f = exog[np.where(exog[:, bifurcate] == bi[0])]
        exog_s = exog[np.where(exog[:, bifurcate] == bi[1])]
        endog_f = endog[np.where(endog[:, 0] == bi[0])]
        endog_s = endog[np.where(endog[:, 0] == bi[1])]
        exog_f = np.delete(exog_f, bifurcate, axis=1)
        exog_s = np.delete(exog_s, bifurcate, axis=1)
        endog_f = endog_f[:, 1]
        endog_s = endog_s[:, 1]
        self.endog = endog[:, 1]

        self.gap = float(endog_f.mean() - endog_s.mean())

        if swap and self.gap < 0:
            endog_f, endog_s = endog_s, endog_f
            exog_f, exog_s = exog_s, exog_f
            self.gap = float(endog_f.mean() - endog_s.mean())
            bi[0], bi[1] = bi[1], bi[0]

        self.bi = bi
        # The group sizes after a swap, so that they match the groups of
        # _f_model and _s_model
        self.len_f, self.len_s = len(endog_f), len(endog_s)

        if hasconst is not None and not hasconst:
            exog_f = add_constant(exog_f, prepend=False, has_constant="skip")
            exog_s = add_constant(exog_s, prepend=False, has_constant="skip")
            self.exog = add_constant(self.exog, prepend=False, has_constant="skip")
            self.neumark = add_constant(
                self.neumark, prepend=False, has_constant="skip"
            )

        self.exog_f_mean = np.mean(exog_f, axis=0)
        self.exog_s_mean = np.mean(exog_s, axis=0)

        self._f_model = OLS(endog_f, exog_f).fit(cov_type=cov_type, cov_kwds=cov_kwds)
        self._s_model = OLS(endog_s, exog_s).fit(cov_type=cov_type, cov_kwds=cov_kwds)

        # Populated by `two_fold`/`three_fold` (and read back by
        # `variance`); declared here so they exist (as None) even before
        # either decomposition method has been called.
        self.submitted_n = None
        self.submitted_conf = None
        self.submitted_weight = None
        self.t_params = None
        self._t_model = None
        self.endow_eff = None
        self.coef_eff = None
        self.int_eff = None
        self.unexplained = None
        self.explained = None

    @_returns_python_scalars
    def variance(self, decomp_type, n=5000, conf=None):
        """
        A helper function to calculate the variance/std

        Used to keep the decomposition functions cleaner.

        Parameters
        ----------
        decomp_type : {2, 3}
            The type of decomposition being bootstrapped. Use 2 for the
            two-fold decomposition or 3 for the three-fold decomposition.

            .. versionchanged:: 0.16.0

                Other values raise ValueError. Previously they returned None.
        n : int, optional
            The number of bootstrap iterations to use to calculate the
            standard errors. This defaults to 5000, but is overridden by
            ``self.submitted_n`` when it is not None.
        conf : float, optional
            Trims the bootstrap replications for a standard error that is
            robust to outlying replications. The ``round(n * (1 - conf))``
            smallest and as many largest replications are dropped, and the
            standard deviation of the others is divided by
            ``sqrt(1 - 2 * z * phi(z) / (2 * conf - 1))``, where ``z`` is
            the ``conf`` quantile and ``phi`` the density of the standard
            normal distribution. This is the standard deviation of a
            standard normal distribution truncated at its ``1 - conf`` and
            ``conf`` quantiles, so that the result estimates the standard
            error when the replications are normally distributed. Must be
            in (0.5, 1]. The default, None, and 1 use the standard
            deviation of all replications. Overridden by
            ``self.submitted_conf`` when it is not None.

            .. versionchanged:: 0.16.0

                The default is the standard deviation of all
                replications. It was the standard deviation of the
                replications without the 1% smallest and largest
                (``conf=0.99``), which understates the bootstrap standard
                error, by about 6.5% when the replications are normally
                distributed. A ``conf`` drops the same number of
                replications at each end, the bounds are rounded instead
                of truncated, the standard deviation is rescaled, and
                values outside (0.5, 1] raise ValueError.

        Returns
        -------
        list of float
            The bootstrapped standard errors for each effect of the
            requested decomposition.
        """
        if decomp_type not in (2, 3):
            raise ValueError(f"decomp_type must be 2 or 3, got {decomp_type!r}")
        if self.submitted_n is not None:
            n = self.submitted_n
        if self.submitted_conf is not None:
            conf = self.submitted_conf
        conf = float_like(conf, "conf", optional=True)
        if conf is not None and not 0.5 < conf <= 1:
            raise ValueError(f"conf must be in (0.5, 1], got {conf}")
        if self.submitted_weight is not None:
            submitted_weight = [
                self.submitted_weight,
                1 - self.submitted_weight,
            ]
        bi = self.bi
        bifurcate = self.bifurcate
        endow_eff_list = []
        coef_eff_list = []
        int_eff_list = []
        exp_eff_list = []
        unexp_eff_list = []
        for _ in range(n):
            endog = np.column_stack((self.bi_col, self.endog))
            exog = self.exog
            amount = len(endog)

            if isinstance(self.rng, np.random.RandomState):
                samples = self.rng.randint(0, high=amount, size=amount)
            else:
                samples = self.rng.integers(0, high=amount, size=amount)
            endog = endog[samples]
            exog = exog[samples]
            neumark = np.delete(exog, bifurcate, axis=1)

            exog_f = exog[np.where(exog[:, bifurcate] == bi[0])]
            exog_s = exog[np.where(exog[:, bifurcate] == bi[1])]
            endog_f = endog[np.where(endog[:, 0] == bi[0])]
            endog_s = endog[np.where(endog[:, 0] == bi[1])]
            exog_f = np.delete(exog_f, bifurcate, axis=1)
            exog_s = np.delete(exog_s, bifurcate, axis=1)
            endog_f = endog_f[:, 1]
            endog_s = endog_s[:, 1]
            endog = endog[:, 1]

            two_fold_type = self.two_fold_type

            if self.hasconst is not None and not self.hasconst:
                exog_f = add_constant(exog_f, prepend=False, has_constant="skip")
                exog_s = add_constant(exog_s, prepend=False, has_constant="skip")
                exog = add_constant(exog, prepend=False, has_constant="skip")
                neumark = add_constant(neumark, prepend=False, has_constant="skip")

            _f_model = OLS(endog_f, exog_f).fit(
                cov_type=self.cov_type, cov_kwds=self.cov_kwds
            )
            _s_model = OLS(endog_s, exog_s).fit(
                cov_type=self.cov_type, cov_kwds=self.cov_kwds
            )
            exog_f_mean = np.mean(exog_f, axis=0)
            exog_s_mean = np.mean(exog_s, axis=0)

            if decomp_type == 3:
                endow_eff = (exog_f_mean - exog_s_mean) @ _s_model.params
                coef_eff = exog_s_mean @ (_f_model.params - _s_model.params)
                int_eff = (exog_f_mean - exog_s_mean) @ (
                    _f_model.params - _s_model.params
                )

                endow_eff_list.append(endow_eff)
                coef_eff_list.append(coef_eff)
                int_eff_list.append(int_eff)

            else:  # decomp_type == 2
                len_f = len(exog_f)
                len_s = len(exog_s)

                if two_fold_type == "cotton":
                    t_params = (len_f / (len_f + len_s) * _f_model.params) + (
                        len_s / (len_f + len_s) * _s_model.params
                    )

                elif two_fold_type == "reimers":
                    t_params = 0.5 * (_f_model.params + _s_model.params)

                elif two_fold_type == "self_submitted":
                    t_params = (
                        submitted_weight[0] * _f_model.params
                        + submitted_weight[1] * _s_model.params
                    )

                elif two_fold_type == "neumark":
                    _t_model = OLS(endog, neumark).fit(
                        cov_type=self.cov_type, cov_kwds=self.cov_kwds
                    )
                    t_params = _t_model.params

                else:
                    _t_model = OLS(endog, exog).fit(
                        cov_type=self.cov_type, cov_kwds=self.cov_kwds
                    )
                    t_params = np.delete(_t_model.params, bifurcate)

                unexplained = (exog_f_mean @ (_f_model.params - t_params)) + (
                    exog_s_mean @ (t_params - _s_model.params)
                )

                explained = (exog_f_mean - exog_s_mean) @ t_params

                unexp_eff_list.append(unexplained)
                exp_eff_list.append(explained)

        if conf is None or conf == 1:
            low, high, scale = 0, n, 1.0
        else:
            # Drop as many replications at each end, and rescale by the
            # standard deviation of the standard normal distribution
            # truncated at its 1 - conf and conf quantiles
            low = round(n * (1 - conf))
            high = n - low
            z = stats.norm.ppf(conf)
            scale = np.sqrt(1 - 2 * z * stats.norm.pdf(z) / (2 * conf - 1))
        if decomp_type == 3:
            return [
                np.std(np.sort(endow_eff_list)[low:high]) / scale,
                np.std(np.sort(coef_eff_list)[low:high]) / scale,
                np.std(np.sort(int_eff_list)[low:high]) / scale,
            ]
        else:  # decomp_type == 2
            return [
                np.std(np.sort(unexp_eff_list)[low:high]) / scale,
                np.std(np.sort(exp_eff_list)[low:high]) / scale,
            ]

    def three_fold(self, std=False, n=None, conf=None):
        """
        Calculates the three-fold Oaxaca Blinder Decompositions

        Parameters
        ----------
        std : bool, optional
            If true, bootstrapped standard errors will be calculated.

            .. versionchanged:: 0.16.0

                Other true values than True, such as 1 or ``numpy.True_``, are
                no longer ignored.
        n : int, optional
            The number of iterations to use to calculate the bootstrapped
            standard errors. This defaults to 5000.
        conf : float, optional
            Trims the bootstrap replications for standard errors that are
            robust to outlying replications, see ``OaxacaBlinder.variance``.
            Must be in (0.5, 1]. The default, None, uses the standard
            deviation of all replications.

            .. versionchanged:: 0.16.0

                The default is the standard deviation of all replications.
                It was the trimmed standard deviation of ``conf=0.99``,
                which understates the bootstrap standard error. The
                trimmed standard deviation of a ``conf`` is rescaled.

        Returns
        -------
        OaxacaResults
            A results container for the three-fold decomposition.
        """
        self.submitted_n = n
        self.submitted_conf = conf
        self.submitted_weight = None
        std_val = None
        self.endow_eff = float(
            (self.exog_f_mean - self.exog_s_mean) @ self._s_model.params
        )
        self.coef_eff = float(
            self.exog_s_mean @ (self._f_model.params - self._s_model.params)
        )
        self.int_eff = float(
            (self.exog_f_mean - self.exog_s_mean)
            @ (self._f_model.params - self._s_model.params)
        )

        if std:
            std_val = self.variance(3)

        return OaxacaResults(
            (self.endow_eff, self.coef_eff, self.int_eff, self.gap),
            3,
            std_val=std_val,
        )

    def two_fold(
        self,
        std=False,
        two_fold_type="pooled",
        submitted_weight=None,
        n=None,
        conf=None,
    ):
        """
        Calculates the two-fold or pooled Oaxaca Blinder Decompositions

        .. versionchanged:: 0.16.0

           The ``"cotton"`` weights use the sample size of the group whose
           coefficients they multiply. When the groups were swapped, which
           ``swap=True`` does if the first group has the lower mean, each
           group's coefficients were weighted by the share of the other
           group, so that the explained and unexplained effects were wrong
           for groups of different sizes.

        Parameters
        ----------
        std : bool, optional
            If true, bootstrapped standard errors will be calculated.

            .. versionchanged:: 0.16.0

                Other true values than True, such as 1 or ``numpy.True_``, are
                no longer ignored.
        two_fold_type : str, optional
            This method allows for the specific calculation of the
            non-discriminatory model. There are five different types
            available at this time: pooled, neumark, cotton, reimers,
            self_submitted. Pooled is the default.

            pooled - This type assumes that the pooled model's parameters
            (a normal regression) is the non-discriminatory model.
            This includes the indicator variable. This is generally
            the best idea. If you have economic justification for
            using others, then use others.

            neumark - This type is the decomposition of Neumark (1988). It
            is similar to the pooled type, but the regression is not done
            including the indicator variable.

            cotton - This type uses the adjustment in Cotton (1988), which
            accounts for the undervaluation of one group causing the
            overvaluation of another. It uses the sample size weights for
            a linear combination of the two model parameters.

            reimers - This type uses a linear combination of the two
            models with both parameters being 50% of the
            non-discriminatory model.

            self_submitted - This allows the user to submit their
            own weights. Please be sure to put the weight of the larger mean
            group only. This should be submitted in the
            submitted_weights variable.

            .. versionchanged:: 0.16.0

                "neumark" selects the decomposition of Neumark (1988). It
                ran the pooled decomposition.

            .. deprecated:: 0.16.0

                "nuemark" is a deprecated alias of "neumark" and will be
                removed after statsmodels 0.18 is released. Other values
                run the pooled decomposition and issue a FutureWarning.
                They will raise a ValueError in statsmodels 0.18.0.
        submitted_weight : int or float, optional
            Required only for self_submitted. This is the submitted weight
            for the larger mean. If the weight for the larger mean is p,
            then the weight for the other mean is 1-p. Only submit the
            first value.
        n : int, optional
            The number of iterations to use to calculate the bootstrapped
            standard errors. This defaults to 5000.
        conf : float, optional
            Trims the bootstrap replications for standard errors that are
            robust to outlying replications, see ``OaxacaBlinder.variance``.
            Must be in (0.5, 1]. The default, None, uses the standard
            deviation of all replications.

            .. versionchanged:: 0.16.0

                The default is the standard deviation of all replications.
                It was the trimmed standard deviation of ``conf=0.99``,
                which understates the bootstrap standard error. The
                trimmed standard deviation of a ``conf`` is rescaled.

        Returns
        -------
        OaxacaResults
            A results container for the two-fold decomposition.
        """
        if two_fold_type == "nuemark":
            warnings.warn(
                'two_fold_type="nuemark" is deprecated and will be removed after '
                'statsmodels 0.18 is released. Use "neumark", which selects the '
                "same decomposition of Neumark (1988).",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            two_fold_type = "neumark"
        known_types = ("pooled", "neumark", "cotton", "reimers", "self_submitted")
        if two_fold_type not in known_types:
            msg = (
                f"two_fold_type={two_fold_type!r} is not one of "
                f"{', '.join(known_types)} and runs the pooled "
                "decomposition. It will raise a ValueError in statsmodels "
                '0.18.0. Pass "pooled" for the pooled decomposition.'
            )
            warnings.warn(
                msg, FutureWarning, stacklevel=_stacklevel_outside_statsmodels()
            )
        self.submitted_n = n
        self.submitted_conf = conf
        std_val = None
        self.two_fold_type = two_fold_type
        self.submitted_weight = submitted_weight

        if two_fold_type == "cotton":
            self.t_params = (
                self.len_f / (self.len_f + self.len_s) * self._f_model.params
            ) + (self.len_s / (self.len_f + self.len_s) * self._s_model.params)

        elif two_fold_type == "reimers":
            self.t_params = 0.5 * (self._f_model.params + self._s_model.params)

        elif two_fold_type == "self_submitted":
            if submitted_weight is None:
                raise ValueError("Please submit weights")
            submitted_weight = [submitted_weight, 1 - submitted_weight]
            self.t_params = (
                submitted_weight[0] * self._f_model.params
                + submitted_weight[1] * self._s_model.params
            )

        elif two_fold_type == "neumark":
            self._t_model = OLS(self.endog, self.neumark).fit(
                cov_type=self.cov_type, cov_kwds=self.cov_kwds
            )
            self.t_params = self._t_model.params

        else:
            self._t_model = OLS(self.endog, self.exog).fit(
                cov_type=self.cov_type, cov_kwds=self.cov_kwds
            )
            self.t_params = np.delete(self._t_model.params, self.bifurcate)

        self.unexplained = float(
            self.exog_f_mean @ (self._f_model.params - self.t_params)
            + self.exog_s_mean @ (self.t_params - self._s_model.params)
        )
        self.explained = float((self.exog_f_mean - self.exog_s_mean) @ self.t_params)

        if std:
            std_val = self.variance(2)

        return OaxacaResults(
            (self.unexplained, self.explained, self.gap), 2, std_val=std_val
        )


class OaxacaResults:
    """
    This class summarizes the fit of the OaxacaBlinder model

    Parameters
    ----------
    results : tuple of float
        The estimated effects. For a two-fold decomposition this is
        (unexplained, explained, gap); for a three-fold decomposition
        this is (endowment effect, coefficient effect, interaction
        effect, gap).
    model_type : {2, 3}
        The type of decomposition that produced ``results``. 2 indicates
        a two-fold decomposition and 3 indicates a three-fold
        decomposition.

        .. versionchanged:: 0.16.0

            Other values raise ValueError. Previously the instance was
            created and its ``summary`` returned None.
    std_val : tuple of float or None, optional
        The bootstrapped standard errors corresponding to each value in
        ``results``, in the same order. None if standard errors were not
        requested.

    Notes
    -----
    Use .summary() to get a table of the fitted values or
    use .params to receive a list of the values
    use .std to receive a list of the standard errors

    If a two-fold model was fitted, this will return
    unexplained effect, explained effect, and the
    mean gap. The list will always be of the following order
    and type. If standard error was asked for, then standard error
    calculations will also be included for each variable after each
    calculated effect.

    unexplained : float
        This is the effect that cannot be explained by the data at hand.
        This does not mean it cannot be explained with more.
    explained : float
        This is the effect that can be explained using the data.
    gap : float
        This is the gap in the mean differences of the two groups.

    If a three-fold model was fitted, this will
    return characteristic effect, coefficient effect
    interaction effect, and the mean gap. The list will
    be of the following order and type. If standard error was asked
    for, then standard error calculations will also be included for
    each variable after each calculated effect.

    endowment effect : float
        This is the effect due to the group differences in
        predictors
    coefficient effect : float
        This is the effect due to differences of the coefficients
        of the two groups
    interaction effect : float
        This is the effect due to differences in both effects
        existing at the same time between the two groups.
    gap : float
        This is the gap in the mean differences of the two groups.

    Attributes
    ----------
    params : tuple of float
        A tuple of all values for the fitted models.
    std : tuple of float or None
        A tuple of standard error calculations, or None if standard
        errors were not requested.
    """

    def __init__(self, results, model_type, std_val=None):
        if model_type not in (2, 3):
            raise ValueError(f"model_type must be 2 or 3, got {model_type!r}")
        self.params = results
        self.std = std_val
        self.model_type = model_type

    def summary(self):
        """Return a summary of the Oaxaca-Blinder effects.

        Returns
        -------
        str
            The effects and, if available, their standard errors, formatted
            to five decimal places. The text has no trailing newline.

        Notes
        -----
        This method returns text without printing it. Use
        ``print(result.summary())`` to display the summary.
        """
        if self.model_type == 2:
            if self.std is None:
                return dedent(f"""\
                Oaxaca-Blinder Two-fold Effects
                Unexplained Effect: {self.params[0]:.5f}
                Explained Effect: {self.params[1]:.5f}
                Gap: {self.params[2]:.5f}""")
            else:
                return dedent(f"""\
                Oaxaca-Blinder Two-fold Effects
                Unexplained Effect: {self.params[0]:.5f}
                Unexplained Standard Error: {self.std[0]:.5f}
                Explained Effect: {self.params[1]:.5f}
                Explained Standard Error: {self.std[1]:.5f}
                Gap: {self.params[2]:.5f}""")
        if self.model_type == 3:
            if self.std is None:
                return dedent(f"""\
                Oaxaca-Blinder Three-fold Effects
                Endowment Effect: {self.params[0]:.5f}
                Coefficient Effect: {self.params[1]:.5f}
                Interaction Effect: {self.params[2]:.5f}
                Gap: {self.params[3]:.5f}""")
            else:
                return dedent(f"""\
                Oaxaca-Blinder Three-fold Effects
                Endowment Effect: {self.params[0]:.5f}
                Endowment Standard Error: {self.std[0]:.5f}
                Coefficient Effect: {self.params[1]:.5f}
                Coefficient Standard Error: {self.std[1]:.5f}
                Interaction Effect: {self.params[2]:.5f}
                Interaction Standard Error: {self.std[2]:.5f}
                Gap: {self.params[3]:.5f}""")
