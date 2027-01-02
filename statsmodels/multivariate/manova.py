"""Multivariate analysis of variance

author: Yichuan Liu
"""
from statsmodels.compat.pandas import Substitution

import numpy as np

from statsmodels.base.model import Model
from statsmodels.formula._manager import FormulaManager

from .multivariate_ols import (
    MultivariateTestResults,
    _hypotheses_doc,
    _multivariate_ols_fit,
    _multivariate_ols_test,
)

__docformat__ = "restructuredtext en"


class MANOVA(Model):
    """
    Multivariate Analysis of Variance

    The implementation of MANOVA is based on multivariate regression and does
    not assume that the explanatory variables are categorical. Any type of
    variables as in regression is allowed.

    Parameters
    ----------
    endog : array_like
        Dependent variables. A nobs x k_endog array where nobs is
        the number of observations and k_endog is the number of dependent
        variables.
    exog : array_like
        Independent variables. A nobs x k_exog array where nobs is the
        number of observations and k_exog is the number of independent
        variables. An intercept is not included by default and should be added
        by the user. Models specified using a formula include an intercept by
        default.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no nan
        checking is done. If 'drop', any observations with nans are dropped.
        If 'raise', an error is raised. Default is 'none'.
    hasconst : None or bool, optional
        Indicates whether the RHS includes a user-supplied constant. If None,
        exog is checked for a constant. If True, a constant is not checked
        for and k_constant is set to 1. If False, a constant is not checked
        for and k_constant is set to 0.
    **kwargs
        Extra arguments that are used to set model properties when using the
        formula interface.

    Attributes
    ----------
    endog : ndarray
        See Parameters.
    exog : ndarray
        See Parameters.

    Notes
    -----
    MANOVA is used though the `mv_test` function, and `fit` is not used.

    The ``from_formula`` interface is the recommended method to specify
    a model and simplifies testing without needing to manually configure
    the contrast matrices.

    References
    ----------
    .. [1] ftp://public.dhe.ibm.com/software/analytics/spss/documentation/
       statistics/20.0/en/client/Manuals/IBM_SPSS_Statistics_Algorithms.pdf
    """
    _formula_max_endog = None

    def __init__(self, endog, exog, missing="none", hasconst=None, **kwargs):
        super().__init__(endog, exog, missing=missing, hasconst=hasconst, **kwargs)
        # self.endog is the ndarray of any array_like endog, with an (n, 1)
        # endog squeezed to 1-d
        if self.endog.ndim == 1:
            raise ValueError(
                "There must be more than one dependent variable to fit MANOVA!"
            )
        self._fittedmod = _multivariate_ols_fit(self.endog, self.exog)

    def fit(self):
        """
        Not used, MANOVA has no fit step

        Raises
        ------
        NotImplementedError
            Always. Call ``mv_test`` directly on the MANOVA instance.
        """
        raise NotImplementedError("fit is not needed to use MANOVA. Call "
                                  "mv_test directly on a MANOVA instance.")

    @Substitution(hypotheses_doc=_hypotheses_doc)
    def mv_test(self, hypotheses=None, skip_intercept_test=False):
        """
        Linear hypotheses testing

        Parameters
        ----------
        %(hypotheses_doc)s
        skip_intercept_test : bool, optional
            If true, then testing the intercept is skipped, the model is not
            changed.
            Note: If a term has a numerically insignificant effect, then
            an exception because of empty arrays may be raised. This can
            happen for the intercept if the data has been demeaned.

        Returns
        -------
        results : MultivariateTestResults
            The results of the multivariate hypotheses tests.

        Notes
        -----
        Testing the linear hypotheses

            L * params * M = C

        where `params` is the regression coefficient matrix for the
        linear model y = x * params, `L` is the contrast matrix, `M` is the
        dependent variable transform matrix and C is the constant matrix.

        If the model is not specified using the formula interface, then the
        hypotheses test each included exogenous variable, one at a time. In
        most applications with categorical variables, the ``from_formula``
        interface should be preferred when specifying a model since it
        provides knowledge about the model when specifying the hypotheses.

        With the formula interface, the default hypotheses test, for each
        term, that the coefficients of the columns of that term are zero.
        When the model has an interaction, the test of a main effect
        therefore depends on the coding of the categorical variables. With
        the default treatment coding, the test of ``A`` in ``A * B`` is a
        test of the effect of ``A`` at the reference level of ``B``. Sum or
        Helmert coding, for example ``C(A, Sum) * C(B, Sum)``, gives the
        type III tests of R's ``car::Anova(..., type=3)`` with ``contr.sum``
        contrasts. For balanced data these equal the sequential tests of R's
        ``summary(manova(...))``. The test of the interaction does not
        depend on the coding.

        .. versionchanged:: 0.16.0

           The degrees of freedom do not depend on the units of the variables.
           Before, variables in very different units, for example GDP in
           dollars and an interest rate, could be counted as linearly
           dependent, which changed the degrees of freedom, F values and
           p-values.
        """
        if hypotheses is None:
            if (
                hasattr(self, "data")
                and self.data is not None
                and hasattr(self.data, "model_spec")
            ):
                mgr = FormulaManager()
                terms = mgr.get_term_name_slices(self.data.model_spec)
                hypotheses = []

                for key in terms:
                    if skip_intercept_test and (
                        key in ("Intercept", mgr.intercept_term)
                    ):
                        continue
                    L_contrast = np.eye(self.exog.shape[1])[terms[key], :]
                    test_name = str(key)
                    if key == mgr.intercept_term:
                        test_name = "Intercept"
                    hypotheses.append([test_name, L_contrast, None])
            else:
                hypotheses = []
                for i in range(self.exog.shape[1]):
                    name = f"x{i:d}"
                    L = np.zeros([1, self.exog.shape[1]])
                    L[0, i] = 1
                    hypotheses.append([name, L, None])

        results = _multivariate_ols_test(
            hypotheses, self._fittedmod, self.exog_names, self.endog_names
        )

        return MultivariateTestResults(results, self.endog_names, self.exog_names)
