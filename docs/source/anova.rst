.. currentmodule:: statsmodels.stats.anova

.. _anova_ref:

ANOVA
=====

Analysis of Variance models containing anova_lm for ANOVA analysis with a
linear OLSModel, and AnovaRM for repeated measures ANOVA, within ANOVA for
balanced data.

Examples
--------

.. ipython:: python

    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    moore = sm.datasets.get_rdataset("Moore", "carData",
                                     cache=True) # load data
    data = moore.data
    data = data.rename(columns={"partner.status":
                                "partner_status"}) # make name pythonic
    moore_lm = ols('conformity ~ C(fcategory, Sum)*C(partner_status, Sum)',
                    data=data).fit()

    table = sm.stats.anova_lm(moore_lm, typ=2) # Type 2 ANOVA DataFrame
    print(table)

A more detailed example for `anova_lm` can be found here:

*  `ANOVA <examples/notebooks/generated/interactions_anova.html>`_

Common questions
----------------

Why does the table depend on the order of the terms?
    The default of :func:`~statsmodels.stats.anova.anova_lm` is ``typ=1``, a
    sequential analysis: each term is tested after the terms before it, so in
    unbalanced data the order matters. ``typ=2`` and ``typ=3`` do not depend on
    the order, as long as the formula keeps the intercept (with ``0 +`` or
    ``- 1`` the first categorical term includes the constant). For ``typ=3``,
    use sum contrasts, ``C(a, Sum)``. With the default treatment contrasts and
    an interaction, a main effect is tested at the reference level of the other
    factor only.

How do I do an analysis of covariance (ANCOVA)?
    Add the continuous covariate to the formula of the linear model, as in
    ``y ~ x + a``, and use ``anova_lm(results, typ=2)``.

Which levels differ?
    :func:`~statsmodels.stats.multicomp.pairwise_tukeyhsd` compares the groups
    of a single factor (one-way). For a factor in a linear model with further
    terms, but no interaction with this factor, use ``t_test_pairwise`` of the
    results, which corrects the p-values for the multiple comparisons.

How do I fit nested fixed factors?
    For a factor ``b`` nested in ``a``, use ``y ~ a + a:b`` and label the
    levels of ``b`` within each level of ``a`` (1, 2, 3 in each), not with
    labels that are unique over all of ``a``, which gives a singular design
    matrix. For random nested effects see :ref:`mixedlm-nested`.

How do I analyze repeated measures?
    :class:`~statsmodels.stats.anova.AnovaRM` handles balanced data with within
    subject factors. For unbalanced data or missing cells, use
    :ref:`mixed models <mixedlmmod>`.

.. code-block:: python

    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import AnovaRM, anova_lm

    rng = np.random.default_rng(0)
    data = pd.DataFrame(
        {"a": rng.choice(["a1", "a2", "a3"], 60), "x": rng.normal(size=60)}
    )
    data["y"] = (data["a"] == "a2") + 0.5 * data["x"] + rng.normal(size=60)

    res = smf.ols("y ~ x + a", data).fit()
    print(anova_lm(res, typ=2))
    print(res.t_test_pairwise("a", method="hs").result_frame)

    long = pd.DataFrame(
        {"id": np.repeat(np.arange(10), 3), "cond": np.tile(["x", "y", "z"], 10)}
    )
    long["y"] = rng.normal(size=30) + rng.normal(size=10)[long["id"]]
    print(AnovaRM(long, "y", "id", within=["cond"]).fit())

Module Reference
----------------

.. module:: statsmodels.stats.anova
   :synopsis: Analysis of Variance

.. autosummary::
   :toctree: generated/

   anova_lm
   AnovaRM
