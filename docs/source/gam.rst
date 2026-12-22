.. currentmodule:: statsmodels.gam.api

.. _gam:

Generalized Additive Models (GAM)
=================================

Generalized Additive Models allow for penalized estimation of smooth terms
in generalized linear models.

See `Module Reference`_ for commands and arguments.

Examples
--------

The following illustrates a Gaussian and a Poisson regression where
categorical variables are treated as linear terms and the effect of
two explanatory variables is captured by penalized B-splines.
The data is from the automobile dataset
https://archive.ics.uci.edu/ml/datasets/automobile
We can load a dataframe with selected columns from the unit test module.

.. ipython:: python

    import statsmodels.api as sm
    from statsmodels.gam.api import GLMGam, BSplines

    # import data
    from statsmodels.gam.tests.test_penalized import df_autos

    # create spline basis for weight and hp
    x_spline = df_autos[['weight', 'hp']]
    bs = BSplines(x_spline, df=[12, 10], degree=[3, 3])

    # penalization weight
    alpha = np.array([21833888.8, 6460.38479])

    gam_bs = GLMGam.from_formula('city_mpg ~ fuel + drive', data=df_autos,
                                 smoother=bs, alpha=alpha)
    res_bs = gam_bs.fit()
    print(res_bs.summary())

    # plot smooth components
    res_bs.plot_partial(0, cpr=True)
    res_bs.plot_partial(1, cpr=True)

    alpha = np.array([8283989284.5829611, 14628207.58927821])
    gam_bs = GLMGam.from_formula('city_mpg ~ fuel + drive', data=df_autos,
                                 smoother=bs, alpha=alpha,
                                 family=sm.families.Poisson())
    res_bs = gam_bs.fit()
    print(res_bs.summary())

    # Optimal penalization weights alpha can be obtained through generalized
    # cross-validation or k-fold cross-validation.
    # The alpha above are from the unit tests against the R mgcv package.
    # The rng provided to each method ensures reproducibility: the
    # generalized cross-validation search takes random steps and the
    # k-fold cross-validation assigns observations to folds at random.

    gam_bs.select_penweight(rng=np.random.default_rng(20260709))[0]
    rng = np.random.default_rng(20260709)
    gam_bs.select_penweight_kfold(rng=rng)[0]

To predict for one car, pass its weight and horsepower in the same order
used to build the splines. Both ``predict`` and ``get_prediction`` accept
a 1-D array for this single observation. With only one smooth variable,
a 1-D array instead supplies one value per observation.

.. ipython:: python

    car = df_autos.iloc[[0]]
    smooth = car[['weight', 'hp']].iloc[0].to_numpy()
    res_bs.predict(exog=car, exog_smooth=smooth)

Predicting outside the observed range
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With the default knot spacing, ``BSplines`` places the boundary knots at
the minimum and maximum of each variable. The heaviest car in the sample
weighs 4066 pounds. To predict for a 4200-pound car, set a wider range
for weight **before fitting**. Pass one dictionary per column of
``x_spline`` in column order. The empty dictionary keeps the defaults
for horsepower.

.. ipython:: python

    bounds = [{'lower_bound': 1400, 'upper_bound': 4500}, {}]
    bs_wide = BSplines(x_spline, df=[12, 10], degree=[3, 3], knot_kwds=bounds)
    model = GLMGam.from_formula('city_mpg ~ fuel + drive', data=df_autos,
                                smoother=bs_wide, alpha=[21833888.8, 6460.38479])
    result = model.fit()
    result.predict(exog=car, exog_smooth=[[4200, 120]])

This uses the first car's fuel and drive categories and assumes 120 hp.
The prediction is inside the new knots but beyond the observed weights,
so the data provide little guidance about the shape of the curve there.
Changing the knots can also change the fit within the observed range.
Neither ``predict`` nor ``get_prediction`` evaluates the spline beyond
its outermost knots, for example at 4501 pounds.


References
^^^^^^^^^^

* Hastie, Trevor, and Robert Tibshirani. 1986. Generalized Additive Models. Statistical Science 1 (3): 297-310.
* Wood, Simon N. 2006. Generalized Additive Models: An Introduction with R. Texts in Statistical Science. Boca Raton, FL: Chapman & Hall/CRC.
* Wood, Simon N. 2017. Generalized Additive Models: An Introduction with R. Second edition. Chapman & Hall/CRC Texts in Statistical Science. Boca Raton: CRC Press/Taylor & Francis Group.


Module Reference
----------------

.. module:: statsmodels.gam.generalized_additive_model
   :synopsis: Generalized Additive Models
.. currentmodule:: statsmodels.gam.generalized_additive_model

Model Class
^^^^^^^^^^^

.. autosummary::
   :toctree: generated/

   GLMGam
   LogitGam

Constrained fitting with ``fit_constrained`` is unavailable for
`GLMGam` and `LogitGam`, including when all smoothing weights are zero.

Results Classes
^^^^^^^^^^^^^^^

.. autosummary::
   :toctree: generated/

   GLMGamResults

Smooth Basis Functions
^^^^^^^^^^^^^^^^^^^^^^

.. module:: statsmodels.gam.smooth_basis
   :synopsis: Classes for Spline and other Smooth Basis Function

.. currentmodule:: statsmodels.gam.smooth_basis

Currently there is verified support for two spline bases

.. autosummary::
   :toctree: generated/

   BSplines
   CyclicCubicSplines

`statsmodels.gam.smooth_basis` includes additional splines and a (global)
polynomial smoother basis but those have not been verified yet.

Cross-Validation
^^^^^^^^^^^^^^^^

.. module:: statsmodels.gam.gam_cross_validation.gam_cross_validation
   :synopsis: K-fold cross-validation for GAM smoothing parameters

.. currentmodule:: statsmodels.gam.gam_cross_validation.gam_cross_validation

.. autosummary::
   :toctree: generated/

   MultivariateGAMCVPath

Families and Link Functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The distribution families in `GLMGam` are the same as for GLM and so are
the corresponding link functions.
Current unit tests only cover Gaussian and Poisson, and GLMGam might not
work for all options that are available in GLM.
