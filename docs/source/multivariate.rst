.. module:: statsmodels.multivariate
   :synopsis: Models for multivariate data

.. currentmodule:: statsmodels.multivariate

.. _multivariate:


Multivariate Statistics :mod:`multivariate`
===========================================

This section includes methods and algorithms from multivariate statistics.


Principal Component Analysis
----------------------------

.. module:: statsmodels.multivariate.pca
   :synopsis: Principal Component Analaysis

.. currentmodule:: statsmodels.multivariate.pca

.. autosummary::
   :toctree: generated/

   PCA
   pca


Factor Analysis
---------------

.. currentmodule:: statsmodels.multivariate.factor

.. autosummary::
   :toctree: generated/

   Factor
   FactorResults


Factor Rotation
---------------

.. currentmodule:: statsmodels.multivariate.factor_rotation

.. autosummary::
   :toctree: generated/

   rotate_factors
   target_rotation
   procrustes
   promax


Canonical Correlation
---------------------

.. currentmodule:: statsmodels.multivariate.cancorr

.. autosummary::
   :toctree: generated/

   CanCorr
   CanCorr.transform
   select_cancorr_penalty
   CanCorr.permutation_test
   CanCorrRankTestResults

Permutation tests of canonical correlations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`CanCorr.permutation_test` provides an alternative to the existing
:meth:`CanCorr.corr_test` Wilks' lambda F approximation for ordinary CCA.
For :math:`m=\min(p,q)` ordered population canonical correlations, row
:math:`k` tests the nested hypothesis

.. math::

   H_k: \rho_k = \cdots = \rho_m = 0.

Rejecting row :math:`k` supports at least :math:`k` nonzero canonical
correlations. This is not a test of an isolated pair of fitted score columns.

The stepwise procedure follows `Winkler et al. (2020)
<https://doi.org/10.1016/j.neuroimage.2020.117065>`_. It constructs complete
orthonormal canonical score bases, including extra columns in the larger view.
For the second and later hypotheses it removes preceding directions from both
bases and re-estimates CCA in the remaining spaces for every row permutation.
Simply permuting the original data and comparing its second or third root
does not remove the association allowed by these hypotheses.

For each tail the statistic is :math:`-\log(\Lambda_k)`, where
:math:`\Lambda_k=\prod_{j=k}^m(1-r_j^2)`. With :math:`B` random permutations,
the raw p-value is :math:`(1+\#\{T_k^{(b)}\ge T_k\})/(B+1)`.
Closed testing reports :math:`p_k=\max_{j\le k}p_j^{raw}`, so reported p-values
are nondecreasing. Reporting fewer hypotheses with ``n_components`` retains
all original tail dimensions. The random generator is local and can be seeded.

The complementary columns are orthogonal in score space, corresponding to
separate within-view whitening before applying the procedure. A Euclidean
complement of coefficients in the original feature units can produce different
permutation statistics when the view sizes differ.

Use independent, identically distributed paired rows, full column rank in
each centered view, and :math:`n>p+q`. Here :math:`n` counts observations and
:math:`p,q` count variables in the two views. The sample-size condition avoids
canonical correlations forced to one by dimension alone. Nuisance regressors,
clustered observations and repeated measurements are not supported.
The first hypothesis has a randomization justification under independence
of the views. Zero covariance alone does not imply independence for arbitrary
distributions. Later hypotheses use estimated canonical directions; the
implementation warns that there is no general finite-sample level guarantee
or universal safe sample-size cutoff. Closed testing cannot repair a
miscalibrated individual test.

See the :doc:`worked example <examples/notebooks/generated/cancorr_permutation>`
for seeded permutation p-values and a comparison with the F approximation.

Ridge canonical correlation
~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`CanCorr` accepts two nonnegative ``penalty`` values for the exog
and endog views. A scalar applies the same value to both. The default zero
penalties retain ordinary CCA, including its collinearity checks and F tests.
Positive penalties permit collinear variables and more variables than
observations. No additional runtime dependencies are required.

For centered training views, write their sample covariance blocks as
:math:`S_{xx}`, :math:`S_{yy}`, and :math:`S_{xy}`. Ridge CCA uses

.. math::

   M = (S_{xx}+\lambda_x I)^{-1/2} S_{xy}
       (S_{yy}+\lambda_y I)^{-1/2},
   \qquad \lambda_x=\alpha_x\frac{\operatorname{tr}(S_{xx})}{p},
   \quad \lambda_y=\alpha_y\frac{\operatorname{tr}(S_{yy})}{q}.

The ``penalty`` argument specifies :math:`(\alpha_x,\alpha_y)`. With
``standardize=True``, sample standard deviations are estimated before these
covariances, using only training observations. Constant columns receive scale
one and are allowed in penalized views; a zero-penalty view must be full rank.
The implementation uses thin SVDs instead of forming and inverting large
feature covariance matrices.

``penalized_roots`` contains the singular values of this ridge problem.
``cancorr`` contains the Pearson correlations of its training score pairs.
These quantities generally differ. The pairs are ordered by the penalized
objective, so their Pearson correlations need not decrease. The fitted
coefficients and training means define :meth:`CanCorr.transform`; new data
are never centered or standardized using their own estimated parameters.

:func:`select_cancorr_penalty` selects a pair from a supplied grid by shuffled
K-fold cross-validation. Each fold fits its own centering, scaling and model,
and evaluates the signed Pearson correlation of the first held-out score
pair. The returned model is refitted on all supplied training rows. Select
penalties on training data and evaluate the final model on separate test
observations. The helper does not promise to improve every component or
outperform a particular fixed penalty.

.. code-block:: python

   from statsmodels.multivariate.api import select_cancorr_penalty

   grid = [(a, b) for a in (0.01, 0.1, 1) for b in (0.01, 0.1, 1)]
   selected = select_cancorr_penalty(
       y_train, x_train, grid, cv=5, standardize=True, rng=123
   )
   x_scores, y_scores = selected.model.transform(x_test, y_test)

The existing :meth:`CanCorr.corr_test` F approximation is unavailable for
positive penalties. This feature adds ridge estimation and penalty selection;
it does not add a significance test for penalized fits.

See the :doc:`ridge CCA example <examples/notebooks/generated/ridge_cancorr>`
for a self-contained wide-data example. The underlying method is described
by H. D. Vinod (1976), *Canonical ridge and econometrics of joint production*,
Journal of Econometrics 4(2), 147-166, doi:10.1016/0304-4076(76)90010-5.


MANOVA
------

.. currentmodule:: statsmodels.multivariate.manova

.. autosummary::
   :toctree: generated/

   MANOVA


Repeated-measures data
^^^^^^^^^^^^^^^^^^^^^^

MANOVA can be used for repeated-measures analyses when the repeated
measurements are represented as multiple dependent variables. In this
wide-format representation, each subject contributes one row, with
separate columns for measurements taken under different conditions
or at different time points.

The multivariate model can test hypotheses about predictors and
linear combinations of the dependent variables. Questions about
within-subject effects require appropriate specification of
multivariate contrasts.

The :class:`MANOVA` implementation is based on multivariate
regression and provides multivariate hypothesis tests through
:meth:`MANOVA.mv_test`. It does not provide a dedicated
repeated-measures interface or automatically construct
within-subject contrasts.

MANOVA and univariate repeated-measures ANOVA have different
formulations and assumptions. For longitudinal data in long format,
particularly when observations are unbalanced or incomplete,
linear mixed-effects models and generalized estimating equations
may also be appropriate. See :ref:`anova_ref` for an overview
of these alternatives.


MultivariateOLS
---------------

`_MultivariateOLS` is a model class with limited features. Currently it
supports multivariate hypothesis tests and is used as backend for MANOVA.

.. currentmodule:: statsmodels.multivariate.multivariate_ols

.. autosummary::
   :toctree: generated/

   _MultivariateOLS
   _MultivariateOLSResults
   MultivariateTestResults


Multivariate Least Squares
---------------------------

`MultivariateLS` is a multivariate least-squares model for a set of
continuous, jointly-modeled response variables.

.. currentmodule:: statsmodels.multivariate.multivariate_ols

.. autosummary::
   :toctree: generated/

   MultivariateLS
   MultivariateLSResults
