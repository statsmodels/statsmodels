.. currentmodule:: statsmodels.base.gmm


.. _gmm:


Generalized Method of Moments :mod:`gmm`
========================================

:mod:`statsmodels.base.gmm` and :mod:`statsmodels.regression.gmm` contain model
classes and functions that are based on estimation with Generalized Method of
Moments.

GMM takes arbitrary non-linear moment conditions and calculates the estimates
either for a given weighting matrix or iteratively by alternating between estimating
the optimal weighting matrix and estimating the parameters. Implementing models with
different moment conditions is done by subclassing GMM. In the minimal implementation
only the moment conditions, `momcond`, have to be defined. The number of moment
conditions is taken from the number of columns of `instrument` and the number of
parameters from the number of columns of `exog`. A model without `instrument` has to
give `k_moms` when it is created, otherwise `fit` raises a TypeError, and a model
without `exog` should give `k_params`, which for example the option
``wargs={"ddof": "k_params"}`` of `fit` uses. `fit` needs `start_params` unless the
subclass defines a `fitstart` method that returns them.

`IVGMM` and `NonlinearIVGMM` estimate instrumental variables models with a
linear and a nonlinear conditional mean. Like the generic class, they use
numerical optimizers and do not take the linear structure into account.
linearmodels (``linearmodels.iv``) has specific implementations for linear
instrumental variables models (``IV2SLS``, ``IVGMM`` and ``IVGMMCUE``).

.. deprecated:: 0.16.0

   ``GMM`` and ``GMMResults`` have moved from
   ``statsmodels.sandbox.regression.gmm`` to :mod:`statsmodels.base.gmm`, and
   ``IVGMM``, ``IVGMMResults`` and ``NonlinearIVGMM`` to
   :mod:`statsmodels.regression.gmm`. The old location is deprecated and will
   be removed in statsmodels 0.18.0. ``IV2SLS``, ``IVRegressionResults``,
   ``LinearIVGMM`` and ``spec_hausman`` are deprecated and will be removed
   in statsmodels 0.18.0.


Module Reference
""""""""""""""""

.. module:: statsmodels.base.gmm
   :synopsis: A framework for implementing Generalized Method of Moments (GMM)

.. autosummary::
   :toctree: generated/

   GMM
   GMMResults

.. module:: statsmodels.regression.gmm
   :synopsis: Instrumental variables estimation with Generalized Method of Moments

.. autosummary::
   :toctree: generated/

   IVGMM
   IVGMMResults
   NonlinearIVGMM
