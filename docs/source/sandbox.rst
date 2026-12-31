.. _sandbox:


Sandbox
=======

.. deprecated:: 0.16.0

   The sandbox is being retired. Its tested and documented parts have moved
   into statsmodels, and everything else in ``statsmodels.sandbox`` is
   deprecated and will be removed in statsmodels 0.18.0. Every
   deprecated name raises a ``FutureWarning`` that names its replacement.

The table shows where the parts of the sandbox went.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Sandbox module
     - New location or replacement
   * - ``sandbox.stats.runs``
     - ``Runs``, ``runstest_1samp`` and ``runstest_2samp`` moved to
       :mod:`statsmodels.stats.runs`. ``median_test_ksample`` is deprecated
       for :func:`scipy.stats.median_test`; ``RunsProb`` and
       ``TotalRunsProb`` are deprecated.
   * - ``sandbox.stats.multicomp``
     - ``MultiComparison``, ``TukeyHSDResults`` and the Tukey HSD function
       ``tukeyhsd`` moved to :mod:`statsmodels.stats.multicomp`. The other
       functions are deprecated; the Studentized range distribution is
       :data:`scipy.stats.studentized_range`.
   * - ``sandbox.regression.gmm``
     - ``GMM`` and ``GMMResults`` moved to :mod:`statsmodels.base.gmm`;
       ``IVGMM``, ``NonlinearIVGMM`` and ``IVGMMResults`` moved to
       :mod:`statsmodels.regression.gmm`. ``IV2SLS``, ``LinearIVGMM``,
       ``IVRegressionResults``, ``spec_hausman`` and ``DistQuantilesGMM``
       are deprecated; linear instrumental variable models are available in
       the linearmodels package.
   * - ``sandbox.regression.predstd``
     - Deprecated. Use ``get_prediction`` of the regression results.
   * - ``sandbox.regression.penalized``
     - ``TheilGLS`` moved to :mod:`statsmodels.regression.penalized`, with
       ``TheilGLSResults`` for ``TheilRegressionResults``. The helpers
       ``next_odd`` and ``coef_restriction_*`` are deprecated.
   * - ``sandbox.distributions``
     - ``ACSkewT_gen`` moved to :mod:`statsmodels.distributions.skewt`. The
       other distributions are deprecated for the distributions in
       :mod:`scipy.stats` and for
       :class:`statsmodels.distributions.edgeworth.ExpandedNormal`.
   * - ``sandbox.nonparametric.kernels``
     - The kernel classes moved to :mod:`statsmodels.nonparametric.kde_kernels`;
       :class:`statsmodels.nonparametric.kde.KDEUnivariate` selects them with
       its ``kernel`` argument. ``NdKernel`` and the smoothing methods of the
       kernels are deprecated.
   * - ``sandbox.nonparametric.smoothers``
     - Deprecated. Use :class:`statsmodels.nonparametric.kernel_regression.KernelReg`
       with ``reg_type="lc"`` and :meth:`numpy.polynomial.Polynomial.fit`.
   * - ``sandbox.panel``
     - Deprecated.
   * - ``sandbox.tsa``
     - Deprecated. ``ArmaFft`` and ``spdar1`` are replaced by
       :class:`statsmodels.tsa.arima_process.ArmaProcess` and
       :func:`statsmodels.tsa.arima_process.arma_periodogram`; the moving
       window statistics by the rolling methods of pandas and the filters of
       :mod:`scipy.ndimage`.
   * - ``sandbox.tools``
     - Deprecated. The cross-validation iterators are available in
       scikit-learn (``sklearn.model_selection``); ``pca`` and ``pcasvd``
       are replaced by :class:`statsmodels.multivariate.pca.PCA`.


Module Reference
----------------

Time Series analysis :mod:`tsa`
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In this part we develop models and functions that will be useful for time
series analysis. Most of the models and function have been moved to
:mod:`statsmodels.tsa`.

Moving Window Statistics
""""""""""""""""""""""""

.. deprecated:: 0.16.0

   The moving window statistics in ``statsmodels.sandbox.tsa.movstat`` are
   deprecated and will be removed in statsmodels 0.18.0.

Most moving window statistics, like rolling mean, moments (up to 4th order), min,
max, mean, and variance, are covered by the functions for `Moving (rolling)
statistics/moments <https://pandas.pydata.org/docs/user_guide/window.html>`_ in Pandas.
The filters :func:`scipy.ndimage.uniform_filter1d`,
:func:`scipy.ndimage.rank_filter` and :func:`scipy.ndimage.median_filter`
with ``mode="nearest"`` repeat the first and last value at the edges, as the
deprecated functions do.

.. module:: statsmodels.sandbox.tsa
   :synopsis: Experimental time-series analysis models

.. currentmodule:: statsmodels.sandbox.tsa

.. autosummary::
   :toctree: generated/

   movstat.movorder
   movstat.movmean
   movstat.movvar
   movstat.movmoment
