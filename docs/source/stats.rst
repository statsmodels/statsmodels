.. module:: statsmodels.stats
   :synopsis: Statistical methods and tests

.. currentmodule:: statsmodels.stats

.. _stats:


Statistics :mod:`stats`
=======================

This section collects various statistical tests and tools.
Some can be used independently of any models, some are intended as extension to the
models and model results.

API Warning: The functions and objects in this category are spread out in
various modules and might still be moved around. We expect that in future the
statistical tests will return class instances with more informative reporting
instead of only the raw numbers.


.. _stattools:


Residual Diagnostics and Specification Tests
--------------------------------------------

.. module:: statsmodels.stats.stattools
   :synopsis: Statistical methods and tests that do not fit into other categories

Autocorrelation
~~~~~~~~~~~~~~~

.. currentmodule:: statsmodels.stats.stattools

.. autosummary::
   :toctree: generated/

   durbin_watson

.. module:: statsmodels.stats.diagnostic
   :synopsis: Statistical methods and tests to diagnose model fit problems

.. currentmodule:: statsmodels.stats.diagnostic

.. autosummary::
   :toctree: generated/

   acorr_breusch_godfrey
   acorr_ljungbox
   acorr_lm
   LMTestResult

Forecast Evaluation
~~~~~~~~~~~~~~~~~~~

.. currentmodule:: statsmodels.stats.diagnostic

.. autosummary::
   :toctree: generated/

   pesaran_timmermann
   PesaranTimmermannResult

.. currentmodule:: statsmodels.tsa.stattools

.. autosummary::
   :toctree: generated/

   diebold_mariano_test
   DieboldMarianoResult
   clark_west_test
   ClarkWestResult


Heteroscedasticity
~~~~~~~~~~~~~~~~~~

.. currentmodule:: statsmodels.stats.diagnostic

.. autosummary::
   :toctree: generated/

   het_arch
   het_breuschpagan
   het_goldfeldquandt
   GoldfeldQuandtResult
   het_white

Kurtosis
~~~~~~~~

.. currentmodule:: statsmodels.stats.stattools

.. autosummary::
   :toctree: generated/

   robust_kurtosis
   expected_robust_kurtosis

Normality
~~~~~~~~~

.. currentmodule:: statsmodels.stats.stattools

.. autosummary::
   :toctree: generated/

   jarque_bera
   omni_normtest

Outliers and Influence
~~~~~~~~~~~~~~~~~~~~~~

.. module:: statsmodels.stats.outliers_influence
   :synopsis: Statistical methods and measures for outliers and influence

.. currentmodule:: statsmodels.stats.outliers_influence

.. autosummary::
   :toctree: generated/

   OLSInfluence
   GLMInfluence
   MLEInfluence
   variance_inflation_factor

Multicollinearity
~~~~~~~~~~~~~~~~~

.. module:: statsmodels.stats.multicollinearity
   :synopsis: Measures and diagnostics for multicollinearity

.. currentmodule:: statsmodels.stats.multicollinearity

.. autosummary::
   :toctree: generated/

   vif
   vif_ridge
   collinear_index

Skewness
~~~~~~~~

.. currentmodule:: statsmodels.stats.stattools

.. autosummary::
   :toctree: generated/
   
   medcouple
   robust_skewness

Stability
~~~~~~~~~

.. currentmodule:: statsmodels.stats.diagnostic

.. autosummary::
   :toctree: generated/

   breaks_cusumolsresid
   breaks_hansen
   recursive_olsresiduals

Specification test
~~~~~~~~~~~~~~~~~~

.. currentmodule:: statsmodels.stats.diagnostic

.. autosummary::
   :toctree: generated/

   compare_cox
   compare_encompassing
   compare_j
   compare_vuong
   NonNestedTestResult
   VuongTestResult
   spec_white
   linear_harvey_collier
   linear_lm
   linear_rainbow
   linear_reset

See also the notes on :ref:`notes on regression diagnostics <diagnostics>`

Sandwich Robust Covariances
---------------------------

The following functions calculate covariance matrices and standard errors for
the parameter estimates that are robust to heteroscedasticity and
autocorrelation in the errors. Similar to the methods that are available
for the LinearModelResults, these methods are designed for use with OLS.

.. currentmodule:: statsmodels.stats

.. autosummary::
   :toctree: generated/

   sandwich_covariance.cov_hac
   sandwich_covariance.cov_nw_panel
   sandwich_covariance.cov_nw_groupsum
   sandwich_covariance.cov_cluster
   sandwich_covariance.cov_cluster_2groups
   sandwich_covariance.cov_white_simple
   sandwich_covariance.weights_bartlett
   sandwich_covariance.weights_uniform

The following are standalone versions of the heteroscedasticity robust
standard errors attached to LinearModelResults

.. autosummary::
   :toctree: generated/

   sandwich_covariance.cov_hc0
   sandwich_covariance.cov_hc1
   sandwich_covariance.cov_hc2
   sandwich_covariance.cov_hc3

   sandwich_covariance.se_cov


Goodness of Fit Tests and Measures
----------------------------------

some tests for goodness of fit for univariate distributions

.. module:: statsmodels.stats.gof
   :synopsis: Goodness of fit measures and tests

.. currentmodule:: statsmodels.stats.gof

.. autosummary::
   :toctree: generated/

   powerdiscrepancy
   gof_chisquare_discrete
   gof_binning_discrete
   chisquare_effectsize
   chisquare
   ChisquareResult

.. currentmodule:: statsmodels.stats.diagnostic

.. autosummary::
   :toctree: generated/

   anderson_statistic
   normal_ad
   kstest_exponential
   kstest_fit
   kstest_normal
   lilliefors

Non-Parametric Tests
--------------------

.. module:: statsmodels.sandbox.stats.runs
   :synopsis: Experimental statistical methods and tests to analyze runs

.. currentmodule:: statsmodels.sandbox.stats.runs

.. autosummary::
   :toctree: generated/

   mcnemar
   symmetry_bowker
   median_test_ksample
   runstest_1samp
   runstest_2samp

.. currentmodule:: statsmodels.stats.descriptivestats

.. autosummary::
   :toctree: generated/

   sign_test

.. currentmodule:: statsmodels.stats.nonparametric

.. autosummary::
   :toctree: generated/

   rank_compare_2indep
   rank_compare_2ordinal
   samplesize_rank_compare_onetail
   SamplesizeRankCompareResult
   RankCompareResult
   ProbSuperiorResult
   TostProbSuperiorResult
   cohensd2problarger
   prob_larger_continuous
   rankdata_2samp
   jonckheere_terpstra
   JonckheereTerpstraResult


Descriptive Statistics
----------------------

.. module:: statsmodels.stats.descriptivestats
   :synopsis: Descriptive statistics

.. currentmodule:: statsmodels.stats.descriptivestats

.. autosummary::
   :toctree: generated/

   describe
   Description

.. _interrater:

Interrater Reliability and Agreement
------------------------------------

The main function that statsmodels has currently available for interrater
agreement measures and tests is Cohen's Kappa. Fleiss' Kappa is currently
only implemented as a measures but without associated results statistics.
Krippendorff's alpha measures agreement for nominal, ordinal, interval and
ratio data with any number of raters and missing ratings, with a bootstrap
confidence interval in :func:`krippendorff_alpha_bootstrap`.

.. module:: statsmodels.stats.inter_rater
.. currentmodule:: statsmodels.stats.inter_rater

.. autosummary::
   :toctree: generated/

   cohens_kappa
   fleiss_kappa
   krippendorff_alpha
   krippendorff_alpha_bootstrap
   KrippendorffAlphaBootstrapResult
   to_table
   aggregate_raters

Multiple Tests and Multiple Comparison Procedures
-------------------------------------------------

`multipletests` is a function for p-value correction, which includes p-value
correction based on fdr in `fdrcorrection` and based on local fdr in
`local_fdr_correction`.
`tukeyhsd` performs simultaneous testing for the comparison of (independent) means.
These three functions are verified.
GroupsStats and MultiComparison are convenience classes to multiple comparisons similar
to one way ANOVA, but still in development.
`MultiComparison.dunnett_t3` performs Dunnett's T3 test for the pairwise comparison of
means when the variances differ across groups.

.. module:: statsmodels.sandbox.stats.multicomp
   :synopsis: Experimental methods for controlling size while performing multiple comparisons


.. currentmodule:: statsmodels.stats.multitest

.. autosummary::
   :toctree: generated/

   multipletests
   fdrcorrection
   local_fdr_correction
   LocalFDRCorrectionResult

.. currentmodule:: statsmodels.sandbox.stats.multicomp

.. autosummary::
   :toctree: generated/

   GroupsStats
   MultiComparison
   TukeyHSDResults
   tukeyhsd

.. module:: statsmodels.stats.multicomp
   :synopsis: Methods for controlling size while performing multiple comparisons

.. currentmodule:: statsmodels.stats.multicomp

.. autosummary::
   :toctree: generated/

   pairwise_tukeyhsd

.. module:: statsmodels.stats.multitest
   :synopsis: Multiple testing p-value and FDR adjustments

.. currentmodule:: statsmodels.stats.multitest

.. autosummary::
   :toctree: generated/

   local_fdr
   fdrcorrection_twostage
   NullDistribution
   RegressionFDR

.. module:: statsmodels.stats.knockoff_regeffects
   :synopsis: Regression Knock-Off Effects

.. currentmodule:: statsmodels.stats.knockoff_regeffects

.. autosummary::
   :toctree: generated/

   CorrelationEffects
   OLSEffects
   ForwardEffects
   RegModelEffects

The following functions are not (yet) public

.. currentmodule:: statsmodels.sandbox.stats.multicomp

.. autosummary::
   :toctree: generated/

   varcorrection_pairs_unbalanced
   varcorrection_pairs_unequal
   varcorrection_unbalanced
   varcorrection_unequal

   StepDown
   catstack
   ccols
   compare_ordered
   distance_st_range
   get_tukeyQcrit
   homogeneous_subsets
   maxzero
   maxzerodown
   mcfdr
   qcrit
   randmvn
   rankdata
   rejectionline
   set_partition
   set_remove_subs
   tiecorrect


.. currentmodule:: statsmodels.stats.multitest

.. autosummary::
   :toctree: generated/

   _ecdf


.. _tost:

Basic Statistics and t-Tests with frequency weights
---------------------------------------------------

Besides basic statistics, like mean, variance, covariance and correlation for
data with case weights, the classes here provide one and two sample tests
for means. The t-tests have more options than those in scipy.stats, but are
more restrictive in the shape of the arrays. Confidence intervals for means
are provided based on the same assumptions as the t-tests.

Additionally, tests for equivalence of means are available for one sample and
for two, either paired or independent, samples. These tests are based on TOST,
two one-sided tests, which have as null hypothesis that the means are not
"close" to each other.

.. module:: statsmodels.stats.weightstats
   :synopsis: Weighted statistics

.. currentmodule:: statsmodels.stats.weightstats

.. autosummary::
   :toctree: generated/

   DescrStatsW
   CompareMeans
   ttest_ind
   ttost_ind
   ttost_paired
   ztest
   ztost
   zconfint

weightstats also contains tests and confidence intervals based on summary
data

.. currentmodule:: statsmodels.stats.weightstats

.. autosummary::
   :toctree: generated/

   _tconfint_generic
   _tstat_generic
   _zconfint_generic
   _zstat_generic
   _zstat_generic2


Power and Sample Size Calculations
----------------------------------

The :mod:`power` module currently implements power and sample size calculations
for the t-tests, normal based test, F-tests and Chisquare goodness of fit test.
The implementation is class based, but the module also provides
three shortcut functions, ``tt_solve_power``, ``tt_ind_solve_power`` and
``zt_ind_solve_power`` to solve for any one of the parameters of the power
equations.


.. module:: statsmodels.stats.power
   :synopsis: Power and size calculations for common tests

.. currentmodule:: statsmodels.stats.power

.. autosummary::
   :toctree: generated/

   TTestIndPower
   TTestPower
   GofChisquarePower
   NormalIndPower
   FTestAnovaPower
   FTestPower
   normal_power_het
   normal_sample_size_one_tail
   tt_solve_power
   tt_ind_solve_power
   zt_ind_solve_power


.. _proportion_stats:

Proportion
----------

Also available are hypothesis test, confidence intervals and effect size for
proportions that can be used with NormalIndPower.

.. module:: statsmodels.stats.proportion
   :synopsis: Tests for proportions

.. currentmodule:: statsmodels.stats.proportion

.. autosummary::
   :toctree: generated

   proportion_confint
   proportion_effectsize

   binom_test
   binom_test_reject_interval
   binom_tost
   binom_tost_reject_interval

   multinomial_proportions_confint

   proportions_ztest
   proportions_ztost
   proportions_chisquare
   proportions_chisquare_allpairs
   proportions_chisquare_pairscontrol

   power_binom_tost
   power_ztost_prop
   samplesize_confint_proportion

Statistics for two independent samples
Status: experimental, API might change, added in 0.12

.. autosummary::
   :toctree: generated

   test_proportions_2indep
   Proportions2indepTestResult
   confint_proportions_2indep
   power_proportions_2indep
   PowerProportionsResult
   tost_proportions_2indep
   TostProportionsResult
   samplesize_proportions_2indep_onetail
   score_test_proportions_2indep
   ScoreTestProportionsResult
   _score_confint_inversion

Statistics for two paired samples
Status: experimental, API might change

.. autosummary::
   :toctree: generated

   confint_proportions_paired


Rates
-----

Statistical functions for rates. This currently includes hypothesis tests for
two independent samples.
See also example notebook for an overview
`Poisson Rates <examples/notebooks/generated/stats_poisson.ipynb>`_

Status: experimental, API might change, added in 0.12, refactored and enhanced
in 0.14

.. module:: statsmodels.stats.rates
   :synopsis: Tests for Poisson rates

.. currentmodule:: statsmodels.stats.rates

statistical function for one sample

.. autosummary::
   :toctree: generated

   test_poisson
   PoissonTestResult
   confint_poisson
   confint_quantile_poisson
   tolerance_int_poisson

statistical function for two independent samples

.. autosummary::
   :toctree: generated

   test_poisson_2indep
   PoissonTest2indepResult
   etest_poisson_2indep
   confint_poisson_2indep
   tost_poisson_2indep
   TostPoissonResult
   nonequivalence_poisson_2indep
   NonequivalencePoissonResult

functions for statistical power

.. autosummary::
   :toctree: generated

   PowerResult
   power_poisson_ratio_2indep
   PowerRatioResult
   power_equivalence_poisson_2indep
   PowerEquivalenceResult
   power_poisson_diff_2indep
   PowerDiffResult
   power_negbin_ratio_2indep
   PowerNegbinRatioResult
   power_equivalence_neginb_2indep


Multivariate
------------

Statistical functions for multivariate samples.

This includes hypothesis test and confidence intervals for mean of sample
of multivariate observations and hypothesis tests for the structure of a
covariance matrix.

Status: experimental, API might change, added in 0.12

.. module:: statsmodels.stats.multivariate
   :synopsis: Statistical functions for multivariate samples.

.. currentmodule:: statsmodels.stats.multivariate

.. autosummary::
   :toctree: generated

   test_mvmean
   confint_mvmean
   confint_mvmean_fromstats
   test_mvmean_2indep
   HotellingResult
   test_cov
   test_cov_blockdiagonal
   test_cov_diagonal
   test_cov_oneway
   CovOnewayResult
   test_cov_spherical
   CovTestResult

.. module:: statsmodels.stats.multivariate_tools
   :synopsis: Tools for multivariate analysis

.. currentmodule:: statsmodels.stats.multivariate_tools

.. autosummary::
   :toctree: generated

   cancorr
   cc_ranktest
   CCRankTestResult
   cc_stats
   CCStatsResult


.. _oneway_stats:

Oneway Anova
------------

Hypothesis test, confidence intervals and effect size for oneway analysis of
k samples.

Status: experimental, API might change, added in 0.12

.. module:: statsmodels.stats.oneway
   :synopsis: Statistical functions for oneway analysis, Anova.

.. currentmodule:: statsmodels.stats.oneway

.. autosummary::
   :toctree: generated


   anova_oneway
   anova_generic
   AnovaResult
   equivalence_oneway
   equivalence_oneway_generic
   EquivalenceOnewayResult
   power_equivalence_oneway
   _power_equivalence_oneway_emp

   test_scale_oneway
   ScaleAnovaResult
   equivalence_scale_oneway
   ScaleEquivalenceResult

   confint_effectsize_oneway
   ConfintEffectSizeResult
   confint_noncentrality
   convert_effectsize_fsqu
   EffectSizeFsquResult
   effectsize_oneway
   f2_to_wellek
   fstat_to_wellek
   wellek_to_f2
   _fstat2effectsize
   FstatEffectSizeResult

   scale_transform
   simulate_power_equivalence_oneway
   SimulatePowerEquivalenceResult


.. _robust_stats:

Robust, Trimmed Statistics
--------------------------

Statistics for samples that are trimmed at a fixed fraction. This includes
class TrimmedMean for one sample statistics. It is used in `stats.oneway`
for trimmed "Yuen" Anova.

Status: experimental, API might change, added in 0.12

.. module:: statsmodels.stats.robust_compare
   :synopsis: Trimmed sample statistics.

.. currentmodule:: statsmodels.stats.robust_compare

.. autosummary::
   :toctree: generated

   TrimmedMean
   scale_transform
   trim_mean
   trimboth


Moment Helpers
--------------

When there are missing values, then it is possible that a correlation or
covariance matrix is not positive semi-definite. The following
functions can be used to find a correlation or covariance matrix that is
positive definite and close to the original matrix.
Additional functions estimate spatial covariance matrix and regularized
inverse covariance or precision matrix.

.. module:: statsmodels.stats.correlation_tools
   :synopsis: Procedures for ensuring correlations are positive semi-definite

.. currentmodule:: statsmodels.stats.correlation_tools

.. autosummary::
   :toctree: generated/

   corr_clipped
   corr_nearest
   corr_nearest_factor
   corr_thresholded
   cov_nearest
   CovNearestResult
   cov_nearest_factor_homog
   FactoredPSDMatrix
   kernel_covariance

.. currentmodule:: statsmodels.stats.regularized_covariance

.. autosummary::
   :toctree: generated/

   RegularizedInvCovariance

Correlation Consistent at the Normal Distribution
--------------------------------------------------

Rank-based correlation estimators (Gaussian-rank, Spearman, Kendall's tau,
and quadrant correlation) can be transformed so that they are consistent
estimators of the Pearson correlation when the underlying data are jointly
normal.

.. module:: statsmodels.stats.covariance
   :synopsis: Correlation and covariance estimators consistent at the normal distribution

.. currentmodule:: statsmodels.stats.covariance

.. autosummary::
   :toctree: generated/

   transform_corr_normal
   corr_normal_scores
   corr_quadrant
   corr_rank

These are utility functions to convert between central and non-central moments, skew,
kurtosis and cummulants.

.. module:: statsmodels.stats.moment_helpers
   :synopsis: Tools for converting moments

.. currentmodule:: statsmodels.stats.moment_helpers

.. autosummary::
   :toctree: generated/

   cum2mc
   mc2mnc
   mc2mvsk
   mnc2cum
   mnc2mc
   mnc2mvsk
   mvsk2mc
   mvsk2mnc
   cov2corr
   Cov2CorrResult
   corr2cov
   se_cov


Mediation Analysis
------------------

Mediation analysis focuses on the relationships among three key variables:
an 'outcome', a 'treatment', and a 'mediator'. Since mediation analysis is a
form of causal inference, there are several assumptions involved that are
difficult or impossible to verify. Ideally, mediation analysis is conducted in
the context of an experiment such as this one in which the treatment is
randomly assigned. It is also common for people to conduct mediation analyses
using observational data in which the treatment may be thought of as an
'exposure'. The assumptions behind mediation analysis are even more difficult
to verify in an observational setting.

.. module:: statsmodels.stats.mediation
   :synopsis: Mediation analysis

.. currentmodule:: statsmodels.stats.mediation

.. autosummary::
   :toctree: generated/

   Mediation
   MediationResults


Intervening Variable Analysis
------------------

Intervening Variable analysis is similary to Mediation analysis, but without 
the restraints of causal inference. In particular, intervening variable 
analysis measures the indirect effect of a treatment variable on an outcome 
variable via an intervening variable (also called a mediator). There are 
two methods of analysis currenlty implemented, Sobel's classic method as 
well as bootstrapping techniques.

.. module:: statsmodels.stats.intervening_variable
   :synopsis: Intervening Variable Anlaysis

.. currentmodule:: statsmodels.stats.intervening_variable

.. autosummary::
   :toctree: generated/

   InterveningVariable
   InterveningVariableResults
   
   


Oaxaca-Blinder Decomposition
----------------------------

The Oaxaca-Blinder, or Blinder-Oaxaca as some call it, decomposition attempts to explain
gaps in means of groups. It uses the linear models of two given regression equations to
show what is explained by regression coefficients and known data and what is unexplained
using the same data. There are two types of Oaxaca-Blinder decompositions, the two-fold
and the three-fold, both of which can and are used in Economics Literature to discuss
differences in groups. This method helps classify discrimination or unobserved effects.
This function attempts to port the functionality of the oaxaca command in STATA to Python.

.. module:: statsmodels.stats.oaxaca
   :synopsis: Oaxaca-Blinder Decomposition

.. currentmodule:: statsmodels.stats.oaxaca

The decomposition results' :meth:`OaxacaResults.summary` method returns a
formatted string, which can be assigned to a variable or written to a file.
It no longer prints to standard output. Code that relied on this printing
behavior should use ``print(result.summary())`` to display the summary.
The returned text preserves the effect order and five-decimal formatting
and has no trailing newline; explicit ``print`` adds the newline as before.

.. autosummary::
   :toctree: generated/

   OaxacaBlinder
   OaxacaResults


Distance Dependence Measures
----------------------------

Distance dependence measures and the Distance Covariance (dCov) test.

.. module:: statsmodels.stats.dist_dependence_measures
   :synopsis: Distance Dependence Measures

.. currentmodule:: statsmodels.stats.dist_dependence_measures

.. autosummary::
   :toctree: generated/

   distance_covariance_test
   distance_statistics
   distance_correlation
   distance_covariance
   distance_variance


Meta-Analysis
-------------

Functions for basic meta-analysis of a collection of sample statistics.

Examples can be found in the notebook

 * `Meta-Analysis <examples/notebooks/generated/metaanalysis1.ipynb>`_

Status: experimental, API might change, added in 0.12

.. module:: statsmodels.stats.meta_analysis
   :synopsis: Meta-Analysis

.. currentmodule:: statsmodels.stats.meta_analysis

.. autosummary::
   :toctree: generated/

   combine_effects
   effectsize_2proportions
   effectsize_smd
   CombineResults
   HomogeneityTestResult

The module also includes internal functions to compute random effects
variance.


.. autosummary::
   :toctree: generated/

   _fit_tau_iter_mm
   _fit_tau_iterative
   _fit_tau_mm
