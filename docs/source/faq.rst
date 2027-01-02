:orphan:

.. currentmodule:: statsmodels

.. _faq:

Frequently Asked Question
=========================

.. contents:: Questions
   :local:
   :depth: 1

What is statsmodels?
--------------------

statsmodels is a Python package that provides a collection of widely-used
statistical models. While statsmodels historically has an econometrics-heavy
user base, the package is designed to be useful to a large variety of
statistical use cases. In comparison with other Python-based modelling
tools, statsmodels focuses more heavily on the statistics and diagnostics
underlying the models than having the most cutting-edge or predictive models.

.. _endog-exog-faq:

What do endog and exog mean?
----------------------------

These are shorthand for endogenous and exogenous variables. You might be more
comfortable with the common ``y`` and ``X`` notation in linear models.
Sometimes the endogenous variable ``y`` is called a dependent variable.
Likewise, sometimes the exogenous variables ``X`` are called the independent
variables. You can read about this in greater detail at :ref:`endog_exog`

.. _missing-faq:

How does statsmodels handle missing data?
-----------------------------------------

Many models take the ``missing`` keyword argument. With ``missing="drop"``
the observations with a missing value are removed before estimation, and with
``missing="raise"`` an error is raised. The default, ``"none"``, does not
remove anything, and for example :class:`~statsmodels.regression.linear_model.OLS`
then raises a ``MissingDataError`` if the data contain NaN. You can find more
information in the docstring of
:class:`statsmodels.base.Model <statsmodels.base.model.Model>`.

Infinite values are not treated as missing: they raise the same error also with
``missing="drop"``. Replace them with NaN first, for example with
``data.replace([np.inf, -np.inf], np.nan)``.

The state space time series models, such as
:class:`~statsmodels.tsa.statespace.sarimax.SARIMAX`,
:class:`~statsmodels.tsa.statespace.structural.UnobservedComponents` and
:class:`~statsmodels.tsa.arima.model.ARIMA`, are different. Dropping rows
would change the spacing of the series, so ``missing="drop"`` has no effect on
these models: it gives a ``FutureWarning`` and will raise an error after
statsmodels 0.18. Leave ``missing`` out. Missing values (NaN) in ``endog`` are
handled by
the Kalman filter, so you can leave them in the series. (The other estimation
methods of ARIMA, such as ``"innovations_mle"`` or ``"yule_walker"``, raise an
error instead.) Missing values in ``exog`` raise an error: fill or interpolate
them before you create the model.

.. code-block:: python

    import numpy as np
    import pandas as pd
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    rng = np.random.default_rng(0)
    index = pd.period_range("2000-01", periods=100, freq="M")
    y = pd.Series(rng.normal(size=100).cumsum(), index=index)
    y.iloc[20:22] = np.nan  # NaN in endog is fine

    res = SARIMAX(y, order=(1, 1, 0)).fit(disp=False)
    print(res.predict(start=index[20], end=index[21]))

.. _export-faq:

How do I export a table of results?
-----------------------------------

The results of ``summary2`` and
:func:`~statsmodels.iolib.summary2.summary_col` hold their tables as pandas
DataFrames, which you can write with pandas or hand to any table package. The
tables of the results classes can also be written directly as LaTeX or HTML.

.. code-block:: python

    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf
    from statsmodels.iolib.summary2 import summary_col

    rng = np.random.default_rng(0)
    data = pd.DataFrame({"x1": rng.normal(size=100), "x2": rng.normal(size=100)})
    data["y"] = 1 + data["x1"] + rng.normal(size=100)

    res1 = smf.ols("y ~ x1", data).fit()
    res2 = smf.ols("y ~ x1 + x2", data).fit()

    # coefficients, standard errors, p-values and intervals as a DataFrame
    coefficients = res2.summary2().tables[1]
    print(coefficients[["Coef.", "Std.Err.", "P>|t|"]])
    coefficients.to_csv("coefficients.csv")

    # several models side by side
    both = summary_col([res1, res2], stars=True)
    print(both.tables[0])

    latex = res2.summary().as_latex()
    html = both.as_html()

.. _save-model-faq:

How do I save a fitted model, and why is the file so large?
-----------------------------------------------------------

Results instances have ``save`` and ``statsmodels.api.load`` reads them back.
Both use :mod:`pickle`, so only load files that you trust. The file contains
the data that the model was estimated with. ``remove_data`` removes the arrays
with one row per observation, after which ``predict`` and ``get_prediction``
still work.

Call ``summary()`` *before* ``remove_data()`` if you want to use the summary
later (also for :func:`~statsmodels.iolib.summary2.summary_col`): it computes
and stores the statistics that need the data. Otherwise ``summary()`` raises a
``ValueError`` that says that the data were removed. Other statistics that were
not
computed before, and ``fittedvalues`` and ``resid``, are not available
afterwards. The model instance loses its data too, so it cannot be fit again.

A model that was created with a formula keeps the original DataFrame, also
after ``remove_data``. If the size matters, create the model from arrays or
DataFrames.

.. code-block:: python

    import numpy as np
    import pandas as pd
    import statsmodels.api as sm

    rng = np.random.default_rng(0)
    data = pd.DataFrame({"x": rng.normal(size=10000)})
    data["y"] = 1 + 2 * data["x"] + rng.normal(size=10000)

    exog = sm.add_constant(data[["x"]])
    res = sm.OLS(data["y"], exog).fit()
    res.summary()
    res.remove_data()
    res.save("ols.pickle")

    loaded = sm.load("ols.pickle")
    new_exog = pd.DataFrame({"const": 1.0, "x": [0.0, 1.0]})
    print(loaded.predict(new_exog))
    print(loaded.get_prediction(new_exog).summary_frame())

.. _robust-cov-faq:

Which robust covariance do I use, and why do my standard errors differ from Stata?
----------------------------------------------------------------------------------

Pass ``cov_type`` to ``fit`` of the linear models, the discrete models and GLM:

- ``"HC0"`` to ``"HC3"``: heteroscedasticity. ``HC1`` to ``HC3`` are small
  sample corrections that exist for linear models only; other models use
  ``HC0`` and warn.
- ``"HAC"``: heteroscedasticity and autocorrelation (Newey-West), with
  ``cov_kwds={"maxlags": m}``.
- ``"cluster"``: correlation within groups, with
  ``cov_kwds={"groups": groups}``.

See :meth:`~statsmodels.regression.linear_model.OLSResults.get_robustcov_results`
for all types and options. Models such as RLM, GEE and QuantReg have their own
choices.

A difference from another package usually comes from one of two defaults.
First, with a robust ``cov_type`` statsmodels uses the normal distribution for
p-values and confidence intervals; pass ``use_t=True`` for the t
distribution, which for ``"cluster"`` has (number of groups - 1) degrees of
freedom. With few groups the difference is large. Second, small sample
correction factors differ:

- OLS: ``cov_type="HC1", use_t=True`` corresponds to Stata's
  ``regress, vce(robust)``, and ``cov_type="cluster", use_t=True`` to
  ``regress, vce(cluster g)``.
- Newey-West: Stata's ``newey`` applies a small sample correction, so use
  ``cov_kwds={"maxlags": m, "use_correction": True}`` and ``use_t=True``.
- Logit and other maximum likelihood models: Stata's ``vce(robust)``
  multiplies by ``n / (n - 1)``, which is
  ``cov_type="HC0", cov_kwds={"scaling_factor": n / (n - 1)}``. Stata's
  ``vce(cluster g)`` multiplies by ``G / (G - 1)`` only, which is
  ``cov_kwds={"groups": g, "use_correction": False, "scaling_factor": G / (G - 1)}``.

.. code-block:: python

    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf

    rng = np.random.default_rng(0)
    g = np.repeat(np.arange(6), 20)
    data = pd.DataFrame({"g": g, "x": rng.normal(size=120) + rng.normal(size=6)[g]})
    data["y"] = 1 + 0.3 * data["x"] + rng.normal(size=6)[g] + rng.normal(size=120)

    model = smf.ols("y ~ x", data)
    res = model.fit(cov_type="cluster", cov_kwds={"groups": data["g"]})
    res_t = model.fit(
        cov_type="cluster", cov_kwds={"groups": data["g"]}, use_t=True
    )
    print(res.bse["x"], res_t.bse["x"])  # the same standard errors
    print(res.pvalues["x"], res_t.pvalues["x"])  # normal and t(5) p-values

.. _use-t-faq:

Why is it a z statistic here and a t statistic there?
-----------------------------------------------------

The value of the statistic is the parameter divided by its standard error in
both cases. The attribute ``use_t`` of the results says which distribution
gives the p-values and confidence intervals. By default:

- t: OLS, WLS, GLS, GLSAR and QuantReg, if the covariance is the default one.
- normal: the linear models fit with a robust ``cov_type``, GLM, the discrete
  models, RLM, GEE, MixedLM and PHReg.

``fit`` of OLS, WLS, GLS, GLSAR, GLM, the discrete models and GEE accepts
``use_t=True`` or ``use_t=False`` to choose. The normal approximation of the
other models is the large sample result; statsmodels does not compute small
sample degrees of freedom for MixedLM (such as Satterthwaite or
Kenward-Roger).

.. _hypothesis-tests-faq:

How do I test hypotheses about the parameters?
----------------------------------------------

The results of most models have

- ``t_test``: one or several linear restrictions, each tested on its own,
- ``wald_test`` and ``f_test``: several restrictions jointly,
- ``wald_test_terms``: one joint test for each term of the model,
- ``t_test_pairwise``: all pairwise comparisons of a categorical variable.

Restrictions can be written with the parameter names. For linear models,
``compare_f_test`` compares a model with a nested model. For maximum
likelihood models, the likelihood ratio test uses the ``llf`` of the two
results.

Tests of single coefficients and a joint test answer different questions and
can disagree. With strongly correlated regressors, each coefficient can be far
from significant while the joint test rejects clearly.

.. code-block:: python

    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf

    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.normal(size=(100, 3)), columns=["x1", "x2", "x3"])
    data["y"] = 1 + data["x1"] + data["x2"] + rng.normal(size=100)

    res = smf.ols("y ~ x1 + x2 + x3", data).fit()
    print(res.t_test("x1 = x2", future_shape=True))  # x1 equal to x2?
    print(res.t_test("x1 = 1", future_shape=True))  # x1 equal to 1?
    print(res.f_test("x2 = 0, x3 = 0"))  # both zero?
    print(res.wald_test_terms(scalar=True, future_shape=True))

    restricted = smf.ols("y ~ x1", data).fit()
    print(res.compare_f_test(restricted))

``future_shape=True`` selects the array shapes that these methods will return
after statsmodels 0.18; without it they emit a ``FutureWarning``.

.. _aic-bic-faq:

Why do AIC and BIC differ from those of other software?
-------------------------------------------------------

For all information criteria of statsmodels, smaller is better. Only differences
between models that are fit to the same observations of the same response are
meaningful.

Models differ in which parameters they count. OLS and GLM count the mean
parameters only, as Stata's ``estat ic`` does after ``regress``, while R's
``AIC`` and ``BIC`` also count the error variance. Discrete models, such as
NegativeBinomial, and time series models, such as SARIMAX and ARIMA, count all
estimated parameters.

The difference from R for OLS and GLM is intentional and is not going to
change. It is the same for every model that is fit to the same observations, 2
for ``aic`` and ``log(nobs)`` for ``bic``, so it does not change which of two
such models has the smaller criterion. Use
:meth:`~statsmodels.regression.linear_model.OLSResults.info_criteria` to
include the variance:

.. code-block:: python

    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf

    rng = np.random.default_rng(0)
    data = pd.DataFrame({"x": rng.normal(size=100)})
    data["y"] = 1 + data["x"] + rng.normal(size=100)

    res = smf.ols("y ~ x", data).fit()
    print(res.aic, res.bic)  # mean parameters only
    print(res.info_criteria("aic", dk_params=1))  # as in R
    print(res.info_criteria("bic", dk_params=1))

.. _scale-faq:

Is ``scale`` a variance or a standard deviation?
------------------------------------------------

It depends on the model. Note that ``scale`` in ``scipy.stats`` distributions,
for example ``scipy.stats.norm``, is a standard deviation.

- OLS, WLS, GLS, GLSAR: ``res.scale`` is the residual *variance*. For GLSAR it
  is the variance of the whitened residuals, and the estimated autoregressive
  coefficients are in ``res.model.rho``.
- GLM: ``res.scale`` is the dispersion, which for the Gaussian family is the
  residual variance.
- RLM: ``res.scale`` is a robust estimate of the *standard deviation*.
- :func:`~statsmodels.robust.scale.mad` and
  :func:`~statsmodels.robust.scale.iqr` estimate the *standard deviation*.
- State space models: the parameters ``sigma2`` are *variances*.

.. _convergence-faq:

My model did not converge. What can I do?
-----------------------------------------

Check whether the optimizer converged: ``res.mle_retvals["converged"]`` for
most maximum likelihood models, ``res.converged`` for GLM and MixedLM. Do not
rely on a warning alone: GLM with the default IRLS method does not warn when it
stops before convergence. Estimates and standard errors of a fit that did not
converge should not be used.

Then try the following.

- Look at the model. Perfect or quasi-perfect separation in binary models,
  collinear regressors, variance components close to zero, overdispersion
  parameters of data that are not overdispersed, or more parameters than the
  data can identify cannot be solved by another optimizer.
- Rescale the regressors. Variables that differ by several orders of magnitude
  make the problem badly conditioned. Center and scale them, then transform the
  parameters back.
- Increase ``maxiter``.
- Use another optimizer with ``method=``, for example ``"bfgs"``, ``"lbfgs"``,
  ``"powell"`` or the derivative free ``"nm"``, and use its result as
  ``start_params`` of a gradient method. No optimizer is the best for all
  problems.

.. code-block:: python

    import numpy as np
    import statsmodels.api as sm

    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1e4, size=500)
    exog = sm.add_constant(x)
    y = rng.negative_binomial(2, 2 / (2 + np.exp(0.5 + 2e-4 * x)))

    model = sm.NegativeBinomial(y, exog)
    res = model.fit(method="nm", maxiter=5000, maxfun=5000, disp=False)
    res = model.fit(method="newton", start_params=res.params, disp=False)
    print(res.mle_retvals["converged"], res.params)

.. _collinear-faq:

Why are the standard errors NaN or huge, or the design matrix singular?
-----------------------------------------------------------------------

Usually some columns of ``exog`` are (almost) linear combinations of other
columns, for example a full set of dummy variables together with a constant, or
the same variable in two units. Check
``numpy.linalg.matrix_rank(exog)`` against the number of columns, and
``res.condition_number`` of linear models.

The linear models and GLM use a pseudo-inverse. They warn with a
``SingularMatrixWarning`` and return one of the solutions. Fitted values and
predictions for data whose columns are related in the same way are unique, but
the single coefficients of the collinear columns are arbitrary: only
combinations of them that are identified can be interpreted. The discrete
models, which need to invert the Hessian, can instead raise a ``LinAlgError``,
or return NaN or huge standard errors, depending on the optimizer. Drop the
redundant columns, or use a regularized estimator.

Very large standard errors also occur when the optimizer did not converge (see
:ref:`convergence-faq`) or with separation in binary models.

.. _add-constant-faq:

Why did ``add_constant`` not add a column?
------------------------------------------

By default :func:`~statsmodels.tools.tools.add_constant` adds nothing if the data
already contain a column with a constant, non-zero value. It then returns
one column less than you may expect, and warns. This happens for example in a
rolling loop where one regressor does not change within a window. Use
``has_constant="add"`` to always add the column, ``has_constant="raise"`` to
get an error, or ``has_constant="skip"`` to add nothing without the warning.
Note that a model with two constant columns is not identified
(see :ref:`collinear-faq`).

.. code-block:: python

    import pandas as pd
    import statsmodels.api as sm

    window = pd.DataFrame({"x": [2.0, 2.0, 2.0]})
    print(sm.add_constant(window))  # only x, with a warning
    print(sm.add_constant(window, has_constant="add"))  # const and x

.. _threads-faq:

How many CPU cores does statsmodels use?
----------------------------------------

statsmodels does its linear algebra with NumPy and SciPy, whose BLAS library
usually starts one thread for each available core. statsmodels itself starts
processes only where you ask for it, for example with ``n_jobs`` in the
:class:`~statsmodels.nonparametric.kernel_density.EstimatorSettings` of the
kernel estimators.

To limit the BLAS threads, set the environment variable of your BLAS library,
for example ``OPENBLAS_NUM_THREADS`` or ``OMP_NUM_THREADS``
(``MKL_NUM_THREADS`` for MKL), **before NumPy is imported**. Setting it later
in the same process has no effect:

.. code-block:: python

    import os

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    import numpy as np
    import statsmodels.api as sm

The ``threadpoolctl`` package changes the number of threads of a running
process, with ``threadpoolctl.threadpool_limits(limits=1)``. If you run many
fits in parallel processes, limit the threads of each process, otherwise the
processes compete for the cores.

.. _plot-twice-faq:

Why is my plot shown twice in a Jupyter notebook?
-------------------------------------------------

The plot functions create a matplotlib figure and return it. The inline backend
of Jupyter draws every open figure at the end of a cell, and Jupyter also shows
the value of the last line of the cell, which is the same figure. End the line
with ``;`` or assign the result:

.. code-block:: python

    import numpy as np
    from statsmodels.graphics.tsaplots import plot_acf

    x = np.random.default_rng(0).normal(size=100)
    fig = plot_acf(x)  # or: plot_acf(x);

.. _orthogonal-regression-faq:

How do I fit an orthogonal (total least squares) regression?
------------------------------------------------------------

There is no model class for it, but with one regressor the line that minimizes
the orthogonal distances is given by the first principal component: it goes
through the means and has the direction of the first eigenvector. The result
depends on the units of the two variables, and this approach does not give
standard errors.

.. code-block:: python

    import numpy as np
    import pandas as pd
    from statsmodels.multivariate.pca import PCA

    rng = np.random.default_rng(0)
    u = rng.normal(size=200)
    data = pd.DataFrame(
        {"x": u + rng.normal(0, 0.3, 200), "y": 2 * u + 1 + rng.normal(0, 0.3, 200)}
    )

    pca = PCA(data, standardize=False, demean=True)
    direction = pca.loadings["comp_0"]
    slope = direction["y"] / direction["x"]
    intercept = data["y"].mean() - slope * data["x"].mean()
    print(slope, intercept)

.. _nnls-faq:

How do I fit a regression with non-negative coefficients?
---------------------------------------------------------

There is no non-negative least squares model in statsmodels. Use
``scipy.optimize.nnls`` for the estimates. Standard errors and p-values of
least squares do not apply when a coefficient is on the boundary.

``GLM(...).fit(method="lbfgs", bounds=...)`` also accepts bounds, but the
``bse`` of that result ignore them, and no warning says so.

.. code-block:: python

    import numpy as np
    from scipy.optimize import nnls

    rng = np.random.default_rng(0)
    exog = rng.normal(size=(100, 3))
    endog = exog @ [1.0, -0.8, 0.5] + rng.normal(size=100)

    params, residual_norm = nnls(exog, endog)
    print(params)

.. _reference-curves-faq:

How do I estimate reference (growth) curves?
--------------------------------------------

Distribution regression, such as GAMLSS or the LMS method, which models the
location, scale and skewness as functions of a covariate, is not available in
statsmodels. Centile curves can be estimated with quantile regression on a
spline of the covariate:

.. code-block:: python

    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf

    rng = np.random.default_rng(0)
    age = rng.uniform(1, 15, 500)
    height = (75 + 6 * age) * np.exp(rng.normal(0, 0.05, 500))
    data = pd.DataFrame({"age": age, "height": height})

    model = smf.quantreg("height ~ bs(age, df=4)", data)
    new = pd.DataFrame({"age": [5.0, 10.0]})
    for q in (0.05, 0.5, 0.95):
        res = model.fit(q=q, bandwidth_scale="resid")
        print(q, res.predict(new).to_numpy())

.. _build-faq:

Why will not statsmodels build?
-------------------------------

Remember that to build, you must have:

- The appropriate dependencies (numpy, pandas, scipy, Cython) installed
- A suitable C compiler
- A working python installation

Please review our :ref:`installation instructions <install>` for details.

You might also try cleaning up your source directory by running:

.. code-block:: bash

    pip uninstall statsmodels
    git clean -xfd

And then attempting to re-compile. If you want to be more aggressive, you
could also reset git to a prior version by:

.. code-block:: bash

    git reset --hard
    git clean -xdf
    git checkout main

I'd like to contribute. Where do I start?
-----------------------------------------

Check out our :doc:`development pages <dev/index>` for a guide on how to
get involved. We accept Pull Requests on our GitHub page for bugfixes and
topics germane to statistics and statistical modeling. In addition, usability
and quality of life enhancements are greatly appreciated as well.

What if my question is not answered here?
-----------------------------------------

You may find answers for questions that have not yet been added here on GitHub
under the `FAQ issues tag <https://github.com/statsmodels/statsmodels/labels/FAQ>`_.
If not, please ask your question on stackoverflow using the
`statsmodels tag <https://stackoverflow.com/questions/tagged/statsmodels>`_ or
on the `mailing list <https://groups.google.com/g/pystatsmodels>`_.
