.. currentmodule:: statsmodels

.. _labelled_inputs:

Labelled Inputs
===============

A pandas ``Series`` or ``DataFrame`` carries labels: the index labels its
rows, and the columns of a ``DataFrame`` label its variables. Many statsmodels
functions pair two or more inputs element by element, such as the counts and
the numbers of observations of two samples, a ``Series`` of weights and the
rows of a model's data, or the columns of ``exog`` and a model's parameter
names. Most of them have paired the inputs by position and ignored the
labels, a few let pandas align them, and a few fail.

statsmodels is moving to one rule for all of them. It applies now if you ask
for it, and becomes the default after statsmodels 0.18 is released.

.. important::

   Until then, the old pairing stays the default. Where the new rule would
   change a result, statsmodels issues a
   :class:`~statsmodels.tools.sm_exceptions.LabelMatchingWarning`. Choose now
   to avoid surprises: pass arrays to keep pairing by position, or turn the
   new rule on with ``statsmodels.set_option("future.match_labels", True)``.

The rule
--------

When a function pairs inputs that carry labels, the labels of each input are
compared with the reference labels: those of the first input with labels, or
labels that belong to the model, such as its parameter names or the row labels
of its data.

* **The same labels in the same order** are paired as they are.
* **The same labels in another order** are matched: the input is reordered to
  the reference labels.
* **Different labels** raise a ``ValueError``. The labels are never aligned
  with a union, as pandas arithmetic does, so there are no rows of NaN.
* **A default index**, ``0, 1, ..., n - 1`` as pandas creates for data without
  labels, counts as no labels: it is paired by position. The exception is a
  default index next to the labels ``0, 1, ..., n - 1`` in another order, for
  example after ``DataFrame.sample`` or ``sort_values``; these are the same
  labels, and they are matched. The ``endog`` and ``exog`` of a model also give
  a ``ValueWarning`` if one has a default index and the other the index
  ``k, k + 1, ..., k + n - 1`` that overlaps it, such as 1, ..., n after
  ``diff().dropna()``, since their rows may be shifted against each other.
* **Arrays, lists and scalars** have no labels and are paired by position.
* **Duplicate labels** are fine if they are the same in all inputs. Labels
  that would have to be reordered with duplicates raise a ``ValueError``.

Examples
--------

Two ``Series`` with the same labels in another order:

.. code-block:: python

   import pandas as pd
   import statsmodels.api as sm

   x = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"])
   y = pd.Series([30.0, 10.0, 20.0], index=["c", "a", "b"])

With the new rule, ``x["a"]`` is paired with ``y["a"]``, which is 10, and the
result is labelled ``a``, ``b``, ``c``. With the old pairing, ``x["a"]`` is
paired with the first value of ``y``, which is 30, and statsmodels warns
that the result will change.

* Different labels, such as ``x`` with
  ``pd.Series([10.0, 20.0, 30.0], index=["a", "b", "d"])``, raise a
  ``ValueError`` with the new rule. With the old pairing, they are paired by
  position with a warning that they will raise.
* A default index, such as ``x`` with ``pd.Series([10.0, 20.0, 30.0])``, is
  paired by position with either rule and gives no warning.
* Arrays, such as ``x`` with ``y.to_numpy()``, are paired by position with
  either rule and give no warning. This is the way to keep pairing by
  position.

Choosing the rule
-----------------

The option ``future.match_labels`` turns the new rule on:

.. code-block:: python

   import statsmodels.api as sm

   sm.set_option("future.match_labels", True)  # match by label from now on
   sm.get_option("future.match_labels")  # True

   with sm.option_context("future.match_labels", False):
       ...  # pair by position inside this block

The functions are also available as ``statsmodels.set_option``,
``statsmodels.get_option`` and ``statsmodels.option_context``. The option
applies to the whole process.

The environment variable ``STATSMODELS_FUTURE_MATCH_LABELS`` sets the option
when statsmodels is imported: ``1``, ``true``, ``yes`` or ``on`` (in any case)
turn it on, and ``0``, ``false``, ``no``, ``off`` or an empty value leave it
off. Any other value gives a warning and leaves it off. ``set_option``
overrides the environment variable.

The warning
-----------

With the option off, a function that would give a different result with the
new rule issues a
:class:`~statsmodels.tools.sm_exceptions.LabelMatchingWarning`, a subclass of
``FutureWarning``. The message names the function and the arguments, and says
whether the inputs will be reordered or will raise. There is no warning when
the result is the same with both rules: identical labels, a default index
next to other labels, and arrays.

To stop the warning, decide now: pass arrays, for example with
``.to_numpy()``, to keep pairing by position, or set the option to match by
label. Both keep working after the default changes.

Timeline
--------

* statsmodels 0.16.0: the option ``future.match_labels`` is False by default.
  Inputs are paired as in earlier releases, with a ``LabelMatchingWarning``
  where the new rule would change the result. A few functions whose results
  are wrong today, because pandas aligns their inputs partly or fails, use
  the new rule already.
* After statsmodels 0.18 is released: the default becomes True.

Exceptions
----------

A few functions keep their own label handling, which already works by name:

* ``predict`` of a model created with a formula takes the variables of new
  data by name, and string or ``dict`` constraints in ``t_test``,
  ``f_test``, ``wald_test`` and ``fit_constrained`` name the parameters.
* The contingency tables, :class:`~statsmodels.stats.contingency_tables.SquareTable`,
  :class:`~statsmodels.stats.contingency_tables.Table2x2` and
  :func:`~statsmodels.stats.contingency_tables.mcnemar`, take the union of the
  row and column categories of a ``DataFrame``, in one order, with zero counts
  for categories that only the rows or only the columns have.
  ``Table2x2`` does this only if the rows and columns have the same categories,
  and otherwise uses the rows and columns in the order given.
* :class:`~statsmodels.tsa.statespace.dynamic_factor_mq.DynamicFactorMQ`
  joins monthly and quarterly data on their dates.

For developers
--------------

Code in statsmodels that pairs two or more inputs that can carry labels uses
``match_by_labels`` of the internal module ``statsmodels.tools._validation``,
which applies the rule, reads the option and issues the warning, and labels
results with the reference labels when the inputs are matched by label.
``always=True`` applies the rule regardless of the option, for functions
whose current result is wrong.

Reference
---------

.. autosummary::
   :toctree: generated/

   set_option
   get_option
   option_context
