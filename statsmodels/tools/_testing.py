"""
Testing helper functions

Warning: current status experimental, mostly copy paste

Warning: these functions will be changed without warning as the need
during refactoring arises.

The first group of functions provide consistency checks

"""

import numpy as np
from numpy.testing import assert_, assert_allclose
import pandas as pd


def is_python_float(value):
    """
    Whether a value is a Python float and not a NumPy scalar

    Parameters
    ----------
    value : object
        The value to check.

    Returns
    -------
    bool
        True for a float, which includes the float subclass of the scalar
        results, and False for ``np.float64`` and other NumPy scalars.
    """
    return isinstance(value, float) and not isinstance(value, np.generic)


def check_ttest_tvalues(results):
    """
    Check that `t_test` gives the same results as params, bse, tvalues, ...

    Parameters
    ----------
    results : Results instance
        Results object to check.

    Raises
    ------
    AssertionError
        If any of the checks fail.
    """
    # test that t_test has same results a params, bse, tvalues, ...
    res = results
    mat = np.eye(len(res.params))
    tt = res.t_test(mat, future_shape=True)

    assert_allclose(tt.effect, res.params, rtol=1e-12)
    assert_allclose(tt.sd, res.bse, rtol=1e-10)
    assert_allclose(tt.tvalue, res.tvalues, rtol=1e-12)
    assert_allclose(tt.pvalue, res.pvalues, rtol=5e-10)
    assert_allclose(tt.conf_int(), res.conf_int(), rtol=1e-10)

    # test params table frame returned by t_test
    table_res = np.column_stack(
        (res.params, res.bse, res.tvalues, res.pvalues, res.conf_int())
    )
    table2 = tt.summary_frame().values
    assert_allclose(table2, table_res, rtol=1e-12)

    # TODO: move this to test_attributes ?
    assert_(hasattr(res, "use_t"))

    tt = res.t_test(mat[0], future_shape=True)
    tt.summary()  # smoke test for #1323
    pvalues = np.asarray(res.pvalues)
    assert_allclose(tt.pvalue, pvalues[0], rtol=5e-10)
    # one restriction gives 1-d arrays, as several do
    for value in (tt.effect, tt.sd, tt.statistic, tt.tvalue, tt.pvalue):
        assert np.shape(value) == (1,)
    # TODO: Adapt more of test_generic_methods.test_ttest_values here?


def check_ftest_pvalues(results):
    """
    Check that the outputs of `res.wald_test` match `res.pvalues`

    Also check that the string representations of `res.summary()` and
    (possibly) `res.summary2()` correctly label either the t or
    z-statistic.

    Parameters
    ----------
    results : Results instance
        Results object to check.

    Raises
    ------
    AssertionError
        If any of the checks fail.

    """
    res = results
    use_t = res.use_t
    k_vars = len(res.params)
    # check default use_t
    pvals = [
        res.wald_test(np.eye(k_vars)[k], use_f=use_t, scalar=True).pvalue
        for k in range(k_vars)
    ]
    assert_allclose(pvals, res.pvalues, rtol=5e-10, atol=1e-25)

    # automatic use_f based on results class use_t
    pvals = [
        res.wald_test(np.eye(k_vars)[k], scalar=True).pvalue
        for k in range(k_vars)
    ]
    assert_allclose(pvals, res.pvalues, rtol=5e-10, atol=1e-25)

    # TODO: Separate these out into summary/summary2 tests?
    # label for pvalues in summary
    string_use_t = "P>|z|" if use_t is False else "P>|t|"
    summ = str(res.summary())
    assert_(string_use_t in summ)

    # try except for models that do not have summary2
    try:
        summ2 = str(res.summary2())
    except AttributeError:
        pass
    else:
        assert_(string_use_t in summ2)


def check_fitted(results):
    """
    Check that fitted values are consistent with resid and predict

    Parameters
    ----------
    results : Results instance
        Results object to check.

    Raises
    ------
    AssertionError
        If any of the checks fail.
    """
    import pytest

    from statsmodels.discrete.discrete_model import DiscreteResults

    # ignore wrapper for isinstance check
    from statsmodels.genmod.generalized_linear_model import GLMResults

    # possibly unwrap -- GEE has no wrapper
    results = getattr(results, "_results", results)

    if isinstance(results, (GLMResults, DiscreteResults)):
        pytest.skip(f"Not supported for {type(results)}")

    res = results
    fitted = res.fittedvalues
    assert_allclose(res.model.endog - fitted, res.resid, rtol=1e-12)
    assert_allclose(fitted, res.predict(), rtol=1e-12)


def check_predict_types(results):
    """
    Check the output type produced by a results object's predict method

    Parameters
    ----------
    results : Results instance
        Results object to check.

    Raises
    ------
    AssertionError
        If any prediction result has an unexpected type or value.

    """
    res = results
    # squeeze to make 1d for single regressor test case
    p_exog = np.squeeze(np.asarray(res.model.exog[:2]))

    # ignore wrapper for isinstance check
    from statsmodels.compat.pandas import (
        assert_frame_equal,
        assert_series_equal,
    )

    from statsmodels.discrete.discrete_model import DiscreteResults
    from statsmodels.genmod.generalized_linear_model import GLMResults

    # possibly unwrap -- GEE has no wrapper
    results = getattr(results, "_results", results)

    if isinstance(results, (GLMResults, DiscreteResults)):
        # SMOKE test only  TODO: mark this somehow
        res.predict(p_exog)
        res.predict(p_exog.tolist())
        res.predict(p_exog[0].tolist())
    else:
        fitted = res.fittedvalues[:2]
        assert_allclose(fitted, res.predict(p_exog), rtol=1e-12)
        # this needs reshape to column-vector:
        assert_allclose(
            fitted, res.predict(np.squeeze(p_exog).tolist()), rtol=1e-12
        )
        # only one prediction:
        assert_allclose(
            fitted[:1], res.predict(p_exog[0].tolist()), rtol=1e-12
        )
        assert_allclose(fitted[:1], res.predict(p_exog[0]), rtol=1e-12)

        # Check that pandas wrapping works as expected
        exog_index = range(len(p_exog))
        predicted = res.predict(p_exog)

        cls = pd.Series if p_exog.ndim == 1 else pd.DataFrame
        predicted_pandas = res.predict(cls(p_exog, index=exog_index))

        # predicted.ndim may not match p_exog.ndim because it may be squeezed
        #  if p_exog has only one column
        cls = pd.Series if predicted.ndim == 1 else pd.DataFrame
        predicted_expected = cls(predicted, index=exog_index)
        if isinstance(predicted_expected, pd.Series):
            assert_series_equal(predicted_expected, predicted_pandas)
        else:
            assert_frame_equal(predicted_expected, predicted_pandas)
