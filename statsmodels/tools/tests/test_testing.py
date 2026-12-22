import re
import warnings

import numpy as np
from numpy.testing import assert_array_equal
import pandas as pd
import pytest

from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tools.testing import (
    Holder,
    MarginTableTestBunch,
    ParamsTableTestBunch,
    assert_equal,
    bunch_factory,
    warns_or_none,
)


@pytest.mark.parametrize(
    "attribute, bunch_type",
    [("params_table", ParamsTableTestBunch), ("margins_table", MarginTableTestBunch)],
)
def test_params_table_classes(attribute, bunch_type):
    table = np.random.default_rng(0).standard_normal((10, 4))
    bunch = bunch_type(**{attribute: table})
    assert attribute in bunch
    # each column of the table is a key, in the order of the table's columns
    for i, column in enumerate(["params", "bse", "tvalues", "pvalues"]):
        assert_array_equal(bunch[column], table[:, i])
        assert_array_equal(getattr(bunch, column), table[:, i])


def test_bunch_factory_columns_tuple():
    table = np.arange(6.0).reshape(3, 2)
    bunch = bunch_factory("table", ("first", "second"))(table=table, other=1)
    assert_array_equal(bunch["first"], [0.0, 2.0, 4.0])
    assert_array_equal(bunch["second"], [1.0, 3.0, 5.0])
    assert bunch.other == 1


def test_bad_table():
    table = np.empty((10, 4))
    with pytest.raises(AttributeError):
        ParamsTableTestBunch(margins_table=table)


def test_holder():
    holder = Holder()
    holder.new_attr = 1
    assert hasattr(holder, "new_attr")
    assert holder.new_attr == 1


def test_holder_str_repr():
    # values are listed in the order given; continuation lines are indented
    holder = Holder(a=1, b="x\ny")
    assert str(holder) == "a = 1\nb = x\n    y"
    expected = "<class 'statsmodels.tools.testing.Holder'>\na = 1\nb = 'x\\ny'"
    assert repr(holder) == expected


def test_assert_equal_forwards_err_msg():
    # GH: the non-pandas branch hardcoded err_msg="" and verbose=True
    # instead of forwarding the caller's arguments.
    with pytest.raises(AssertionError, match="my custom message"):
        assert_equal(1, 2, err_msg="my custom message")


@pytest.mark.parametrize(
    "make",
    [
        lambda name: pd.Index([1, 2, 3], name=name),
        lambda name: pd.Series([1, 2, 3], name=name),
        lambda name: pd.DataFrame(
            {"x": [1, 2, 3]}, index=pd.Index([4, 5, 6], name=name)
        ),
    ],
    ids=["index", "series", "frame"],
)
def test_assert_equal_pandas_forwards_kwds(make):
    # GH: the pd.Index branch dropped **kwds entirely, even though the
    # docstring documents it as being passed through for Index too.
    # The names differ, which only the pandas assert functions check.
    left = make("a")
    right = make("b")
    with pytest.raises(AssertionError, match=r'Attribute "names?" are different'):
        assert_equal(left, right)
    assert_equal(left, right, check_names=False)
    with pytest.raises(AssertionError):
        assert_equal(left * 2, right, check_names=False)


def test_warns_or_none():
    # no warning and the allowed warning pass
    with warns_or_none(RuntimeWarning):
        pass
    with warns_or_none(RuntimeWarning, match="platform"):
        warnings.warn("platform dependent", RuntimeWarning, stacklevel=2)
    # a subclass and one of several categories are allowed
    with warns_or_none((FutureWarning, UserWarning)):
        warnings.warn("subclass", ConvergenceWarning, stacklevel=2)
        warnings.warn("future", FutureWarning, stacklevel=2)


def test_warns_or_none_other_warning():
    # warnings that are not allowed are emitted when the block ends
    with pytest.warns(UserWarning, match="other category"):
        with warns_or_none(RuntimeWarning):
            warnings.warn("other category", UserWarning, stacklevel=2)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        with warns_or_none(RuntimeWarning, match="platform"):
            warnings.warn("platform dependent", RuntimeWarning, stacklevel=2)
            warnings.warn("other message", RuntimeWarning, stacklevel=2)
    assert [str(w.message) for w in record] == ["other message"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="not allowed"):
            with warns_or_none(RuntimeWarning):
                warnings.warn("not allowed", UserWarning, stacklevel=2)


@pytest.mark.parametrize(
    "match", ["platform", re.compile("platform")], ids=["str", "pattern"]
)
def test_warns_or_none_match(match):
    # only messages that start with a match of the pattern are allowed
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        with warns_or_none(RuntimeWarning, match=match):
            warnings.warn("platform dependent", RuntimeWarning, stacklevel=2)
            warnings.warn("other message", RuntimeWarning, stacklevel=2)
            warnings.warn("not platform", RuntimeWarning, stacklevel=2)
    assert [str(w.message) for w in record] == ["other message", "not platform"]
