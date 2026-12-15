"""Tests for the public namespaces statsmodels.iolib and statsmodels.iolib.api"""
from types import ModuleType

import pytest

import statsmodels.iolib
from statsmodels.iolib import api
from statsmodels.iolib.foreign import savetxt
from statsmodels.iolib.smpickle import load_pickle, save_pickle
from statsmodels.iolib.table import SimpleTable, csv2st

EXPECTED = {
    "SimpleTable": SimpleTable,
    "csv2st": csv2st,
    "load_pickle": load_pickle,
    "save_pickle": save_pickle,
    "savetxt": savetxt,
}


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_api_exports_defining_object(name):
    assert getattr(api, name) is EXPECTED[name]


def test_api_all_is_the_public_names():
    public = {
        name
        for name, value in vars(api).items()
        if not name.startswith("_") and not isinstance(value, ModuleType)
    }
    assert sorted(api.__all__) == sorted(public)
    assert set(api.__all__) == set(EXPECTED)
    assert len(api.__all__) == len(set(api.__all__))


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_iolib_exports_defining_object(name):
    assert getattr(statsmodels.iolib, name) is EXPECTED[name]


def test_iolib_all_is_api_plus_test():
    # statsmodels.iolib exports the same names as the api module and the
    # test runner
    assert sorted(statsmodels.iolib.__all__) == sorted([*api.__all__, "test"])
    for name in statsmodels.iolib.__all__:
        assert hasattr(statsmodels.iolib, name)
    assert callable(statsmodels.iolib.test)
