import pytest

from statsmodels.iolib import tableformatting
from statsmodels.iolib.tableformatting import fmt_2cols, fmt_params


@pytest.mark.parametrize(
    "name, key, expected",
    [
        ("fmt_1_right", "colwidths", 16),
        ("fmt2", "data_fmts", ["%18s", "-%19s", "%18s", "%19s"]),
        ("fmt3", "data_fmts", ["%s", "%s", "%8s", "%s", "%11s", "%11s"]),
    ],
)
def test_unused_names_are_deprecated(name, key, expected):
    match = f"tableformatting.{name} is not used"
    with pytest.warns(FutureWarning, match=match) as rec:
        value = getattr(tableformatting, name)
    assert value[key] == expected
    # the warning points at the caller
    assert rec[0].filename == __file__
    with pytest.warns(FutureWarning, match="removed after statsmodels 0.18"):
        getattr(tableformatting, name)


def test_unused_name_import():
    with pytest.warns(FutureWarning, match="tableformatting.fmt3 is not used"):
        from statsmodels.iolib.tableformatting import fmt3  # noqa: F401


def test_unknown_name():
    name = "not_a_format"
    with pytest.raises(AttributeError, match="has no attribute 'not_a_format'"):
        getattr(tableformatting, name)


def test_used_formats_unchanged():
    # the formats built from the deprecated names keep their options
    assert fmt_2cols["colwidths"] == 18
    assert fmt_2cols["stub_fmt"] == "-%21s"
    assert fmt_2cols["data_fmts"] == ["%18s", "-%19s", "%18s", "%19s"]
    assert fmt_params["data_fmts"] == ["%s", "%s", "%8s", "%s", "%11s", "%11s"]
    assert fmt_params["colwidths"] == 10


def test_star_import():
    # the deprecated names are part of a star import, with a warning
    namespace = {}
    with pytest.warns(FutureWarning, match="is not used by statsmodels") as rec:
        exec("from statsmodels.iolib.tableformatting import *", namespace)  # noqa: S102
    assert len(rec) == 3
    for name in tableformatting.__all__:
        assert name in namespace
    assert namespace["fmt2"]["data_fmts"] == ["%18s", "-%19s", "%18s", "%19s"]
    assert namespace["fmt_2cols"] is tableformatting.fmt_2cols
    added = {name for name in namespace if not name.startswith("__")}
    assert added == set(tableformatting.__all__)
