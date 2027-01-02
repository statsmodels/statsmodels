"""
Summary Table formatting

This is here to help keep the formatting consistent across the different
models.

.. deprecated:: 0.16.0

   ``fmt_1_right``, ``fmt2`` and ``fmt3`` are deprecated and will be removed
   after statsmodels 0.18 is released. They have no replacement.
"""
import copy
import warnings

from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

# The names of a star import. It includes the deprecated names fmt_1_right,
# fmt2 and fmt3, which warn through __getattr__
__all__ = [
    "fmt2",  # noqa: F822
    "fmt3",  # noqa: F822
    "fmt_1_right",  # noqa: F822
    "fmt_2",
    "fmt_2cols",
    "fmt_base",
    "fmt_latex",
    "fmt_params",
    "fmt_txt",
    "gen_fmt",
]

gen_fmt = {
    "data_fmts": ["%s", "%s", "%s", "%s", "%s"],
    "empty_cell": "",
    "colwidths": 7,
    "colsep": "   ",
    "row_pre": "  ",
    "row_post": "  ",
    "table_dec_above": '": ',
    "table_dec_below": None,
    "header_dec_below": None,
    "header_fmt": "%s",
    "stub_fmt": "%s",
    "title_align": "c",
    "header_align": "r",
    "data_aligns": "r",
    "stubs_align": "l",
    "fmt": "txt"
}

# Note table_1l_fmt over rides the below formating unless it is not
# appended to table_1l
_fmt_1_right = {
    "data_fmts": ["%s", "%s", "%s", "%s", "%s"],
    "empty_cell": "",
    "colwidths": 16,
    "colsep": "   ",
    "row_pre": "",
    "row_post": "",
    "table_dec_above": '": ',
    "table_dec_below": None,
    "header_dec_below": None,
    "header_fmt": "%s",
    "stub_fmt": "%s",
    "title_align": "c",
    "header_align": "r",
    "data_aligns": "r",
    "stubs_align": "l",
    "fmt": "txt"
}

fmt_2 = {
    "data_fmts": ["%s", "%s", "%s", "%s"],
    "empty_cell": "",
    "colwidths": 10,
    "colsep": " ",
    "row_pre": "  ",
    "row_post": "   ",
    "table_dec_above": '": ',
    "table_dec_below": '": ',
    "header_dec_below": "-",
    "header_fmt": "%s",
    "stub_fmt": "%s",
    "title_align": "c",
    "header_align": "r",
    "data_aligns": "r",
    "stubs_align": "l",
    "fmt": "txt"
}


# new version  # TODO: as of when?  compared to what?  is old version needed?
fmt_base = {
    "data_fmts": ["%s", "%s", "%s", "%s", "%s"],
    "empty_cell": "",
    "colwidths": 10,
    "colsep": " ",
    "row_pre": "",
    "row_post": "",
    "table_dec_above": "=",
    "table_dec_below": "=",
    "header_dec_below": "-",
    "header_fmt": "%s",
    "stub_fmt": "%s",
    "title_align": "c",
    "header_align": "r",
    "data_aligns": "r",
    "stubs_align": "l",
    "fmt": "txt"
}

fmt_2cols = copy.deepcopy(fmt_base)

_fmt2 = {
    "data_fmts": ["%18s", "-%19s", "%18s", "%19s"],  # TODO: TODO: what?
    "colsep": " ",
    "colwidths": 18,
    "stub_fmt": "-%21s",
}
fmt_2cols.update(_fmt2)

fmt_params = copy.deepcopy(fmt_base)

_fmt3 = {
    "data_fmts": ["%s", "%s", "%8s", "%s", "%11s", "%11s"],
}
fmt_params.update(_fmt3)

"""
Summary Table formating
This is here to help keep the formating consistent across the different models
"""
fmt_latex = {
    "colsep": " & ",
    "colwidths": None,
    "data_aligns": "r",
    "data_fmt": "%s",
    "data_fmts": ["%s"],
    "empty": "",
    "empty_cell": "",
    "fmt": "ltx",
    "header": "%s",
    "header_align": "c",
    "header_dec_below": "\\hline",
    "header_fmt": "%s",
    "missing": "--",
    "row_dec_below": None,
    "row_post": "  \\\\",
    "strip_backslash": True,
    "stub": "%s",
    "stub_align": "l",
    "stub_fmt": "%s",
    "table_dec_above": "\\hline",
    "table_dec_below": "\\hline"}

fmt_txt = {
    "colsep": " ",
    "colwidths": None,
    "data_aligns": "r",
    "data_fmts": ["%s"],
    "empty": "",
    "empty_cell": "",
    "fmt": "txt",
    "header": "%s",
    "header_align": "c",
    "header_dec_below": "-",
    "header_fmt": "%s",
    "missing": "--",
    "row_dec_below": None,
    "row_post": "",
    "row_pre": "",
    "stub": "%s",
    "stub_align": "l",
    "stub_fmt": "%s",
    "table_dec_above": "-",
    "table_dec_below": None,
    "title_align": "c"}


# Names that nothing in statsmodels uses. They are deprecated and kept
# until statsmodels 0.18 is released.
_DEPRECATED = {
    "fmt_1_right": _fmt_1_right,
    "fmt2": _fmt2,
    "fmt3": _fmt3,
}


def __getattr__(name):
    if name in _DEPRECATED:
        warnings.warn(
            f"statsmodels.iolib.tableformatting.{name} is not used by "
            "statsmodels and is deprecated. It will be removed after "
            "statsmodels 0.18 is released. It has no replacement.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return _DEPRECATED[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
