import numpy as np
from numpy.testing import assert_equal
import pandas as pd
import pytest

from statsmodels.iolib.table import (
    Cell,
    Row,
    SimpleTable,
    csv2st,
    default_html_fmt,
    default_latex_fmt,
    default_txt_fmt,
)
from statsmodels.regression.linear_model import OLS

ltx_fmt1 = default_latex_fmt.copy()
html_fmt1 = default_html_fmt.copy()


class TestSimpleTable:
    def test_simple_table_1(self):
        # Basic test, test_simple_table_1
        desired = """
=====================
      header1 header2
---------------------
stub1 1.30312 2.73999
stub2 1.95038 2.65765
---------------------
"""
        test1data = [[1.30312, 2.73999], [1.95038, 2.65765]]
        test1stubs = ("stub1", "stub2")
        test1header = ("header1", "header2")
        actual = SimpleTable(test1data, test1header, test1stubs,
                             txt_fmt=default_txt_fmt)
        actual = f"\n{actual.as_text()}\n"
        assert_equal(desired, str(actual))

    def test_simple_table_2(self):
        #  Test SimpleTable.extend_right()
        desired = """
=============================================================
           header s1 header d1            header s2 header d2
-------------------------------------------------------------
stub R1 C1  10.30312  10.73999 stub R1 C2  50.95038  50.65765
stub R2 C1  90.30312  90.73999 stub R2 C2  40.95038  40.65765
-------------------------------------------------------------
"""
        data1 = [[10.30312, 10.73999], [90.30312, 90.73999]]
        data2 = [[50.95038, 50.65765], [40.95038, 40.65765]]
        stubs1 = ["stub R1 C1", "stub R2 C1"]
        stubs2 = ["stub R1 C2", "stub R2 C2"]
        header1 = ["header s1", "header d1"]
        header2 = ["header s2", "header d2"]
        actual1 = SimpleTable(data1, header1, stubs1, txt_fmt=default_txt_fmt)
        actual2 = SimpleTable(data2, header2, stubs2, txt_fmt=default_txt_fmt)
        actual1.extend_right(actual2)
        actual = f"\n{actual1.as_text()}\n"
        assert_equal(desired, str(actual))

    def test_simple_table_3(self):
        # Test SimpleTable.extend() as in extend down
        desired = """
==============================
           header s1 header d1
------------------------------
stub R1 C1  10.30312  10.73999
stub R2 C1  90.30312  90.73999
           header s2 header d2
------------------------------
stub R1 C2  50.95038  50.65765
stub R2 C2  40.95038  40.65765
------------------------------
"""
        data1 = [[10.30312, 10.73999], [90.30312, 90.73999]]
        data2 = [[50.95038, 50.65765], [40.95038, 40.65765]]
        stubs1 = ["stub R1 C1", "stub R2 C1"]
        stubs2 = ["stub R1 C2", "stub R2 C2"]
        header1 = ["header s1", "header d1"]
        header2 = ["header s2", "header d2"]
        actual1 = SimpleTable(data1, header1, stubs1, txt_fmt=default_txt_fmt)
        actual2 = SimpleTable(data2, header2, stubs2, txt_fmt=default_txt_fmt)
        actual1.extend(actual2)
        actual = f"\n{actual1.as_text()}\n"
        assert_equal(desired, str(actual))

    def test_simple_table_4(self):
        # Basic test, test_simple_table_4 test uses custom txt_fmt
        txt_fmt1 = dict(data_fmts=["%3.2f", "%d"],
                        empty_cell=" ",
                        colwidths=1,
                        colsep=" * ",
                        row_pre="* ",
                        row_post=" *",
                        table_dec_above="*",
                        table_dec_below="*",
                        header_dec_below="*",
                        header_fmt="%s",
                        stub_fmt="%s",
                        title_align="r",
                        header_align="r",
                        data_aligns="r",
                        stubs_align="l",
                        fmt="txt"
                        )
        ltx_fmt1 = default_latex_fmt.copy()
        html_fmt1 = default_html_fmt.copy()
        cell0data = 0.0000
        cell1data = 1
        row0data = [cell0data, cell1data]
        row1data = [2, 3.333]
        table1data = [row0data, row1data]
        test1stubs = ("stub1", "stub2")
        test1header = ("header1", "header2")
        tbl = SimpleTable(table1data, test1header, test1stubs, txt_fmt=txt_fmt1,
                          ltx_fmt=ltx_fmt1, html_fmt=html_fmt1)

        def test_txt_fmt1(self):
            # Limited test of custom txt_fmt
            desired = """
*****************************
*       * header1 * header2 *
*****************************
* stub1 *    0.00 *       1 *
* stub2 *    2.00 *       3 *
*****************************
"""
            actual = f"\n{tbl.as_text()}\n"
            # print(actual)
            # print(desired)
            assert_equal(actual, desired)

        def test_ltx_fmt1(self):
            # Limited test of custom ltx_fmt
            desired = r"""
\begin{tabular}{lcc}
\toprule
               & \textbf{header1} & \textbf{header2}  \\
\midrule
\textbf{stub1} &       0.0        &        1          \\
\textbf{stub2} &        2         &      3.333        \\
\bottomrule
\end{tabular}
"""
            actual = f"\n{tbl.as_latex_tabular(center=False)}\n"
            # print(actual)
            # print(desired)
            assert_equal(actual, desired)
            # Test "center=True" (the default):
            desired_centered = rf"""
\begin{{center}}
{desired[1:-1]}
\end{{center}}
"""
            actual_centered = f"\n{tbl.as_latex_tabular()}\n"
            assert_equal(actual_centered, desired_centered)

        def test_html_fmt1(self):
            # Limited test of custom html_fmt
            desired = """
<table class="simpletable">
<tr>
    <td></td>    <th>header1</th> <th>header2</th>
</tr>
<tr>
  <th>stub1</th>   <td>0.0</td>      <td>1</td>
</tr>
<tr>
  <th>stub2</th>    <td>2</td>     <td>3.333</td>
</tr>
</table>
"""
            stripped = "\n".join([line.rstrip() for line in tbl.as_html().split("\n")])
            actual = f"\n{stripped}\n"
            assert_equal(actual, desired)
        test_txt_fmt1(self)
        test_ltx_fmt1(self)
        test_html_fmt1(self)

    def test_simple_table_special_chars(self):
        # Simple table with characters: (%, >, |, _, $, &, #)
        cell0c_data = 22
        cell1c_data = 1053
        row0c_data = [cell0c_data, cell1c_data]
        row1c_data = [23, 6250.4]
        table1c_data = [row0c_data, row1c_data]
        test1c_stubs = (">stub1%", "stub_2")
        test1c_header = ("#header1$", "header&|")
        tbl_c = SimpleTable(table1c_data, test1c_header, test1c_stubs, ltx_fmt=ltx_fmt1)

        def test_ltx_special_chars(self):
            # Test for special characters (latex) in headers and stubs
            desired = r"""
\begin{tabular}{lcc}
\toprule
                    & \textbf{\#header1\$} & \textbf{header\&$|$}  \\
\midrule
\textbf{$>$stub1\%} &          22          &         1053          \\
\textbf{stub\_2}    &          23          &        6250.4         \\
\bottomrule
\end{tabular}
"""
            actual = f"\n{tbl_c.as_latex_tabular(center=False)}\n"
            assert_equal(actual, desired)
        test_ltx_special_chars(self)

    def test_regression_with_tuples(self):
        rs = np.random.default_rng(312323)
        i = pd.Series(np.arange(20).tolist() * 10, name="i")
        y = pd.Series(rs.standard_normal(200), name="y")
        x = pd.Series(rs.standard_normal(200), name="x")

        df = pd.DataFrame(index=i.index)
        df = df.join(i)
        endo = df.join(y)
        exo = df.join(x)
        endo_groups = endo.groupby("i")
        exo_groups = exo.groupby("i")
        exo_df = exo_groups.agg(["sum", "max"])
        endo_df = endo_groups.agg(["sum", "max"])
        reg = OLS(exo_df[[("x", "sum")]], endo_df).fit()
        interesting_lines = []
        import warnings
        with warnings.catch_warnings():
            # Catch ominormal warning, not interesting here
            warnings.simplefilter("ignore")
            for line in str(reg.summary()).splitlines():
                if "_" in line:
                    interesting_lines.append(line[:38])

        desired = ["Dep. Variable:                  x_sum ",
                   "y_sum          0.6380      0.225      ",
                   "y_max          0.7972      0.367      "]

        assert_equal(sorted(desired), sorted(interesting_lines))

    def test_default_alignment(self):
        desired = """
=====================
      header1 header2
---------------------
stub1 1.30312    2.73
stub2 1.95038     2.6
---------------------
"""
        test1data = [[1.30312, 2.73], [1.95038, 2.6]]
        test1stubs = ("stub1", "stub2")
        test1header = ("header1", "header2")
        actual = SimpleTable(test1data, test1header, test1stubs,
                             txt_fmt=default_txt_fmt)
        actual = f"\n{actual.as_text()}\n"
        assert_equal(desired, str(actual))

    def test__repr_latex(self):
        desired = r"""
\begin{center}
\begin{tabular}{lcc}
\toprule
               & \textbf{header1} & \textbf{header2}  \\
\midrule
\textbf{stub1} &      5.394       &       29.3        \\
\textbf{stub2} &       343        &       34.2        \\
\bottomrule
\end{tabular}
\end{center}
"""
        testdata = [[5.394, 29.3], [343, 34.2]]
        teststubs = ("stub1", "stub2")
        testheader = ("header1", "header2")
        tbl = SimpleTable(testdata, testheader, teststubs,
                          txt_fmt=default_txt_fmt)
        actual = f"\n{tbl._repr_latex_()}\n"
        assert_equal(actual, desired)


@pytest.mark.parametrize("stubs", [("x", "y"), ["x", "y"], ("x", 2)])
def test_csv2st_stubs_sequence(tmp_path, stubs):
    # Stubs given directly label the rows of a file without a stub column
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    table = csv2st(csv_path, headers=True, stubs=stubs)
    assert table.data == [["", "a", "b"], [str(stubs[0]), "1", "2"], [str(stubs[1]), "3", "4"]]
    # The same table as one with the stubs in the file
    stubbed = tmp_path / "stubbed.csv"
    stubbed.write_text(f"s,a,b\n{stubs[0]},1,2\n{stubs[1]},3,4\n", encoding="utf-8")
    assert table.as_text() == csv2st(stubbed, headers=True, stubs=True).as_text()


@pytest.mark.parametrize(
    "name, data",
    [
        ("headers", [["x", "y"], ["1", "2"], ["3", "4"]]),
        ("stubs", [["x", "1", "2"], ["y", "3", "4"]]),
    ],
)
def test_csv2st_labels_str(tmp_path, name, data):
    # A str is a sequence of characters, which is rarely what is meant
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("1,2\n3,4\n", encoding="utf-8")
    with pytest.warns(FutureWarning, match=f"{name} that is a str is split"):
        actual = csv2st(csv_path, **{name: "xy"})
    assert actual.data == data
    assert csv2st(csv_path, **{name: ("x", "y")}).data == data


@pytest.mark.parametrize("name", ["headers", "stubs"])
def test_csv2st_labels_invalid(tmp_path, name):
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("1,2\n3,4\n", encoding="utf-8")
    with pytest.raises(TypeError, match=f"{name} must be a bool or a sequence"):
        csv2st(csv_path, **{name: 1})


def test_csv2st_numpy_bool(tmp_path):
    # NumPy bools are bools
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("a,s,t\nx,1,2\ny,3,4\n", encoding="utf-8")
    expected = csv2st(csv_path, headers=True, stubs=True)
    actual = csv2st(csv_path, headers=np.True_, stubs=np.True_)
    assert actual.data == expected.data == [["", "s", "t"], ["x", "1", "2"], ["y", "3", "4"]]
    assert csv2st(csv_path, headers=np.False_, stubs=np.False_).data[0] == ["a", "s", "t"]


def test_csv2st_title(tmp_path):
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("1,2\n", encoding="utf-8")
    assert csv2st(csv_path, title="Ti").title == "Ti"
    assert csv2st(csv_path).title is None
    # Other types ran, in HTML, where the title is formatted as a str
    with pytest.warns(FutureWarning, match="title must be a str or None"):
        table = csv2st(csv_path, title=5)
    assert "<caption>5</caption>" in table.as_html()


def test_csv2st_csvfile(tmp_path):
    # A str and a path-like object are paths, and nothing else is
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("1,2\n", encoding="utf-8")
    assert csv2st(str(csv_path)).data == csv2st(csv_path).data == [["1", "2"]]
    with pytest.raises(TypeError):
        csv2st(1)


def test_csv2st_roundtrip(tmp_path):
    # csv2st is exported from statsmodels.iolib.api but had no test coverage.
    csv_path = tmp_path / "table.csv"
    csv_path.write_text(
        "name,value,weight\nfirst,1.5,10\nsecond,2.5,20\nthird,3.5,30\n",
        encoding="utf-8",
    )

    tbl = csv2st(str(csv_path), headers=True)
    text = str(tbl)
    for token in ["name", "value", "weight", "first", "2.5", "third", "30"]:
        assert token in text

    tbl_stubs = csv2st(str(csv_path), headers=True, stubs=True)
    stubbed = str(tbl_stubs)
    # with stubs=True the first column becomes row labels rather than data
    assert "first" in stubbed
    assert "second" in stubbed

    tbl_with_title = csv2st(str(csv_path), headers=True, title="My Table")
    assert "My Table" in str(tbl_with_title)


def test_csv2st_mismatched_row_lengths_raises(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("a,b\n1,2\n3\n", encoding="utf-8")
    with pytest.raises(OSError, match="All rows"):
        csv2st(str(csv_path))


def test_simple_table_pad():
    # SimpleTable.pad is a deprecated instance-method wrapper that simply
    # delegates to the module-level pad() function.
    from statsmodels.iolib.table import pad as pad_func

    tbl = SimpleTable([[1, 2]], ["h1", "h2"], ["s1"])

    assert tbl.pad("abc", 6, "l") == "abc   "
    assert tbl.pad("abc", 6, "r") == "   abc"
    assert tbl.pad("abc", 7, "c") == "  abc  "

    for align in ("l", "r", "c"):
        assert tbl.pad("xy", 5, align) == pad_func("xy", 5, align)


TABLE_DATA = [[1.30312, 2.73999], [1.95038, 2.65765]]
TABLE_KWARGS = dict(
    headers=("header1", "header2"),
    stubs=("stub1", "stub2"),
    data_fmts=["%3.1f", "%5.3f"],
    data_aligns="lr",
)
TABLE_OUTPUTS = ("as_text", "as_html", "as_latex_tabular", "as_csv")


@pytest.mark.parametrize(
    "datatypes",
    [np.array([1, 0]), [np.int64(1), np.int32(0)], np.array([1, 0], dtype=np.int8)],
    ids=["ndarray", "numpy-scalars", "int8"],
)
def test_simple_table_numpy_int_datatypes(datatypes):
    # NumPy integers index data_fmts and data_aligns, as Python ints do
    expected = SimpleTable(TABLE_DATA, datatypes=[1, 0], **TABLE_KWARGS)
    actual = SimpleTable(TABLE_DATA, datatypes=datatypes, **TABLE_KWARGS)
    for output in TABLE_OUTPUTS:
        assert getattr(actual, output)() == getattr(expected, output)()
    # Column 1 has datatype 1 ("%5.3f", right) and column 2 datatype 0
    # ("%3.1f", left), in columns as wide as the headers
    rows = actual.as_text().splitlines()
    assert rows[3] == "stub1   1.303 2.7    "


@pytest.mark.parametrize(
    "datatypes",
    [[True, False], np.array([True, False])],
    ids=["list", "ndarray"],
)
def test_simple_table_bool_datatypes(datatypes):
    # Bools are not integers: True and False indexed data_fmts as 1 and 0
    table = SimpleTable(TABLE_DATA, datatypes=datatypes, **TABLE_KWARGS)
    with pytest.raises(ValueError, match="Unknown cell datatype: True"):
        table.as_text()


@pytest.mark.parametrize(
    "colwidths",
    [12, np.int64(12), np.int32(12), 12.0],
    ids=["int", "int64", "int32", "float"],
)
def test_simple_table_int_like_colwidths(colwidths):
    # A NumPy integer or an integral float is the width of every column. A
    # list with one width per column, which takes the other branch, is the
    # reference.
    expected = SimpleTable(TABLE_DATA, **TABLE_KWARGS).as_text(colwidths=[12] * 3)
    actual = SimpleTable(TABLE_DATA, **TABLE_KWARGS).as_text(colwidths=colwidths)
    assert actual == expected
    # Three columns of 12 characters and two separators of one space
    assert all(len(row) == 38 for row in actual.splitlines())


def test_simple_table_bool_colwidths():
    # A bool is not a width: True was a width of 1
    table = SimpleTable(TABLE_DATA, **TABLE_KWARGS)
    with pytest.raises(TypeError):
        table.as_text(colwidths=True)


@pytest.mark.parametrize("row", [[3, 4], Row([3, 4])], ids=["list", "row"])
def test_simple_table_insert_data_row(row):
    # The cells of a row of data are formatted as the data of the table
    table = SimpleTable([[1, 2]], headers=["a", "b"])
    table.insert(1, row)
    assert table.as_text() == "===\na b\n---\n3 4\n1 2\n---"
    assert table.data == [["a", "b"], [3, 4], [1, 2]]


def test_simple_table_insert_data_row_formats():
    # Datatypes are those of the columns, and the datatype of a cell is kept
    table = SimpleTable([[1.5, 2]], data_fmts=["%.2f", "%d"])
    table.insert(0, [3.14159, 7.9])
    assert table.as_text() == "======\n3.14 7\n1.50 2\n------"
    table.insert(0, Row([Cell(5.5, datatype=1), 6.5]))
    assert table.as_text() == "======\n   5 6\n3.14 7\n1.50 2\n------"
    # A table without data has no datatypes
    table = SimpleTable([])
    table.insert(0, [3, 4])
    assert table.as_text() == "===\n3 4\n---"


def test_simple_table_insert_idx():
    def table():
        return SimpleTable([[1, 2], [5, 6]], headers=["a", "b"])

    for idx, position in [(1, 1), (np.int64(2), 2), (-1, 2)]:
        actual = table()
        actual.insert(idx, [3, 4])
        assert actual.data[position] == [3, 4]
    # A bool ran, as 0 and 1
    actual = table()
    with pytest.warns(FutureWarning, match="idx that is a bool"):
        actual.insert(True, [3, 4])
    assert actual.data[1] == [3, 4]
    for idx in [1.0, "1", None]:
        with pytest.raises(TypeError, match="idx must be integer_like"):
            table().insert(idx, [3, 4])


def test_simple_table_insert_datatype(recwarn):
    table = SimpleTable([[1.5, 2]], data_fmts=["%.2f", "%d"])
    # An int is the index of the format of every cell without a datatype
    table.insert(0, [3.14159, 7.9], datatype=np.int64(1))
    assert table.as_text() == "======\n   3 7\n1.50 2\n------"
    # A str is a label, whose case is kept
    table.insert(0, ["Label", "Label"], datatype="Header")
    assert table[0].datatype == "Header"
    assert len(recwarn) == 0
    table.pop(0)
    # A row that has no datatype is a row of data
    table.insert(0, Row([3.14159, 7.9], datatype=None))
    assert table.as_text().splitlines()[1] == "3.14 7"
    for datatype in [1.5, ["data"], b"data"]:
        with pytest.warns(FutureWarning, match="datatype must be a str or an int"):
            table.insert(0, [1, 2], datatype=datatype)


def test_simple_table_without_data_rows():
    # A table without data rows ends with the header row, whose string
    # includes the rule below it. Its length, 2 * 8 + 1, was the width of the
    # title and of the rules above and below the table.
    table = SimpleTable([], headers=["a", "bc", "def"], title="Ti")
    desired = "   Ti   \n========\na bc def\n--------\n--------"
    assert table.as_text() == desired
    # The same lines as a table with a data row that fits the columns,
    # without that row
    with_row = SimpleTable([["x", "y", "z"]], headers=["a", "bc", "def"], title="Ti")
    lines = with_row.as_text().splitlines()
    assert table.as_text() == "\n".join(lines[:4] + lines[5:])
    # CSV has no rules, and its title was already as wide as the header
    assert table.as_csv() == "   Ti   \na,bc,def"


def test_simple_table_row_decoration():
    # With a decoration line below every row, the last data row also ends
    # with one, and the table rules were 2 * 5 + 1 wide
    table = SimpleTable(
        [[1, 2, 3], [4, 5, 6]], headers=["a", "b", "c"], txt_fmt={"row_dec_below": "~"}
    )
    desired = "=====\na b c\n-----\n1 2 3\n~~~~~\n4 5 6\n~~~~~\n-----"
    assert table.as_text() == desired
    # The table without the row decoration, with a line of ~ after each row
    plain = SimpleTable([[1, 2, 3], [4, 5, 6]], headers=["a", "b", "c"])
    lines = plain.as_text().splitlines()
    decorated = lines[:4] + ["~" * 5] + lines[4:5] + ["~" * 5] + lines[5:]
    assert table.as_text() == "\n".join(decorated)
