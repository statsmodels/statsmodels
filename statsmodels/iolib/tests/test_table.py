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
    get_output_format,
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


def test_csv2st_header_only(tmp_path):
    # A file with a header row only is a table without data rows
    csv_path = tmp_path / "header.csv"
    csv_path.write_text("a,bc\n", encoding="utf-8")
    desired = SimpleTable([], headers=["a", "bc"]).as_text()
    assert csv2st(csv_path, headers=True).as_text() == desired
    assert csv2st(csv_path, headers=True).data == [["a", "bc"]]


@pytest.mark.parametrize("headers", [False, True], ids=["no-headers", "headers"])
@pytest.mark.parametrize("stubs", [False, True], ids=["no-stubs", "stubs"])
def test_csv2st_no_rows(tmp_path, headers, stubs):
    # Reading the headers of a file without rows gave StopIteration
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("", encoding="utf-8")
    with pytest.raises(OSError, match="The CSV file has no rows"):
        csv2st(csv_path, headers=headers, stubs=stubs)


def test_csv2st_mismatched_row_lengths_raises(tmp_path):
    csv_path = tmp_path / "bad.csv"
    csv_path.write_text("a,b\n1,2\n3\n", encoding="utf-8")
    with pytest.raises(OSError, match="All rows"):
        csv2st(str(csv_path))


def test_csv2st_headers_sequence(tmp_path):
    # Headers given as a tuple replace the header row, and are converted to str
    csv_path = tmp_path / "table.csv"
    csv_path.write_text("1,2\n3,4\n", encoding="utf-8")
    desired = "===\nx y\n---\n1 2\n3 4\n---"
    assert csv2st(csv_path, headers=("x", "y")).as_text() == desired
    assert csv2st(csv_path, headers=(1, 2)).as_text() == desired.replace("x y", "1 2")
    # The data are str, as they are read
    assert csv2st(csv_path).data == [["1", "2"], ["3", "4"]]


@pytest.mark.parametrize("stubs", [False, True], ids=["no-stubs", "stubs"])
def test_csv2st_skips_blank_rows(tmp_path, stubs):
    # Blank lines of the file are not rows of the table
    blank = tmp_path / "blank.csv"
    blank.write_text("a,b\n\nx,1\n\ny,2\n", encoding="utf-8")
    plain = tmp_path / "plain.csv"
    plain.write_text("a,b\nx,1\ny,2\n", encoding="utf-8")
    actual = csv2st(blank, headers=True, stubs=stubs)
    assert actual.data == csv2st(plain, headers=True, stubs=stubs).data
    if stubs:
        # The first header labels the stubs, so its cell is empty
        assert actual.data == [["", "b"], ["x", "1"], ["y", "2"]]
    else:
        assert actual.data == [["a", "b"], ["x", "1"], ["y", "2"]]


def test_simple_table_pad():
    # SimpleTable.pad is a deprecated instance-method wrapper that simply
    # delegates to the module-level pad() function.
    from statsmodels.iolib.table import pad as pad_func

    tbl = SimpleTable([[1, 2]], ["h1", "h2"], ["s1"])

    with pytest.warns(FutureWarning, match="removed after statsmodels 0.18"):
        assert tbl.pad("abc", 6, "l") == "abc   "
    with pytest.warns(FutureWarning, match="SimpleTable.pad is deprecated"):
        assert tbl.pad("abc", 6, "r") == "   abc"
    with pytest.warns(FutureWarning, match="statsmodels.iolib.table.pad"):
        assert tbl.pad("abc", 7, "c") == "  abc  "

    for align in ("l", "r", "c"):
        with pytest.warns(FutureWarning):
            assert tbl.pad("xy", 5, align) == pad_func("xy", 5, align)


def test_simple_table_data():
    # The data of each row, with the empty cell above the stubs
    table = SimpleTable(
        [[1, 2.5], [3, "x"]], headers=["a", "b"], stubs=["s", "t"], title="T"
    )
    assert table.data == [["", "a", "b"], ["s", 1, 2.5], ["t", 3, "x"]]
    assert [row.data for row in table] == table.data


def test_simple_table_repr_html():
    table = SimpleTable([[1.26]], title="T")
    desired = (
        '<table class="simpletable">\n<caption>T</caption>\n'
        "<tr>\n  <td>1.3</td>\n</tr>\n</table>"
    )
    # The options are those of as_html
    options = {"data_fmts": ["<td>%.1f</td>"]}
    assert table._repr_html_(**options) == desired
    assert table.as_html(**options) == desired
    assert table._repr_html_() == table.as_html()


def test_simple_table_insert_row():
    # A Row, whose datatype is the datatype of the new row
    table = SimpleTable([[1, 2]])
    table.insert(0, Row(["a", "b"], datatype="header"))
    assert table.as_text() == "===\na b\n1 2\n---"
    # A sequence is a row without a datatype, which labels its cells
    table = SimpleTable([[1, 2]], headers=["a", "b"])
    table.insert(1, [3, 4])
    table.label_cells(lambda cell: 0 if cell.datatype is None else None)
    assert table.as_text() == "===\na b\n---\n3 4\n1 2\n---"


def test_simple_table_multiline_headers():
    # The decoration is below the last line of the header only
    table = SimpleTable([[1, 2]], headers=["a\nb", "cd"])
    desired = ["====", "a cd", "b   ", "----", "1  2", "----"]
    assert table.as_text() == "\n".join(desired)
    assert [row.datatype for row in table] == ["header", "header", "data"]


def test_simple_table_insert_stubs():
    table = SimpleTable([[1, 2], [3, 4]], headers=["a", "b"])
    table.insert_stubs(0, ["s", "t"])
    desired = "=====\n  a b\n-----\ns 1 2\nt 3 4\n-----"
    assert table.as_text() == desired
    # Cells are inserted as they are
    cells = [Cell("s", datatype="stub"), Cell("t", datatype="stub")]
    table = SimpleTable([[1, 2], [3, 4]], headers=["a", "b"])
    table.insert_stubs(0, cells)
    assert table.as_text() == desired
    assert table[1][0] is cells[0]
    assert table[2][0] is cells[1]
    # The stubs of every data row are needed
    table = SimpleTable([[1, 2], [3, 4]], headers=["a", "b"])
    with pytest.raises(ValueError, match="length of stubs must match"):
        table.insert_stubs(0, ["s"])


def test_simple_table_int_stubs_latex():
    # Only str cells are escaped, and an int stub is shown as its str
    table = SimpleTable([[1, 2]], stubs=[1])
    desired = (
        "\\begin{tabular}{lcc}\n\\toprule\n\\textbf{1} & 1 & 2  \\\\\n"
        "\\bottomrule\n\\end{tabular}"
    )
    assert table.as_latex_tabular(center=False) == desired
    same = SimpleTable([[1, 2]], stubs=["1"])
    assert same.as_latex_tabular(center=False) == desired


def test_simple_table_latex_replacements(monkeypatch):
    # The characters of the replacements entry of default_latex_fmt are escaped
    table = SimpleTable([["a#b"]])
    desired = "\\begin{tabular}{c}\n\\toprule\n%s  \\\\\n\\bottomrule\n\\end{tabular}"
    assert table.as_latex_tabular(center=False) == desired % "a\\#b"
    # and nothing is escaped without the entry
    monkeypatch.delitem(default_latex_fmt, "replacements")
    table = SimpleTable([["a#b"]])
    assert table.as_latex_tabular(center=False) == desired % "a#b"


@pytest.mark.parametrize(
    "options, desired",
    [
        ({"data_fmts": None, "data_fmt": "%.2f"}, "====\n2.50\n----"),
        ({"data_fmts": None}, "===\n2.5\n---"),
        ({"data_fmts": [lambda x: f"<{x}>"]}, "=====\n<2.5>\n-----"),
    ],
    ids=["data_fmt", "default", "callable"],
)
def test_simple_table_data_fmts(options, desired):
    # data_fmt is the deprecated name of the single format in data_fmts
    assert SimpleTable([[2.5]], **options).as_text() == desired


def test_simple_table_data_fmts_invalid():
    table = SimpleTable([[2.5]], data_fmts=[5])
    with pytest.raises(TypeError, match="Must be a string or a callable"):
        table.as_text()


def test_simple_table_colwidths_zero():
    # Without a width, cells are not padded and columns do not align
    table = SimpleTable([[1, 22], [333, 4]])
    assert table.as_text(colwidths=0) == "=====\n1 22\n333 4\n-----"
    assert table.as_text() == "======\n  1 22\n333  4\n------"


def test_simple_table_colwidths_cycle():
    # Fewer widths than columns are repeated: 3, 5, 3
    table = SimpleTable([[1, 2, 3]])
    desired = "=============\n  1     2   3\n-------------"
    assert table.as_text(colwidths=[3, 5]) == desired
    assert table.as_text(colwidths=[3, 5, 3]) == desired
    table = SimpleTable([[1, 2, 3, 4]])
    desired = f"{'=' * 19}\n  1     2   3     4\n{'-' * 19}"
    assert table.as_text(colwidths=[3, 5]) == desired


def test_simple_table_html_decoration_unsupported():
    # Only text and LaTeX tables have decoration lines
    table = SimpleTable(
        [[1, 2]], headers=["a", "b"], html_fmt={"header_dec_below": "-"}
    )
    with pytest.raises(ValueError, match="cannot decorate a html header"):
        table.as_html()


@pytest.mark.parametrize(
    "alias, name",
    [
        ("text", "txt"),
        ("htm", "html"),
        ("ltx", "latex"),
        ("txt", "txt"),
        ("html", "html"),
        ("latex", "latex"),
        ("csv", "csv"),
    ],
)
def test_get_output_format(alias, name):
    assert get_output_format(alias) == name


def test_output_format_unknown():
    with pytest.raises(ValueError, match="unknown output format pdf"):
        get_output_format("pdf")
    row = Row(["a"], datatype="header")
    with pytest.raises(ValueError, match="unknown output format pdf"):
        row.as_string("pdf")
    with pytest.raises(ValueError, match="unknown output format pdf"):
        row.add_format("pdf", colsep="")


class TestRow:
    def test_without_table(self):
        # A row without a table has no column widths unless it is given
        row = Row(["a", "bc"], datatype="header")
        assert row.as_string("txt") == "a bc"
        assert Row(["", "bc"], datatype="header").as_string("txt") == " bc"
        assert row.as_string("txt", colwidths=[3, 4]) == " a   bc "
        # Cells with a datatype of their own use the format of the datatype
        row = Row([Cell(1.5, datatype=0), Cell("x", datatype=0)])
        assert row.as_string("txt", colwidths=[5, 3]) == "  1.5   x"
        assert row.data == [1.5, "x"]

    def test_add_format(self):
        table = SimpleTable([[1.5, 2.5], [3.5, 4.5]])
        table[0].add_format("text", colsep=" | ")
        table[0].add_format("txt", row_dec_below="~")
        # An alias is stored under the name of the format, and options of
        # several calls are kept
        assert table[0].special_fmts == {"txt": {"colsep": " | ", "row_dec_below": "~"}}
        assert table[1].special_fmts == {}
        lines = table.as_text().splitlines()
        assert lines[1:4] == ["1.5 | 2.5", "~" * 9, "3.5 4.5"]
        # The format of another output format is separate
        table[1].add_format("html", row_pre="<tr class='b'>\n  ")
        assert table[1].special_fmts["html"] == {"row_pre": "<tr class='b'>\n  "}
        html = table.as_html().splitlines()
        assert html[1] == "<tr>"
        assert html[4] == "<tr class='b'>"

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


def test_simple_table_bool_datatypes_numpy():
    # NumPy bools never indexed data_fmts
    datatypes = np.array([True, False])
    table = SimpleTable(TABLE_DATA, datatypes=datatypes, **TABLE_KWARGS)
    with pytest.raises(ValueError, match="Unknown cell datatype: True"):
        table.as_text()


@pytest.mark.parametrize("box", [list, tuple])
def test_simple_table_bool_datatypes_deprecated(box):
    # True and False indexed data_fmts and data_aligns as 1 and 0
    expected = SimpleTable(TABLE_DATA, datatypes=[1, 0], **TABLE_KWARGS)
    with pytest.warns(FutureWarning, match="A bool in datatypes is deprecated"):
        actual = SimpleTable(TABLE_DATA, datatypes=box([True, False]), **TABLE_KWARGS)
    for output in TABLE_OUTPUTS:
        assert getattr(actual, output)() == getattr(expected, output)()


@pytest.mark.parametrize(
    "convert",
    [tuple, np.array, pd.Index, pd.Series, iter],
    ids=["tuple", "ndarray", "index", "series", "iterator"],
)
def test_simple_table_headers_stubs_sequences(convert):
    # Headers and stubs are any sequence of str, such as the labels of a frame
    headers = ["h1", "h2"]
    stubs = ["s1", "s2"]
    expected = SimpleTable(TABLE_DATA, headers, stubs).as_text()
    assert expected.splitlines()[1:4] == [
        "      h1      h2  ",
        "-" * 18,
        "s1 1.30312 2.73999",
    ]
    actual = SimpleTable(TABLE_DATA, convert(headers), convert(stubs))
    assert actual.as_text() == expected
    assert actual.data == [
        ["", "h1", "h2"],
        ["s1", 1.30312, 2.73999],
        ["s2", 1.95038, 2.65765],
    ]


@pytest.mark.parametrize("name", ["headers", "stubs"])
def test_simple_table_headers_stubs_str(name, recwarn):
    # A str is a sequence of characters, which is rarely what is meant
    expected = SimpleTable(TABLE_DATA, **{name: ["h", "i"]}).as_text()
    with pytest.warns(FutureWarning, match=f"{name} that is a str is split"):
        actual = SimpleTable(TABLE_DATA, **{name: "hi"})
    assert actual.as_text() == expected
    # An empty str is nothing, as an empty list is
    assert SimpleTable(TABLE_DATA, **{name: ""}).data == TABLE_DATA
    assert len(recwarn) == 0


@pytest.mark.parametrize("empty", [[], (), np.array([]), pd.Index([])])
def test_simple_table_empty_headers_stubs(empty):
    # Empty headers and stubs add no row and no column
    table = SimpleTable(TABLE_DATA, empty, empty)
    assert table.data == TABLE_DATA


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


def test_simple_table_row_format_output_formats():
    # The formats added to a row for text do not change the CSV of the table,
    # and the CSV has formats of its own
    table = SimpleTable([[1.5, 2.5], [3.5, 4.5]], headers=["a", "b"])
    csv = " a , b \n1.5,2.5\n3.5,4.5"
    assert table.as_csv() == csv
    table[0].add_format("txt", colsep=" | ", header_dec_below="~")
    table[1].add_format("txt", row_pre="* ")
    assert table.as_csv() == csv
    assert table.as_text().splitlines()[1:4] == [" a  |  b ", "~" * 9, "* 1.5 2.5"]
    table[2].add_format("csv", colsep=";", row_post=";")
    assert table.as_csv() == " a , b \n1.5,2.5\n3.5;4.5;"
    assert table.as_text().splitlines()[-2] == "3.5 4.5"


def test_simple_table_csv_decoration():
    # A decoration line below the header is an option of the CSV format
    table = SimpleTable(
        [[1.5, 2.5]], headers=["a", "b"], csv_fmt={"header_dec_below": "-"}
    )
    assert table.as_csv() == " a , b \n-------\n1.5,2.5"


@pytest.mark.parametrize("kind", ["str labels", "int labels", "Float64", "mixed"])
def test_simple_table_dataframe(kind):
    # A DataFrame is the 2d array of its values, and its labels are not the
    # headers or stubs. It raised a KeyError (str column labels) or a
    # TypeError (int labels).
    data = TABLE_DATA
    kwargs_list = [{}, TABLE_KWARGS]
    if kind == "mixed":
        data = [["a", 3, 1.5], ["b", 4, 2.25]]
        df = pd.DataFrame(data, columns=["name", "n", "x"], index=["i1", "i2"])
        kwargs_list = [{}, {"headers": ["h1", "h2", "h3"], "stubs": ["s1", "s2"]}]
    else:
        columns = ["c1", "c2"] if kind == "str labels" else [0, 1]
        df = pd.DataFrame(data, columns=columns, index=["i1", "i2"])
        if kind == "Float64":
            df = df.astype("Float64")
    for kwargs in kwargs_list:
        expected = SimpleTable(data, **kwargs)
        actual = SimpleTable(df, **kwargs)
        assert actual.as_text() == expected.as_text()
        assert actual.as_csv() == expected.as_csv()
        assert actual.as_html() == expected.as_html()
        assert actual.as_latex_tabular() == expected.as_latex_tabular()
