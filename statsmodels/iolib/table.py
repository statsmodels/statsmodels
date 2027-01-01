"""
Provides a simple table class

A SimpleTable is essentially a list of lists plus some formatting
functionality.

Notes
-----
Dependencies: the Python 2.5+ standard library.

Installation: just copy this module into your working directory (or
anywhere in your pythonpath).

Basic use::

   mydata = [[11,12],[21,22]]  # data MUST be 2-dimensional
   myheaders = [ "Column 1", "Column 2" ]
   mystubs = [ "Row 1", "Row 2" ]
   tbl = SimpleTable(mydata, myheaders, mystubs, title="Title")
   print( tbl )
   print( tbl.as_csv() )

A SimpleTable is inherently (but not rigidly) rectangular.
You should create it from a *rectangular* (2d!) iterable of data.
Each item in your rectangular iterable will become the data
of a single Cell.  In principle, items can be any object,
not just numbers and strings.  However, default conversion
during table production is by simple string interpolation.
(So you cannot have a tuple as a data item *and* rely on
the default conversion.)

A SimpleTable allows only one column (the first) of stubs at
initilization, concatenation of tables allows you to produce tables
with interior stubs.  (You can also assign the datatype 'stub' to the
cells in any column, or use ``insert_stubs``.) A SimpleTable can be
concatenated with another SimpleTable or extended by another
SimpleTable. ::

    table1.extend_right(table2)
    table1.extend(table2)


A SimpleTable can be initialized with `datatypes`: a list of ints that
provide indexes into `data_fmts` and `data_aligns`.  Each data cell is
assigned a datatype, which will control formatting.  If you do not
specify the `datatypes` list, it will be set to ``range(ncols)`` where
`ncols` is the number of columns in the data.  (I.e., cells in a
column have their own datatype.) This means that you can just specify
`data_fmts` without bothering to provide a `datatypes` list.  If
``len(datatypes)<ncols`` then datatype assignment will cycle across a
row.  E.g., if you provide 10 columns of data with ``datatypes=[0,1]``
then you will have 5 columns of datatype 0 and 5 columns of datatype
1, alternating.  Corresponding to this specification, you should provide
a list of two ``data_fmts`` and a list of two ``data_aligns``.

Cells can be assigned labels as their `datatype` attribute.
You can then provide a format for that label.
Use the SimpleTable's `label_cells` method to do this.  ::

    def mylabeller(cell):
        if cell.data is np.nan:
            return 'missing'

    mytable.label_cells(mylabeller)
    print(mytable.as_text(missing='-'))

Potential problems for Python 3: calls ``next`` instead of ``__next__``.
The 2to3 tool should handle that no problem. (We will switch to the
`next` function if 2.5 support is ever dropped.) Let us know if you
find other problems.

:contact: alan dot isaac at gmail dot com
:requires: Python 2.5.1+
:note: current version
:note: HTML data format currently specifies tags
:todo: support a bit more of http://www.oasis-open.org/specs/tr9503.html
:todo: add colspan support to Cell
:since: 2008-12-21
:change: 2010-05-02 eliminate newlines that came before and after table
:change: 2010-05-06 add `label_cells` to `SimpleTable`
"""
from statsmodels.compat.python import lmap, lrange

import csv
from itertools import cycle, zip_longest
from pathlib import Path
import warnings

import pandas as pd

from statsmodels.tools._validation import (
    int_like,
    is_bool_like,
    is_int_like,
    string_like,
)
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def _csv_labels(value, name):
    """
    Return a bool, or the headers or stubs of csv2st as a tuple of str
    """
    if is_bool_like(value, strict=True):
        return bool(value)
    if isinstance(value, str):
        warnings.warn(
            f"{name} that is a str is split into its characters. This is "
            "deprecated and will raise a TypeError after statsmodels 0.18 is "
            f"released. Pass {name} as a sequence of str.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    try:
        return tuple(str(val) for val in value)
    except TypeError:
        raise TypeError(f"{name} must be a bool or a sequence of str") from None


def _has_items(seq):
    """
    Test whether a sequence of headers or stubs is not empty

    The truth value of an array or a pandas object is ambiguous, so the length
    is used when there is one. An iterator has no length and is not empty.
    """
    try:
        return len(seq) > 0
    except TypeError:
        return bool(seq)


def csv2st(csvfile, headers=False, stubs=False, title=None):
    """
    Return SimpleTable instance, created from the data in a CSV file

    Parameters
    ----------
    csvfile : str or path-like
        Path to a file containing comma separated values.
    headers : bool or tuple of str, optional
        The first row may contain headers: set headers=True. Can also
        supply headers directly as a tuple of strings.
    stubs : bool or tuple of str, optional
        The first column may contain stubs: set stubs=True. Can also
        supply stubs directly as a tuple of strings.
    title : str, optional
        The title of the table.

    Returns
    -------
    SimpleTable
        The table created from the CSV file.
    """
    headers = _csv_labels(headers, "headers")
    stubs = _csv_labels(stubs, "stubs")
    try:
        title = string_like(title, "title", optional=True, lower=False)
    except TypeError:
        warnings.warn(
            "title must be a str or None. Any other type is deprecated and "
            "will raise a TypeError after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    rows = list()
    with Path(csvfile).open(encoding="utf-8") as fh:
        reader = csv.reader(fh)
        use_stubs = stubs is True
        if headers is True:
            _headers = next(reader, [])  # none for a file without rows
            if use_stubs:
                # The first column of the header row labels the stub
                # column, which has no corresponding entry once the stub
                # values are split off from each data row below.
                _headers = _headers[1:]
        elif headers is False:
            _headers = ()
        else:
            _headers = headers
        if use_stubs:
            _stubs = list()
            for row in reader:
                if row:
                    _stubs.append(row[0])
                    rows.append(row[1:])
        else:  # no stubs, or stubs provided
            _stubs = () if stubs is False else stubs
            for row in reader:
                if row:
                    rows.append(row)
    if not rows and not _headers:
        raise OSError("The CSV file has no rows.")
    if any(len(row) != len(rows[0]) for row in rows):
        raise OSError("All rows of CSV file must have same length.")
    return SimpleTable(data=rows, headers=_headers, stubs=_stubs, title=title)


class SimpleTable(list):
    r"""
    Produce a simple ASCII, CSV, HTML, or LaTeX table

    Constructed from a *rectangular* (2d!) array of data, not necessarily
    numerical. Directly supports at most one header row, which should be
    the length of data[0]. Directly supports at most one stubs column,
    which must be the length of data. (But see `insert_stubs` method.)
    See globals `default_txt_fmt`, `default_csv_fmt`, `default_html_fmt`,
    and `default_latex_fmt` for formatting options.

    Examples
    --------
    >>> from statsmodels.iolib.table import SimpleTable
    >>> mydata = [[11,12],[21,22]]  # data MUST be 2-dimensional
    >>> myheaders = [ "Column 1", "Column 2" ]
    >>> mystubs = [ "Row 1", "Row 2" ]
    >>> tbl = SimpleTable(mydata, myheaders, mystubs, title="Title")
    >>> print( tbl )
             Title
    =======================
          Column 1 Column 2
    -----------------------
    Row 1       11       12
    Row 2       21       22
    -----------------------
    >>> print( tbl.as_html() )
    <table class="simpletable">
    <caption>Title</caption>
    ...
    </table>
    >>> # set column specific data formatting
    >>> tbl = SimpleTable(mydata, myheaders, mystubs, data_fmts=["%3.2f","%d"])
    >>> print( tbl.as_csv() )
         ,Column 1,Column 2
    Row 1,11.00   ,12
    Row 2,21.00   ,22
    >>> print( tbl.as_latex_tabular() )
    \begin{center}
    \begin{tabular}{lcc}
    ...
    \end{tabular}
    \end{center}
    """
    def __init__(self, data, headers=None, stubs=None, title="",
                 datatypes=None, csv_fmt=None, txt_fmt=None, ltx_fmt=None,
                 html_fmt=None, celltype=None, rowtype=None, **fmt_dict):
        """
        Parameters
        ----------
        data : list of lists, 2d array (not matrix!) or DataFrame
            R rows by K columns of table elements

            .. versionchanged:: 0.16.0

               A DataFrame is used as the 2d array of its values,
               ``data.to_numpy()``. Its index and column labels are not
               used as stubs or headers. A DataFrame raised a ``KeyError``
               or a ``TypeError``.
        headers : sequence of str, optional
            sequence of K strings, one per header

            .. deprecated:: 0.16.0

               A str, which is split into characters, is deprecated and will
               raise a TypeError after statsmodels 0.18 is released.
        stubs : sequence of str, optional
            sequence of R strings, one per stub. A str is deprecated as for
            `headers`.
        title : str, optional
            title of the table
        datatypes : list of int, optional
            indexes to `data_fmts`

            .. versionchanged:: 0.16.0

               NumPy integers are indexes, as ints are. Bools are not. A
               ``colwidths`` option that is a NumPy integer or an integral
               float is the width of every column, as an int is.

            .. deprecated:: 0.16.0

               True and False in a list or tuple give a ``FutureWarning`` and
               are used as 1 and 0. They will raise a ``ValueError`` in
               statsmodels 0.18.
        txt_fmt : dict, optional
            text formatting options
        ltx_fmt : dict, optional
            latex formatting options
        csv_fmt : dict, optional
            csv formatting options
        html_fmt : dict, optional
            html formatting options
        celltype : class, optional
            the cell class for the table (default: Cell)
        rowtype : class, optional
            the row class for the table (default: Row)
        fmt_dict : dict
            general formatting options
        """
        if isinstance(data, pd.DataFrame):
            data = data.to_numpy()
        self.title = title
        self._datatypes = datatypes
        if self._datatypes is None:
            self._datatypes = [] if len(data) == 0 else lrange(len(data[0]))
        elif isinstance(datatypes, (list, tuple)) and any(
            isinstance(datatype, bool) for datatype in datatypes
        ):
            warnings.warn(
                "A bool in datatypes is deprecated and will raise a ValueError "
                "in statsmodels 0.18. True and False are used as 1 and 0. Pass "
                "ints.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            self._datatypes = [
                int(datatype) if isinstance(datatype, bool) else datatype
                for datatype in datatypes
            ]
        # start with default formatting
        self._txt_fmt = default_txt_fmt.copy()
        self._latex_fmt = default_latex_fmt.copy()
        self._csv_fmt = default_csv_fmt.copy()
        self._html_fmt = default_html_fmt.copy()
        # substitute any general user specified formatting
        # :note: these will be overridden by output specific arguments
        self._csv_fmt.update(fmt_dict)
        self._txt_fmt.update(fmt_dict)
        self._latex_fmt.update(fmt_dict)
        self._html_fmt.update(fmt_dict)
        # substitute any output-type specific formatting
        self._csv_fmt.update(csv_fmt or {})
        self._txt_fmt.update(txt_fmt or {})
        self._latex_fmt.update(ltx_fmt or {})
        self._html_fmt.update(html_fmt or {})
        self.output_formats = dict(
            txt=self._txt_fmt,
            csv=self._csv_fmt,
            html=self._html_fmt,
            latex=self._latex_fmt
        )
        self._Cell = celltype or Cell
        self._Row = rowtype or Row
        rows = self._data2rows(data)  # a list of Row instances
        list.__init__(self, rows)
        self._add_headers_stubs(headers, stubs)
        self._colwidths = {}

    def __str__(self):
        return self.as_text()

    def __repr__(self):
        return str(type(self))

    def _repr_html_(self, **fmt_dict):
        return self.as_html(**fmt_dict)

    def _repr_latex_(self, center=True, **fmt_dict):
        return self.as_latex_tabular(center, **fmt_dict)

    def _add_headers_stubs(self, headers, stubs):
        """
        Add headers and stubs to table, if provided at initialization

        Parameters
        ----------
        headers : sequence of str
            K strings, where K is number of columns
        stubs : sequence of str
            R strings, where R is number of non-header rows

        Notes
        -----
        A header row does not receive a stub.
        """
        for name, labels in (("headers", headers), ("stubs", stubs)):
            if isinstance(labels, str) and labels:
                warnings.warn(
                    f"{name} that is a str is split into its characters. This "
                    "is deprecated and will raise a TypeError after "
                    f"statsmodels 0.18 is released. Pass {name} as a sequence "
                    "of str.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        if _has_items(headers):
            self.insert_header_row(0, headers, dec_below="header_dec_below")
        if _has_items(stubs):
            self.insert_stubs(0, stubs)

    def insert(self, idx, row, datatype=None):
        """
        Insert a row into a table

        Parameters
        ----------
        idx : int
            The index at which to insert the row. A bool is deprecated.
        row : sequence of data or cells
            The row to insert.
        datatype : str or int, optional
            The datatype of the row, e.g., 'data' or 'header', or the index
            of a data format, which is the datatype of its cells that have
            none of their own. Other types are deprecated. If None,
            taken from ``row.datatype`` if available, otherwise 'data'.
            The cells of a 'data' row that have no datatype of their own
            have the datatypes of the columns of the data, as in a new table.

            .. versionchanged:: 0.16.0

               A row of data can be inserted: before, the table could not be
               formatted, as its cells had no datatype that is a format.
        """
        if isinstance(idx, bool):
            warnings.warn(
                "idx that is a bool is deprecated and will raise a TypeError "
                "after statsmodels 0.18 is released. Pass an int.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            idx = int(idx)
        idx = int_like(idx, "idx", strict=True)
        if datatype is None:
            datatype = getattr(row, "datatype", None)
        if datatype is None:
            datatype = "data"
        if not is_int_like(datatype, strict=True):
            try:
                datatype = string_like(datatype, "datatype", lower=False)
            except TypeError:
                warnings.warn(
                    "datatype must be a str or an int. Any other type is "
                    "deprecated and will raise a TypeError after statsmodels "
                    "0.18 is released.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        row = self._Row(row, datatype=datatype, table=self)
        if datatype == "data":
            # the cells of a data row have the datatypes of the data columns
            dtypes = cycle(self._datatypes or lrange(len(row)))
            for cell in row:
                dtype = next(dtypes)
                if cell._datatype in (None, "data"):
                    cell.datatype = dtype
        list.insert(self, idx, row)

    def insert_header_row(self, rownum, headers, dec_below="header_dec_below"):
        """
        Insert a row of headers

        Parameters
        ----------
        rownum : int
            The index at which to insert the header row.
        headers : sequence of str
            The header strings, one per column. The strings may contain
            newlines, to indicate multiline headers.
        dec_below : str, optional
            The decoration tag to use below the header row.
        """
        header_rows = [header.split("\n") for header in headers]
        # rows in reverse order
        rows = list(zip_longest(*header_rows, **dict(fillvalue="")))
        rows.reverse()
        for i, row in enumerate(rows):
            self.insert(rownum, row, datatype="header")
            if i == 0:
                self[rownum].dec_below = dec_below
            else:
                self[rownum].dec_below = None

    def insert_stubs(self, loc, stubs):
        """
        Insert column of stubs at column `loc`

        If there is a header row, it gets an empty cell.
        So ``len(stubs)`` should equal the number of non-header rows.

        Parameters
        ----------
        loc : int
            The column at which to insert the stubs.
        stubs : sequence of str
            The stub strings, one per non-header row.
        """
        _Cell = self._Cell
        stubs = iter(stubs)
        for row in self:
            if row.datatype == "header":
                empty_cell = _Cell("", datatype="empty")
                row.insert(loc, empty_cell)
            else:
                try:
                    row.insert_stub(loc, next(stubs))
                except StopIteration as exc:
                    raise ValueError("length of stubs must match table length") from exc

    def _data2rows(self, raw_data):
        """
        Convert raw data into a list of Row instances

        Parameters
        ----------
        raw_data : list of lists or 2d array
            The raw table data.

        Returns
        -------
        list of Row
            The raw data as rows of cells.
        """

        _Cell = self._Cell
        _Row = self._Row
        rows = []
        for datarow in raw_data:
            dtypes = cycle(self._datatypes)
            newrow = _Row(datarow, datatype="data", table=self, celltype=_Cell)
            for cell in newrow:
                cell.datatype = next(dtypes)
                cell.row = newrow  # a cell knows its row
            rows.append(newrow)

        return rows

    def pad(self, s, width, align):
        """
        Pad a string; use the pad function of this module instead

        .. deprecated:: 0.16.0

           ``SimpleTable.pad`` is deprecated and will be removed after
           statsmodels 0.18 is released. Use ``statsmodels.iolib.table.pad``.

        Parameters
        ----------
        s : str
            The string to pad.
        width : int
            The width, in characters, to pad `s` to.
        align : str
            One of 'l', 'r' or 'c' for left, right or center alignment.

        Returns
        -------
        str
            The padded string.
        """
        warnings.warn(
            "SimpleTable.pad is deprecated and will be removed after "
            "statsmodels 0.18 is released. Use statsmodels.iolib.table.pad "
            "instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return pad(s, width, align)

    def _get_colwidths(self, output_format, **fmt_dict):
        """
        Compute the widths of each column

        Parameters
        ----------
        output_format : str
            One of 'txt', 'csv', 'html' or 'latex'.
        **fmt_dict
            Additional formatting options that override the table's
            output-specific formatting.

        Returns
        -------
        list of int
            The calculated width of each column.
        """
        output_format = get_output_format(output_format)
        fmt = self.output_formats[output_format].copy()
        fmt.update(fmt_dict)
        ncols = max(len(row) for row in self)
        request = fmt.get("colwidths")
        if request == 0:  # assume no extra space desired (e.g, CSV)
            return [0] * ncols
        elif request is None:  # assume no extra space desired (e.g, CSV)
            request = [0] * ncols
        elif is_int_like(request):
            request = [int(request)] * ncols
        elif len(request) < ncols:
            request = [request[i % len(request)] for i in range(ncols)]
        min_widths = []
        # TODO: This strict False is hiding bugs. Should be True and bug fixes
        for col in zip(*self, strict=False):
            maxwidth = max(len(c.format(0, output_format, **fmt)) for c in col)
            min_widths.append(maxwidth)
        result = lmap(max, min_widths, request)
        return result

    def get_colwidths(self, output_format, **fmt_dict):
        """
        Return the widths of each column, using a cache

        Parameters
        ----------
        output_format : str
            One of 'txt', 'csv', 'html' or 'latex'.
        **fmt_dict
            Additional formatting options that override the table's
            output-specific formatting.

        Returns
        -------
        list of int
            The width of each column.
        """
        call_args = [output_format]
        for k, v in sorted(fmt_dict.items()):
            if isinstance(v, list):
                call_args.append((k, tuple(v)))
            elif isinstance(v, dict):
                call_args.append((k, tuple(sorted(v.items()))))
            else:
                call_args.append((k, v))
        key = tuple(call_args)
        try:
            return self._colwidths[key]
        except KeyError:
            self._colwidths[key] = self._get_colwidths(output_format,
                                                       **fmt_dict)
            return self._colwidths[key]

    def _get_fmt(self, output_format, **fmt_dict):
        """
        Return the formatting options

        Parameters
        ----------
        output_format : str
            One of 'txt', 'csv', 'html' or 'latex'.
        **fmt_dict
            Additional formatting options that override the table's
            output-specific formatting.

        Returns
        -------
        dict
            The formatting options.
        """
        output_format = get_output_format(output_format)
        # first get the default formatting
        fmt = self.output_formats[output_format].copy()
        # then, add formatting specific to this call
        fmt.update(fmt_dict)
        return fmt

    def as_csv(self, **fmt_dict):
        """
        Return the table in CSV format

        Currently only supports comma separator.

        Parameters
        ----------
        **fmt_dict
            Additional formatting options that override the table's CSV
            formatting.

        Returns
        -------
        str
            The table formatted as CSV.
        """
        # fetch the format, which may just be default_csv_format
        fmt = self._get_fmt("csv", **fmt_dict)
        return self._as_text("csv", fmt)

    def as_text(self, **fmt_dict):
        """
        Return the table as text

        Parameters
        ----------
        **fmt_dict
            Additional formatting options that override the table's text
            formatting.

        Returns
        -------
        str
            The table formatted as text.
        """
        # fetch the text format, override with fmt_dict
        fmt = self._get_fmt("txt", **fmt_dict)
        return self._as_text("txt", fmt)

    def _as_text(self, output_format, fmt):
        """
        Return the table as text, with the row formats of an output format

        Parameters
        ----------
        output_format : str
            One of 'txt' or 'csv'.
        fmt : dict
            The formatting options of the table.

        Returns
        -------
        str
            The table formatted as text.
        """
        # get rows formatted as strings
        formatted_rows = [row.as_string(output_format, **fmt) for row in self]
        # The width of the last row, without the decoration line below it (a
        # table without data rows ends with the header row and its rule)
        rowlen = len(formatted_rows[-1].split("\n")[0])

        # place decoration above the table body, if desired
        table_dec_above = fmt.get("table_dec_above", "=")
        if table_dec_above:
            formatted_rows.insert(0, table_dec_above * rowlen)
        # next place a title at the very top, if desired
        # note: user can include a newlines at end of title if desired
        title = self.title
        if title:
            title = pad(self.title, rowlen, fmt.get("title_align", "c"))
            formatted_rows.insert(0, title)
        # add decoration below the table, if desired
        table_dec_below = fmt.get("table_dec_below", "-")
        if table_dec_below:
            formatted_rows.append(table_dec_below * rowlen)
        return "\n".join(formatted_rows)

    def as_html(self, **fmt_dict):
        """
        Return the table in HTML format

        This is the default formatter for HTML tables.

        Parameters
        ----------
        **fmt_dict
            Additional formatting options that override the table's HTML
            formatting.

        Returns
        -------
        str
            The table formatted as HTML.
        """
        # fetch the text format, override with fmt_dict
        fmt = self._get_fmt("html", **fmt_dict)
        formatted_rows = ['<table class="simpletable">']
        if self.title:
            title = f"<caption>{self.title}</caption>"
            formatted_rows.append(title)
        formatted_rows.extend(row.as_string("html", **fmt) for row in self)
        formatted_rows.append("</table>")
        return "\n".join(formatted_rows)

    def as_latex_tabular(self, center=True, **fmt_dict):
        """
        Return the table as a LaTeX tabular environment

        Parameters
        ----------
        center : bool, optional
            If True, wrap the tabular environment in a center environment.
        **fmt_dict
            Additional formatting options that override the table's LaTeX
            formatting.

        Returns
        -------
        str
            The table formatted as a LaTeX tabular environment.

        Notes
        -----
        Requires the booktabs package.
        """
        # fetch the text format, override with fmt_dict
        fmt = self._get_fmt("latex", **fmt_dict)

        formatted_rows = []
        if center:
            formatted_rows.append(r"\begin{center}")

        table_dec_above = fmt["table_dec_above"] or ""
        table_dec_below = fmt["table_dec_below"] or ""

        prev_aligns = None
        last = None
        for row in self + [last]:
            if row == last:
                aligns = None
            else:
                aligns = row.get_aligns("latex", **fmt)

            if aligns != prev_aligns:
                # When the number/type of columns changes...
                if prev_aligns:
                    # ... if there is a tabular to close, close it...
                    formatted_rows.append(table_dec_below)
                    formatted_rows.append(r"\end{tabular}")
                if aligns:
                    # ... and if there are more lines, open a new one:
                    formatted_rows.append(rf"\begin{{tabular}}{{{aligns}}}")
                    if not prev_aligns:
                        # (with a nice line if it's the top of the whole table)
                        formatted_rows.append(table_dec_above)
            if row != last:
                formatted_rows.append(
                    row.as_string(output_format="latex", **fmt))
            prev_aligns = aligns
        # tabular does not support caption, but make it available for
        # figure environment
        if self.title:
            title = rf"%\caption{{{self.title}}}"
            formatted_rows.append(title)
        if center:
            formatted_rows.append(r"\end{center}")

        # Replace $$ due to bug in GH 5444
        return "\n".join(formatted_rows).replace("$$", " ")

    def extend_right(self, table):
        """
        Extend each row of `self` with the corresponding row of `table`

        Does **not** import formatting from ``table``.
        This generally makes sense only if the two tables have
        the same number of rows, but that is not enforced.

        Parameters
        ----------
        table : SimpleTable
            The table whose rows are appended to the rows of `self`.

        Notes
        -----
        To extend by appending a table below, just use `extend`,
        which is the ordinary list method. This generally makes sense
        only if the two tables have the same number of columns,
        but that is not enforced.
        """
        for row1, row2 in zip(self, table, strict=True):
            row1.extend(row2)

    def label_cells(self, func):
        """
        Label cells based on `func`

        Parameters
        ----------
        func : callable
            Called with each cell in the table. If ``func(cell) is None``
            then the cell's datatype is not changed; otherwise it is set
            to ``func(cell)``.
        """
        for row in self:
            for cell in row:
                label = func(cell)
                if label is not None:
                    cell.datatype = label

    @property
    def data(self):
        """list of list : The data of each row in the table"""
        return [row.data for row in self]


def pad(s, width, align):
    """
    Return the string padded with spaces, based on alignment parameter

    Parameters
    ----------
    s : str
        The string to pad.
    width : int
        The width, in characters, to pad `s` to.
    align : str
        One of 'l' or 'r' for left or right alignment. Any other value
        centers the string.

    Returns
    -------
    str
        The padded string.
    """
    if align == "l":
        s = s.ljust(width)
    elif align == "r":
        s = s.rjust(width)
    else:
        s = s.center(width)
    return s


class Row(list):
    """
    Provides a table row as a list of cells

    A row can belong to a SimpleTable, but does not have to.

    Parameters
    ----------
    seq : sequence of data or cells
        The contents of the row.
    datatype : str, optional
        One of 'data' or 'header'.
    table : SimpleTable, optional
        The table the row belongs to, if any.
    celltype : class, optional
        The cell class used to wrap the values in `seq`. If None, uses
        `table._Cell` if `table` is not None, otherwise `Cell`.
    dec_below : str, optional
        (e.g., 'header_dec_below' or 'row_dec_below')
        decoration tag, identifies the decoration to go below the row.
        (Decoration is repeated as needed for text formats.)
    **fmt_dict
        General formatting options for the row.
    """
    def __init__(self, seq, datatype="data", table=None, celltype=None,
                 dec_below="row_dec_below", **fmt_dict):
        self.datatype = datatype
        self.table = table
        if celltype is None:
            if table is None:
                celltype = Cell
            else:
                celltype = table._Cell
        self._Cell = celltype
        self._fmt = fmt_dict
        self.special_fmts = {}  # special formatting for any output format
        self.dec_below = dec_below
        list.__init__(self, (celltype(cell, row=self) for cell in seq))

    def add_format(self, output_format, **fmt_dict):
        """
        Add row-instance specific formatting for an output format

        Parameters
        ----------
        output_format : str
            One of 'txt', 'csv', 'html' or 'latex'.
        **fmt_dict
            Formatting options to apply to this row for `output_format`.

        Examples
        --------
        >>> from statsmodels.iolib.table import SimpleTable
        >>> tbl = SimpleTable([[11, 12], [21, 22]], ["Column 1", "Column 2"],
        ...                   ["Row 1", "Row 2"])
        >>> myrow = tbl[1]  # the first row below the header
        >>> myrow.add_format('txt', row_dec_below='+-')
        >>> print(tbl)
        =======================
              Column 1 Column 2
        -----------------------
        Row 1       11       12
        +-+-+-+-+-+-+-+-+-+-+-+
        Row 2       21       22
        -----------------------
        """
        output_format = get_output_format(output_format)
        if output_format not in self.special_fmts:
            self.special_fmts[output_format] = {}
        self.special_fmts[output_format].update(fmt_dict)

    def insert_stub(self, loc, stub):
        """
        Insert a stub cell in the row at `loc`

        Parameters
        ----------
        loc : int
            The position at which to insert the stub.
        stub : str or Cell
            The stub to insert. If not already a cell, it is wrapped in
            a cell with datatype 'stub'.
        """
        _Cell = self._Cell
        if not isinstance(stub, _Cell):
            stub = _Cell(stub, datatype="stub", row=self)
        self.insert(loc, stub)

    def _get_fmt(self, output_format, **fmt_dict):
        """
        Return the formatting options

        Parameters
        ----------
        output_format : str
            One of 'txt', 'csv', 'html' or 'latex'.
        **fmt_dict
            Additional formatting options that override the row's
            formatting.

        Returns
        -------
        dict
            The formatting options.
        """
        output_format = get_output_format(output_format)
        # first get the default formatting
        fmt = default_fmts[output_format].copy()
        # second get table specific formatting (if possible)
        try:
            fmt.update(self.table.output_formats[output_format])
        except AttributeError:
            pass
        # finally, add formatting for this row and this call
        fmt.update(self._fmt)
        fmt.update(fmt_dict)
        special_fmt = self.special_fmts.get(output_format, None)
        if special_fmt is not None:
            fmt.update(special_fmt)
        return fmt

    def get_aligns(self, output_format, **fmt_dict):
        """
        Return the sequence of column alignments

        Parameters
        ----------
        output_format : str
            One of 'txt', 'csv', 'html' or 'latex'.
        **fmt_dict
            Additional formatting options; should provide conformable
            `data_aligns`.

        Returns
        -------
        str
            The alignment of each column, one character per column.
        """
        fmt = self._get_fmt(output_format, **fmt_dict)
        return "".join(cell.alignment(output_format, **fmt) for cell in self)

    def as_string(self, output_format="txt", **fmt_dict):
        """
        Return the formatted row

        This is the default formatter for rows. Override this to get
        different formatting. A row formatter must accept as arguments
        a row (self) and an output format, one of
        ('html', 'txt', 'csv', 'latex').

        Parameters
        ----------
        output_format : str, optional
            One of 'txt', 'csv', 'html' or 'latex'.
        **fmt_dict
            Additional formatting options that override the row's
            formatting.

        Returns
        -------
        str
            The formatted row.
        """
        fmt = self._get_fmt(output_format, **fmt_dict)

        # get column widths
        try:
            colwidths = self.table.get_colwidths(output_format, **fmt)
        except AttributeError:
            colwidths = fmt.get("colwidths")
        if colwidths is None:
            colwidths = (0,) * len(self)

        colsep = fmt["colsep"]
        row_pre = fmt.get("row_pre", "")
        row_post = fmt.get("row_post", "")
        formatted_cells = []
        for cell, width in zip(self, colwidths, strict=True):
            content = cell.format(width, output_format=output_format, **fmt)
            formatted_cells.append(content)
        formatted_row = row_pre + colsep.join(formatted_cells) + row_post
        formatted_row = self._decorate_below(formatted_row, output_format,
                                             **fmt)
        return formatted_row

    def _decorate_below(self, row_as_string, output_format, **fmt_dict):
        """
        Append the row's decoration line, if any

        This really only makes sense for the text and latex output formats.

        Parameters
        ----------
        row_as_string : str
            The already formatted row.
        output_format : str
            One of 'txt', 'csv', 'html' or 'latex'.
        **fmt_dict
            Formatting options; `self.dec_below` is looked up in this dict
            to determine the decoration character(s), if any.

        Returns
        -------
        str
            The row with its decoration line appended, if applicable.
        """
        dec_below = fmt_dict.get(self.dec_below, None)
        if dec_below is None:
            result = row_as_string
        else:
            output_format = get_output_format(output_format)
            if output_format in ("txt", "csv"):
                row0len = len(row_as_string)
                dec_len = len(dec_below)
                repeat, addon = divmod(row0len, dec_len)
                result = row_as_string + "\n" + (dec_below * repeat +
                                                 dec_below[:addon])
            elif output_format == "latex":
                result = row_as_string + "\n" + dec_below
            else:
                raise ValueError(f"I cannot decorate a {output_format} header.")
        return result

    @property
    def data(self):
        """list : The data of each cell in the row"""
        return [cell.data for cell in self]


class Cell:
    """
    Provides a table cell

    A cell can belong to a Row, but does not have to.

    Parameters
    ----------
    data : object or Cell, optional
        The cell's data. If a Cell instance is passed, its data,
        datatype and formatting are copied.
    datatype : object, optional
        The cell's datatype, e.g., an int index into `data_fmts`, or a
        label such as 'stub' or 'header'.
    row : Row, optional
        The row the cell belongs to, if any.
    **fmt_dict
        General formatting options for the cell.
    """
    def __init__(self, data="", datatype=None, row=None, **fmt_dict):
        if isinstance(data, Cell):
            # might have passed a Cell instance
            self.data = data.data
            # a cell without a row and a datatype has no datatype to copy
            self._datatype = data.datatype if data.row is not None else data._datatype
            self._fmt = dict(data._fmt)
        else:
            self.data = data
            self._datatype = datatype
            self._fmt = {}
        self._fmt.update(fmt_dict)
        self.row = row

    def __str__(self):
        return f"{self.data}"

    def _get_fmt(self, output_format, **fmt_dict):
        """
        Return the formatting options

        Parameters
        ----------
        output_format : str
            One of 'txt', 'csv', 'html' or 'latex'.
        **fmt_dict
            Additional formatting options that override the cell's
            formatting.

        Returns
        -------
        dict
            The formatting options.
        """
        output_format = get_output_format(output_format)
        # first get the default formatting
        fmt = default_fmts[output_format].copy()
        # then get any table specific formatting
        try:
            fmt.update(self.row.table.output_formats[output_format])
        except AttributeError:
            pass
        # then get any row specific formatting
        try:
            fmt.update(self.row._fmt)
        except AttributeError:
            pass
        # finally add formatting for this instance and call
        fmt.update(self._fmt)
        fmt.update(fmt_dict)
        return fmt

    def alignment(self, output_format, **fmt_dict):
        """
        Return the cell's alignment

        Parameters
        ----------
        output_format : str
            One of 'txt', 'csv', 'html' or 'latex'.
        **fmt_dict
            Additional formatting options that override the cell's
            formatting.

        Returns
        -------
        str
            One of 'l', 'c' or 'r'.
        """
        fmt = self._get_fmt(output_format, **fmt_dict)
        datatype = self.datatype
        data_aligns = fmt.get("data_aligns", "c")
        if is_int_like(datatype, strict=True):
            align = data_aligns[int(datatype) % len(data_aligns)]
        elif datatype == "stub":
            # still support deprecated `stubs_align`
            align = fmt.get("stubs_align") or fmt.get("stub_align", "l")
        elif datatype in fmt:
            label_align = f"{datatype}_align"
            align = fmt.get(label_align, "c")
        else:
            raise ValueError(f"Unknown cell datatype: {datatype}")
        return align

    @staticmethod
    def _latex_escape(data, fmt, output_format):
        """
        Escape special LaTeX characters in `data`, if needed

        Parameters
        ----------
        data : object
            The cell content to escape. Only str instances are modified.
        fmt : dict
            Formatting options; may contain a "replacements" dict mapping
            characters to their LaTeX-escaped replacement.
        output_format : str
            One of 'txt', 'csv', 'html' or 'latex'. If not 'latex', `data`
            is returned unchanged.

        Returns
        -------
        object
            The escaped data, or the original `data` if `output_format`
            is not 'latex' or `data` is not a str.
        """
        if output_format != "latex":
            return data
        if "replacements" in fmt:
            if isinstance(data, str):
                for repl in sorted(fmt["replacements"]):
                    data = data.replace(repl, fmt["replacements"][repl])
        return data

    def format(self, width, output_format="txt", **fmt_dict):
        """
        Return the formatted cell

        This is the default formatter for cells. Override this to get
        different formatting. A cell formatter must accept as arguments
        a cell (self) and an output format, one of
        ('html', 'txt', 'csv', 'latex'). It will generally respond to
        the datatype, one of (int, 'header', 'stub').

        Parameters
        ----------
        width : int
            The width, in characters, to pad the formatted cell to.
        output_format : str, optional
            One of 'txt', 'csv', 'html' or 'latex'.
        **fmt_dict
            Additional formatting options that override the cell's
            formatting.

        Returns
        -------
        str
            The formatted, padded cell content.
        """
        fmt = self._get_fmt(output_format, **fmt_dict)

        data = self.data
        datatype = self.datatype
        data_fmts = fmt.get("data_fmts")
        if data_fmts is None:
            # chk allow for deprecated use of data_fmt
            data_fmt = fmt.get("data_fmt")
            if data_fmt is None:
                data_fmt = "%s"
            data_fmts = [data_fmt]
        if is_int_like(datatype, strict=True):
            datatype = int(datatype) % len(data_fmts)  # constrain to indexes
            data_fmt = data_fmts[datatype]
            if isinstance(data_fmt, str):
                content = data_fmt % (data,)
            elif callable(data_fmt):
                content = data_fmt(data)
            else:
                raise TypeError("Must be a string or a callable")
            if datatype == 0:
                content = self._latex_escape(content, fmt, output_format)
        elif datatype in fmt:
            data = self._latex_escape(data, fmt, output_format)

            dfmt = fmt.get(datatype)
            try:
                content = dfmt % (data,)
            except TypeError:  # dfmt is not a substitution string
                content = dfmt
        else:
            raise ValueError(f"Unknown cell datatype: {datatype}")
        align = self.alignment(output_format, **fmt)
        return pad(content, width, align)

    def get_datatype(self):
        """
        Return the cell's datatype

        Returns
        -------
        object
            The cell's own datatype if set, otherwise the datatype of
            the row the cell belongs to.
        """
        if self._datatype is None:
            dtype = self.row.datatype
        else:
            dtype = self._datatype
        return dtype

    def set_datatype(self, val):
        """
        Set the cell's datatype

        Parameters
        ----------
        val : object
            The new datatype for the cell.
        """
        # TODO: add checking
        self._datatype = val
    datatype = property(get_datatype, set_datatype)


# begin: default formats for SimpleTable
""" Some formatting suggestions:

- if you want rows to have no extra spacing,
  set colwidths=0 and colsep=''.
  (Naturally the columns will not align.)
- if you want rows to have minimal extra spacing,
  set colwidths=1.  The columns will align.
- to get consistent formatting, you should leave
  all field width handling to SimpleTable:
  use 0 as the field width in data_fmts.  E.g., ::

        data_fmts = ["%#0.6g","%#0.6g","%#0.4g","%#0.4g"],
        colwidths = 14,
        data_aligns = "r",
"""
default_txt_fmt = dict(
    fmt="txt",
    # basic table formatting
    table_dec_above="=",
    table_dec_below="-",
    title_align="c",
    # basic row formatting
    row_pre="",
    row_post="",
    header_dec_below="-",
    row_dec_below=None,
    colwidths=None,
    colsep=" ",
    data_aligns="r",  # GH 1477
    # data formats
    # data_fmt="%s",  # deprecated; use data_fmts
    data_fmts=["%s"],
    # labeled alignments
    # stubs_align='l',   # deprecated; use data_fmts
    stub_align="l",
    header_align="c",
    # labeled formats
    header_fmt="%s",  # deprecated; just use 'header'
    stub_fmt="%s",  # deprecated; just use 'stub'
    header="%s",
    stub="%s",
    empty_cell="",  # deprecated; just use 'empty'
    empty="",
    missing="--",
)

default_csv_fmt = dict(
    fmt="csv",
    table_dec_above=None,  # '',
    table_dec_below=None,  # '',
    # basic row formatting
    row_pre="",
    row_post="",
    header_dec_below=None,  # '',
    row_dec_below=None,
    title_align="",
    data_aligns="l",
    colwidths=None,
    colsep=",",
    # data formats
    data_fmt="%s",  # deprecated; use data_fmts
    data_fmts=["%s"],
    # labeled alignments
    # stubs_align='l',   # deprecated; use data_fmts
    stub_align="l",
    header_align="c",
    # labeled formats
    header_fmt='"%s"',  # deprecated; just use 'header'
    stub_fmt='"%s"',  # deprecated; just use 'stub'
    empty_cell="",  # deprecated; just use 'empty'
    header="%s",
    stub="%s",
    empty="",
    missing="--",
)

default_html_fmt = dict(
    # basic table formatting
    table_dec_above=None,
    table_dec_below=None,
    header_dec_below=None,
    row_dec_below=None,
    title_align="c",
    # basic row formatting
    colwidths=None,
    colsep=" ",
    row_pre="<tr>\n  ",
    row_post="\n</tr>",
    data_aligns="c",
    # data formats
    data_fmts=["<td>%s</td>"],
    data_fmt="<td>%s</td>",  # deprecated; use data_fmts
    # labeled alignments
    # stubs_align='l',   # deprecated; use data_fmts
    stub_align="l",
    header_align="c",
    # labeled formats
    header_fmt="<th>%s</th>",  # deprecated; just use `header`
    stub_fmt="<th>%s</th>",  # deprecated; just use `stub`
    empty_cell="<td></td>",  # deprecated; just use `empty`
    header="<th>%s</th>",
    stub="<th>%s</th>",
    empty="<td></td>",
    missing="<td>--</td>",
)

default_latex_fmt = dict(
    fmt="ltx",
    # basic table formatting
    table_dec_above=r"\toprule",
    table_dec_below=r"\bottomrule",
    header_dec_below=r"\midrule",
    row_dec_below=None,
    strip_backslash=True,  # NotImplemented
    # row formatting
    row_post=r"  \\",
    data_aligns="c",
    colwidths=None,
    colsep=" & ",
    # data formats
    data_fmts=["%s"],
    data_fmt="%s",  # deprecated; use data_fmts
    # labeled alignments
    # stubs_align='l',   # deprecated; use data_fmts
    stub_align="l",
    header_align="c",
    empty_align="l",
    # labeled formats
    header_fmt=r"\textbf{%s}",  # deprecated; just use 'header'
    stub_fmt=r"\textbf{%s}",  # deprecated; just use 'stub'
    empty_cell="",  # deprecated; just use 'empty'
    header=r"\textbf{%s}",
    stub=r"\textbf{%s}",
    empty="",
    missing="--",
    # replacements will be processed in lexicographical order
    replacements={"#": r"\#",
                  "$": r"\$",
                  "%": r"\%",
                  "&": r"\&",
                  ">": r"$>$",
                  "_": r"\_",
                  "|": r"$|$"}
)

default_fmts = dict(
    html=default_html_fmt,
    txt=default_txt_fmt,
    latex=default_latex_fmt,
    csv=default_csv_fmt
)
output_format_translations = dict(
    htm="html",
    text="txt",
    ltx="latex"
)


def get_output_format(output_format):
    """
    Normalize an output format string to a canonical name

    Parameters
    ----------
    output_format : str
        The output format, either one of 'html', 'txt', 'latex' or 'csv',
        or one of the aliases in `output_format_translations` ('htm',
        'text' or 'ltx').

    Returns
    -------
    str
        One of 'html', 'txt', 'latex' or 'csv'.
    """
    if output_format not in ("html", "txt", "latex", "csv"):
        try:
            output_format = output_format_translations[output_format]
        except KeyError as exc:
            raise ValueError(f"unknown output format {output_format}") from exc
    return output_format
