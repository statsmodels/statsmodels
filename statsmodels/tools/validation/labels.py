"""
Pairing of inputs that carry pandas labels

The rule, the option ``future.match_labels`` and the timeline are described
in the user guide, ``docs/source/labelled_inputs.rst``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype

from statsmodels._options import get_option
from statsmodels.tools.sm_exceptions import LabelMatchingWarning

from .validation import bool_like, int_like, is_int_like, string_like

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

__all__ = ["LabelMatch", "is_default_index", "match_by_labels"]

_OPTION = "future.match_labels"
_AXIS_ERROR = "axis must be 0, 1, (0, 1) or a list with one of these for each array"
_TO_POSITION = "pass arrays (for example with .to_numpy())"


class LabelMatch(NamedTuple):
    """
    Inputs paired by :func:`match_by_labels`

    Attributes
    ----------
    arrays : tuple
        The inputs in the order given. If `matched` is True, a Series or
        DataFrame whose labels are the reference labels in another order is
        reordered to them and keeps its type. All other inputs are returned
        unchanged.
    labels : Index or None
        The reference labels that the inputs are matched to, from
        `reference` or from the inputs (see :func:`match_by_labels`). None
        if no input has labels and no reference was given.
    wrap : callable
        ``wrap(result)`` labels an array result with `labels`; see
        :func:`match_by_labels`.
    matched : bool
        True if the inputs were matched by label, because the option
        ``future.match_labels`` is True or ``always=True`` was passed. False
        if they are paired by position as in earlier releases.

    Notes
    -----
    .. versionadded:: 0.16.0
    """

    arrays: tuple
    labels: pd.Index | None
    wrap: Callable[[Any], Any]
    matched: bool


def is_default_index(index: Any) -> bool:
    """
    Check whether an index is the default index 0, 1, ..., n - 1

    Parameters
    ----------
    index : object
        The value to check, usually the index or the columns of a Series or
        DataFrame.

    Returns
    -------
    bool
        True if `index` is a pandas Index with an integer dtype that holds
        0, 1, ..., n - 1 in this order, such as the ``RangeIndex`` that pandas
        gives data without labels. False for anything else.

    Notes
    -----
    pandas 2 turns a ``RangeIndex`` into an ``Index`` of int64 in some
    operations, such as selecting rows with a list or ``query``, where
    pandas 3 keeps a ``RangeIndex``. Both count as default so that the result
    does not depend on the pandas version. The name of the index is ignored.

    .. versionadded:: 0.16.0

    Examples
    --------
    >>> import pandas as pd
    >>> from statsmodels.tools.validation import is_default_index
    >>> is_default_index(pd.RangeIndex(3)), is_default_index(pd.Index([0, 1, 2]))
    (True, True)
    >>> is_default_index(pd.RangeIndex(1, 4)), is_default_index(pd.Index([2, 0, 1]))
    (False, False)
    """
    if isinstance(index, pd.RangeIndex):
        return index.equals(pd.RangeIndex(len(index)))
    if not isinstance(index, pd.Index) or not is_integer_dtype(index.dtype):
        return False
    if index.hasnans:
        return False
    values = index.to_numpy(dtype=np.int64)
    return bool(np.array_equal(values, np.arange(len(index))))


def _axes(axis: Any, nobj: int) -> list[tuple[int, ...]]:
    def one(spec):
        if isinstance(spec, tuple):
            if len(spec) == 2 and all(is_int_like(s, strict=True) for s in spec):
                if (int(spec[0]), int(spec[1])) == (0, 1):
                    return (0, 1)
        elif is_int_like(spec, strict=True) and int(spec) in (0, 1):
            return (int(spec),)
        raise ValueError(f"{_AXIS_ERROR}; got {spec!r}")

    if isinstance(axis, list):
        if len(axis) != nobj:
            raise ValueError(
                f"{_AXIS_ERROR}; the list has {len(axis)} entries for {nobj} arrays"
            )
        return [one(spec) for spec in axis]
    return [one(axis)] * nobj


def _labels(obj: Any, axis: int) -> pd.Index | None:
    if isinstance(obj, pd.DataFrame):
        return obj.index if axis == 0 else obj.columns
    if isinstance(obj, pd.Series) and axis == 0:
        return obj.index
    return None


def _isin(labels: pd.Index, other: pd.Index) -> np.ndarray:
    # pandas raises for a MultiIndex and an Index with another number of
    # levels, which have no labels in common
    if labels.nlevels != other.nlevels:
        return np.zeros(len(labels), dtype=bool)
    return np.asarray(labels.isin(other), dtype=bool)


def _same_set(labels: pd.Index, other: pd.Index) -> bool:
    return bool(_isin(labels, other).all() and _isin(other, labels).all())


def _compare(labels: pd.Index, target: pd.Index) -> tuple[str, np.ndarray | None]:
    # labels is known not to equal target
    if (
        len(labels) == len(target)
        and labels.nlevels == target.nlevels
        and labels.is_unique
        and target.is_unique
    ):
        indexer = labels.get_indexer(target)
        if (indexer >= 0).all():
            return "reorder", indexer
    if _same_set(labels, target):
        return "duplicate", None
    return "different", None


def _show(labels: pd.Index) -> str:
    shown = ", ".join(repr(value) for value in labels[:3].tolist())
    return shown + (", ..." if len(labels) > 3 else "")


def _difference(labels: pd.Index, target: pd.Index, lab: str, ref: str) -> str:
    parts = []
    only_labels = labels[~_isin(labels, target)]
    if len(only_labels):
        parts.append(f"{_show(only_labels)} only in {lab}")
    only_target = target[~_isin(target, labels)]
    if len(only_target):
        parts.append(f"{_show(only_target)} only in {ref}")
    return "; ".join(parts)


def _make_wrap(
    arrays: tuple, specs: list[tuple[int, ...]], labels: pd.Index | None
) -> Callable[[Any], Any]:
    names = [obj.name for obj in arrays if isinstance(obj, pd.Series)]
    name = None
    if names and all(other == names[0] for other in names[1:]):
        name = names[0]
    frames = [
        obj
        for obj, spec in zip(arrays, specs, strict=True)
        if isinstance(obj, pd.DataFrame) and spec == (0,)
    ]
    columns = None
    if frames and all(f.columns.equals(frames[0].columns) for f in frames[1:]):
        columns = frames[0].columns
    square = (0, 1) in specs

    def wrap(result: Any) -> Any:
        if isinstance(result, tuple):
            return tuple(wrap(item) for item in result)
        if labels is None or isinstance(result, (pd.Series, pd.DataFrame)):
            return result
        shape = np.shape(result)
        if len(shape) not in (1, 2) or shape[0] != len(labels):
            return result
        values = np.asarray(result)
        if values.ndim == 1:
            return pd.Series(values, index=labels, name=name)
        if square and shape[1] == len(labels):
            cols = labels
        elif columns is not None and len(columns) == shape[1]:
            cols = columns
        else:
            cols = None
        return pd.DataFrame(values, index=labels, columns=cols)

    return wrap


def match_by_labels(
    *arrays: Any,
    names: Sequence[str],
    func: str,
    reference: Any = None,
    reference_name: str | None = None,
    axis: int | tuple[int, int] | list = 0,
    always: bool = False,
    stacklevel: int = 2,
) -> LabelMatch:
    """
    Pair inputs that carry pandas labels by label or by position

    Use this function wherever a function pairs two or more inputs that can
    carry labels: rows of Series and DataFrames, the columns of a DataFrame
    and parameter names, or the rows and columns of a covariance matrix.

    Parameters
    ----------
    *arrays : object
        The inputs, as given to the calling function. Series and DataFrames
        have labels; ndarrays, lists, scalars and other objects do not and
        are returned unchanged.
    names : sequence of str
        The argument names of `arrays`, one for each, used in messages.
    func : str
        The name of the calling function as users see it, such as
        ``"confint_proportions_2indep"`` or ``"TTestIndPower.power"``, used
        in messages.
    reference : array_like, optional
        The reference labels, for example the parameter names of a model,
        the row labels of its data or a forecast index. If not given, the
        first labels of `arrays` that are not a default index are the
        reference. A default index as `reference` is paired by position with
        other labels, unless they are its labels in another order.
    reference_name : str, optional
        A description of `reference` for messages, such as
        ``"the parameter names"``.
    axis : {0, 1, (0, 1)} or list, optional
        The labels of each input: 0 for the index (rows), 1 for the columns
        of a DataFrame, (0, 1) for both, for square inputs such as a
        covariance matrix. A list gives one of these for each input. A
        Series has an index only, so it has no labels on axis 1. All labels
        are matched to the same reference; call the function once for each
        kind of labels.
    always : bool, optional
        If True, match by label whatever the option ``future.match_labels``
        says. Use it where today's result is wrong, for example where pandas
        aligns the inputs partly or fails, so that there is no result to
        keep.
    stacklevel : int, optional
        The stack level of the warning, counted from the calling function:
        the default, 2, points at the line that calls it.

    Returns
    -------
    LabelMatch
        A named tuple with the inputs (``arrays``), the reference labels
        (``labels``), a function that labels results (``wrap``) and whether
        the inputs were matched by label (``matched``).

    Raises
    ------
    ValueError
        If the inputs are matched by label and the labels of an input differ
        from the reference labels, or are the reference labels in another
        order with duplicate labels. Also if `names` or `axis` does not fit
        the number of inputs, or if `stacklevel` is smaller than 1.
    TypeError
        If `func`, `names` or `reference_name` is not a string, `always` is
        not a bool or `stacklevel` is not an int.

    Warns
    -----
    LabelMatchingWarning
        If the inputs are paired by position (the option is False and
        `always` is False) and matching by label would change the result:
        the labels of an input are the reference labels in another order, or
        differ from them so that the call would raise.

    See Also
    --------
    is_default_index
        The check for a default index.
    statsmodels.set_option
        Turn on matching by label with ``"future.match_labels"``.

    Notes
    -----
    The rule, applied to each input's labels against the reference labels:

    * the same labels in the same order: unchanged;
    * the same labels in another order: reordered to the reference;
    * other labels: a ``ValueError``;
    * a default index (see :func:`is_default_index`), and inputs without
      labels: paired by position, unless the default index has the same
      labels as the reference in another order, which are matched like any
      other labels.

    pandas aligns labels with a union, which gives NaN for labels that only
    one input has; this function never does. It also does not check shapes,
    which stays with the calling function.

    Until statsmodels 0.18 is released the rule applies only if the option
    ``future.match_labels`` is True or `always` is True. Otherwise the inputs
    are returned unchanged and paired by position as before, with a
    ``LabelMatchingWarning`` where the rule would change the result. After
    0.18 the default of the option becomes True.

    ``wrap(result)`` returns a 1-d array result whose length is the number
    of reference labels as a Series with these labels, named if all Series
    inputs have the same name, and a 2-d result with that many rows as a
    DataFrame. Its columns are the reference labels for square inputs, or
    the common columns of the DataFrame inputs on axis 0 if the widths fit.
    Tuples are wrapped elementwise; scalars, pandas objects and other
    results are returned unchanged. Use ``wrap`` only if ``matched`` is True,
    so that the type of the results changes only when the inputs are matched
    by label.

    .. versionadded:: 0.16.0

    Examples
    --------
    A function that pairs two inputs, and keeps its array result unless the
    inputs are matched by label:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statsmodels.api as sm
    >>> from statsmodels.tools.validation import match_by_labels
    >>> def difference(x, y):
    ...     m = match_by_labels(x, y, names=["x", "y"], func="difference")
    ...     x, y = m.arrays
    ...     result = np.asarray(x) - np.asarray(y)
    ...     return m.wrap(result) if m.matched else result
    >>> x = pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"])
    >>> y = pd.Series([30.0, 10.0, 20.0], index=["c", "a", "b"])
    >>> with sm.option_context("future.match_labels", True):
    ...     print(difference(x, y))
    a    -9.0
    b   -18.0
    c   -27.0
    dtype: float64

    With the option off, ``difference(x, y)`` pairs the inputs by position,
    with a ``LabelMatchingWarning``. Arrays are paired by position without
    a warning:

    >>> difference(x, y.to_numpy())
    array([-29.,  -8., -17.])
    """
    func = string_like(func, "func", lower=False)
    if isinstance(names, str) or len(names) != len(arrays):
        raise ValueError("names must be a sequence with one name for each array")
    names = [string_like(name, "names", lower=False) for name in names]
    reference_name = string_like(
        reference_name, "reference_name", optional=True, lower=False
    )
    always = bool_like(always, "always", strict=True)
    stacklevel = int_like(stacklevel, "stacklevel", strict=True)
    if stacklevel < 1:
        raise ValueError("stacklevel must be 1 or larger")
    specs = _axes(axis, len(arrays))

    entries = []
    for pos, (obj, spec) in enumerate(zip(arrays, specs, strict=True)):
        for ax in spec:
            labels = _labels(obj, ax)
            if labels is not None:
                entries.append((pos, ax, labels))

    def describe(pos, ax):
        return f"{names[pos]}.{'index' if ax == 0 else 'columns'}"

    first = next((e for e in entries if not is_default_index(e[2])), None)
    target = target_name = None
    if reference is not None:
        target = reference if isinstance(reference, pd.Index) else pd.Index(reference)
        target_name = reference_name or "the reference labels"
        if first is not None and is_default_index(target):
            # A default reference is paired by position with labels that are
            # not 0, ..., n - 1 in another order
            if not _same_set(first[2], target):
                target, target_name = first[2], describe(first[0], first[1])
    elif first is not None:
        target, target_name = first[2], describe(first[0], first[1])
    elif entries:
        target, target_name = entries[0][2], describe(entries[0][0], entries[0][1])

    issues = []
    for pos, ax, labels in entries:
        if labels is target or labels.equals(target):
            continue
        kind, indexer = _compare(labels, target)
        if kind == "different" and is_default_index(labels):
            continue
        issues.append((kind, pos, ax, labels, indexer))

    matched = always or bool(get_option(_OPTION))
    if issues and not matched:
        clauses = []
        for kind, pos, ax, labels, _ in issues:
            lab = describe(pos, ax)
            if kind == "reorder":
                clauses.append(
                    f"{lab} has the labels of {target_name} in another order "
                    "and will be reordered"
                )
            elif kind == "duplicate":
                clauses.append(
                    f"{lab} has the labels of {target_name} in another order "
                    "with duplicate labels, which will raise a ValueError"
                )
            else:
                detail = _difference(labels, target, lab, target_name)
                clauses.append(
                    f"{lab} and {target_name} have different labels ({detail}), "
                    "which will raise a ValueError"
                )
        warnings.warn(
            f"{func} pairs labelled inputs by position. After statsmodels 0.18 "
            "is released it will match them by label, and here the result "
            f"changes: {'; '.join(clauses)}. To keep pairing by position, "
            f"{_TO_POSITION}; to match by label now, call "
            'statsmodels.set_option("future.match_labels", True).',
            LabelMatchingWarning,
            stacklevel=stacklevel + 1,
        )
    elif issues:
        reordered = list(arrays)
        for kind, pos, ax, labels, indexer in issues:
            lab = describe(pos, ax)
            if kind == "duplicate":
                raise ValueError(
                    f"{func}: {lab} has the labels of {target_name} in another "
                    "order, but they cannot be matched because the labels are "
                    f"not unique. To pair them by position, {_TO_POSITION}."
                )
            if kind == "different":
                detail = _difference(labels, target, lab, target_name)
                raise ValueError(
                    f"{func}: {lab} and {target_name} have different labels "
                    f"({detail}). Inputs with labels are matched by label; to "
                    f"pair them by position, {_TO_POSITION}."
                )
            reordered[pos] = reordered[pos].take(indexer, axis=ax)
        arrays = tuple(reordered)
    return LabelMatch(arrays, target, _make_wrap(arrays, specs, target), matched)
