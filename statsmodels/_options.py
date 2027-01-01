"""
Global options

The options change behaviour throughout statsmodels. Each is registered in
``_REGISTRY`` with its default, a validator and the environment variable
that sets its value when statsmodels is imported. Options named
``future.*`` turn on a behaviour now that becomes the default in a later
release.

This module is imported by ``import statsmodels`` and uses only the
standard library.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from typing import TYPE_CHECKING, Any, NamedTuple
import warnings

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

__all__ = ["get_option", "option_context", "set_option"]


class _Option(NamedTuple):
    default: Any
    validator: Callable[[str, Any], Any]
    from_text: Callable[[str], Any]
    env: str


_TRUE_TEXT = ("1", "true", "yes", "on")
_FALSE_TEXT = ("0", "false", "no", "off", "")


def _validate_bool(name: str, value: Any) -> bool:
    from statsmodels.tools._validation import bool_like

    return bool_like(value, name, strict=True)


def _bool_from_text(text: str) -> bool:
    text = text.strip().lower()
    if text in _TRUE_TEXT:
        return True
    if text in _FALSE_TEXT:
        return False
    raise ValueError("1, true, yes, on, 0, false, no, off or empty (in any case)")


_REGISTRY: dict[str, _Option] = {
    "future.match_labels": _Option(
        default=False,
        validator=_validate_bool,
        from_text=_bool_from_text,
        env="STATSMODELS_FUTURE_MATCH_LABELS",
    ),
    "future.pandas_predict": _Option(
        default=False,
        validator=_validate_bool,
        from_text=_bool_from_text,
        env="STATSMODELS_FUTURE_PANDAS_PREDICT",
    ),
    "future.python_scalars": _Option(
        default=False,
        validator=_validate_bool,
        from_text=_bool_from_text,
        env="STATSMODELS_FUTURE_PYTHON_SCALARS",
    ),
}


def _initial_value(name: str, option: _Option) -> Any:
    text = os.environ.get(option.env)
    if text is None:
        return option.default
    try:
        return option.from_text(text)
    except ValueError as exc:
        warnings.warn(
            f"The environment variable {option.env} has the value {text!r}, "
            f"which is not one of {exc}. The default {name}={option.default!r} "
            "is used.",
            RuntimeWarning,
            # fixed: _initial_value only runs while statsmodels/__init__.py
            # imports this module, and the level counts from here to the
            # import statement of the user
            stacklevel=4,
        )
        return option.default


_VALUES: dict[str, Any] = {}
# a loop, as a comprehension adds a frame on some versions of Python
for _name, _option in _REGISTRY.items():
    _VALUES[_name] = _initial_value(_name, _option)


def _check_name(name: Any) -> str:
    if not isinstance(name, str) or name not in _REGISTRY:
        valid = ", ".join(repr(key) for key in _REGISTRY)
        raise ValueError(f"Unknown option {name!r}. The options are: {valid}.")
    return name


def get_option(name: str) -> Any:
    """
    Get the value of a global option

    Parameters
    ----------
    name : str
        The name of the option, for example ``"future.match_labels"``.

    Returns
    -------
    object
        The current value of the option.

    Raises
    ------
    ValueError
        If `name` is not the name of an option.

    See Also
    --------
    set_option
        Set the value of an option, and the list of options.
    option_context
        Set the value of an option inside a ``with`` block.

    Notes
    -----
    .. versionadded:: 0.16.0

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> sm.get_option("future.match_labels")
    False
    """
    return _VALUES[_check_name(name)]


def set_option(name: str, value: Any) -> None:
    """
    Set the value of a global option

    Parameters
    ----------
    name : str
        The name of the option. See Notes for the options.
    value : object
        The new value. It is checked against the type of the option.

    Raises
    ------
    ValueError
        If `name` is not the name of an option.
    TypeError
        If `value` has the wrong type for the option.

    See Also
    --------
    get_option
        Get the value of an option.
    option_context
        Set the value of an option inside a ``with`` block and restore it
        afterwards.

    Notes
    -----
    The options apply to the whole process, in every thread, until they are
    set again. Each option can also be set by an environment variable, which
    is read once when statsmodels is imported; ``set_option`` overrides it.

    The options are:

    ``future.match_labels`` : bool
        If True, functions that pair two or more inputs that carry pandas
        labels match them by label: the same labels in another order are
        reordered, and different labels raise a ``ValueError``. A default
        ``RangeIndex`` and arrays are paired by position. If False (the
        default until statsmodels 0.18 is released), the inputs are paired by
        position as in earlier releases, with a ``LabelMatchingWarning``
        where matching by label would change the result. The environment
        variable is ``STATSMODELS_FUTURE_MATCH_LABELS`` (``1``, ``true``,
        ``yes`` or ``on`` for True; ``0``, ``false``, ``no``, ``off`` or
        empty for False). See :ref:`labelled_inputs`.
    ``future.pandas_predict`` : bool
        If True, ``results.predict()`` without ``exog`` is a Series or
        DataFrame with the row labels of the data if the model has pandas
        data. If False (the default until statsmodels 0.18 is released), it
        is an array as in earlier releases, with a ``FutureWarning``.
        ``MNLogit``, ``PHReg`` and the time series models return pandas
        objects with either value. The environment variable is
        ``STATSMODELS_FUTURE_PANDAS_PREDICT``, with the same values.
    ``future.python_scalars`` : bool
        If True, scalar results such as ``rsquared`` or a test statistic are
        plain Python floats. If False (the default until statsmodels 0.18 is
        released), they are floats that still have the attributes of the
        NumPy scalars of earlier releases, such as ``round``, ``item`` and
        ``shape``, which give a ``FutureWarning``. A scalar that a results
        instance has already computed keeps its type. The environment
        variable is ``STATSMODELS_FUTURE_PYTHON_SCALARS``, with the same
        values.

    .. versionadded:: 0.16.0

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> sm.set_option("future.match_labels", True)
    >>> sm.get_option("future.match_labels")
    True
    >>> sm.set_option("future.match_labels", False)
    """
    name = _check_name(name)
    _VALUES[name] = _REGISTRY[name].validator(name, value)


@contextmanager
def option_context(name: str, value: Any) -> Iterator[None]:
    """
    Set the value of a global option inside a ``with`` block

    Parameters
    ----------
    name : str
        The name of the option. See :func:`set_option` for the options.
    value : object
        The value inside the block.

    Yields
    ------
    None
        The option has `value` until the block ends, including when it ends
        with an exception, and then its earlier value again.

    Raises
    ------
    ValueError
        If `name` is not the name of an option.
    TypeError
        If `value` has the wrong type for the option.

    See Also
    --------
    get_option
        Get the value of an option.
    set_option
        Set the value of an option, and the list of options.

    Notes
    -----
    Contexts can be nested. The option is global, so the value also applies
    to other threads while the block runs.

    ``option_context`` can also decorate a function, which then runs with
    the option set.

    .. versionadded:: 0.16.0

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> with sm.option_context("future.match_labels", True):
    ...     print(sm.get_option("future.match_labels"))
    True
    >>> sm.get_option("future.match_labels")
    False
    """
    name = _check_name(name)
    value = _REGISTRY[name].validator(name, value)
    previous = _VALUES[name]
    _VALUES[name] = value
    try:
        yield
    finally:
        _VALUES[name] = previous
