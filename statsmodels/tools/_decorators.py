"""Decorators and descriptors used for cached attributes"""

from functools import wraps
import sys
import warnings

import numpy as np

from statsmodels._options import _VALUES as _OPTIONS
from statsmodels.tools.sm_exceptions import (
    CacheWriteWarning,
    _stacklevel_outside_statsmodels,
)

__all__ = [
    "ResettableCache",
    "cache_readonly",
    "cache_writable",
    "cached_data",
    "cached_value",
    "deprecated_alias",
]

# Marks a name that is not in the cache. None cannot do this, because None is a
# valid cached value
_NOT_CACHED = object()


class _FloatScalar(float):
    """
    A float that still has the attributes of a NumPy scalar, which warn

    Scalar results were NumPy scalars or 0-d arrays before statsmodels 0.16,
    so that code such as ``res.rsquared.round(3)`` or ``res.aic.item()``
    worked. An attribute that a float lacks and ``np.float64`` has is taken
    from ``np.float64(self)`` with a ``FutureWarning``. In all other respects,
    including its repr, the value is a float, and arithmetic with it returns a
    float. It is pickled and copied as a float.

    Division by zero gives inf or nan as in NumPy, with a ``FutureWarning``,
    because a float raises a ``ZeroDivisionError``.

    With the option ``future.python_scalars`` the results are plain floats.

    NumPy, pandas and SciPy look for these attributes in their arguments, for
    example ``np.round(value, 2)`` calls ``value.round``. They, and the code
    of statsmodels, get the attribute without a warning.
    """

    __slots__ = ()

    def __getattr__(self, name):
        if name.startswith("__") or not hasattr(np.float64, name):
            raise AttributeError(f"'float' object has no attribute '{name}'")
        if _called_by_user(sys._getframe(1)):
            warnings.warn(
                "Scalar results are Python floats since statsmodels 0.16. "
                f"Using the NumPy attribute {name!r} of a result is deprecated "
                "and will raise an AttributeError in statsmodels 0.18. Use a "
                "Python or NumPy function instead, for example "
                "round(value, 3) or np.float64(value). Set the option "
                "future.python_scalars to True to get plain floats now.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        return getattr(np.float64(self), name)

    def __truediv__(self, other):
        try:
            return super().__truediv__(other)
        except ZeroDivisionError:
            return _divide_by_zero(self, other, sys._getframe(1))

    def __rtruediv__(self, other):
        try:
            return super().__rtruediv__(other)
        except ZeroDivisionError:
            return _divide_by_zero(other, self, sys._getframe(1))

    def __reduce__(self):
        return float, (float(self),)


def _called_by_user(frame):
    """
    Whether a frame is outside statsmodels and the packages that it uses
    """
    caller = frame.f_globals.get("__name__", "")
    package = caller.partition(".")[0]
    internal = package == "statsmodels" and ".tests." not in caller
    return not internal and package not in ("numpy", "pandas", "scipy")


def _divide_by_zero(numerator, denominator, frame):
    """
    Divide scalar results by zero as NumPy does, with a FutureWarning

    Parameters
    ----------
    numerator, denominator : float
        The operands, at least one of them a `_FloatScalar`.
    frame : frame
        The frame that divides them.

    Returns
    -------
    float
        inf, -inf or nan.
    """
    if _called_by_user(frame):
        warnings.warn(
            "Scalar results are Python floats since statsmodels 0.16. Division "
            "by zero of a result still gives inf or nan, which is deprecated, "
            "and will raise a ZeroDivisionError in statsmodels 0.18. Use "
            "np.divide to keep inf and nan. Set the option "
            "future.python_scalars to True to get plain floats now.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    return float(np.float64(numerator) / np.float64(denominator))


def _python_scalar(value):
    """
    Convert a NumPy number, bool or 0-d array to a Python scalar

    Parameters
    ----------
    value : object
        The value to convert.

    Returns
    -------
    object
        A float, int or bool if `value` is a real NumPy scalar or a 0-d array,
        otherwise `value` itself. Unless the option ``future.python_scalars``
        is set, the float is a `_FloatScalar`, which has the attributes of a
        NumPy scalar for a deprecation period. A float is converted to a
        `_FloatScalar` too: a result that is computed from other scalar
        results is a float.
    """
    if type(value) is float:
        pass
    elif isinstance(value, np.generic) or (
        type(value) is np.ndarray and value.ndim == 0
    ):
        kind = value.dtype.kind
        if kind != "f":
            return value.item() if kind in "biu" else value
        value = value.item()
    else:
        return value
    return value if _OPTIONS["future.python_scalars"] else _FloatScalar(value)


def _python_scalars(value):
    """
    Convert NumPy scalars, also those in a tuple or list, to Python scalars

    Parameters
    ----------
    value : object
        The value to convert.

    Returns
    -------
    object
        `value` with real NumPy scalars and 0-d arrays converted, see
        `_python_scalar`. Arrays with a dimension are not changed.
    """
    if type(value) in (tuple, list):
        return type(value)(_python_scalars(val) for val in value)
    if isinstance(value, tuple) and hasattr(value, "_make"):
        # NamedTuple
        return value._make(_python_scalars(val) for val in value)
    return _python_scalar(value)


def _returns_python_scalars(func):
    """
    Decorate a function to return Python scalars instead of NumPy scalars

    Parameters
    ----------
    func : callable
        The function. The conversion is that of `_python_scalars`.

    Returns
    -------
    callable
        The decorated function.
    """

    @wraps(func)
    def wrapper(*args, **kwargs):
        return _python_scalars(func(*args, **kwargs))

    return wrapper


class ResettableCache(dict):
    """Dictionary cache retained for backward compatibility"""

    def __init__(self, *args, **kwargs):
        """Initialize the cache"""
        super().__init__(*args, **kwargs)
        self.__dict__ = self


def deprecated_alias(
    old_name, new_name, remove_version=None, msg=None, warning=FutureWarning
):
    """
    Deprecate attribute in favor of alternative name

    Parameters
    ----------
    old_name : str
        Old, deprecated name
    new_name : str
        New name
    remove_version : str, optional
        Version that the alias will be removed
    msg : str, optional
        Message to show.  Default is
        `old_name` is a deprecated alias for `new_name`
    warning : type, optional
        Warning class, a subclass of Warning, to give.  Default is
        FutureWarning.

    Returns
    -------
    property
        A property that warns and then gets or sets `new_name`.

    Notes
    -----
    Older or less-used classes may not conform to statsmodels naming
    conventions.  `deprecated_alias` lets us bring them into conformance
    without breaking backward-compatibility.

    Examples
    --------
    Instances of the `Foo` class have a `nvars` attribute, but it _should_
    be called `neqs`:

    >>> import warnings
    >>> from statsmodels.tools._decorators import deprecated_alias
    >>> class Foo:
    ...     nvars = deprecated_alias('nvars', 'neqs')
    ...     def __init__(self, neqs):
    ...         self.neqs = neqs
    >>> foo = Foo(3)

    Using ``nvars`` gives a FutureWarning, which is recorded here:

    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     foo.nvars
    3
    >>> print(caught[0].message)
    nvars is a deprecated alias for neqs

    """
    if msg is None:
        msg = f"{old_name} is a deprecated alias for {new_name}"
        if remove_version is not None:
            msg += f", will be removed in version {remove_version}"

    def fget(self):
        warnings.warn(msg, warning, stacklevel=_stacklevel_outside_statsmodels())
        return getattr(self, new_name)

    def fset(self, value):
        warnings.warn(msg, warning, stacklevel=_stacklevel_outside_statsmodels())
        setattr(self, new_name, value)

    res = property(fget=fget, fset=fset)
    return res


class CachedAttribute:
    """Descriptor that caches a read-only attribute on first access"""

    def __init__(self, func, cachename=None):
        self.fget = func
        self.name = func.__name__
        self.cachename = cachename or "_cache"

    def __get__(self, obj, type=None):
        if obj is None:
            return self.fget
        # Get the cache or set a default one if needed
        _cachename = self.cachename
        _cache = getattr(obj, _cachename, None)
        if _cache is None:
            setattr(obj, _cachename, {})
            _cache = getattr(obj, _cachename)
        # Get the name of the attribute to set and cache
        name = self.name
        _cachedval = _cache.get(name, None)
        if _cachedval is None:
            _cachedval = _python_scalar(self.fget(obj))
            _cache[name] = _cachedval

        return _cachedval

    def __set__(self, obj, value):
        errmsg = f"The attribute '{self.name}' cannot be overwritten"
        warnings.warn(
            errmsg, CacheWriteWarning, stacklevel=_stacklevel_outside_statsmodels()
        )


class CachedWritableAttribute(CachedAttribute):
    """Descriptor that caches an attribute and permits reassignment"""

    def __set__(self, obj, value):
        # Create the cache if needed, as __get__ does
        _cache = getattr(obj, self.cachename, None)
        if _cache is None:
            _cache = {}
            setattr(obj, self.cachename, _cache)
        _cache[self.name] = value


class _cache_readonly(property):
    """Decorate a method as a CachedAttribute"""

    def __init__(self, cachename=None):
        self.func = None
        self.cachename = cachename

    def __call__(self, func):
        return CachedAttribute(func, cachename=self.cachename)


class cache_writable(_cache_readonly):
    """
    Decorate a method as a CachedWritableAttribute

    Parameters
    ----------
    cachename : str, optional
        Name of the instance attribute that holds the cache dictionary.
        Default is "_cache".
    """

    def __call__(self, func):
        """Return a writable cached descriptor for func"""
        return CachedWritableAttribute(func, cachename=self.cachename)


class cache_readonly:
    """
    Decorator for read-only, cached properties

    Acts as a property that is computed once and then stored in the
    instance's ``_cache`` dictionary. This allows ``remove_data``
    to identify and clear cached values.

    Vendored to replace pandas._libs.properties.cache_readonly
    which is a private C extension.

    .. versionchanged:: 0.16.0

       A result of None is cached again, as in statsmodels 0.14, instead of
       being computed on every access. ``remove_data`` deletes the cached
       values instead of setting them to None, so that an attribute is
       computed again from the remaining data when it is next accessed.

       A NumPy scalar or 0-d array is returned as a Python float, int or
       bool. Use ``np.divide`` to divide two cached scalars if the
       denominator can be zero, since Python raises ZeroDivisionError.

    Parameters
    ----------
    func : callable
        The function to cache.

    Examples
    --------
    >>> from statsmodels.tools._decorators import cache_readonly
    >>> class Foo:
    ...     @cache_readonly
    ...     def bar(self):
    ...         return 42
    >>> f = Foo()
    >>> f.bar
    42
    """

    def __init__(self, func):
        self.func = func
        self.fget = func
        self.__doc__ = getattr(func, "__doc__", None)
        self.__name__ = func.__name__
        self.__module__ = func.__module__

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self
        # Use _cache dict — same as pandas implementation
        # This is required for remove_data() to work correctly
        try:
            cache = obj._cache
        except AttributeError:
            cache = obj._cache = {}
        val = cache.get(self.__name__, _NOT_CACHED)
        if val is _NOT_CACHED:
            val = _python_scalar(self.func(obj))
            cache[self.__name__] = val
        return val

    def __set__(self, obj, values):
        raise AttributeError(f"The attribute '{self.__name__}' cannot be set.")


class cached_data(cache_readonly):
    """
    Decorator for read-only, cached properties that hold data arrays

    Behaves like ``cache_readonly``. ``remove_data`` deletes the cached
    values of these attributes when they are defined in a base class of the
    results class, as well as all cached values of the results class itself.
    """


# cached_value behaves identically to cache_readonly. It marks values that
# are not data, and has no effect.
cached_value = cache_readonly
