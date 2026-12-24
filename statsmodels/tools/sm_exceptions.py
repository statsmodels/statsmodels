"""
Contains custom errors and warnings

Errors should derive from Exception or another custom error. Custom errors are
only needed if standard errors, for example ValueError or TypeError, are not
accurate descriptions of the reason for the error.

Warnings should derive from either an existing warning or another custom
warning, and should usually be accompanied by a string using the format
warning_name_doc that serves as a generic message to use when the warning is
raised.
"""

import sys
import warnings

# Modules whose frames lie between a caller and the statsmodels code that it
# runs: decorators, such as the deprecate_kwarg of pandas, contextlib, which
# runs option_context, and importlib.import_module
_DECORATOR_MODULES = frozenset(
    {"contextlib", "importlib", "pandas.util._decorators"}
)
# statsmodels modules whose functions only wrap the function called: the
# results wrappers and the decorators of statsmodels.compat.pandas
_WRAPPER_MODULES = frozenset({"statsmodels.base.wrapper", "statsmodels.compat.pandas"})
# Packages that call a function which they were given, such as the objective of
# a SciPy optimizer or the function of numpy.apply_along_axis. Their frames are
# skipped only if statsmodels called them
_CALLBACK_PACKAGES = ("joblib", "numpy", "pandas", "scipy")


def _in_package(name, package):
    return name == package or name.startswith(f"{package}.")


def _is_import_frame(frame):
    # The frames of the import system that warnings.warn does not count
    filename = frame.f_code.co_filename
    return "importlib" in filename and "_bootstrap" in filename


def _walk_to_caller(frame):
    """
    Walk from a statsmodels frame to the first caller outside statsmodels

    Parameters
    ----------
    frame : frame
        The frame of the function that issues a warning.

    Returns
    -------
    entry : frame
        The outermost statsmodels frame below the caller that is not a
        results wrapper or a decorator: the function that the caller called.
    level : int
        The stack level of the caller, counted from `frame`, which is 1.

    Notes
    -----
    A package of `_CALLBACK_PACKAGES` that has no statsmodels frame further
    out was not called by statsmodels, so its frame is the caller.
    """
    level = 1
    entry = frame
    # The result if the callback package met last has no statsmodels caller
    library_caller = None
    while frame.f_back is not None:
        name = frame.f_globals.get("__name__", "")
        if _in_package(name, "statsmodels") and ".tests." not in name:
            library_caller = None
            if name not in _WRAPPER_MODULES:
                entry = frame
        elif name not in _DECORATOR_MODULES:
            if not any(_in_package(name, package) for package in _CALLBACK_PACKAGES):
                break
            if library_caller is None:
                library_caller = entry, level
        frame = frame.f_back
        while frame.f_back is not None and _is_import_frame(frame):
            frame = frame.f_back
        level += 1
    return library_caller or (entry, level)


def _stacklevel_outside_statsmodels():
    """
    Stack level of the first caller that is not statsmodels library code

    The result is meant for the ``stacklevel`` argument of ``warnings.warn`` in
    the function that calls this helper, so that the warning is attributed to
    user code and not to one of the many statsmodels frames between the user
    and the warning. Every warning that statsmodels issues uses it. Modules in
    a ``tests`` package are treated as user code. The frames of decorators,
    such as the ``deprecate_kwarg`` of pandas, of ``contextlib`` and of
    ``importlib`` are skipped, and so are those of joblib, NumPy, pandas and
    SciPy when statsmodels called them.
    """
    return _walk_to_caller(sys._getframe(1))[1]


def _public_entry():
    """
    The statsmodels function that user code called, and its stack level

    Returns
    -------
    name : str
        The name of the outermost statsmodels function below the first
        caller outside statsmodels, skipping the results wrappers and
        decorators: ``Class.method`` for a method, the class name for
        ``__init__`` and the function name otherwise. For example
        ``"SARIMAXResults.forecast"`` when the user called ``forecast``,
        which calls ``predict`` and ``get_prediction``.
    stacklevel : int
        The ``stacklevel`` for ``warnings.warn`` in the function that calls
        this helper, as :func:`_stacklevel_outside_statsmodels` gives it.
    """
    entry, level = _walk_to_caller(sys._getframe(1))
    name = entry.f_code.co_name
    obj = entry.f_locals.get("self")
    if obj is not None:
        cls = type(obj).__name__
        name = cls if name == "__init__" else f"{cls}.{name}"
    return name, level


# Errors
class PerfectSeparationError(Exception):
    """Error due to perfect prediction in discrete models"""


class MissingDataError(Exception):
    """Error raised if variables contain missing values when forbidden"""


class X13NotFoundError(Exception):
    """Error locating the X13 binary"""


class X13Error(Exception):
    """Error when running modes using X13"""


class ParseError(Exception):
    """Error when parsing a docstring"""

    def __str__(self):
        message = self.args[0]
        if hasattr(self, "docstring"):
            message = f"{message} in {self.docstring}"
        return message


# Warning
class X13Warning(Warning):
    """Unexpected conditions when using X13"""


class IOWarning(RuntimeWarning):
    """Resource not deleted"""


class ModuleUnavailableWarning(Warning):
    """Non-fatal import error"""


module_unavailable_doc = """
The module {0} is not available. Cannot run in parallel.
"""


class ModelWarning(UserWarning):
    """Base internal Warning class to simplify end-user filtering"""


class ConvergenceWarning(ModelWarning):
    """Nonlinear optimizer failed to converge to a unique solution"""


convergence_doc = """
Failed to converge on a solution.
"""


class CacheWriteWarning(ModelWarning):
    """Attempting to write to a read-only cached value"""


class IterationLimitWarning(ModelWarning):
    """Iteration limit reached without convergence"""


iteration_limit_doc = """
Maximum iteration reached.
"""


class InvalidTestWarning(ModelWarning):
    """Test not applicable to model"""


class NotImplementedWarning(ModelWarning):
    """Non-fatal function non-implementation"""


class OutputWarning(ModelWarning):
    """Function output contains atypical values"""


class DomainWarning(ModelWarning):
    """Variables are not compliant with required domain constraints"""


class ValueWarning(ModelWarning):
    """Non-fatal out-of-range value given"""


class EstimationWarning(ModelWarning):
    """Unexpected condition encountered during estimation"""


class SingularMatrixWarning(ModelWarning):
    """Non-fatal matrix inversion affects output results"""


class HypothesisTestWarning(ModelWarning):
    """Issue occurred when performing hypothesis test"""


class InterpolationWarning(ModelWarning):
    """Table granularity and limits restrict interpolation"""


class PrecisionWarning(ModelWarning):
    """Numerical implementation affects precision"""


class SpecificationWarning(ModelWarning):
    """Non-fatal model specification issue"""


class HessianInversionWarning(ModelWarning):
    """Hessian noninvertible and standard errors unavailable"""


class CollinearityWarning(ModelWarning):
    """Variables are highly collinear"""


class PerfectSeparationWarning(ModelWarning):
    """Perfect separation or prediction"""


class LabelMatchingWarning(FutureWarning):
    """
    Labelled inputs paired by position will be matched by label

    Issued where a function pairs pandas inputs by position although their
    labels differ in a way that changes the result once the inputs are
    matched by label, the default after statsmodels 0.18 is released.

    .. versionadded:: 0.16.0
    """


class InfeasibleTestError(RuntimeError):
    """Test statistic cannot be computed"""


recarray_exception = """
recarray support has been removed from statsmodels. Use pandas DataFrames
for structured data.
"""


warnings.simplefilter("always", ModelWarning)
warnings.simplefilter("always", ConvergenceWarning)
warnings.simplefilter("always", CacheWriteWarning)
warnings.simplefilter("always", IterationLimitWarning)
warnings.simplefilter("always", InvalidTestWarning)
