"""
Names and attribute paths of statsmodels 0.15, deprecated until 0.18

This module is imported by ``import statsmodels`` and uses only the standard
library until it warns.
"""

import importlib
import sys
import warnings

VERSION_FLAG = (
    "statsmodels does not need it. Use packaging.version to compare versions "
    "instead."
)
NO_PUBLIC_VALIDATION = (
    "The validation helpers are internal to statsmodels and have no public "
    "replacement."
)


def deprecated_getattr(module_name, names=None, submodules=()):
    """
    Create the ``__getattr__`` of a module with deprecated names

    Parameters
    ----------
    module_name : str
        The ``__name__`` of the module.
    names : dict, optional
        The keys are the old names. A value is the present home of the
        object, ``"module"`` for a module and ``"module:attribute"``
        otherwise, or a tuple of the home and a sentence that says what to use
        instead.
    submodules : tuple of str, optional
        Submodules of a package that statsmodels 0.15 had loaded, and that are
        imported when they are used as an attribute.

    Returns
    -------
    callable
        The ``__getattr__``. It raises AttributeError for any other name.
    """
    names = {} if names is None else names

    def __getattr__(name):
        # True when the import system tests for the name in "from package
        # import name"
        caller = sys._getframe(1).f_code
        from_import = (
            caller.co_name == "_handle_fromlist" and "importlib" in caller.co_filename
        )
        if name in submodules:
            path = f"{module_name}.{name}"
            spec = getattr(sys.modules.get(path), "__spec__", None)
            # Leave the import to the import system, which also handles a
            # circular import of a partially imported submodule
            if from_import or getattr(spec, "_initializing", False):
                raise AttributeError(name)
            obj = importlib.import_module(path)
            message = (
                f"Using {path} without importing it is deprecated and will be "
                f"removed in statsmodels 0.18. Use `import {path}` instead."
            )
        elif name in names:
            entry = names[name]
            home, advice = entry if isinstance(entry, tuple) else (entry, None)
            home_module, _, attribute = home.partition(":")
            obj = importlib.import_module(home_module)
            if attribute:
                obj = getattr(obj, attribute)
            if from_import:
                # The import statement gets the attribute again, and warns then
                return obj
            if advice is None:
                if not attribute:
                    code = f"import {home_module} as {name}"
                else:
                    code = f"from {home_module} import {attribute}"
                    if attribute != name:
                        code += f" as {name}"
                advice = f"Use `{code}` instead."
            message = (
                f"{module_name}.{name} is deprecated and will be removed in "
                f"statsmodels 0.18. {advice}"
            )
        else:
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")

        # Imports statsmodels.tools, which is too much for import statsmodels
        from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

        warnings.warn(
            message, FutureWarning, stacklevel=_stacklevel_outside_statsmodels()
        )
        return obj

    return __getattr__
