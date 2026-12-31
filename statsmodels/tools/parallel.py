"""
Parallel utility function using joblib

copied from https://github.com/mne-tools/mne-python

Author: Alexandre Gramfort <gramfort@nmr.mgh.harvard.edu>
License: Simplified BSD

changes for statsmodels (Josef Perktold)
- import from joblib directly, not from sklearn.externals

"""

from statsmodels.tools.sm_exceptions import (
    ModuleUnavailableWarning,
    _stacklevel_outside_statsmodels,
    module_unavailable_doc,
)


def parallel_func(func, n_jobs, verbose=5):
    """
    Return parallel instance with delayed function

    Util function to use joblib only if available

    Parameters
    ----------
    func : callable
        A function
    n_jobs : int
        Number of jobs to run in parallel. -1 uses all CPUs.
    verbose : int, optional
        Verbosity level. Default is 5.

    Returns
    -------
    parallel : joblib.Parallel or callable
        A joblib.Parallel instance, or the builtin ``list`` if joblib is not
        installed. Call it with an iterable of calls of `my_func`.
    my_func : callable
        ``joblib.delayed(func)``, or `func` if joblib is not installed.
    n_jobs : int
        The number of jobs: `n_jobs`, with -1 replaced by the number of
        CPUs, or 1 if joblib is not installed.

    Warns
    -----
    ModuleUnavailableWarning
        If joblib is not installed, or if `n_jobs` is -1 and the number of
        CPUs cannot be determined (`n_jobs` is then 1).

    Examples
    --------
    >>> from math import sqrt
    >>> from statsmodels.tools.parallel import parallel_func
    >>> parallel, p_func, n_jobs = parallel_func(sqrt, n_jobs=-1, verbose=0)
    >>> n_jobs >= 1  # the number of CPUs
    True
    >>> parallel(p_func(i**2) for i in range(10))
    [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]

    """
    try:
        from joblib import Parallel, delayed

        parallel = Parallel(n_jobs, verbose=verbose)
        my_func = delayed(func)

        if n_jobs == -1:
            try:
                import multiprocessing

                n_jobs = multiprocessing.cpu_count()
            except (ImportError, NotImplementedError):
                import warnings

                warnings.warn(
                    module_unavailable_doc.format("multiprocessing"),
                    ModuleUnavailableWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                n_jobs = 1

    except ImportError:
        import warnings

        warnings.warn(
            module_unavailable_doc.format("joblib"),
            ModuleUnavailableWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        n_jobs = 1
        my_func = func
        parallel = list
    return parallel, my_func, n_jobs
