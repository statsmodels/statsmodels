"""
Deprecated location of the multiple comparison code

MultiComparison, TukeyHSDResults and tukeyhsd moved to
statsmodels.stats.multicomp. The other names of this module are deprecated
and will be removed after statsmodels 0.18 is released.
"""

import warnings

from statsmodels.stats import _multicomp
from statsmodels.stats._multicomp import (  # noqa: F401  deprecated, warn when used
    GroupsStats,
    StepDown,
    Tukeythreegene,
    catstack,
    compare_ordered,
    contrast_all_one,
    contrast_allpairs,
    contrast_diff_mean,
    distance_st_range,
    fdrcorrection_bak,
    get_tukey_pvalue,
    get_tukeyQcrit,
    get_tukeyQcrit2,
    homogeneous_subsets,
    maxzero,
    maxzerodown,
    mcfdr,
    multicontrast_pvalues,
    randmvn,
    rankdata,
    rejectionline,
    set_partition,
    set_remove_subs,
    simultaneous_ci,
    tiecorrect,
    tukey_pvalues,
    varcorrection_pairs_unbalanced,
    varcorrection_pairs_unequal,
    varcorrection_unbalanced,
    varcorrection_unequal,
)

_MOVED = ("MultiComparison", "TukeyHSDResults", "tukeyhsd")


def __getattr__(name):
    if name in _MOVED:
        warnings.warn(
            f"statsmodels.sandbox.stats.multicomp.{name} moved to "
            "statsmodels.stats.multicomp. The sandbox name is deprecated and "
            "will be removed after statsmodels 0.18 is released. Use "
            f"statsmodels.stats.multicomp.{name} instead.",
            FutureWarning,
            stacklevel=2,
        )
        return getattr(_multicomp, name)
    if name in _multicomp._DEPRECATED_TABLE:
        _multicomp._warn_deprecated(name, _multicomp._STUDENTIZED_RANGE_PPF)
        return _multicomp._DEPRECATED_TABLE[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
