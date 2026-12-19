Canonical rank permutation reference
====================================

cancorr_permutation.json contains inputs, explicit zero-based row permutations,
and independent numerical results from base R cancor (R version in the file).
Cases (observations, exog variables, endog variables, random permutations):
(24, 4, 2, 39)
(24, 3, 3, 39)
(24, 2, 5, 39)

The full orthonormal score bases include complementary columns when the view
sizes differ. Each permutation re-estimates CCA on every remaining tail. The
statistic is minus log Wilks lambda; raw p-values include the observed arrangement
and closed p-values are their cumulative maximum. This is the score-orthogonal,
separately whitened-view version of the procedure in:

Winkler AM, Renaud O, Smith SM, Nichols TE (2020). Permutation inference for
canonical correlation analysis. NeuroImage 220, 117065.
https://doi.org/10.1016/j.neuroimage.2020.117065

The R script implements the calculation independently using cancor, not the
Python implementation or the authors' PermCCA software. Complements orthogonal
in raw-feature coefficient space may give different permutation statistics.
The numerical reference does not establish finite-sample error control.

To regenerate, install R package jsonlite (used only for file I/O), then run
from this directory:

    Rscript cancorr_permutation.R cancorr_permutation.json /tmp/reference.json

No R installation is needed for the Python tests. Inputs and row orders are
stored to remove any dependence on the R or NumPy random number generator.
Absolute tolerances of 1e-13 (roots) and 1e-12 (statistics) allow for floating-point
SVD differences. P-values are checked at the supplied permutation resolution.
