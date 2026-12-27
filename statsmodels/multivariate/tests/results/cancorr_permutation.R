# Independent numerical reference: base R cancor, full orthogonal score bases.
# This implements the whitened-view version of Winkler et al. (2020), with
# no nuisance covariates. It does not import or copy PermCCA implementation.
# Usage: Rscript cancorr_permutation.R cancorr_permutation.json output.json
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Expected input and output paths")
library(jsonlite)
inputs <- fromJSON(args[1], simplifyVector = FALSE)$cases
as_matrix <- function(x) do.call(rbind, lapply(x, unlist))
results <- lapply(inputs, function(case) {
    x <- as_matrix(case$x)
    y <- as_matrix(case$y)
    permutations <- as_matrix(case$permutations)
    fit <- cancor(x, y)
    # cancor returns complete coefficient matrices even for unequal dimensions.
    u <- scale(x, center = TRUE, scale = FALSE) %*% fit$xcoef
    v <- scale(y, center = TRUE, scale = FALSE) %*% fit$ycoef
    m <- length(fit$cor)
    observed <- sapply(seq_len(m), function(k) -sum(log1p(-fit$cor[k:m]^2)))
    null <- matrix(0, nrow(permutations), m)
    for (j in seq_len(nrow(permutations))) {
        for (k in seq_len(m)) {
            tail <- cancor(u[permutations[j, ] + 1L, k:ncol(u), drop = FALSE],
                           v[, k:ncol(v), drop = FALSE])$cor
            null[j, k] <- -sum(log1p(-tail^2))
        }
    }
    raw <- (1 + colSums(sweep(null, 2, observed, ">=") |
                       abs(sweep(null, 2, observed, "-")) < 1e-12)) / (nrow(null) + 1)
    list(x = x, y = y, permutations = permutations, roots = fit$cor,
         statistic = observed, null_distribution = null,
         pvalues_raw = raw, pvalues = cummax(raw))
})
write_json(list(reference = paste("base R cancor;", R.version.string),
                description = "Full orthogonal canonical score bases; fixed zero-based row permutations; plus-one p-values; no nuisance covariates.",
                cases = results), args[2], digits = 16, pretty = TRUE, auto_unbox = TRUE)
