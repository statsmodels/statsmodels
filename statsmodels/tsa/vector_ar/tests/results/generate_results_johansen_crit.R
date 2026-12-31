# Asymptotic critical values of the Johansen trace and maximum eigenvalue tests
# from the gamma approximation of Doornik (1998), "Approximations to the asymptotic
# distributions of cointegration tests", Journal of Economic Surveys 12, in R
# package tsDyn. Used in vector_ar/tests/test_coint.py.
#
# Run from this directory: Rscript generate_results_johansen_crit.R
suppressPackageStartupMessages(library(tsDyn))
# deterministic terms: none, unrestricted constant, unrestricted linear trend
cases <- c("-1" = "H_z", "0" = "H_lc", "1" = "H_ql")
rows <- NULL
for (type in c("trace", "eigen")) for (p in names(cases)) {
  crit <- tsDyn:::gamma_doornik_all(q = c(0.9, 0.95, 0.99), nmp = 1:12,
                                    test = cases[[p]], type = type)
  rows <- rbind(rows, data.frame(type = type, p = p, n = 1:12,
    crit90 = sprintf("%.6g", crit[, 1]), crit95 = sprintf("%.6g", crit[, 2]),
    crit99 = sprintf("%.6g", crit[, 3])))
}
write.csv(rows, "results_johansen_crit.csv", row.names = FALSE, quote = FALSE)
cat(R.version.string, "\ntsDyn", format(packageVersion("tsDyn")), "\n")
