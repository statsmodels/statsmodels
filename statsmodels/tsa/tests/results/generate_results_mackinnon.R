# P-values and critical values of the Dickey-Fuller and Engle-Granger tau tests
# from the program of MacKinnon (1996), "Numerical distribution functions for
# unit root and cointegration tests", Journal of Applied Econometrics 11, in R
# package urca. urca::punitroot is the case of one series of this function.
#
# Used in tests/test_adfvalues.py. Run from this directory:
# Rscript generate_results_mackinnon.R
library(urca)
regression <- c("n", "c", "ct", "ctt")
# nobs = 0 is the asymptotic distribution
urcval <- function(arg, nobs, n_series, reg, nc)
  urca:::.urcval(arg, nobs = nobs, niv = n_series, itt = 1,
                 itv = match(reg, regression), nc = nc)

rows <- NULL
for (reg in regression) for (n_series in 1:6) {
  stat <- seq(-7, 1, by = 0.5)
  rows <- rbind(rows, data.frame(regression = reg, n_series = n_series, stat = stat,
    pvalue = sprintf("%.6g", urcval(stat, 0, n_series, reg, 2))))
}
write.csv(rows, "results_mackinnon_pvalue.csv", row.names = FALSE, quote = FALSE)

rows <- NULL
for (reg in regression) for (n_series in if (reg == "n") 1 else 1:12)
  for (nobs in c(0, 50, 200)) {
    crit <- sprintf("%.6g", urcval(c(0.01, 0.05, 0.1), nobs, n_series, reg, 1))
    rows <- rbind(rows, data.frame(regression = reg, n_series = n_series, nobs = nobs,
      crit1 = crit[1], crit5 = crit[2], crit10 = crit[3]))
  }
write.csv(rows, "results_mackinnon_crit.csv", row.names = FALSE, quote = FALSE)
cat(R.version.string, "\nurca", format(packageVersion("urca")), "\n")
