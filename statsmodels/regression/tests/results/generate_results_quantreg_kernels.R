# Writes quantreg_kernels_r.csv, reference standard errors of quantile
# regression for statsmodels/regression/tests/test_quantile_regression.py
#
# R 4.6.2, quantreg 6.1. Run from the root of the statsmodels repository:
#   Rscript statsmodels/regression/tests/results/generate_results_quantreg_kernels.R
#
# summary.rq(se = "ker") is the Powell sandwich with a Gaussian kernel and the
# Hall-Sheather or Bofinger bandwidth. The other kernels and the Chamberlain
# bandwidth use the same code of quantreg, with dnorm and bandwidth.rq
# replaced in the environment of the function. With iid errors the covariance
# is tau (1 - tau) / f(0)^2 (X'X)^-1, f(0) the mean of the kernel weights.
library(quantreg)
data(engel)

kernels <- list(
  gau = dnorm,
  epa = function(u) ifelse(abs(u) < 1, 3 / 4 * (1 - u^2), 0),
  biw = function(u) ifelse(abs(u) < 1, 15 / 16 * (1 - u^2)^2, 0),
  cos = function(u) ifelse(abs(u) < 1 / 2, 1 + cos(2 * pi * u), 0),
  par = function(u) {
    a <- abs(u)
    ifelse(a < 1 / 2, 4 / 3 - 8 * a^2 + 8 * a^3,
           ifelse(a < 1, 8 * (1 - a)^3 / 3, 0))
  }
)
bandwidths <- list(
  hsheather = function(p, n, hs) bandwidth.rq(p, n, hs = TRUE),
  bofinger = function(p, n, hs) bandwidth.rq(p, n, hs = FALSE),
  chamberlain = function(p, n, hs) qnorm(0.975) * sqrt(p * (1 - p) / n)
)
stopifnot(sapply(kernels, function(k) {
  all.equal(integrate(k, -8, 8, rel.tol = 1e-10)$value, 1, tolerance = 1e-8)
}))

rows <- NULL
for (q in c(0.1, 0.5, 0.75)) {
  fit <- rq(foodexp ~ income, tau = q, data = engel)
  for (k in names(kernels)) {
    for (b in names(bandwidths)) {
      summary_ker <- quantreg::summary.rq
      environment(summary_ker) <- list2env(
        list(dnorm = kernels[[k]], bandwidth.rq = bandwidths[[b]]),
        parent = asNamespace("quantreg")
      )
      s <- summary_ker(fit, se = "ker", covariance = TRUE)
      if (k == "gau" && b != "chamberlain") {
        s0 <- summary(fit, se = "ker", hs = b == "hsheather")
        stopifnot(identical(s$coefficients, s0$coefficients))
      }
      iid <- sqrt(q * (1 - q) * diag(solve(s$J))) / s$scale
      rows <- rbind(rows, data.frame(
        q = q, kernel = k, bandwidth = b,
        const = coef(fit)[[1]], income = coef(fit)[[2]],
        robust_const = s$coefficients[1, 2],
        robust_income = s$coefficients[2, 2],
        iid_const = iid[[1]], iid_income = iid[[2]]
      ))
    }
  }
}
rows[-(1:3)] <- lapply(rows[-(1:3)], format, digits = 12, trim = TRUE)
write.csv(rows, "statsmodels/regression/tests/results/quantreg_kernels_r.csv",
          row.names = FALSE, quote = FALSE)
