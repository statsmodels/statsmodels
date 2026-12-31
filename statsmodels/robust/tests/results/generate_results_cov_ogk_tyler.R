# Reference values for cov_ogk, cov_tyler and cov_tyler_regularized with the
# hbk data, used in robust/tests/test_covariance.py
#
# Run from this directory: Rscript generate_results_cov_ogk_tyler.R
# It writes results_cov_ogk_tyler.csv, one row for each row of a matrix.
library(robustbase)
out <- NULL
save_matrix <- function(name, x) {
  x <- as.matrix(x)
  if (ncol(x) == 1) x <- t(x)
  values <- matrix(sprintf("%.15g", x), nrow(x))
  out <<- rbind(out, data.frame(name = name, unname(values)))
}
hbk <- as.matrix(read.csv("hbk.csv"))
n <- nrow(hbk)
p <- ncol(hbk)

## OGK, the consistency factor of the reweighted covariance is the one that
## robustbase uses for covMcd. covOGK does not use it and divides by the number of
## observations that are kept. The bivariate covariance covGK has its own scale
## argument, and mad in R rounds the constant for consistency to 1.4826.
mad_exact <- function(x, mu.too = FALSE, ...)
  c(if (mu.too) median(x), mad(x, constant = 1 / qnorm(0.75)))
scales <- list(mad = mad_exact, scaleTau2 = scaleTau2)
for (scale in names(scales)) for (beta in c(0.9, 0.975)) {
  wfun <- function(d, p, ...) hard.rejection(d, p, beta = beta)
  gk <- function(x, y, ...) covGK(x, y, scalefn = scales[[scale]])
  r <- covOGK(hbk, sigmamu = scales[[scale]], rcov = gk, weight.fn = wfun)
  key <- paste("ogk", scale, beta)
  save_matrix(paste(key, "n_factor"), c(sum(r$weights), robustbase:::.MCDcons(p, beta), 0, 0))
  save_matrix(paste(key, "loc_raw"), r$center)
  save_matrix(paste(key, "cov_raw"), r$cov)
  save_matrix(paste(key, "mean"), r$wcenter)
  save_matrix(paste(key, "cov"), r$wcov)
}

## Tyler's shape matrix, fixed point iteration, for data with center zero
x <- sweep(hbk, 2, apply(hbk, 2, median))
step <- function(v) {
  d <- mahalanobis(x, rep(0, p), v)
  p / n * crossprod(x / sqrt(d))
}
v <- diag(p)
for (i in 1:2000) { v <- step(v); v <- v * p / sum(diag(v)) }
# normalize="normal": the median of the distances is the chi2(p) median
save_matrix("tyler normal", v * median(mahalanobis(x, rep(0, p), v)) / qchisq(0.5, p))
# normalize="weights": Ollila, Palomar and Pascal (2023), equation (6)
save_matrix("tyler weights", v / mean(p / mahalanobis(x, rep(0, p), v)))

## Regularized Tyler, Chen, Wiesel and Hero (2011), equations (8) and (9)
regularized <- function(rho) {
  v <- diag(p)
  for (i in 1:2000) {
    v <- (1 - rho) * step(v) + rho * diag(p)
    v <- v * p / sum(diag(v))
  }
  v
}
save_matrix("regularized 0.2", regularized(0.2))
# plug-in shrinkage, equation (13). The paper leaves the pilot estimate of the
# covariance with trace p open. It is here the correlation with the MAD around
# zero as scales.
scale <- apply(x, 2, mad, center = 0)
m <- crossprod(sweep(x, 2, sqrt(colMeans(sweep(x, 2, colMeans(x))^2)), "/"))
m <- m * outer(scale, scale)
m <- m * p / sum(diag(m))
tr <- sum(diag(m %*% m))
rho <- (p^2 + (1 - 2 / p) * tr) /
  ((p^2 - n * p - 2 * n) + (n + 1 + 2 * (n - 1) / p) * tr)
save_matrix("regularized shrinkage", c(rho, 0, 0, 0))
save_matrix("regularized plug-in", regularized(rho))
write.csv(out, "results_cov_ogk_tyler.csv", row.names = FALSE, quote = FALSE)
cat(R.version.string, "\n")
cat("robustbase", format(packageVersion("robustbase")), "\n")
