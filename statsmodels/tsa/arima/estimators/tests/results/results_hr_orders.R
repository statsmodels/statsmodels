# Hannan-Rissanen estimates of ARMA models for the lake data of Brockwell and
# Davis, used in tests/test_hannan_rissanen.py.
#
# Run from this directory: Rscript results_hr_orders.R itsmr.R
# itsmr.R is the source file of package itsmr, https://github.com/cran/itsmr,
# leave out the argument if the package is installed.
arg <- commandArgs(TRUE)
if (length(arg)) sys.source(arg[1], environment()) else library(itsmr)
show <- function(name, x) cat(name, "=", paste(sprintf("%.10g", x), collapse = ", "), "\n")
x <- lake
n <- length(x)

# second step, itsmr uses an initial autoregression of order 20 + p + q
for (order in list(c(1, 1), c(0, 2), c(1, 2), c(2, 2), c(1, 3))) {
  a <- hannan(x, order[1], order[2])
  show(paste0("itsmr (", order[1], ", ", order[2], ")"), c(if (order[1] > 0) a$phi, a$theta))
}

# All three steps of Brockwell and Davis (2016), section 5.1.4, with lm and
# filter, for any lags. itsmr does not have the third step.
hr <- function(ar, ma, m, third = TRUE, fixed_ar = NULL) {
  z <- x - mean(x)
  long <- ar.yw(z, aic = FALSE, order.max = m, demean = FALSE)$ar
  e <- stats::filter(z, c(1, -long), sides = 1)
  lagged <- function(v, l) c(rep(NA, l), v[1:(n - l)])
  design <- cbind(sapply(ar, lagged, v = z), sapply(ma, lagged, v = e))
  y <- z
  if (!is.null(fixed_ar)) {
    y <- z - fixed_ar * design[, 1]
    design <- design[, -1]
  }
  # the sample starts after the largest MA lag of the long autoregression
  keep <- seq_len(n) > m + max(ma)
  s <- lm(y[keep] ~ 0 + design[keep, ])
  b <- unname(coef(s))
  if (!third) return(c(b, summary(s)$sigma^2))
  phi <- numeric(max(ar)); phi[ar] <- b[seq_along(ar)]
  theta <- numeric(max(ma)); theta[ma] <- b[-seq_along(ar)]
  k <- max(ar, ma)
  r <- numeric(n)
  for (t in (k + 1):n)
    r[t] <- z[t] - sum(phi * z[t - seq_along(phi)]) - sum(theta * r[t - seq_along(theta)])
  v <- stats::filter(r, phi, method = "recursive")
  w <- stats::filter(r, -theta, method = "recursive")
  d3 <- cbind(sapply(ar, lagged, v = v), sapply(ma, lagged, v = w))
  keep3 <- seq_len(n) > k
  b <- b + unname(coef(lm(r[keep3] ~ 0 + d3[keep3, ])))
  c(b, mean((y - design %*% b)[keep]^2))
}
show("step 2 (1, 2)", hr(1, 1:2, 23, third = FALSE))
show("step 2 lags ar 1, 3 ma 1", hr(c(1, 3), 1, 22, third = FALSE))
show("step 2 ar.L1 = 0.5 (2, 1)", hr(1:2, 1, 22, third = FALSE, fixed_ar = 0.5))
show("step 3 (1, 1)", hr(1, 1, 22))
show("step 3 (2, 1)", hr(1:2, 1, 22))
show("step 3 (1, 2)", hr(1, 1:2, 23))
show("step 3 lags ar 1, 3 ma 1", hr(c(1, 3), 1, 22))
cat(R.version.string, "\n")
