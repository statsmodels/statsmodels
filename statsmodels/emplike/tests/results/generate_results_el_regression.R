# Reference values of OLSResults.el_test and conf_int_el for
# statsmodels/emplike/tests/test_regression.py
#
# R 4.6.2, emplik 1.3-3. Run from the root of the statsmodels repository:
#   Rscript statsmodels/emplike/tests/results/generate_results_el_regression.R
#
# el.test gives the empirical likelihood ratio of the mean of the estimating
# equations x (y - x b). With regressors that are not stochastic, x - mean(x)
# and x^2 - mean(x^2) are added. The parameters that are not tested are
# profiled out with optim.
library(emplik)

d <- read.csv("statsmodels/datasets/stackloss/stackloss.csv")
y <- d$STACKLOSS

llr <- function(beta, x, stochastic) {
  z <- x * as.numeric(y - x %*% beta)
  if (!stochastic) {
    r <- x[, -1, drop = FALSE]
    z <- cbind(z, sweep(r, 2, colMeans(r)), sweep(r^2, 2, colMeans(r^2)))
  }
  z <- sweep(z, 2, apply(abs(z), 2, max), "/")
  el.test(z, rep(0, ncol(z)), maxit = 100, gradtol = 1e-14, svdtol = 1e-14)$`-2LLR`
}
profile <- function(nums, vals, x, stochastic) {
  free <- setdiff(seq_len(ncol(x)), nums)
  s <- summary(lm(y ~ x - 1))$coefficients[free, 2]
  # start at the constrained least squares estimates
  start <- coef(lm(y - x[, nums, drop = FALSE] %*% vals ~ x[, free] - 1))
  full <- function(t) {
    beta <- numeric(ncol(x))
    beta[nums] <- vals
    beta[free] <- start + s * t
    beta
  }
  f <- function(t) llr(full(t), x, stochastic)
  if (length(free) == 1) {
    o <- optimize(f, c(-2, 2), tol = 1e-10)
    return(list(value = o$objective, par = full(o$minimum)))
  }
  t <- rep(0, length(free))
  for (i in 1:4) {
    o <- optim(t, f, control = list(reltol = 1e-15, maxit = 5000))
    t <- o$par
  }
  list(value = o$value, par = full(t))
}

x2 <- cbind(1, d$AIRFLOW, d$WATERTEMP)
x1 <- x2[, 1:2]
b <- coef(summary(lm(y ~ x1 - 1)))[2, ]
for (stochastic in c(TRUE, FALSE)) {
  cat("\nstochastic", stochastic, "\n")
  cat("all", format(llr(c(-51.5, 0.7, 1.25), x2, stochastic), digits = 12), "\n")
  for (case in list(list(c(2, 3), c(0.6, 1.5)), list(2, 0.8), list(3, 1))) {
    p <- profile(case[[1]], case[[2]], x2, stochastic)
    cat("params", case[[1]] - 1, ":", format(p$value, digits = 12),
        "nuisance", format(p$par, digits = 9), "\n")
  }
  # limits for the slope of the regression on AIRFLOW and a constant
  for (sig in c(0.01, 0.05, 0.1)) {
    g <- function(v) profile(2, v, x1, stochastic)$value - qchisq(1 - sig, 1)
    lo <- uniroot(g, c(b[1] - 5 * b[2], b[1]), tol = 1e-10)$root
    hi <- uniroot(g, c(b[1], b[1] + 2 * b[2]), tol = 1e-10)$root
    cat("sig", sig, "limits", format(c(lo, hi), digits = 10), "\n")
  }
}
