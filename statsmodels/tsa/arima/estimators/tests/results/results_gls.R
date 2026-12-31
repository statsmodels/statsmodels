# Regression with ARMA errors by maximum likelihood, used in tests/test_gls.py.
# The converged feasible GLS estimates of statsmodels gls with an ARMA estimator
# that maximizes the likelihood are the joint maximum likelihood estimates.
#
# Run from this directory: Rscript results_gls.R
d <- read.csv("../../../../../datasets/macrodata/macrodata.csv")
exog <- cbind(const = 1, as.matrix(d[, c("unemp", "tbilrate")]))
lcons <- 100 * log(d$realcons)
lgdp <- cbind(lgdp = 100 * log(d$realgdp))

fit <- function(name, y, x, order, seasonal = c(0, 0, 0), fixed = NULL) {
  sarima <- function(...)
    arima(y, order = order, seasonal = list(order = seasonal, period = 4), xreg = x,
          include.mean = FALSE, fixed = fixed, ...)
  r <- sarima(transform.pars = FALSE, method = "CSS-ML")
  k <- if (is.null(fixed)) length(coef(r)) else sum(is.na(fixed))
  # restarts with small steps for the numerical derivatives
  for (i in 1:5)
    r <- sarima(transform.pars = FALSE, method = "ML", init = coef(r),
                optim.control = list(reltol = 1e-16, maxit = 2000, ndeps = rep(1e-5, k)))
  # order: ARMA parameters, regression coefficients, sigma2
  cat(name, "=", paste(sprintf("%.10g", c(coef(r), r$sigma2)), collapse = ", "), "\n")
}
fit("arma", d$infl, exog, c(1, 0, 1))
fit("seasonal", d$infl, exog, c(1, 0, 1), c(1, 0, 0))
fit("fixed", d$infl, exog, c(1, 0, 1), fixed = c(0.8, NA, NA, -0.5, NA))
# gls differences the data of an integrated model
fit("integrated", diff(lcons), diff(lgdp), c(1, 0, 1))
fit("seasonally integrated", diff(diff(lcons), 4), diff(diff(lgdp), 4), c(1, 0, 0), c(1, 0, 0))

# AR(2) errors with the Yule-Walker and Burg estimators of R, iterated GLS with
# the covariance matrix of the errors
y <- d$infl
n <- length(y)
for (name in c("yule_walker", "burg")) {
  beta <- solve(crossprod(exog), crossprod(exog, y))
  for (i in 1:200) {
    u <- drop(y - exog %*% beta)
    ar2 <- if (name == "burg") ar.burg(u, aic = FALSE, order.max = 2, demean = FALSE)
           else ar.yw(u, aic = FALSE, order.max = 2, demean = FALSE)
    v <- toeplitz(ARMAacf(ar = c(ar2$ar), lag.max = n - 1))
    beta <- solve(crossprod(exog, solve(v, exog)), crossprod(exog, solve(v, y)))
  }
  cat(name, "=", paste(sprintf("%.10g", c(ar2$ar, beta)), collapse = ", "), "\n")
}
cat(R.version.string, "\n")
