# Reference values of GLS, GLSAR and yule_walker for
# statsmodels/regression/tests/test_regression.py
#
# R 4.6.2, nlme 3.1-170. Run from the root of the statsmodels repository:
#   Rscript statsmodels/regression/tests/results/generate_results_gls_glsar.R
library(nlme)
show <- function(name, v) {
  cat(name, paste(format(as.numeric(v), digits = 15, trim = TRUE), collapse = ", "), "\n")
}

# GLS with a known covariance, maximum likelihood ---------------------------
d <- read.csv("statsmodels/datasets/longley/longley.csv")
d$t <- seq_len(nrow(d))
d$v <- d$GNP / 1000
ar1 <- corAR1(0.6, form = ~t, fixed = TRUE)
fits <- list(
  ar1 = gls(TOTEMP ~ GNP + POP, d, correlation = ar1, method = "ML"),
  het = gls(TOTEMP ~ GNP + POP, d, weights = varFixed(~v), method = "ML"),
  both = gls(TOTEMP ~ GNP + POP, d, correlation = ar1, weights = varFixed(~v),
             method = "ML")
)
for (m in names(fits)) {
  f <- fits[[m]]
  s <- summary(f)$tTable
  cat("\n", m, "df of logLik", attr(logLik(f), "df"), "\n")
  show("params", coef(f))
  # vcov of nlme has the divisor n - p also for the ML fit
  show("bse", s[, "Std.Error"])
  show("llf, aic, bic", c(logLik(f), AIC(f), BIC(f)))
}

# Yule-Walker ----------------------------------------------------------------
yule_walker <- function(x, order, adjusted = TRUE, df = length(x), demean = TRUE) {
  n <- length(x)
  k <- 0:order
  r <- acf(x, lag.max = order, type = "covariance", demean = demean,
           plot = FALSE)$acf[, 1, 1]
  # acf has the divisor n for all lags
  r <- r * n / (df - k * adjusted)
  R <- toeplitz(r[1:order])
  rho <- solve(R, r[-1])
  list(rho = rho, sigma = sqrt(r[1] - sum(rho * r[-1])), Rinv = solve(R))
}
sun <- read.csv("statsmodels/datasets/sunspots/sunspots.csv")$SUNACTIVITY
# The divisor n gives the estimates of ar.yw
stopifnot(all.equal(yule_walker(sun, 4, FALSE)$rho,
                    as.numeric(ar.yw(sun, order.max = 4, aic = FALSE)$ar)))
cat("\nyule_walker, sunspots, order 4\n")
cases <- list(default = list(), df = list(df = 300), mle_df = list(adjusted = FALSE, df = 300),
              nodemean = list(demean = FALSE))
for (m in names(cases)) {
  yw <- do.call(yule_walker, c(list(sun, 4), cases[[m]]))
  cat(m, "\n")
  show("rho", yw$rho)
  show("sigma", yw$sigma)
  show("Rinv[1, ]", yw$Rinv[1, ])
  show("Rinv[2, ]", yw$Rinv[2, ])
}

# GLSAR with two lags --------------------------------------------------------
# lm on y_t - rho_1 y_(t-1) - rho_2 y_(t-2), iterated with the adjusted
# Yule-Walker estimates of the residuals of the untransformed regression
m <- read.csv("statsmodels/datasets/macrodata/macrodata.csv")
y <- m$infl
x <- cbind(1, m$unemp, m$tbilrate)
n <- length(y)
transform <- function(v, rho) {
  v <- as.matrix(v)
  v[3:n, ] - rho[1] * v[2:(n - 1), ] - rho[2] * v[1:(n - 2), ]
}
rho <- c(0, 0)
for (i in 1:200) {
  ys <- transform(y, rho)
  xs <- transform(x, rho)
  fit <- lm(ys ~ xs - 1)
  new <- yule_walker(as.numeric(y - x %*% coef(fit)), 2)$rho
  if (max(abs(new - rho)) < 1e-14) break
  rho <- new
}
cat("\nGLSAR(2) iterations", i, "\n")
show("rho", rho)
show("params", coef(fit))
show("bse", sqrt(diag(vcov(fit))))
show("llf", logLik(fit))
show("Durbin-Watson", sum(diff(resid(fit))^2) / sum(resid(fit)^2))
