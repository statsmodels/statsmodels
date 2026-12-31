# Reference values for the Gaussian process regression ProcessMLE.
# Tests: statsmodels/regression/tests/test_processreg.py
#
# R 4.6.2, nlme 3.1-170, mvtnorm 1.4-2, numDeriv 2016.8-1.1
# Run in this directory: Rscript generate_results_processreg.R
# It writes processreg_data.csv and results_processreg.csv.
library(nlme)
library(mvtnorm)
library(numDeriv)

# Covariance of a Gaussian process at the times t with standard deviations sc
# and smoothness sm. The process is white noise smoothed by a normal kernel
# with variance sm / 2 at each time (Paciorek and Schervish 2006), so that the
# correlation is a normal density with variance (sm_i + sm_j) / 2, scaled to
# one at distance zero.
gpcov <- function(t, sc, sm) {
  d0 <- dnorm(0, 0, sqrt(sm))
  r <- dnorm(outer(t, t, "-"), 0, sqrt(outer(sm, sm, "+") / 2)) /
    sqrt(outer(d0, d0))
  outer(sc, sc) * r
}

set.seed(8472)
ngroup <- 60
m <- 6
n <- ngroup * m
# irregular times, at least 0.3 apart: the covariance is well conditioned
d <- data.frame(g = rep(1:ngroup, each = m),
                t = round(rep(1:m, ngroup) + runif(n, -0.35, 0.35), 4),
                x = round(rnorm(n), 4), z = round(runif(n, -1, 1), 4))
# y: standard deviation and smoothness depend on z, with noise
# y0: constant smoothness, no noise; y1: constant everything, with noise
sim <- function(sc, sm, no) {
  e <- numeric(n)
  for (ii in split(1:n, d$g))
    e[ii] <- rmvnorm(1, sigma = gpcov(d$t[ii], sc[ii], sm[ii]) +
                       diag(no[ii]^2, m))
  round(1 + 0.5 * d$x + e, 5)
}
one <- rep(1, n)
d$y <- sim(exp(0.2 + 0.5 * d$z), exp(1.2 + 0.6 * d$z), exp(-1 + 0.3 * d$z))
d$y0 <- sim(exp(0.2 + 0.5 * d$z), 0.8 * one, 0 * one)
d$y1 <- sim(1.2 * one, 1.5 * one, 0.6 * one)
write.csv(d, "processreg_data.csv", row.names = FALSE)

out <- list()
add <- function(case, params, se, llf)
  out[[length(out) + 1]] <<- data.frame(case = case, i = seq_along(params),
                                        params = params, bse = se, llf = llf)

# Maximum likelihood with the multivariate normal density of mvtnorm. The
# standard errors are from the Hessian of numDeriv.
X <- cbind(1, d$x)
Z <- cbind(1, d$z)
loglik <- function(p, y, noise, varying) {
  k <- if (varying) 2 else 1
  mu <- c(X %*% p[1:2])
  sc <- exp(c(Z %*% p[3:4]))
  sm <- exp(c(Z[, 1:k, drop = FALSE] %*% p[4 + 1:k]))
  no <- if (noise) exp(c(Z %*% p[4 + k + 1:2])) else 0 * sc
  s <- 0
  for (ii in split(1:n, d$g))
    s <- s + dmvnorm(y[ii], mu[ii], gpcov(d$t[ii], sc[ii], sm[ii]) +
                       diag(no[ii]^2, m), log = TRUE, checkSymmetry = FALSE)
  s
}
mle <- function(case, y, start, noise, varying) {
  # the log-likelihood at another point, for differences
  add(paste0(case, "_start"), start, NA, loglik(start, y, noise, varying))
  f <- function(p) {
    # BFGS can try extreme values in its first line searches
    if (max(abs(p)) > 10) return(1e10)
    -loglik(p, y, noise, varying)
  }
  p <- optim(start, f, method = "BFGS", control = list(maxit = 500))$par
  # Newton steps with accurate derivatives
  for (i in 1:4) p <- p - solve(hessian(f, p), grad(f, p))
  add(case, p, sqrt(diag(solve(hessian(f, p)))), -f(p))
}
mle("varying_noise", d$y, c(1, 0.5, 0.2, 0.5, 1.2, 0.6, -1, 0.3), TRUE, TRUE)
mle("varying", d$y0, c(1, 0.5, 0.2, 0.5, -0.2, 0), FALSE, TRUE)

# Constant smoothness with nlme::gls. The correlation is exp(-(d / range)^2),
# so smoothness = range^2 / 2, and the standard deviation is
# sigma * exp(delta * z). No standard errors: gls has them only for the mean,
# from the expected information.
ctrl <- glsControl(tolerance = 1e-12, msTol = 1e-14, msMaxIter = 1000,
                   maxIter = 1000, msVerbose = FALSE)
fit <- gls(y0 ~ x, d, correlation = corGaus(form = ~ t | g),
           weights = varExp(form = ~ z), method = "ML", control = ctrl)
range <- coef(fit$modelStruct$corStruct, unconstrained = FALSE)
add("gls", c(coef(fit), log(fit$sigma),
             coef(fit$modelStruct$varStruct, unconstrained = FALSE),
             log(range^2 / 2)), NA, c(logLik(fit)))

# Constant smoothness, standard deviation and noise. The nugget of nlme is the
# part of the total variance sigma^2 that is noise.
fit <- gls(y1 ~ x, d, correlation = corGaus(form = ~ t | g, nugget = TRUE),
           method = "ML", control = ctrl)
p <- coef(fit$modelStruct$corStruct, unconstrained = FALSE)
add("gls_nugget", c(coef(fit), log(fit$sigma * sqrt(1 - p[2])),
                    log(p[1]^2 / 2), log(fit$sigma * sqrt(p[2]))),
    NA, c(logLik(fit)))
# the same model without noise
fit <- gls(y1 ~ x, d, correlation = corGaus(form = ~ t | g), method = "ML",
           control = ctrl)
p <- coef(fit$modelStruct$corStruct, unconstrained = FALSE)
add("gls_no_nugget", c(coef(fit), log(fit$sigma), log(p^2 / 2)), NA,
    c(logLik(fit)))

res <- do.call(rbind, out)
for (v in c("params", "bse", "llf")) res[[v]] <- sprintf("%.13g", res[[v]])
write.csv(res, "results_processreg.csv", row.names = FALSE, quote = FALSE)
