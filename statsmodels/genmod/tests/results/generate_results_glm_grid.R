# Reference values for the GLM family x link x weights grid in
# test_glm.py, written to glm_grid_*.csv.
# R 4.6.2, sandwich 3.1.3, statmod 1.5.3, tweedie 3.3.2, MASS 7.3.66.
# Run from this directory:  Rscript generate_results_glm_grid.R
#
# glm_grid_data.csv is simulated here. It is stored, and read back below, so
# the reference values do not depend on the random number generator.
suppressMessages({library(sandwich); library(statmod); library(tweedie); library(MASS)})

if (!file.exists("glm_grid_data.csv")) {
  set.seed(20261229)
  n <- 80
  x1 <- round(runif(n, -1, 1), 3); x2 <- round(runif(n), 3)
  eta <- 0.8 + 0.3 * x1 - 0.2 * x2
  trials <- sample(5:15, n, TRUE)
  dat <- data.frame(
    x1, x2, trials,
    fw = sample(1:3, n, TRUE), vw = sample(c(0.5, 0.8, 1, 1.5, 2), n, TRUE),
    off = round(runif(n, -0.05, 0.05), 3),
    unit = rep(1:10, each = 8), time = rep(1:8, 10),
    gaussian = round(exp(eta) + rnorm(n, sd = 0.3), 4),
    gamma = round(rgamma(n, 4, scale = exp(eta) / 4), 4),
    invgauss = round(rinvgauss(n, exp(eta), dispersion = 0.1), 4),
    poisson = rpois(n, exp(eta + 0.4)),
    negbin = rnbinom(n, size = 1 / 0.6, mu = exp(eta + 0.4)),
    binomial = rbinom(n, trials, 0.45 + 0.15 * x1 - 0.1 * x2),
    tweedie = round(rtweedie(n, power = 1.5, mu = exp(eta), phi = 1), 4))
  write.csv(dat, "glm_grid_data.csv", row.names = FALSE, quote = FALSE)
}
dat <- read.csv("glm_grid_data.csv")
dat$prop <- dat$binomial / dat$trials

# links: inverse link as an expression in eta, used for the glm fit and, by
# symbolic differentiation, for the observed information
inv <- list(
  identity = quote(eta), log = quote(exp(eta)), inverse = quote(1 / eta),
  sqrt = quote(eta^2), inverse_squared = quote(eta^(-1/2)),
  power_m0.5 = quote(eta^(-2)), power_m1.5 = quote(eta^(-1/1.5)),
  logit = quote(1 / (1 + exp(-eta))), probit = quote(pnorm(eta)),
  cauchit = quote(atan(eta) / pi + 0.5), cloglog = quote(1 - exp(-exp(eta))),
  loglog = quote(exp(-exp(-eta))), logc = quote(1 - exp(eta)),
  nbinom = quote(1 / (0.6 * (exp(-eta) - 1))))
fwd <- list(
  identity = quote(mu), log = quote(log(mu)), inverse = quote(1 / mu),
  sqrt = quote(sqrt(mu)), inverse_squared = quote(mu^(-2)),
  power_m0.5 = quote(mu^(-0.5)), power_m1.5 = quote(mu^(-1.5)),
  logit = quote(log(mu / (1 - mu))), probit = quote(qnorm(mu)),
  cauchit = quote(tan(pi * (mu - 0.5))), cloglog = quote(log(-log(1 - mu))),
  loglog = quote(-log(-log(mu))), logc = quote(log(1 - mu)),
  nbinom = quote(log(0.6 * mu / (1 + 0.6 * mu))))
make_link <- function(name) {
  f <- function(e, v) function(x) rep_len(eval(e, setNames(list(x), v)), length(x))
  structure(list(linkfun = f(fwd[[name]], "mu"), linkinv = f(inv[[name]], "eta"),
                 mu.eta = f(D(inv[[name]], "eta"), "eta"),
                 valideta = function(eta) TRUE, name = name), class = "link-glm")
}
# terms of the log-likelihood that depend on mu, for scale 1
kern <- list(
  gaussian = quote(y * mu - mu^2 / 2), poisson = quote(y * log(mu) - mu),
  binomial = quote(y * log(mu) + (1 - y) * log(1 - mu)),
  gamma = quote(-y / mu - log(mu)), invgauss = quote(-y / (2 * mu^2) + 1 / mu),
  negbin = quote(y * log(mu) - (y + 1 / 0.6) * log(1 + 0.6 * mu)),
  tweedie1.5 = quote(-2 * y * mu^(-0.5) - 2 * mu^0.5),
  tweedie2.5 = quote(-y * mu^(-1.5) / 1.5 + 2 * mu^(-0.5)))
# log density at mean mu and dispersion phi, prior weight w (phi / w)
dens <- list(
  gaussian = function(y, mu, phi, w, m) dnorm(y, mu, sqrt(phi / w), log = TRUE),
  gamma = function(y, mu, phi, w, m) dgamma(y, w / phi, scale = mu * phi / w, log = TRUE),
  invgauss = function(y, mu, phi, w, m) dinvgauss(y, mu, dispersion = phi / w, log = TRUE),
  poisson = function(y, mu, phi, w, m) w * dpois(y, mu, log = TRUE),
  negbin = function(y, mu, phi, w, m) w * dnbinom(y, size = 1 / 0.6, mu = mu, log = TRUE),
  binomial = function(y, mu, phi, w, m) w * dbinom(round(y * m), m, mu, log = TRUE),
  tweedie1.5 = function(y, mu, phi, w, m)
    log(sapply(seq_along(y), function(i)
      dtweedie_series(y[i], power = 1.5, mu = mu[i], phi = phi / w[i]))),
  tweedie2.5 = function(y, mu, phi, w, m) rep(NA, length(y)))
fam_obj <- function(family, link) {
  lk <- make_link(link)
  switch(family,
    gaussian = gaussian(lk), poisson = poisson(lk), binomial = binomial(lk),
    gamma = Gamma(lk), invgauss = inverse.gaussian(lk),
    negbin = {
      f <- negative.binomial(1 / 0.6)
      f[c("link", "linkfun", "linkinv", "mu.eta", "valideta")] <-
        list(link, lk$linkfun, lk$linkinv, lk$mu.eta, lk$valideta)
      f
    },
    {
      p <- as.numeric(sub("tweedie", "", family))
      f <- statmod::tweedie(var.power = p, link.power = 0)
      f[c("link", "linkfun", "linkinv", "mu.eta", "valideta")] <-
        list(link, lk$linkfun, lk$linkinv, lk$mu.eta, lk$valideta)
      f
    })
}
subst <- function(e, val) do.call(substitute, list(e, list(mu = val)))

one <- function(family, link, weights) {
  d <- dat
  resp <- switch(family, binomial = "prop", tweedie1.5 = "tweedie",
                 tweedie2.5 = "gamma", family)
  d$y <- d[[resp]]
  d$m <- if (family == "binomial") d$trials else 1
  d$w <- if (weights %in% c("var", "all")) d$vw else 1
  d$o <- if (weights == "all") d$off else 0
  # frequency weights are repeated rows
  if (weights %in% c("freq", "all")) d <- d[rep(seq_len(nrow(d)), d$fw), ]
  d$pw <- d$w * d$m
  fam <- fam_obj(family, link)
  start <- c(fam$linkfun(weighted.mean(d$y, d$pw)), 0, 0)
  # binomial with prior weights that are not counts warns
  fit <- suppressWarnings(glm(y ~ x1 + x2, family = fam, data = d, weights = pw,
             offset = o, start = start, epsilon = 1e-14, maxit = 500))
  stopifnot(fit$converged)
  X <- model.matrix(fit); mu <- fitted(fit); eta <- fit$linear.predictors
  y <- d$y; nobs <- nrow(X)
  fixed <- family %in% c("poisson", "binomial", "negbin")
  pearson <- sum(residuals(fit, "pearson")^2)
  phi <- if (fixed) 1 else pearson / fit$df.residual
  ll_eta <- subst(kern[[family]], inv[[link]])
  l1 <- eval(D(ll_eta, "eta")); l2 <- eval(D(D(ll_eta, "eta"), "eta"))
  if (length(l2) == 1) l2 <- rep(l2, nobs)
  stopifnot(max(abs(crossprod(X, d$pw * l1))) < 1e-6 * sum(abs(d$pw * l1)))
  oim_inv <- solve(crossprod(X, -d$pw * l2 * X))      # scale 1
  eim_inv <- summary(fit, dispersion = 1)$cov.scaled
  psi <- X * d$pw * l1
  se <- function(v) sqrt(diag(v))
  sand <- function(meat) oim_inv %*% (nobs * meat) %*% oim_inv
  # estfun() of glm divides the scores by the dispersion, undo it
  ef <- estfun(fit)
  k <- sum(ef * psi) / sum(ef^2)
  stopifnot(max(abs(ef * k - psi)) < 1e-6 * max(abs(psi)))
  meat0 <- k^2 * meatHC(fit, type = "HC0")
  meatc <- function(cl) k^2 * meatCL(fit, cluster = cl, type = "HC0", cadjust = FALSE)
  scal <- function(phi) sum(dens[[family]](y, mu, phi, d$w, d$m))
  aic <- if (weights %in% c("none", "freq")) AIC(fit) else NA
  bic <- if (weights %in% c("none", "freq")) BIC(fit) else NA
  c(coef(fit), se(eim_inv * phi), se(oim_inv * phi),
    se(vcovHC(fit, type = "HC0")), se(sand(meat0)),
    se(vcovCL(fit, d$unit, type = "HC1", cadjust = TRUE)),
    se(sand(meatc(d$unit))), se(sand(meatc(d[c("unit", "time")]))),
    deviance(fit), fit$null.deviance, fit$df.residual, pearson, phi, scal(phi), aic, bic)
}
names3 <- function(s) paste0(s, 0:2)
cn <- c(unlist(lapply(c("params", "eim", "oim", "hc0_eim", "hc0_oim", "cl_eim",
                        "cl_oim", "cl2_oim"), names3)),
        "deviance", "null_deviance", "df_resid", "pearson", "scale", "llf", "aic", "bic")
grid <- list(
  gaussian = c("identity", "log", "inverse"), gamma = c("inverse", "log", "identity"),
  invgauss = c("inverse_squared", "inverse", "log", "identity"),
  poisson = c("log", "identity", "sqrt"),
  negbin = c("log", "nbinom", "identity", "sqrt"),
  binomial = c("logit", "probit", "cloglog", "loglog", "cauchit", "log", "logc", "identity"),
  tweedie1.5 = c("log", "power_m0.5", "sqrt", "identity"),
  tweedie2.5 = c("log", "power_m1.5", "sqrt"))
out <- NULL
for (f in names(grid)) for (l in grid[[f]]) for (w in c("none", "freq", "var", "all")) {
  # one weight at a time only for the first link of each family
  if (w %in% c("freq", "var") && l != grid[[f]][1]) next
  r <- one(f, l, w)
  out <- rbind(out, c(f, l, w, sprintf("%.11g", r)))
}
colnames(out) <- c("family", "link", "weights", cn)
write.csv(out, "glm_grid_r.csv", row.names = FALSE, quote = FALSE)
