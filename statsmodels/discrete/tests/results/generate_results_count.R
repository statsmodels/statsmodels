# Reference values for count models: zero-inflated, hurdle, truncated,
# generalized Poisson and geometric models, with predictions
#
# Run in this directory: Rscript generate_results_count.R
# Reads results_count_data.csv and writes results_count_r.json.
# With the argument "data" the (simulated) data are written first.
#
# Created with R 4.6.2, glmmTMB 1.1.14, pscl 1.5.9, marginaleffects 1.0.0,
# VGAM 1.1.14, numDeriv 2016.8.1.1, jsonlite 2.1.0
library(glmmTMB)
library(pscl)
library(marginaleffects)
library(numDeriv)
library(jsonlite)

if ("data" %in% commandArgs(trailingOnly = TRUE)) {
  set.seed(20261230)
  n <- 600
  x1 <- round(rnorm(n), 3)
  x2 <- rbinom(n, 1, 0.4)
  mu <- exp(1 + 0.4 * x1 - 0.5 * x2)
  infl <- rbinom(n, 1, plogis(-1 + 0.7 * x1))
  rgp <- function(mu, sd_factor) {
    # variance mu * sd_factor^2
    sapply(seq_along(mu), function(i) {
      f <- rep_len(sd_factor, length(mu))[i]
      k <- 0:200
      theta <- mu[i] / f
      lambda <- 1 - 1 / f
      a <- pmax(theta + lambda * k, 0)
      sample(k, 1, prob = exp(log(theta) + (k - 1) * log(a) - a - lfactorial(k)))
    })
  }
  y_pois <- rpois(n, mu)
  y_nb1 <- rnbinom(n, mu = mu, size = mu / 0.8)
  y_nb2 <- rnbinom(n, mu = mu, size = 1 / 0.5)
  y_gp1 <- rgp(mu, 1.4)
  y_gp2 <- rgp(mu, 1 + 0.15 * mu)
  # negative binomial (theta = 0.5) zero part, zero-truncated NB2 count part
  mu0 <- exp(0.5 + 1.5 * x1 - 0.8 * x2)
  positive <- rbinom(n, 1, 1 - dnbinom(0, mu = mu0, size = 0.5))
  p0 <- dnbinom(0, mu = mu, size = 2)
  y_hurdle <- positive * qnbinom(p0 + runif(n) * (1 - p0), mu = mu, size = 2)
  dta <- data.frame(
    x1, x2, y_hurdle, y_zip = y_pois * (1 - infl), y_zinb1 = y_nb1 * (1 - infl),
    y_zinb2 = y_nb2 * (1 - infl), y_zigp1 = y_gp1 * (1 - infl),
    y_zigp2 = y_gp2 * (1 - infl), y_nb1, y_nb2, y_gp1, y_gp2,
    y_under = rgp(mu, 0.8))
  write.csv(dta, "results_count_data.csv", row.names = FALSE)
}
dta <- read.csv("results_count_data.csv")
x <- cbind(1, dta$x1, dta$x2)
z <- cbind(1, dta$x1)
res <- list()

# Newton steps from the estimates, so that they do not depend on the optimizer
polish <- function(par, gr, he) {
  for (i in 1:5) par <- par - solve(he(par), gr(par))
  par
}

# glmmTMB, with the exact derivatives of the negative log-likelihood
# --------------------------------------------------------------------
# The parameters are the count and the inflation coefficients and the log of
# the dispersion parameter sigma. dispersion() maps it to alpha.
tmb <- function(fit, dispersion = exp) {
  obj <- fit$obj
  par <- polish(fit$fit$par, function(p) drop(obj$gr(p)), obj$he)
  cov <- solve(obj$he(par))
  type <- names(par)
  is_disp <- grepl("disp", type)
  ix <- c(which(type == "betazi"), which(type == "beta"), which(is_disp))
  transform <- function(p) {
    p[is_disp] <- dispersion(p[is_disp])
    p[ix]
  }
  jac <- jacobian(transform, unname(par))
  list(params = transform(unname(par)), llf = -obj$fn(par)[1],
       cov = jac %*% cov %*% t(jac), par = par)
}
out <- function(r) {
  list(params = r$params, bse = sqrt(diag(as.matrix(r$cov))), llf = r$llf)
}
gp1_alpha <- function(b) sqrt(exp(b)) - 1  # variance is mu * (1 + alpha)^2
fit_tmb <- function(y, family, zi = TRUE, dispersion = exp, ...) {
  d <- transform(dta, y = dta[[y]])
  if (grepl("truncated", family)) d <- d[d$y > 0, ]
  fit <- glmmTMB(y ~ x1 + x2, ziformula = if (zi) ~x1 else ~0, data = d,
                 family = family, ...)
  tmb(fit, dispersion)
}
res$zip_logit <- out(fit_tmb("y_zip", "poisson"))

# Predictions of the zero-inflated models and their delta method standard
# errors, of the first rows, from glmmTMB
predict_tmb <- function(y, family) {
  fit <- glmmTMB(y ~ x1 + x2, ziformula = ~x1, family = family,
                 data = transform(dta, y = dta[[y]]),
                 control = glmmTMBControl(optCtrl = list(
                   rel.tol = 1e-14, x.tol = 1e-14, iter.max = 1000)))
  r <- lapply(c("mean" = "response", "mean-main" = "conditional",
                "prob-main" = "zprob", "linear" = "link"), function(type) {
    p <- predict(fit, newdata = dta[1:3, ], type = type, se.fit = TRUE)
    list(predicted = unname(p$fit), se = unname(p$se.fit))
  })
  # zprob is the probability of inflation
  r[["prob-main"]]$predicted <- 1 - r[["prob-main"]]$predicted
  avg <- avg_predictions(fit, type = "response", re.form = NA,
                         numderiv = "richardson")
  r$mean_average <- list(predicted = avg$estimate, se = avg$std.error)
  # not available in glmmTMB: closed forms, and a numerical delta method with
  # the covariance matrix of glmmTMB
  est <- tmb(fit, gp1_alpha)
  parts <- function(par) {
    zi <- plogis(drop(z[1:3, ] %*% par[1:2]))
    mu <- exp(drop(x[1:3, ] %*% par[3:5]))
    # P(y = 0) and variance / mean of the generalized Poisson are
    # exp(-mu / (1 + alpha)) and (1 + alpha)^2, alpha is 0 for Poisson
    alpha <- if (length(par) == 6) par[6] else 0
    list("prob-zero" = zi + (1 - zi) * exp(-mu / (1 + alpha)),
         "mean-nonzero" = mu / (1 - exp(-mu / (1 + alpha))),
         "var" = (1 - zi) * mu * ((1 + alpha)^2 + zi * mu))
  }
  for (type in c("prob-zero", "mean-nonzero", "var")) {
    fun <- function(par) parts(par)[[type]]
    jac <- jacobian(fun, est$params)
    r[[type]] <- list(predicted = fun(est$params),
                      se = sqrt(diag(jac %*% est$cov %*% t(jac))))
  }
  r
}
res$zip_predict <- predict_tmb("y_zip", "poisson")
res$zigp1_predict <- predict_tmb("y_zigp1", "genpois")
res$zinb1_logit <- out(fit_tmb("y_zinb1", "nbinom1"))
res$zinb2_logit <- out(fit_tmb("y_zinb2", "nbinom2", dispersion = function(b) exp(-b)))
res$zigp1_logit <- out(fit_tmb("y_zigp1", "genpois", dispersion = gp1_alpha))
res$trunc_nb1 <- out(fit_tmb("y_nb1", "truncated_nbinom1", FALSE))
res$trunc_gp1 <- out(fit_tmb("y_gp1", "truncated_genpois", FALSE, gp1_alpha))
res$gp1_under <- out(fit_tmb("y_under", "genpois", FALSE, gp1_alpha))
# geometric: negative binomial with theta fixed at 1
res$geometric <- out(fit_tmb("y_nb2", "nbinom2", FALSE, start = list(betadisp = 0),
                             map = list(betadisp = factor(NA))))

# pscl
# ----
zinb <- zeroinfl(y_zinb2 ~ x1 + x2 | x1, data = dta, dist = "negbin",
                 link = "probit", reltol = 1e-15)
# theta = 1 / alpha and log(theta) = -log(alpha): se(alpha) = alpha * se(log(theta))
res$zinb2_probit <- list(
  params = unname(c(coef(zinb, "zero"), coef(zinb, "count"), 1 / zinb$theta)),
  bse = c(unname(sqrt(diag(vcov(zinb)))[c(4:5, 1:3)]),
          zinb$SE.logtheta / zinb$theta), llf = zinb$loglik)
for (dist in c("poisson", "negbin")) for (zdist in c("poisson", "negbin")) {
  fit <- hurdle(y_hurdle ~ x1 + x2, data = dta, dist = dist, zero.dist = zdist,
                reltol = 1e-15)
  null <- hurdle(y_hurdle ~ 1, data = dta, dist = dist, zero.dist = "poisson")
  count <- unname(coef(fit, "count"))
  zero <- unname(coef(fit, "zero"))
  se <- unname(sqrt(diag(vcov(fit))))
  bse_count <- se[1:3]
  bse_zero <- se[4:6]
  if (dist == "negbin") {
    count <- c(count, 1 / fit$theta[["count"]])
    bse_count <- c(bse_count, fit$SE.logtheta[["count"]] / fit$theta[["count"]])
  }
  if (zdist == "negbin") {
    zero <- c(zero, 1 / fit$theta[["zero"]])
    bse_zero <- c(bse_zero, fit$SE.logtheta[["zero"]] / fit$theta[["zero"]])
  }
  res[[paste("hurdle", dist, zdist, sep = "_")]] <- list(
    params = c(zero, count), bse = c(bse_zero, bse_count), llf = fit$loglik,
    llnull = null$loglik, aic = AIC(fit), bic = BIC(fit),
    resid_pearson = unname(residuals(fit, type = "pearson"))[1:10])
  if (dist == "poisson" && zdist == "poisson") {
    # Delta method standard errors, of the first rows and of the average. The
    # covariance of theta is not in vcov(fit), so this is only for Poisson.
    pred <- function(type, fun, ...) {
      p <- fun(fit, type = type, vcov = TRUE, numderiv = "richardson", ...)
      list(predicted = p$estimate, se = p$std.error)
    }
    rows <- dta[1:3, ]
    res$hurdle_predict <- list(
      "mean" = pred("response", predictions, newdata = rows),
      "mean-main" = pred("count", predictions, newdata = rows),
      "mean_average" = pred("response", avg_predictions))
  }
}

# Maximum likelihood with the probability functions of stats and VGAM
# -------------------------------------------------------------------
# for the parametrizations that no package fits
dnbp <- function(p) function(y, mu, alpha) {
  dnbinom(y, mu = mu, size = mu^(2 - p) / alpha, log = TRUE)
}
dgpp <- function(p) function(y, mu, alpha) {
  # VGAM::dgenpois2 has variance mu * (1 + disppar * mu)^2
  VGAM::dgenpois2(y, meanpar = mu, disppar = alpha * mu^(p - 2), log = TRUE)
}
ml <- function(nll, start) {
  opt <- optim(start, nll, method = "BFGS",
               control = list(maxit = 1000, reltol = 1e-14))
  par <- opt$par
  for (i in 1:3) par <- par - solve(hessian(nll, par), grad(nll, par))
  list(params = par, cov = solve(hessian(nll, par)), llf = -nll(par))
}
zi_nll <- function(y, dens, linkinv) function(par) {
  if (par[6] <= 0) return(1e10)
  prob <- linkinv(drop(z %*% par[1:2]))
  d <- dens(y, exp(drop(x %*% par[3:5])), par[6])
  -sum(ifelse(y == 0, log(prob + (1 - prob) * exp(d)), log1p(-prob) + d))
}
trunc_nll <- function(y, dens, trunc) {
  keep <- y > trunc
  function(par) {
    if (par[4] <= 0) return(1e10)
    mu <- exp(drop(x[keep, ] %*% par[1:3]))
    below <- sapply(0:trunc, function(k) exp(dens(rep(k, sum(keep)), mu, par[4])))
    -sum(dens(y[keep], mu, par[4]) - log1p(-rowSums(as.matrix(below))))
  }
}
start_zi <- c(-0.7, 0.4, 1, 0.4, -0.5, 0.4)
res$zinb1_probit <- out(ml(zi_nll(dta$y_zinb1, dnbp(1), pnorm), start_zi))
res$zinb1.5_logit <- out(ml(zi_nll(dta$y_zinb2, dnbp(1.5), plogis), start_zi))
res$zigp1_probit <- out(ml(zi_nll(dta$y_zigp1, dgpp(1), pnorm), start_zi))
start_zi[6] <- 0.15
res$zigp2_logit <- out(ml(zi_nll(dta$y_zigp2, dgpp(2), plogis), start_zi))
res$zigp2_probit <- out(ml(zi_nll(dta$y_zigp2, dgpp(2), pnorm), start_zi))
start <- c(1, 0.4, -0.5, 0.4)
res$trunc_nb1.5 <- out(ml(trunc_nll(dta$y_nb1, dnbp(1.5), 0), start))
res$trunc1_nb1 <- out(ml(trunc_nll(dta$y_nb1, dnbp(1), 1), start))
res$trunc1_gp1 <- out(ml(trunc_nll(dta$y_gp1, dgpp(1), 1), start))
start[4] <- 0.15
res$trunc_gp2 <- out(ml(trunc_nll(dta$y_gp2, dgpp(2), 0), start))
res$trunc1_gp2 <- out(ml(trunc_nll(dta$y_gp2, dgpp(2), 1), start))
gp_nll <- function(y, dens) function(par) {
  if (par[4] <= 0) return(1e10)
  -sum(dens(y, exp(drop(x %*% par[1:3])), par[4]))
}
res$gp1.5 <- out(ml(gp_nll(dta$y_gp2, dgpp(1.5)), start))

# Influence: estimates without observation i, by one Newton step
# --------------------------------------------------------------
# d_params is H^{-1} s, with s the score without observation i. H is the
# Hessian of the full sample in full, and that without observation i in
# deleted, the definition of dfbeta in the package glmtoolbox.
zip_obj <- function(w) {
  glmmTMB(y_zip ~ x1 + x2, ziformula = ~x1, data = transform(dta, w = w),
          family = poisson, weights = w, doFit = TRUE)$obj
}
par <- fit_tmb("y_zip", "poisson")$par
ones <- rep(1, nrow(dta))
he <- zip_obj(ones)$he(par)
ix <- c(4, 5, 1, 2, 3)  # the inflation parameters first
steps <- lapply(1:6, function(i) {
  obj <- zip_obj(replace(ones, i, 0))
  s <- drop(obj$gr(par))
  list(full = solve(he, s)[ix], deleted = solve(obj$he(par), s)[ix])
})
res$influence <- list(
  zip = unname(do.call(rbind, lapply(steps, `[[`, "full"))),
  zip_deleted = unname(do.call(rbind, lapply(steps, `[[`, "deleted"))))
one_step <- function(y, dens, start) {
  par <- ml(gp_nll(y, dens), start)$params
  he <- hessian(gp_nll(y, dens), par)
  contribution <- function(i) function(par) {
    -dens(y[i], exp(sum(x[i, ] * par[1:3])), par[4])
  }
  t(sapply(1:6, function(i) -solve(he, grad(contribution(i), par))))
}
res$influence$nb2 <- one_step(dta$y_nb2, dnbp(2), start)
res$influence$nb1 <- one_step(dta$y_nb1, dnbp(1), start)
res$influence$gp1 <- one_step(dta$y_gp1, dgpp(1), start)
res$influence$gp2 <- one_step(dta$y_gp2, dgpp(2), start)

# Diagnostics of the Poisson model for zero-inflated data
# -------------------------------------------------------
# DCluster 0.2-10 depends on spdep. DeanB only needs stats, so that its file
# R/dean_test.R can also be sourced before this script is run.
if (!exists("DeanB")) library(DCluster)
fit <- glm(y_zip ~ x1 + x2, poisson, dta,
           control = glm.control(epsilon = 1e-15, maxit = 100))
dean_b <- DeanB(fit, alternative = "two.sided")
# The score for nb1 is that of the generalized Poisson distribution at
# lambda = 0, 2 is the derivative of log(sigma) = -2 log(1 - lambda). The
# variance of the score is 2 for each observation.
obj <- glmmTMB(y_zip ~ x1 + x2, dta, genpois)$obj
dean_c <- -2 * obj$gr(c(coef(fit), 0))[4] / sqrt(2 * nrow(dta))
# Test of He et al. (2019): observed minus expected number of zeros. The
# variance is reduced by that of the expected number (marginaleffects).
p0 <- exp(-fitted(fit))
expected <- predictions(
  fit, type = "response", numderiv = "richardson",
  hypothesis = function(x) data.frame(term = "p0", estimate = sum(exp(-x$estimate))))
zeros <- (sum(dta$y_zip == 0) - sum(p0)) /
  sqrt(sum(p0 * (1 - p0)) - expected$std.error^2)
constant <- vcdExtra::zero.test(dta$y_zip)
res$diagnostic <- list(
  dean_b = unname(dean_b$statistic), dean_b_pvalue = unname(dean_b$p.value),
  dean_c = dean_c, zeros = zeros, zero_test = constant$statistic,
  zero_test_pvalue = constant$prob)

write_json(res, "results_count_r.json", digits = NA, auto_unbox = TRUE,
           pretty = TRUE)
