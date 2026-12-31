# Reference values for the results methods of the discrete models: get_margeff,
# get_prediction, score_test, info_criteria, fit_constrained, get_influence
#
# Run in this directory: Rscript generate_results_discrete.R
# Reads results_discrete_data.csv and writes results_discrete_r.json.
# With the argument "data" the (simulated) data are written first.
#
# Created with R 4.6.2, marginaleffects 1.0.0, glmmTMB 1.1.14, nnet 7.3.21,
# sandwich 3.1.3, survival 3.8.12, glmtoolbox 0.1.12,
# VGAM 1.1.14, numDeriv 2016.8.1.1, jsonlite 2.1.0
library(glmmTMB)
library(marginaleffects)
library(nnet)
library(survival)
library(sandwich)
library(numDeriv)
library(jsonlite)

if ("data" %in% commandArgs(trailingOnly = TRUE)) {
  set.seed(20261231)
  n <- 250
  x1 <- round(rnorm(n, 0.5), 3)
  x2 <- rbinom(n, 1, 0.4)
  x3 <- rpois(n, 1.5)
  lp <- -0.5 + 0.6 * x1 - 0.7 * x2 + 0.2 * x3
  p <- cbind(1, exp(lp), exp(-lp / 2 + 0.3 * x2))
  dta <- data.frame(
    x1, x2, x3, y_bin = rbinom(n, 1, plogis(lp)),
    y_cat = apply(p, 1, function(pr) sample(0:2, 1, prob = pr)),
    y_count = rnbinom(n, mu = exp(0.8 + 0.5 * lp), size = 2))
  write.csv(dta, "results_discrete_data.csv", row.names = FALSE)
}
dta <- read.csv("results_discrete_data.csv")
n <- nrow(dta)
f_bin <- y_bin ~ x1 + x2 + x3
f_count <- y_count ~ x1 + x2 + x3
xvars <- c("x1", "x2", "x3")
res <- list()
eps <- glm.control(epsilon = 1e-15, maxit = 100)
tight <- glmmTMBControl(optCtrl = list(rel.tol = 1e-15, x.tol = 1e-15,
                                       iter.max = 1000, eval.max = 1000))
# glmmTMB uses the observed information, as statsmodels does. It differs from
# the expected information of glm for the probit and negative binomial models.
fits <- list(
  logit = glm(f_bin, binomial, dta, control = eps),
  probit = glmmTMB(f_bin, dta, binomial("probit"), control = tight),
  poisson = glm(f_count, poisson, dta, control = eps),
  nb2 = glmmTMB(f_count, dta, nbinom2, control = tight),
  nb1 = glmmTMB(f_count, dta, nbinom1, control = tight),
  gp1 = glmmTMB(f_count, dta, genpois, control = tight),
  mnlogit = multinom(y_cat ~ x1 + x2 + x3, dta, reltol = 1e-15, abstol = 0,
                     maxit = 1000, trace = FALSE))

# Predicted means, the first five observations and averages
# ---------------------------------------------------------
wts <- dta$x3 + 1
res$predict <- lapply(fits[names(fits) != "mnlogit"], function(fit) {
  p <- predict(fit, newdata = dta[1:5, ], type = "response", se.fit = TRUE)
  l <- predict(fit, newdata = dta[1:5, ], type = "link", se.fit = TRUE)
  args <- list(fit, type = "response", numderiv = "richardson")
  if (inherits(fit, "glmmTMB")) args$re.form <- NA
  avg <- do.call(avg_predictions, args)
  wavg <- do.call(avg_predictions, c(args, list(wts = wts)))
  list(mean = list(predicted = unname(p$fit), se = unname(p$se.fit)),
       linear = list(predicted = unname(l$fit), se = unname(l$se.fit)),
       average = list(predicted = avg$estimate, se = avg$std.error),
       weighted = list(predicted = wavg$estimate, se = wavg$std.error))
})

# Score tests of the exclusion of x2 and x3
# -----------------------------------------
rao <- function(formula, family) {
  full <- glm(formula, family, dta, control = eps)
  null <- update(full, . ~ x1)
  a <- anova(null, full, test = "Rao")
  list(statistic = a$Rao[2], pvalue = a[["Pr(>Chi)"]][2])
}
res$score_test <- list(logit = rao(f_bin, binomial), poisson = rao(f_count, poisson))
# The multinomial logit is the Poisson model with an effect for each
# observation, for the indicators of the categories. It starts at the solution.
long <- data.frame(id = factor(rep(seq_len(n), 3)), cat = rep(0:2, each = n),
                   dta[rep(seq_len(n), 3), xvars])
long$y <- as.integer(long$cat == rep(dta$y_cat, 3))
long <- transform(long, one1 = 1 * (cat == 1), one2 = 1 * (cat == 2))
start <- c(fitted(update(fits$mnlogit, . ~ x1)))
null <- glm(y ~ id + one1 + one2 + one1:x1 + one2:x1, poisson, long,
            mustart = start, control = eps)
start <- c(fitted(fits$mnlogit))
full <- update(null, . ~ . + one1:x2 + one2:x2 + one1:x3 + one2:x3)
a <- anova(null, full, test = "Rao")
res$score_test$mnlogit <- list(statistic = a$Rao[2], pvalue = a[["Pr(>Chi)"]][2])
# score and observed information of the full model at the restricted estimates
lm_test <- function(g, h, df) {
  stat <- drop(g %*% solve(h, g))
  list(statistic = stat, pvalue = pchisq(stat, df, lower.tail = FALSE))
}
rao_tmb <- function(full, null, family) {
  full <- glmmTMB(full, dta, family, control = tight)$obj
  null <- glmmTMB(null, dta, family, control = tight)
  par <- null$fit$par
  for (i in 1:3) par <- par - solve(null$obj$he(par), drop(null$obj$gr(par)))
  par <- append(par, c(0, 0), 2)
  lm_test(drop(full$gr(par)), full$he(par), 2)
}
null_bin <- y_bin ~ x1
null_count <- y_count ~ x1
res$score_test$probit <- rao_tmb(f_bin, null_bin, binomial("probit"))
res$score_test$nb2 <- rao_tmb(f_count, null_count, nbinom2)
res$score_test$nb1 <- rao_tmb(f_count, null_count, nbinom1)
res$score_test$gp1 <- rao_tmb(f_count, null_count, genpois)
# The dispersion alpha = a0 + a1 * x3, null hypothesis a1 = 0. glmmTMB models
# log(alpha), the observed information depends on this choice.
rao_dispersion <- function(dens, start) {
  xx <- cbind(1, dta$x1)
  nll <- function(b) {
    alpha <- b[3] + if (length(b) == 4) b[4] * dta$x3 else 0
    if (any(alpha <= 0)) return(1e10)
    -sum(dens(dta$y_count, exp(drop(xx %*% b[1:2])), alpha))
  }
  par <- optim(start, nll, method = "BFGS")$par
  for (i in 1:4) par <- par - solve(hessian(nll, par), grad(nll, par))
  par <- c(par, 0)
  lm_test(grad(nll, par), hessian(nll, par), 1)
}
res$score_test$nb2_dispersion <- rao_dispersion(
  function(y, mu, alpha) dnbinom(y, mu = mu, size = 1 / alpha, log = TRUE),
  c(0.6, 0.2, 0.6))
res$score_test$gp2_dispersion <- rao_dispersion(
  function(y, mu, alpha) VGAM::dgenpois2(y, mu, alpha, log = TRUE),
  c(0.6, 0.2, 0.2))
# generalized (robust) score test of GEE with one observation per cluster
library(glmtoolbox)
rao_gee <- function(formula, family) {
  d <- cbind(dta, id = seq_len(n))
  full <- glmgee(formula, id = id, family = family, corstr = "independence",
                 data = d, toler = 1e-12)
  null <- glmgee(update(formula, . ~ x1), id = id, family = family,
                 corstr = "independence", data = d, toler = 1e-12)
  a <- anova(null, full, test = "score", verbose = FALSE)
  list(statistic = a[1, 1], pvalue = a[1, 3])
}
res$score_test$logit_hc0 <- rao_gee(f_bin, binomial())
res$score_test$poisson_hc0 <- rao_gee(f_count, poisson())

# Information criteria for misspecified models
# --------------------------------------------
# TIC of Takeuchi, and GBIC and GBIC_p, equations (20) and (23) of Lv and Liu
# (2014, JRSS B 76), with H = A^{-1} B from sandwich
res$info_criteria <- lapply(fits[c("logit", "poisson")], function(fit) {
  h <- bread(fit) %*% meat(fit)
  llf <- as.numeric(logLik(fit))
  gbic <- -2 * llf + length(coef(fit)) * log(n) - log(det(h))
  list(aic = AIC(fit), bic = BIC(fit), tic = -2 * llf + 2 * sum(diag(h)),
       gbic = gbic, gbicp = gbic + sum(diag(h)))
})

# Estimates with the constraints b1 + b2 = 0.2 and b3 = 0.1
# ---------------------------------------------------------
# substituting b2 = 0.2 - b1 gives an offset
con <- transform(dta, z = x1 - x2, o = 0.2 * x2 + 0.1 * x3)
jac <- rbind(c(1, 0), c(0, 1), c(0, -1), c(0, 0))
constrained <- function(formula, family) {
  fit <- glmmTMB(formula, con, family, offset = o, control = tight)
  b <- fixef(fit)$cond
  list(params = unname(drop(jac %*% b)) + c(0, 0, 0.2, 0.1),
       cov = unname(jac %*% vcov(fit)$cond %*% t(jac)),
       llf = as.numeric(logLik(fit)))
}
res$constrained <- list(probit = constrained(y_bin ~ z, binomial("probit")),
                        logit = constrained(y_bin ~ z, binomial))
# Multinomial logit as a conditional logit with the categories as
# alternatives; the coefficients of x1 are equal, those of x3 are zero
alt <- transform(long, x1both = x1 * (cat != 0),
                 x21 = x2 * (cat == 1), x22 = x2 * (cat == 2))
fit <- clogit(y ~ one1 + x1both + x21 + one2 + x22 + strata(id), alt,
              control = coxph.control(eps = 1e-14, toler.chol = 1e-15,
                                      iter.max = 50))
b <- unname(coef(fit))
jac <- matrix(0, 8, 5)
jac[cbind(c(1, 2, 3, 5, 6, 7), c(1, 2, 3, 4, 2, 5))] <- 1
res$constrained$mnlogit <- list(
  params = drop(jac %*% b), cov = jac %*% unname(vcov(fit)) %*% t(jac),
  llf = fit$loglik[2])

# Influence measures of glm, first 10 observations
# ------------------------------------------------
res$influence <- lapply(list(
  logit = fits$logit, poisson = fits$poisson,
  probit = glm(f_bin, binomial("probit"), dta, control = eps)), function(fit) {
  list(hat = unname(hatvalues(fit)[1:10]), cooks = unname(cooks.distance(fit)[1:10]),
       # deletion with one step from the full sample estimates
       dfbeta = unname(dfbeta(fit)[1:10, ]),
       resid_studentized = unname(rstandard(fit, type = "pearson")[1:10]),
       bse = unname(sqrt(diag(vcov(fit)))))
})

# Marginal effects
# ----------------
at <- function(fun) as.data.frame(lapply(dta[xvars], fun))
points <- list(mean = at(mean), median = at(median), zero = at(function(x) 0))
# slopes() takes discrete changes for a binary variable, x2 is left out
continuous <- c("x1", "x3")
# the order is x1, x3 for the first category, then for the second, ...
tidy <- function(m) {
  m <- as.data.frame(m)
  group <- if (is.null(m$group)) rep(0, nrow(m)) else as.numeric(m$group)
  m <- m[order(group, m$term), ]
  list(margeff = m$estimate, se = m$std.error)
}
res$margins <- lapply(names(fits), function(name) {
  fit <- fits[[name]]
  type <- if (name == "mnlogit") "probs" else "response"
  if (inherits(fit, "glmmTMB")) {
    args <- list(fit, type = type, re.form = NA)
  } else {
    args <- list(fit, type = type)
  }
  args$numderiv <- "richardson"
  r <- list()
  for (m in c("dydx", "eyex", "dyex", "eydx")) {
    r[[paste0("overall_", m)]] <- tidy(do.call(
      avg_slopes, c(args, list(variables = continuous, slope = m, eps = 1e-3))))
    for (p in names(points)) {
      # elasticities are zero at zero
      if (p == "zero" && m %in% c("eyex", "dyex")) next
      r[[paste(p, m, sep = "_")]] <- tidy(do.call(
        slopes, c(args, list(variables = continuous, slope = m, eps = 1e-3,
                             newdata = points[[p]]))))
    }
  }
  # dummy = TRUE and count = TRUE: discrete changes, 0 to 1 for the dummy x2
  # and x - 1 to x + 1, divided by two, for the count x3
  step <- list(dydx = list(function(hi, lo) mean(hi - lo),
                           function(hi, lo) mean(hi - lo) / 2),
               eydx = list(function(hi, lo) mean(log(hi) - log(lo)),
                           function(hi, lo) mean(log(hi) - log(lo)) / 2))
  for (m in names(step)) {
    d <- do.call(avg_comparisons, c(args, list(
      variables = list(x2 = 0:1), comparison = step[[m]][[1]])))
    k <- do.call(avg_comparisons, c(args, list(
      variables = list(x3 = function(x) data.frame(lo = x - 1, hi = x + 1)),
      comparison = step[[m]][[2]])))
    r[[paste0("dummy_", m)]] <- tidy(d)
    r[[paste0("count_", m)]] <- tidy(k)
  }
  if (inherits(fit, "glm")) {
    r$hc0_dydx <- tidy(do.call(avg_slopes, c(args, list(
      variables = continuous, eps = 1e-3, vcov = sandwich(fit)))))
  }
  r
})
names(res$margins) <- names(fits)

write_json(res, "results_discrete_r.json", digits = NA, auto_unbox = TRUE,
           pretty = TRUE)
