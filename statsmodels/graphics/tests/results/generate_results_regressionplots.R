# Reference values for added_variable_resids and ceres_resids in
# ../test_regressionplots.py
# R 4.6.2, car 3.1.5, gee 4.13.30
# Run in this directory: Rscript generate_results_regressionplots.R
# Writes regressionplots_data.csv, added_variable_r.csv and ceres_r.csv. The
# focus variable is x1 everywhere.
options(digits = 15, contrasts = c("contr.treatment", "contr.poly"))
write <- function(x, name) {
  write.csv(format(x, digits = 15, trim = TRUE), name, row.names = FALSE, quote = FALSE)
}

set.seed(77120)
n <- 48
x1 <- round(rnorm(n), 6)
x2 <- round(0.5 * x1^2 + rnorm(n, sd = 0.7), 6)
x3 <- round(rnorm(n) - 0.4 * x1, 6)
eta <- 0.4 + 0.4 * x1 - 0.3 * x2 + 0.2 * x3
dta <- data.frame(
  x1, x2, x3,
  gaussian = round(eta + 0.3 * x1^2 + rnorm(n, sd = 0.5), 6),
  poisson = rpois(n, exp(eta)),
  gamma = round(rgamma(n, 4, 4 / exp(eta)), 6),
  trials = sample(1:9, n, replace = TRUE),
  weights = sample(1:5, n, replace = TRUE),
  group = rep(1:12, each = 4)
)
dta$success <- rbinom(n, dta$trials, pnorm(eta / 2))
write(dta, "regressionplots_data.csv")

control <- glm.control(epsilon = 1e-15, maxit = 100)
fit <- function(rhs, case) {
  form <- function(lhs) as.formula(paste(lhs, "~", rhs))
  switch(case,
    gaussian = glm(form("gaussian"), gaussian, dta, control = control),
    poisson = glm(form("poisson"), poisson, dta, control = control),
    poisson_freq = glm(form("poisson"), poisson, dta, weights = weights, control = control),
    gamma = glm(form("gamma"), Gamma("log"), dta, weights = weights, control = control),
    binomial = glm(form("cbind(success, trials - success)"), binomial("probit"),
                   dta, control = control)
  )
}

# Added variable plot: residuals of the model without x1, and residuals of the
# weighted regression of x1 on the other variables with the weights of the
# last IRLS step (they include the prior weights) or without these weights
others <- cbind(1, x2, x3)
added <- list()
for (case in c("poisson", "poisson_freq", "gamma", "binomial")) {
  reduced <- fit("x2 + x3", case)
  full <- fit("x1 + x2 + x3", case)
  added[[case]] <- data.frame(
    pearson = residuals(reduced, "pearson"),
    deviance = residuals(reduced, "deviance"),
    focus_weighted = lsfit(others, x1, wt = full$weights, intercept = FALSE)$residuals,
    focus = lsfit(others, x1, intercept = FALSE)$residuals
  )
}
# car::avPlot computes the same without prior weights. With prior weights it
# multiplies the IRLS weights by them once more, so it is not used for them.
pdf(NULL)
mod <- glm(poisson ~ x1 + x2 + x3, poisson, dta, control = control)
wang <- car::avPlot(mod, "x1", type = "Wang")
weisberg <- car::avPlot(mod, "x1", type = "Weisberg")
# car refits with the default convergence criterion of glm
stopifnot(all.equal(wang[, 1], unname(added$poisson$focus_weighted), tolerance = 1e-7),
          all.equal(weisberg[, 1], unname(added$poisson$focus), tolerance = 1e-7),
          all.equal(wang[, 2], unname(added$poisson$pearson), tolerance = 1e-7))
write(do.call(cbind, added), "added_variable_r.csv")

# CERES residuals: working residuals of the model with x1 replaced by the
# conditional means, plus the part of the fit due to the conditional means
ceres <- function(cond, case) {
  dta$cond <<- cond
  mod <- fit("x2 + x3 + cond", case)
  drop(residuals(mod, "working") + cond %*% coef(mod)[-(1:3)])
}
# conditional means of the default: lowess of the left singular vectors of the
# other variables
smooth <- function(f) {
  u <- svd(scale(cbind(x2, x3), scale = FALSE))$u
  apply(u, 2, function(v) lowess(x1, v, f = f, iter = 3, delta = 0)$y[rank(x1)])
}
given <- cbind(x1, x1^2)
out <- list()
for (case in c("gaussian", "poisson", "gamma", "binomial")) {
  out[[paste0(case, "_given")]] <- ceres(given, case)
  out[[paste0(case, "_066")]] <- ceres(smooth(0.66), case)
  out[[paste0(case, "_040")]] <- ceres(smooth(0.4), case)
}
# GEE with an exchangeable working correlation
x <- cbind(1, x2, x3, given)
invisible(capture.output(suppressMessages(
  mod <- gee::gee(dta$poisson ~ x - 1, id = dta$group, family = poisson,
                  corstr = "exchangeable", tol = 1e-12, maxiter = 200)
)))
mu <- exp(drop(x %*% coef(mod)))
out$gee_given <- (dta$poisson - mu) / mu + drop(given %*% coef(mod)[4:5])
# car::ceresPlot adds loess smooths of x2 and x3 to a model that keeps x1, and
# centers the partial residuals of x1: the conditional means are x1 and both
# smooths, up to a constant
for (v in c("x2", "x3")) out[[paste0("loess_", v)]] <- fitted(loess(dta[[v]] ~ x1))
trace(car:::ceresPlot.lm, exit = quote(car_resid <<- drop(partial.res)), print = FALSE,
      where = asNamespace("car"))
for (case in c("gaussian", "poisson")) {
  mod <- glm(as.formula(paste(case, "~ x1 + x2 + x3")), case, dta, control = control)
  car::ceresPlot(mod, "x1", smooth = FALSE)
  out[[paste0("car_", case)]] <- car_resid
}
write(as.data.frame(out), "ceres_r.csv")
