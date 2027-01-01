# Reference values for post-estimation results of GLM in test_glm.py,
# written to glm_extra_r.csv and glm_influence_r.csv.
# R 4.6.2, sandwich 3.1.3, marginaleffects 1.0.0, statmod 1.5.3, mmmgee 1.20,
# glmnet 5.0, MuMIn 1.48.19, DescTools 0.99.60, tweedie 3.3.2,
# MASS 7.3.66.
# Run from this directory, after generate_results_glm_grid.R:
#   Rscript generate_results_glm_extra.R
suppressMessages({
  library(sandwich); library(marginaleffects); library(statmod); library(mmmgee)
  library(glmnet); library(MuMIn); library(DescTools); library(tweedie); library(MASS)
})
dat <- read.csv("glm_grid_data.csv")
dat$z1 <- dat$x1^2; dat$z2 <- dat$x1 * dat$x2; dat$id <- seq_len(nrow(dat))
expanded <- dat[rep(seq_len(nrow(dat)), dat$fw), ]
ctl <- glm.control(epsilon = 1e-14, maxit = 500)
nb <- function(link) eval(bquote(negative.binomial(1 / 0.6, link = .(link))))
fams <- list(
  gaussian_log = list("gaussian", gaussian("log")), gamma_log = list("gamma", Gamma("log")),
  invgauss_log = list("invgauss", inverse.gaussian("log")),
  poisson_log = list("poisson", poisson()), negbin_log = list("negbin", nb("log")),
  binomial_logit = list("cbind(binomial, trials - binomial)", binomial()),
  binomial_cloglog = list("cbind(binomial, trials - binomial)", binomial("cloglog")),
  binomial_cauchit = list("cbind(binomial, trials - binomial)", binomial("cauchit")),
  tweedie1.5_log = list("tweedie", statmod::tweedie(1.5, 0)),
  tweedie2.5_log = list("gamma", statmod::tweedie(2.5, 0)))
fixed <- c("poisson_log", "negbin_log", "binomial_logit", "binomial_cloglog", "binomial_cauchit")
fit <- function(case, weights = "none", rhs = "x1 + x2") {
  d <- if (weights == "freq") expanded else dat
  d$w <- if (weights == "var") d$vw else 1
  fml <- as.formula(paste(fams[[case]][[1]], "~", rhs))
  # binomial with prior weights that are not counts warns
  suppressWarnings(eval(bquote(glm(.(fml), family = fams[[.(case)]][[2]], data = d,
                                   weights = w, control = ctl))))
}
disp <- function(f, case) if (case %in% fixed) 1 else summary(f)$dispersion
rows <- list()
add <- function(stat, case, weights, v)
  rows[[length(rows) + 1]] <<- c(stat, case, weights, sprintf("%.12g", c(v, rep(NA, 6 - length(v)))))
se <- function(v) sqrt(diag(v))

# HAC and panel HAC, expected information bread, no small sample correction
for (case in c("gamma_log", "poisson_log", "binomial_cloglog")) {
  f <- fit(case)
  add("hac", case, "none", se(NeweyWest(f, lag = 3, prewhite = FALSE, adjust = FALSE)))
  pl <- function(agg) se(vcovPL(f, cluster = dat$unit, order.by = dat$time, lag = 2,
                                aggregate = agg, adjust = FALSE))
  add("hac_panel", case, "none", pl(FALSE))
  add("hac_groupsum", case, "none", pl(TRUE))
}

# t inference and deviance scale
for (case in c("gamma_log", "invgauss_log", "tweedie1.5_log")) {
  f <- fit(case); tab <- coef(summary(f))
  add("pvalues_t", case, "none", tab[, 4])
  q <- qt(0.975, f$df.residual)
  add("conf_int_t", case, "none", c(tab[, 1] - q * tab[, 2], tab[, 1] + q * tab[, 2]))
  add("bse_dev", case, "none", se(vcov(summary(f, dispersion = deviance(f) / f$df.residual))))
}

# information criteria and pseudo R-squared. R uses deviance / n as scale of
# each model, and counts the scale as a parameter
for (case in c("poisson_log", "negbin_log", "binomial_logit", "gaussian_log", "gamma_log", "invgauss_log"))
  for (w in c("none", "freq")) {
    f <- fit(case, w)
    n <- length(f$y); f0 <- fit(case, w, "1")
    cs <- 1 - exp(2 / n * (as.numeric(logLik(f0)) - as.numeric(logLik(f))))
    # PseudoR2 does not refit the null model of a two-column binomial response
    if (w == "none" && case != "binomial_logit")
      stopifnot(all.equal(cs, unname(PseudoR2(f, "CoxSnell"))))
    add("prsq", case, w, c(cs, 1 - as.numeric(logLik(f)) / as.numeric(logLik(f0))))
  }
for (case in c("poisson_log", "negbin_log")) {
  f <- fit(case)
  add("qaic", case, "none", QAIC(f, chat = 1.7))
}
f <- fit("tweedie1.5_log")
add("aic_tweedie", "tweedie1.5_log", "none", tweedie_AIC(f))
add("llf_eql", "tweedie1.5_log", "none", sum(log(dtweedie_saddle(f$y, power = 1.5,
    mu = fitted(f), phi = summary(f)$dispersion, eps = 0))))

# Anscombe residuals of the first observations from their definition, the
# integral of V(t)^(-1/3) from mu to y divided by V(mu)^(1/6)
varfun <- list(negbin_log = function(t) t + 0.6 * t^2, tweedie1.5_log = function(t) t^1.5,
               tweedie2.5_log = function(t) t^2.5)
for (case in names(varfun)) {
  f <- fit(case); v <- varfun[[case]]
  add("anscombe", case, "none", sapply(1:6, function(i)
    integrate(function(t) v(t)^(-1/3), fitted(f)[i], f$y[i], rel.tol = 1e-11)$value /
      v(fitted(f)[i])^(1/6)))
}

# marginal effects. vcov of the negative.binomial family has an estimated
# dispersion, so the covariance is given
for (case in setdiff(names(fams), c("binomial_logit", "gaussian_log", "tweedie2.5_log")))
  for (s in c("dydx", "eyex")) {
    f <- fit(case)
    m <- avg_slopes(f, slope = s, numderiv = list("richardson"),
                    vcov = vcov(summary(f, dispersion = disp(f, case))))
    add(paste0("margeff_", s), case, "none", c(m$estimate, m$std.error))
  }
for (case in c("poisson_log", "gamma_log")) {
  f <- fit(case, "freq")
  m <- avg_slopes(f, newdata = expanded, numderiv = list("richardson"))
  add("margeff_dydx", case, "freq", c(m$estimate, m$std.error))
}

# predicted means at new rows with an offset, and the weighted average of the
# predicted means of the sample with weights vw
new <- data.frame(x1 = c(-0.5, 0, 0.8), x2 = c(0.1, 0.9, 0.4), off = c(0.1, -0.2, 0.3))
pred_fits <- list(
  gamma_log = glm(gamma ~ x1 + x2 + offset(off), Gamma("log"), dat, weights = vw, control = ctl),
  gamma_inverse = glm(gamma ~ x1 + x2 + offset(off), Gamma(), dat, weights = vw, control = ctl),
  binomial_cloglog = suppressWarnings(glm(
    cbind(binomial, trials - binomial) ~ x1 + x2 + offset(off), binomial("cloglog"), dat,
    weights = vw, control = ctl)))
for (case in names(pred_fits)) {
  f <- pred_fits[[case]]
  p <- predict(f, new, type = "response", se.fit = TRUE)
  add("predict", case, "var_offset", c(p$fit, p$se.fit))
  m <- avg_predictions(f, type = "response", wts = dat$vw, newdata = dat,
                       numderiv = list("richardson"))
  add("predict_average", case, "var_offset", c(m$estimate, m$std.error))
}

# score tests of two omitted variables at the dispersion of the restricted model
for (case in c("gaussian_log", "gamma_log", "poisson_log", "binomial_cloglog"))
  for (w in c("none", "freq", "var")) {
    f <- fit(case, w); fu <- fit(case, w, "x1 + x2 + z1 + z2"); phi <- disp(f, case)
    d <- if (w == "freq") expanded else dat
    # the Rao column of anova is not divided by the dispersion, its p-value is
    rao <- anova(f, fu, test = "Rao", dispersion = phi)
    add("score_joint", case, w, c(rao$Rao[2] / phi, rao$`Pr(>Chi)`[2]))
    add("score_separate", case, w, glm.scoretest(f, cbind(d$z1, d$z2), dispersion = phi))
  }
# observed information from the symbolic second derivative of the log-likelihood
# with respect to the linear predictor
X <- as.matrix(cbind(1, dat[c("x1", "x2", "z1", "z2")]))
ll <- list(
  gamma_log = quote(-gamma / exp(eta) - eta),
  binomial_cloglog = quote(binomial * log(1 - exp(-exp(eta))) - (trials - binomial) * exp(eta)))
for (case in names(ll)) {
  f <- fit(case); d <- cbind(dat, eta = predict(f)); phi <- disp(f, case)
  u <- crossprod(X, eval(D(ll[[case]], "eta"), d)) / phi
  oim <- crossprod(X, -eval(D(D(ll[[case]], "eta"), "eta"), d) * X) / phi
  add("score_joint_oim", case, "none", t(u) %*% solve(oim, u))
}
# robust score test, uncentered outer product and expected information
for (case in c("poisson_log", "gamma_log")) {
  g <- geem2(reformulate(c("x1", "x2", "z1", "z2"), fams[[case]][[1]]), id = id, data = dat,
             family = fams[[case]][[2]], corstr = "independence", tol = 1e-13,
             conv.criterion = "difference", restriction = list(L = cbind(0, 0, 0, diag(2)), r = c(0, 0)))
  s <- mmmgee.test(g, L = list(cbind(0, 0, 0, diag(2))), r = list(c(0, 0)), statistic = "score",
                   type = "quadratic", biascorr = FALSE, asymptotic = TRUE)
  add("score_hc0", case, "none", unlist(s$test$global[1, c(1, 3)]))
}

# penalized fits: intercept not penalized, columns not standardized. With
# weights glmnet uses weights / sum(weights), so its lambda is the statsmodels
# alpha divided by the mean of var_weights
X <- as.matrix(dat[c("x1", "x2", "z1", "z2", "time")]); X[, "time"] <- X[, "time"] / 8
glmnet.control(epsnr = 1e-15, mxitnr = 500)
for (case in c("gamma_log", "invgauss_log", "negbin_log", "tweedie1.5_log")) {
  y <- dat[[fams[[case]][[1]]]]
  pen <- function(a, ...) as.numeric(as.matrix(coef(glmnet(X, y, family = fams[[case]][[2]],
    standardize = FALSE, lambda = c(0.05, 0.02, 0.01), alpha = a,
    control = list(thresh = 1e-15, maxit = 1e6, epsnr = 1e-15, mxitnr = 500), ...)))[, 3])
  add("enet_lasso", case, "none", pen(1))
  add("enet_half", case, "var_offset", pen(0.5, weights = dat$vw, offset = dat$off))
  add("enet_ridge", case, "none", pen(0))
}
# unpenalized fit of the variables that the lasso selects for gamma_log
f <- fit("gamma_log", "none", "x1 + z2")
add("refit", "gamma_log", "none", c(coef(f), se(vcov(f))))

out <- do.call(rbind, rows)
colnames(out) <- c("stat", "case", "weights", paste0("v", 0:5))
write.csv(out, "glm_extra_r.csv", row.names = FALSE, quote = FALSE)

# influence measures. dfbetas and dffits of R use the leave-one-out sigma
f <- fit("gamma_log", "var"); inf <- influence(f)
out <- cbind(dfbeta(f), dfbetas(f), dffits(f), inf$sigma, hatvalues(f), cooks.distance(f),
             rstandard(f, type = "pearson"))
colnames(out) <- c(paste0("dfbeta", 0:2), paste0("dfbetas", 0:2), "dffits", "sigma_i", "hat",
                   "cooks", "rstandard")
write.csv(apply(out, 2, function(x) sprintf("%.12g", x)), "glm_influence_r.csv",
          row.names = FALSE, quote = FALSE)
