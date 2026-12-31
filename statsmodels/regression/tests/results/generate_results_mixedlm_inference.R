# Reference values for tests and profile likelihoods of MixedLM, crossed
# random effects, and penalized fits.
# Tests: statsmodels/regression/tests/test_lme_inference.py
#
# R 4.6.2, lme4 2.1-0, nlme 3.1-170, car 3.1-5, glmnet 5.0, blme 1.0-8,
# numDeriv 2016.8-1.1
# Run in this directory: Rscript generate_results_mixedlm_inference.R
# It writes penicillin.csv, mixedlm_penalized.csv and
# results_mixedlm_inference.csv.
library(lme4)
library(car)
library(glmnet)

out <- list()
add <- function(case, value)
  out[[length(out) + 1]] <<- data.frame(case = case, i = seq_along(c(value)),
                                        value = c(value))
ctrl <- lmerControl(optimizer = "bobyqa",
                    optCtrl = list(rhobeg = 0.2, rhoend = 1e-10, maxfun = 20000),
                    calc.derivs = FALSE)

# --- t, F and Wald tests: random intercept model for the dietox data.
# The random intercept model is a regression with exchangeable errors, for
# which nlme::gls has t and F tests with nobs - rank(X) degrees of freedom, as
# MixedLM. (lme4 has no p-values, lmerTest uses the smaller Satterthwaite or
# Kenward-Roger degrees of freedom.) Cu has the levels 1, 2, 3.
dietox <- read.csv("dietox.csv")
dietox$Cu <- factor(dietox$Cu)
dietox$Time2 <- dietox$Time^2 / 10
form <- Weight ~ Time + Time2 + Cu
fit <- nlme::gls(form, dietox, method = "REML",
                 correlation = nlme::corCompSymm(form = ~ 1 | Pig),
                 control = nlme::glsControl(tolerance = 1e-12, msTol = 1e-14))
tab <- summary(fit)$tTable
add("t_value", tab[, "t-value"])
add("t_pvalue", tab[, "p-value"])
# contrasts Cu3 - Cu2 and 10 Time + Time2, with intervals from the t
# distribution, and the joint F test of both Cu effects
L <- rbind(c(0, 0, 0, -1, 1), c(0, 10, 1, 0, 0))
for (j in 1:2) {
  a <- anova(fit, L = L[j, ])
  add(paste0("contrast_F_", j), c(a[["F-value"]], a[["p-value"]]))
}
a <- anova(fit, L = cbind(0, 0, 0, diag(2)))
add("cu_F", c(a[["F-value"]], a[["p-value"]], a[["numDF"]]))
# the 95% interval with half width se * qt(0.975, nobs - rank(X))
add("conf_int_t", tab[, "Value"] +
      outer(tab[, "Std.Error"], qt(c(0.025, 0.975), nrow(dietox) - 5)))
fit <- lmer(update(form, . ~ . + (1 | Pig)), dietox, control = ctrl)
a <- linearHypothesis(fit, cbind(0, 0, 0, diag(2)), test = "Chisq")
add("cu_chi2", c(a[2, "Chisq"], a[2, "Pr(>Chisq)"], a[2, "Df"]))
# (the rhs argument of linearHypothesis is ignored for lmer, so use strings)
a <- linearHypothesis(fit, c("Cu3 - Cu2 = 1", "10 * Time + Time2 = 60"),
                      test = "Chisq")
add("contrasts_chi2", c(a[2, "Chisq"], a[2, "Pr(>Chisq)"], a[2, "Df"]))
add("z_value", coef(summary(fit))[, "t value"])
add("conf_int_z", confint(fit, method = "Wald", parm = "beta_"))

# --- crossed random effects
write.csv(Penicillin, "penicillin.csv", row.names = FALSE, quote = FALSE)
for (reml in c(TRUE, FALSE)) {
  nm <- if (reml) "reml" else "ml"
  fit <- lmer(diameter ~ 1 + (1 | plate) + (1 | sample), Penicillin,
              REML = reml, control = ctrl)
  vc <- as.data.frame(VarCorr(fit))
  add(paste0("crossed_", nm),
      c(fixef(fit), sqrt(vcov(fit)[1, 1]), vc$vcov, c(logLik(fit))))
  re <- ranef(fit, condVar = TRUE)
  add(paste0("crossed_ranef_", nm), c(re$plate[, 1], re$sample[, 1]))
  # conditional covariance matrix of all random effects: plates, then samples
  cv <- as.matrix(lme4:::condVar(fit, scaled = TRUE))
  stopifnot(all.equal(diag(cv), c(attr(re$plate, "postVar"),
                                  attr(re$sample, "postVar")),
                      check.attributes = FALSE))
  add(paste0("crossed_condvar_", nm), cv[c(1, 2, 24, 25, 30), c(1, 2, 24, 25, 30)])
}
# nested: conditional variances of batch and cask effects
fit <- lmer(strength ~ 1 + (1 | sample) + (1 | batch), pastes, control = ctrl)
re <- ranef(fit, condVar = TRUE)
add("nested_condvar", c(attr(re$batch, "postVar")[1],
                        attr(re$sample, "postVar")[1]))

# --- penalized fixed effects with the variances of the unpenalized fit: lasso
# and ridge regression on the data whitened with the estimates of lme4
set.seed(2951)
xn <- paste0("x", 1:5)
d <- data.frame(g = rep(1:30, each = 5), matrix(rnorm(750), 150))
names(d)[-1] <- xn
d$y <- d$x1 + 0.6 * d$x3 - 0.3 * d$x5 + rep(rnorm(30), each = 5) + rnorm(150)
d <- round(d, 4)
write.csv(d, "mixedlm_penalized.csv", row.names = FALSE, quote = FALSE)
for (reml in c(TRUE, FALSE)) {
  nm <- if (reml) "reml" else "ml"
  fit <- lmer(y ~ 0 + x1 + x2 + x3 + x4 + x5 + (1 | g), d, REML = reml,
              control = ctrl)
  s2 <- sigma(fit)^2
  V <- s2 * (getME(fit, "Z") %*% t(getME(fit, "Z")) * getME(fit, "theta")^2 +
               Diagonal(nrow(d)))
  W <- chol(solve(as.matrix(V)))
  yw <- c(W %*% d$y)
  Xw <- W %*% as.matrix(d[, xn])
  n <- nrow(d)
  # MixedLM minimizes |yw - Xw b|^2 + alpha |b|_1, glmnet
  # |yw - Xw b|^2 / (2 n) + lambda |b|_1
  # llf is the log-likelihood at the penalized estimate, the scale is profiled
  loglik <- function(b, V) {
    V0 <- as.matrix(V) / s2
    r <- d$y - as.matrix(d[, xn]) %*% b
    X <- as.matrix(d[, xn])
    m <- if (reml) n - 5 else n
    q <- c(crossprod(r, solve(V0, r)))
    l <- m * (log(2 * pi * q / m) + 1) + c(determinant(V0)$modulus)
    if (reml) l <- l + c(determinant(crossprod(X, solve(V0, X)))$modulus)
    -l / 2
  }
  for (alpha in c(5, 15, 30, 60)) {
    g <- glmnet(Xw, yw, lambda = alpha / (2 * n), standardize = FALSE,
                intercept = FALSE,
                control = list(thresh = 1e-22, maxit = 1e7))
    b <- as.numeric(g$beta)
    add(paste0("lasso_", nm, "_", alpha), c(b, loglik(b, V)))
  }
  # L2 penalty alpha * sum(b^2) added to -loglik: least squares with rows added
  b <- coef(lm.fit(rbind(Xw, sqrt(2 * 10) * diag(5)), c(yw, rep(0, 5))))
  add(paste0("ridge_", nm), c(b, loglik(b, V)))
}

# --- penalized covariance matrix of the random effects: the penalty
# -w logdet(Psi) of penalties.PSD, with Psi relative to the scale, is the log
# density of a Wishart prior with infinite scale and w = (df - k - 1) / 2.
# The unpenalized REML estimate of these data is singular.
d <- read.csv("mixedlm_optimum.csv")
d <- d[d$case == "slope_reml", ]
w <- 0.75
# The log-likelihood in the fixed effects and Psi, with the scale profiled out.
# MixedLM has the standard errors of the observed information, the inverse of
# the Hessian in all parameters. lme4 has those of the expected information,
# in which the fixed effects and the variances are uncorrelated.
X <- cbind(1, d$x, d$z)
loglik <- function(p, reml) {
  Psi <- matrix(p[c(4, 5, 5, 6)], 2)
  l <- 0; rss <- 0; xvx <- 0
  for (ii in split(seq_len(nrow(d)), d$g)) {
    V0 <- diag(length(ii)) + X[ii, 1:2] %*% Psi %*% t(X[ii, 1:2])
    r <- d$y[ii] - X[ii, ] %*% p[1:3]
    l <- l + c(determinant(V0)$modulus)
    rss <- rss + c(crossprod(r, solve(V0, r)))
    xvx <- xvx + crossprod(X[ii, ], solve(V0, X[ii, ]))
  }
  m <- nrow(d) - if (reml) 3 else 0
  if (reml) l <- l + c(determinant(xvx)$modulus)
  -(l + m * (log(2 * pi * rss / m) + 1)) / 2
}
for (reml in c(TRUE, FALSE)) {
  nm <- if (reml) "reml" else "ml"
  fit <- blme::blmer(y ~ x + z + (1 + x | g), d, REML = reml, control = ctrl,
                     cov.prior = wishart(df = 2 * w + 2 + 1, scale = Inf))
  v <- VarCorr(fit)$g[c(1, 2, 4)]
  h <- numDeriv::hessian(loglik, c(fixef(fit), v / sigma(fit)^2), reml = reml)
  add(paste0("cov_pen_", nm),
      c(fixef(fit), sqrt(diag(solve(-h)))[1:3], v, sigma(fit)^2))
}
# the same without the penalty, for data with an estimate that is not singular
d <- read.csv("mixedlm_optimum.csv")
d <- d[d$case == "slope_ml", ]
X <- cbind(1, d$x, d$z)
fit <- lmer(y ~ x + z + (1 + x | g), d, control = ctrl)
v <- VarCorr(fit)$g[c(1, 2, 4)]
h <- numDeriv::hessian(loglik, c(fixef(fit), v / sigma(fit)^2), reml = TRUE)
add("observed_information", c(fixef(fit), sqrt(diag(solve(-h)))[1:3]))
add("expected_information", c(fixef(fit), sqrt(diag(as.matrix(vcov(fit))))))

res <- do.call(rbind, out)
res$value <- sprintf("%.14g", res$value)
write.csv(res, "results_mixedlm_inference.csv", row.names = FALSE, quote = FALSE)
