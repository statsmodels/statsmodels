# Case deletion diagnostics of GLM, GEE, beta regression, negative binomial and
# zero-inflated Poisson models for test_influence.py, written to
# influence_models_R.json.
# Run in this directory: Rscript generate_results_influence_models.R
# R 4.6.0 or later is needed: before, influence.glm, dfbeta, dfbetas and dffits
# used deviance instead of Pearson residuals and always leave-one-out scales.
# R 4.6.2, betareg 3.2.6, boot 1.3.32, glmtoolbox 0.1.12 (built with lgamma and
# digamma of base R in place of the ones of Rfast), sandwich 3.1.3
# glm warns about convergence because epsilon is below the machine precision.
library(betareg)
library(boot)
library(glmtoolbox)
library(jsonlite)
library(numDeriv)

ctrl <- glm.control(epsilon = 1e-20, maxit = 200)
res <- list()

# ---- GLM ------------------------------------------------------------------
glm_results <- function(fit) {
  infl <- influence(fit)
  gd <- glm.diag(fit)
  p <- fit$rank
  list(
    params = coef(fit),
    dispersion = summary(fit)$dispersion,
    hat = gd$h, resid_studentized = gd$rp, cooks = cooks.distance(fit),
    cooks_pvalue = pf(cooks.distance(fit), p, fit$df.residual, lower.tail = FALSE),
    sigma = infl$sigma,
    dfbeta = dfbeta(fit), dfbetas = dfbetas(fit), dffits = dffits(fit)
  )
}
mice <- data.frame(y = c(0, 2, 14, 19, 30), n = 40, x = 1:5)
constrict <- read.csv("binary_constrict.csv", row.names = 1)
scot <- read.csv("../../../datasets/scotland/scotvote.csv")
scot$w <- rep(c(1, 2, 0.5, 3), length.out = nrow(scot))
cpunish <- read.csv("../../../datasets/cpunish/cpunish.csv")
glms <- list(
  logit = glm(cbind(y, n - y) ~ x, binomial, mice, control = ctrl),
  probit = glm(constrict ~ log_rate + log_volumne, binomial("probit"), constrict,
    control = ctrl
  ),
  gamma = glm(YES ~ COUTAX + UNEMPF + AGE, Gamma("log"), scot, control = ctrl),
  gamma_weights = glm(YES ~ COUTAX + UNEMPF + AGE, Gamma("log"), scot,
    weights = w, control = ctrl
  ),
  poisson_exposure = glm(EXECUTIONS ~ PERPOVERTY + SOUTH + offset(log(VC100k96)),
    poisson, cpunish,
    control = ctrl
  )
)
res$glm <- lapply(glms, glm_results)

# ---- GEE ------------------------------------------------------------------
gee_data <- read.csv("../../../genmod/tests/results/gee_small_sample.csv")
gee_results <- function(formula, family, corstr) {
  fit <- glmgee(formula, id = id, family = family, corstr = corstr,
    data = gee_data, toler = 1e-12, maxit = 500
  )
  list(
    params = coef(fit)[, 1], corr = fit$corr[1, 2], phi = fit$phi,
    d_params = dfbeta(fit, method = "Preisser-Qaqish"),
    cooks = cooks.distance(fit, method = "Preisser-Qaqish", varest = "model")[, 1],
    bse_naive = sqrt(diag(vcov(fit, type = "model"))),
    leverage = leverage(fit, level = "clusters")[, 1]
  )
}
res$gee <- list(
  gaussian = gee_results(y_gauss ~ x1 + x2, gaussian, "Exchangeable"),
  poisson = gee_results(y_pois ~ x1 + x2, poisson, "Exchangeable"),
  binomial = gee_results(y_bin ~ x1 + x2, binomial, "Independence")
)

# Cook's distance of a step, a quadratic form in the information, over all params.
# df_resid is that of statsmodels, for the count models nobs minus the number of
# mean parameters.
cooks_mle <- function(step, info, df_resid) {
  k <- ncol(step)
  cooks <- rowSums((step %*% info) * step) / k
  list(value = cooks, pvalue = pf(cooks, k, df_resid, lower.tail = FALSE))
}

# ---- beta regression --------------------------------------------------------
food <- read.csv("../../../othermod/tests/results/foodexpenditure.csv")
food$ratio <- food$food / food$income
bfit <- betareg(ratio ~ income + persons | persons, food, link.phi = "log",
  control = betareg.control(fstol = 1e-14, reltol = 1e-14)
)
# observed information, while betareg's vcov uses the expected information:
# derivative of betareg's score, which depends on the fit through the parameters
b <- unname(coef(bfit))
score <- function(par) {
  fit <- bfit
  fit$coefficients[[1]][] <- par[1:3]
  fit$coefficients[[2]][] <- par[4:5]
  colSums(sandwich::estfun(fit))
}
se <- sqrt(diag(vcov(bfit)))
hess <- jacobian(function(d) score(b + d * se), numeric(5)) / outer(rep(1, 5), se)
# one Newton step without the division by 1 - hat
step <- sandwich::estfun(bfit) %*% solve(-hess)
hat <- gleverage(bfit)
res$beta <- list(
  params = b, hat = hat, bse = sqrt(diag(solve(-hess))), step = step,
  cooks = cooks_mle(step / (1 - hat), -hess, nrow(step) - 5)
)

# ---- glmtoolbox models: score of each observation and analytic Hessian ------
newton_step <- function(fit, theta, n) {
  envir <- environment(fit$score)
  environment(fit$hess) <- envir
  # polish the estimates to the exact root of the score
  for (it in 1:3) {
    theta <- theta - as.numeric(solve(fit$hess(theta), fit$score(theta)))
  }
  info <- -fit$hess(theta)
  score <- t(sapply(seq_len(n), function(i) {
    assign("weights", as.numeric(seq_len(n) == i), envir)
    if (exists("zeros", envir)) {
      assign("weights2", envir$weights[!envir$zeros], envir)
    }
    as.numeric(fit$score(theta))
  }))
  list(params = theta, score = score, info = info)
}
rand <- read.csv("influence_counts.csv")
n <- nrow(rand)
nb_results <- function(family) {
  fit <- overglm(y ~ x1 + x2, family = family, data = rand, epsilon = 1e-12, maxit = 500)
  ns <- newton_step(fit, as.numeric(fit$coefficients), n)
  theta <- ns$params
  # leverage: derivative of the score with respect to the response
  envir <- environment(fit$score)
  y0 <- envir$y
  dscore <- matrix(0, n, length(theta))
  for (i in seq_len(n)) {
    assign("weights", as.numeric(seq_len(n) == i), envir)
    dscore[i, ] <- jacobian(function(yi) {
      yy <- y0
      yy[i] <- yi
      assign("y", yy, envir)
      as.numeric(fit$score(theta))
    }, y0[i])
  }
  xx <- cbind(1, rand$x1, rand$x2)
  mu <- as.numeric(exp(xx %*% theta[1:3]))
  # glmtoolbox estimates log(alpha); the step for alpha is alpha times its step
  jac <- diag(c(1, 1, 1, exp(theta[4])))
  cov <- solve(ns$info)
  hat <- rowSums((cbind(mu * xx, 0) %*% cov) * dscore)
  list(
    params = c(theta[1:3], exp(theta[4])),
    step = ns$score %*% cov %*% jac,
    hat = hat, bse = sqrt(diag(jac %*% cov %*% jac)),
    cooks = cooks_mle(ns$score %*% cov / (1 - hat), ns$info, n - 3)
  )
}
# glmtoolbox's nb1 has the variance mu + alpha * mu^2, the usual NB2 (p=2), and
# its nb2 has (1 + alpha) * mu, the usual NB1 (p=1)
res$nbp2 <- nb_results("nb1(log)")
res$nbp1 <- nb_results("nb2(log)")

zfit <- zeroinf(yz ~ x1 + x2 | x1, family = "poi(log)", data = rand, epsilon = 1e-12, maxit = 500)
theta <- as.numeric(c(zfit$coefficients$counts, zfit$coefficients$zeros))
zs <- newton_step(zfit, theta, n)
theta <- zs$params
cov <- solve(zs$info)
step <- zs$score %*% cov
res$zip <- list(
  params = theta, step = step, bse = sqrt(diag(cov)),
  cooks = cooks_mle(step, zs$info, n - 3)
)

pkgs <- c("betareg", "boot", "glmtoolbox", "numDeriv", "sandwich")
res$versions <- as.list(c(
  R = as.character(getRversion()),
  sapply(pkgs, function(p) as.character(packageVersion(p)))
))
strip <- function(z) if (is.list(z)) lapply(z, strip) else unname(z)
write_json(strip(res), "influence_models_R.json", digits = NA, auto_unbox = TRUE)
