# Reference values for ConditionalLogit, ConditionalPoisson and
# ConditionalMNLogit in test_conditional.py
#
# Run in this directory: Rscript generate_results_conditional.R
# Reads results_conditional_data.csv and writes results_conditional_r.json.
# With the argument "data" the (simulated) data are written first.
#
# Created with R 4.6.2, survival 3.8.12, gnm 1.1.5, glmnet 5.0, jsonlite 2.1.0
library(survival)
library(glmnet)
library(gnm)
library(jsonlite)

if ("data" %in% commandArgs(trailingOnly = TRUE)) {
  set.seed(20261229)
  sizes <- rep(c(3, 4, 5), 10)
  g <- rep(seq_along(sizes), sizes)
  n <- length(g)
  x <- matrix(round(rnorm(3 * n), 3), n)
  u <- rnorm(length(sizes))[g]
  offset <- round(runif(n, -0.5, 0.5), 3)
  lp1 <- u + 0.6 * x[, 1] - 0.5 * x[, 2]
  lp2 <- -u - 0.4 * x[, 1] + 0.8 * x[, 2] + 0.2 * x[, 3]
  p <- cbind(1, exp(lp1), exp(lp2))
  y_cat <- apply(p, 1, function(pr) sample(0:2, 1, prob = pr))
  y_bin <- rbinom(n, 1, plogis(lp1))
  y_count <- rpois(n, exp(0.3 + u + 0.4 * x[, 1] - 0.3 * x[, 2] + offset))
  dta <- data.frame(g, y_bin, y_cat, y_count, x1 = x[, 1], x2 = x[, 2],
                    x3 = x[, 3], offset)
  write.csv(dta, "results_conditional_data.csv", row.names = FALSE)
}
dta <- read.csv("results_conditional_data.csv")
x <- as.matrix(dta[, c("x1", "x2", "x3")])
res <- list()

# Conditional multinomial logit as a conditional logit over arrangements
#
# Given how often each category occurs in a group, the observed assignment of
# categories to the members is one of the distinct arrangements of the
# categories. This is McFadden's choice model with the arrangements as
# alternatives and the regressors sum_i x_i 1(y_i = j), for j = 1, ..., J - 1.
arrangements <- function(y) {
  if (length(y) == 1) return(matrix(y, 1))
  do.call(rbind, lapply(sort(unique(y)), function(v) {
    cbind(v, arrangements(y[-match(v, y)]))
  }))
}
expand <- function(y, x, g) {
  k_cat <- max(y)
  do.call(rbind, lapply(unique(g), function(i) {
    yi <- y[g == i]
    xi <- x[g == i, , drop = FALSE]
    a <- unname(arrangements(yi))
    z <- do.call(cbind, lapply(seq_len(k_cat), function(j) (a == j) %*% xi))
    colnames(z) <- paste0("y", rep(seq_len(k_cat), each = ncol(x)), "_",
                          colnames(x))
    data.frame(g = i, case = as.integer(apply(a, 1, function(r) all(r == yi))),
               z)
  }))
}
clogit_results <- function(d, formula) {
  fit <- clogit(formula, data = d, control = coxph.control(
    eps = 1e-14, toler.chol = 1e-16, iter.max = 50))
  list(params = unname(coef(fit)), bse = unname(sqrt(diag(vcov(fit)))),
       cov = unname(vcov(fit)), llf = fit$loglik[2], llnull = fit$loglik[1],
       llr = unname(summary(fit)$logtest["test"]), aic = AIC(fit),
       llr_pvalue = unname(summary(fit)$logtest["pvalue"]),
       pvalues = unname(summary(fit)$coefficients[, "Pr(>|z|)"]),
       conf_int = unname(confint(fit)))
}
d_cat <- expand(dta$y_cat, x[, 1:2], dta$g)
res$mnlogit <- clogit_results(
  d_cat, case ~ y1_x1 + y1_x2 + y2_x1 + y2_x2 + strata(g))
# logarithm of the number of permutations that give the same arrangement
res$mnlogit$log_duplicates <- sum(lfactorial(table(dta$g, dta$y_cat)))
res$logit <- clogit_results(dta, y_bin ~ x1 + x2 + x3 + strata(g))

# Conditional Poisson: the slopes of the Poisson model with group effects. The
# conditional likelihood is multinomial given the totals of the groups.
for (with_offset in c(FALSE, TRUE)) {
  o <- if (with_offset) dta$offset else rep(0, nrow(dta))
  fit <- gnm(y_count ~ x1 + x2, eliminate = factor(g), family = poisson,
             data = dta, offset = o, tolerance = 1e-14, iterMax = 100)
  b <- coef(fit)[c("x1", "x2")]
  llf <- function(b) {
    mu <- exp(drop(x[, 1:2] %*% b) + o)
    sum(sapply(split(seq_along(mu), dta$g), function(ix)
      dmultinom(dta$y_count[ix], prob = mu[ix], log = TRUE)))
  }
  res[[if (with_offset) "poisson_offset" else "poisson"]] <- list(
    params = unname(b), llf = llf(b), llnull = llf(0 * b),
    bse = unname(sqrt(diag(vcov(fit))[c("x1", "x2")])))
}

# Elastic net. The objective function of glmnet is
# -llf / N + lambda * (l1_ratio * |b|_1 + (1 - l1_ratio) / 2 * |b|_2^2)
# with N the number of rows, so lambda is alpha times nobs / N.
net <- function(..., alpha, l1_wt, nobs, n_rows, k) {
  lam <- alpha * nobs / n_rows
  fit <- glmnet(..., alpha = l1_wt, lambda = lam * c(100, 10, 3, 1),
                standardize = FALSE,
                control = list(thresh = 1e-22, maxit = 1e7))
  unname(as.matrix(fit$beta)[seq_len(k), 4])
}
# a stratified Cox model with one event per stratum is a conditional logit
d_bin <- expand(dta$y_bin, x, dta$g)
informative <- ave(dta$y_bin, dta$g) %in% c(0, 1)
nobs <- sum(!informative)
y_cox <- stratifySurv(Surv(rep(1, nrow(d_bin)), d_bin$case), d_bin$g)
for (l1 in c(1, 0.5)) {
  res[[paste0("logit_net_", l1)]] <- net(
    x = as.matrix(d_bin[, -(1:2)]), y = y_cox, family = "cox",
    cox.ties = "breslow", alpha = 0.03, l1_wt = l1, nobs = nobs,
    n_rows = nrow(d_bin), k = 3)
}
# unpenalized group effects give the conditional likelihood; glmnet rescales
# penalty.factor to sum to the number of columns
keep <- ave(dta$y_count, dta$g, FUN = sum) > 0
dummies <- model.matrix(~ factor(g), dta[keep, ])[, -1]
pf <- c(1, 1, 1, rep(0, ncol(dummies)))
for (l1 in c(1, 0.5)) {
  res[[paste0("poisson_net_", l1)]] <- net(
    x = cbind(x[keep, ], dummies), y = dta$y_count[keep], family = "poisson",
    penalty.factor = pf, alpha = 0.1 * sum(pf) / length(pf), l1_wt = l1,
    nobs = 1, n_rows = 1, k = 3)
}
write_json(res, "results_conditional_r.json", digits = NA, auto_unbox = TRUE,
           pretty = TRUE)
