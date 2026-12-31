# Reference values for PHReg.fit_regularized
#
# Written with R 4.6.2, glmnet 5.0 and survival 3.8.12.  Run from this
# directory:
#   Rscript generate_results_phreg_regularized.R
# It writes phreg_regularized.csv.
#
# Notes on the conversions
#  - glmnet minimizes -loglike / sum(w) + lambda * penalty, statsmodels
#    minimizes -loglike / nobs + alpha * penalty.  They are the same without
#    weights; with weights lambda = alpha * nobs / sum(w).
#  - glmnet rescales penalty.factor to sum to the number of variables, so a
#    vector alpha is lambda = mean(alpha), penalty.factor = alpha / mean(alpha).
library(glmnet)
library(survival)

data <- read.table("survival_data_100_5.csv")
time <- data[, 1]
status <- data[, 2]
entry <- data[, 3]
x <- as.matrix(data[, 4:8])
colnames(x) <- NULL
n <- nrow(x)
strata <- rep(1:2, n / 2)
weights <- rep(c(1, 2, 0.5, 1.5), n / 4)
offset <- rep(c(-0.2, 0.1, 0.3, 0, 0.4), n / 5)
alphav <- c(0.02, 0.1, 0.05, 0, 0.2)

out <- NULL
add <- function(name, coef) {
  out <<- rbind(out, data.frame(name = name, k = seq_along(coef) - 1,
                                coef = sprintf("%.17g", as.vector(coef))))
}

fit <- function(y, alpha, lambda, ...) {
  # a decreasing path, the solution of interest is the last one
  path <- if (lambda > 0) lambda * c(8, 4, 2, 1) else c(0.2, 0.05, 0)
  md <- glmnet(x, y, family = "cox", alpha = alpha, lambda = path,
               standardize = FALSE, control = list(thresh = 1e-15, maxit = 1e6),
               ...)
  as.matrix(coef(md))[, length(path)]
}

for (ties in c("breslow", "efron")) {
  right <- Surv(time, status)
  trunc <- Surv(entry, time, status)
  tag <- function(s) paste(ties, s, sep = "_")
  add(tag("none"), fit(right, 1, 0, cox.ties = ties))
  add(tag("lasso"), fit(right, 1, 0.1, cox.ties = ties))
  add(tag("enet"), fit(right, 0.5, 0.05, cox.ties = ties))
  add(tag("ridge"), fit(right, 0, 0.05, cox.ties = ties))
  add(tag("entry"), fit(trunc, 0.5, 0.05, cox.ties = ties))
  add(tag("strata"), fit(stratifySurv(right, strata), 0.5, 0.05,
                         cox.ties = ties))
  add(tag("entry_strata"), fit(stratifySurv(trunc, strata), 0.5, 0.05,
                               cox.ties = ties))
  add(tag("offset"), fit(right, 0.5, 0.05, offset = offset, cox.ties = ties))
  add(tag("weights"), fit(right, 0.5, 0.05 * n / sum(weights),
                          weights = weights, cox.ties = ties))
  add(tag("vector"), fit(right, 0.5, mean(alphav),
                         penalty.factor = alphav / mean(alphav),
                         cox.ties = ties))

  # Second source for the unpenalized and the ridge fit.  The penalty of
  # ridge() is theta / 2 * sum(coef**2) and is not divided by nobs.
  ctl <- coxph.control(eps = 1e-13, toler.chol = 1e-14, iter.max = 100,
                       outer.max = 100)
  add(tag("none_coxph"),
      coef(coxph(Surv(time, status) ~ x, ties = ties, control = ctl)))
  add(tag("ridge_coxph"),
      coef(coxph(Surv(time, status) ~ ridge(x, theta = n * 0.05, scale = FALSE),
                 ties = ties, control = ctl)))

  # refit=True: the variables that the lasso selects, without penalty
  b <- fit(right, 1, 0.1, cox.ties = ties)
  keep <- which(b != 0)
  md <- coxph(Surv(time, status) ~ x[, keep], ties = ties, control = ctl)
  b[] <- 0
  b[keep] <- coef(md)
  add(tag("refit"), b)
  b[keep] <- sqrt(diag(vcov(md)))
  add(tag("refit_bse"), b)
}

write.csv(out, "phreg_regularized.csv", row.names = FALSE, quote = FALSE)
