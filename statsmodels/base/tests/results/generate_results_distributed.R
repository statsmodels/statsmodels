# Reference values for DistributedModel: the averaged and debiased lasso of Lee,
# Liu, Sun and Taylor (2017), Communication-efficient sparse regression, JMLR
# 18, with the lasso fits of glmnet.
# Tests: statsmodels/base/tests/test_distributed_estimation.py
#
# R 4.6.2, glmnet 5.0
# Run in this directory: Rscript generate_results_distributed.R
# It writes distributed_data.csv and results_distributed.csv.
library(glmnet)

set.seed(3187)
n <- 240
p <- 6
X <- matrix(rnorm(n * p), n) + 0.5 * rnorm(n)
beta <- c(1, -0.5, 0, 0.8, 0, 0)
y <- c(X %*% beta) + 1.5 * rnorm(n)
b <- rbinom(n, 1, plogis(c(X %*% beta)))
d <- round(data.frame(y = y, b = b, X), 5)
names(d)[-(1:2)] <- paste0("x", 1:p)
write.csv(d, "distributed_data.csv", row.names = FALSE, quote = FALSE)
X <- as.matrix(d[, -(1:2)])

lasso <- function(X, y, lambda, family = "gaussian")
  as.numeric(glmnet(X, y, family = family, lambda = lambda,
                    standardize = FALSE, intercept = FALSE,
                    control = list(thresh = 1e-20, maxit = 1e7))$beta)

# lambda is the penalty of the criterion -loglik / n + lambda |b|_1 with the
# variance 1 in the Gaussian likelihood
fit <- function(y, family, m, lambda) {
  part <- split(1:n, rep(1:m, each = n / m))
  cols <- split(1:p, rep(1:m, each = ceiling(p / m))[1:p])
  b <- grad <- 0
  Theta <- matrix(0, p, p)
  for (k in 1:m) {
    Xk <- X[part[[k]], ]
    yk <- y[part[[k]]]
    nk <- nrow(Xk)
    bk <- lasso(Xk, yk, lambda, family)
    eta <- c(Xk %*% bk)
    if (family == "gaussian") {
      mu <- eta
      w <- rep(1, nk)
    } else {
      mu <- plogis(eta)
      w <- mu * (1 - mu)
    }
    b <- b + bk / m
    grad <- grad + c(crossprod(Xk, yk - mu)) / nk / m
    # machine k has the rows cols[[k]] of the approximate inverse of the Hessian
    # by nodewise lasso (van de Geer et al. 2014)
    Xw <- sqrt(w) * Xk
    for (j in cols[[k]]) {
      g <- lasso(Xw[, -j], Xw[, j], lambda)
      tau2 <- mean((Xw[, j] - Xw[, -j] %*% g)^2) + lambda * sum(abs(g))
      Theta[j, j] <- 1 / tau2
      Theta[j, -j] <- -g / tau2
    }
  }
  list(naive = b, debiased = b + c(Theta %*% grad))
}

out <- NULL
for (m in 1:3) for (lambda in c(0.05, 0.2)) {
  r1 <- fit(d$y, "gaussian", m, lambda)
  r2 <- fit(d$b, "binomial", m, lambda)
  v <- rbind(ols_naive = r1$naive, ols_debiased = r1$debiased,
             logit_naive = r2$naive, logit_debiased = r2$debiased)
  colnames(v) <- colnames(X)
  out <- rbind(out, data.frame(case = rownames(v), partitions = m,
                               alpha = lambda, v))
}
out[, -(1:3)] <- lapply(out[, -(1:3)], function(v) sprintf("%.13g", v))
write.csv(out, "results_distributed.csv", row.names = FALSE, quote = FALSE)
