# Writes regularized_r.csv, reference values of fit_regularized of OLS and WLS
# for statsmodels/regression/tests/test_regression.py
#
# R 4.6.2, glmnet 5.0. Run from the root of the statsmodels repository:
#   Rscript statsmodels/regression/tests/results/generate_results_regularized.R
#
# glmnet minimizes, for weights that sum to n and y with sum(w y^2) / n = 1,
#   sum(w (y - o - X b)^2) / (2 n) + lambda sum(f_j ((1 - a) b_j^2 / 2 + a |b_j|))
# For another scale of y the L2 penalty is divided by that scale. It rescales w
# to sum to n and the penalty factors f to sum to p.
# The square root lasso and the lasso with the profile likelihood have no
# program here that takes a given penalty. Their first order conditions are
# those of a lasso with a penalty that depends on the residuals, so that they
# are fixed points of glmnet:
#   sqrt(RSS / n) + alpha |b| / n : lambda = alpha / n sqrt(RSS / n)
#   log(RSS) / 2  + alpha |b|     : lambda = alpha RSS / n
library(glmnet)

data <- as.matrix(read.csv("statsmodels/regression/tests/results/lasso_data.csv",
                           header = FALSE))[1:100, ]
n <- nrow(data)
i <- seq_len(n)
x <- data[, 2:6] / 100
p <- ncol(x)
unit <- rep(1, n)
w <- 1 + (i - 1) %% 4       # weights 1, 2, 3, 4, 1, ...
o <- (i %% 5 - 2) / 4       # offset
vec <- c(0.5, 1, 0, 2, 1.5) # relative penalty weights

# scale of y that glmnet divides out, 1 for the weights and offset in use
unit_scale <- function(y, w, o) {
  o + (y - o) / sqrt(sum(w * (y - o)^2) / sum(w))
}
fit <- function(y, w, o, a, lambda, f = rep(1, p)) {
  f0 <- glmnet(x, y, weights = w, offset = o, alpha = a, penalty.factor = f,
               lambda = lambda * sum(f) / p, intercept = FALSE,
               standardize = FALSE,
               control = list(thresh = 1e-22, maxit = 1e7))
  b <- as.numeric(coef(f0))[-1]
  # first order conditions of the function in the header
  g <- colSums(w * (y - o - x %*% b)[, 1] * x) / sum(w) - lambda * f * (1 - a) * b
  on <- b != 0
  stopifnot(abs(g[on] - lambda * f[on] * a * sign(b[on])) < 1e-9,
            abs(g[!on]) <= lambda * f[!on] * a + 1e-9)
  b
}
fixed_point <- function(y, w, o, lambda_of_rss) {
  lambda <- lambda_of_rss(sum(w * (y - o)^2) / sum(w))
  for (k in 1:500) {
    b <- fit(y, w, o, 1, lambda)
    new <- lambda_of_rss(sum(w * (y - o - x %*% b)^2) / sum(w))
    if (abs(new / lambda - 1) < 1e-13) return(b)
    lambda <- new
  }
  stop("no convergence")
}

y0 <- data[, 1] / 200
rows <- NULL
add <- function(name, weighted, offset, a, alpha, b) {
  rows <<- rbind(rows, data.frame(
    name, weighted, offset, L1_wt = a, alpha,
    t(setNames(b, paste0("b", 1:p)))
  ))
}
for (weighted in 0:1) {
  wt <- if (weighted) w else unit
  y <- unit_scale(y0, wt, 0 * i)
  for (a in c(0, 0.5, 1)) {
    add("scalar", weighted, 0, a, 0.1, fit(y, wt, 0 * i, a, 0.1))
    add("vector", weighted, 0, a, 0.1, fit(y, wt, 0 * i, a, 0.1, vec))
  }
  for (alpha in c(5, 20)) {
    add("sqrt_lasso", weighted, 0, 1, alpha,
        fixed_point(y, wt, 0 * i, function(s2) alpha / n * sqrt(s2)))
  }
  add("profile", weighted, 0, 1, 0.1,
      fixed_point(y, wt, 0 * i, function(s2) 0.1 * s2))
}
y <- unit_scale(y0, unit, o)
for (a in c(0, 0.5, 1)) {
  add("scalar", 0, 1, a, 0.1, fit(y, unit, o, a, 0.1))
}
add("sqrt_lasso", 0, 1, 1, 20,
    fixed_point(y, unit, o, function(s2) 20 / n * sqrt(s2)))

rows[paste0("b", 1:p)] <- lapply(rows[paste0("b", 1:p)], format,
                                 digits = 12, trim = TRUE)
write.csv(rows, "statsmodels/regression/tests/results/regularized_r.csv",
          row.names = FALSE, quote = FALSE)
