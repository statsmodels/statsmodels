# Reference values for penalized Logit models: LogitGam and PenalizedMixin with
# trim. Tests: statsmodels/gam/tests/test_gam.py
#
# R 4.6.2, mgcv 1.9-4
# Run in this directory: Rscript generate_results_logit_gam.R
# It writes results_logit_gam.csv.
library(mgcv)
library(splines)

out <- NULL
# mgcv minimizes -2 loglik + sp b'S b, so that sp = 2 alpha for the penalized
# log-likelihood loglik - alpha b'S b. The standard errors are from the
# inverse of the negative Hessian of the penalized log-likelihood (Vp).
add <- function(case, y, X, S, alpha) {
  fit <- gam(y ~ 0 + X, family = binomial, paraPen = list(X = list(S)),
             sp = 2 * alpha, method = "REML",
             control = gam.control(epsilon = 1e-14, maxit = 200))
  b <- coef(fit)
  loglik <- sum(dbinom(y, 1, fitted(fit), log = TRUE))
  out <<- rbind(out, data.frame(
    case = case, stat = c(paste0("b", seq_along(b)), paste0("se", seq_along(b)),
                          "loglik", "penalized"),
    value = c(b, sqrt(diag(fit$Vp)), loglik,
              loglik - alpha * c(t(b) %*% S %*% b))))
}

# cubic B-splines, 8 basis functions with interior knots at the quantiles; the
# penalty matrix is the integral of the products of the second derivatives.
# These are linear between knots, for which Simpson's rule is exact.
d <- read.csv("prediction_from_mgcv.csv")
interior <- quantile(d$x, 1:4 / 5)
B <- unclass(bs(d$x, knots = interior, degree = 3, intercept = TRUE))
B <- matrix(B, nrow(d))
knots <- c(rep(min(d$x), 4), interior, rep(max(d$x), 4))
kn <- unique(knots)
S <- 0
for (i in seq_len(length(kn) - 1)) {
  h <- kn[i + 1] - kn[i]
  # one-sided values at the ends of the interval, from two points inside
  u <- kn[i] + h * c(0.25, 0.75)
  D <- splineDesign(knots, u, ord = 4, derivs = 2)
  D <- rbind(1.5 * D[1, ] - 0.5 * D[2, ], colMeans(D), 1.5 * D[2, ] - 0.5 * D[1, ])
  S <- S + h / 6 * t(D) %*% diag(c(1, 4, 1)) %*% D
}
for (alpha in c(1e-3, 0.1, 10))
  add(paste0("gam_", alpha), d$ybin, B, S, alpha)

# ridge penalty 0.5, 2 of the columns x and x^2 without the column that is
# trimmed; the constant is not penalized
x <- d$x / max(d$x)
add("trim", d$ybin, cbind(1, x, x^2), diag(c(0, 0.5, 2)), 1)

out$value <- sprintf("%.13g", out$value)
write.csv(out, "results_logit_gam.csv", row.names = FALSE, quote = FALSE)
