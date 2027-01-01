# Reference values for the empirical likelihood tests
#
# Written with R 4.6.2, emplik 1.3.3 and gmm 1.9.1.  Run from this directory:
#   Rscript generate_results_emplike.R
# It writes emplike_r.csv.
#
# emplik::el.test gives -2 times the log empirical likelihood ratio of a vector
# of means.  Nuisance parameters are profiled out here with optim, and
# intervals are found with uniroot.  gmm::gel(type = "EL") minimizes over the
# parameters itself and is used as a second source.
library(emplik)
library(gmm)

out <- NULL
add <- function(name, x) {
  x <- as.vector(x)
  out <<- rbind(out, data.frame(name = name, k = seq_along(x) - 1,
                                value = sprintf("%.17g", x)))
}
crit <- qchisq(0.95, 1)

el <- function(g) {
  if (!all(is.finite(g))) return(1e10)
  # scaled moments, so that the tolerance of el.test is relative
  g <- sweep(g, 2, apply(abs(g), 2, max), "/")
  r <- el.test(g, rep(0, ncol(g)), maxit = 50, gradtol = 1e-10)
  # el.test replaces the logarithm by a quadratic outside of the convex hull,
  # where the weights do not sum to one
  if (abs(sum(r$wts) / nrow(g) - 1) > 1e-6) 1e4 + r$"-2LLR" else r$"-2LLR"
}
# minimum over the nuisance parameters, in units of their scale
profile_el <- function(moments, start, scale) {
  f <- function(p) el(moments(start + scale * p))
  if (length(start) == 1)
    return(optimize(f, c(-3, 3), tol = 1e-10)$objective)
  p <- rep(0, length(start))
  for (i in 1:2)
    p <- optim(p, f, method = "BFGS",
               control = list(reltol = 1e-15, ndeps = rep(1e-5, length(p))))$par
  f(p)
}
interval <- function(stat, lower, estimate, upper) {
  f <- function(x) stat(x) - crit
  c(uniroot(f, c(lower, estimate), tol = 1e-9)$root,
    uniroot(f, c(estimate, upper), tol = 1e-9)$root)
}
gel_llr <- function(moments, start) {
  fit <- gel(function(theta, x) moments(theta), x = 0, tet0 = start, type = "EL",
             tol_lam = 1e-12, tol_obj = 1e-12, tol_mom = 1e-8, maxiterlam = 500,
             optfct = "optim",
             control = list(reltol = 1e-15, maxit = 5000))
  list(llr = specTest(fit)$test["LR test", 1], coef = coef(fit))
}

star98 <- read.csv("../../../datasets/star98/star98.csv")

# ---- DescStatUV.ci_skew, ci_kurt and DescStatMV.ci_corr --------------------------
# the columns after the two of the response, as in test_descriptive.py
exog <- as.matrix(star98[, -(1:2)])
x <- exog[1:50, 6]
n <- length(x)
mv <- c(mean(x), mean((x - mean(x))^2))
se <- c(sqrt(mv[2] / n), mv[2] * sqrt(2 / n))
z <- (x - mv[1]) / sqrt(mv[2])

skew_stat <- function(s) profile_el(function(p) {
  d <- x - p[1]
  cbind(d, d^2 - p[2], d^3 / p[2]^1.5 - s)
}, mv, se)
kurt_stat <- function(k) profile_el(function(p) {
  d <- x - p[1]
  cbind(d, d^2 - p[2], d^4 / p[2]^2 - 3 - k)
}, mv, se)
add("skew_ci", interval(skew_stat, mean(z^3) - 0.8, mean(z^3), mean(z^3) + 0.8))
add("kurt_ci", interval(kurt_stat, mean(z^4) - 3 - 0.8, mean(z^4) - 3,
                        mean(z^4) - 3 + 1.5))

xy <- exog[1:50, 6:7]
m <- colMeans(xy)
v <- colMeans(sweep(xy, 2, m)^2)
corr_stat <- function(r) profile_el(function(p) {
  d <- sweep(xy, 2, p[1:2])
  cbind(d, sweep(d^2, 2, p[3:4]), d[, 1] * d[, 2] - r * sqrt(p[3] * p[4]))
}, c(m, v), c(sqrt(v / n), v * sqrt(2 / n)))
r <- cor(xy)[1, 2]
add("corr_ci", interval(corr_stat, r - 0.35, r, r + 0.3))

# ---- ANOVA with three groups --------------------------------------------------------
groups <- list(exog[1:30, 2], exog[1:25, 3], exog[31:60, 2])
mu0 <- mean(unlist(groups))
anova_stat <- function(mu) sum(sapply(groups, function(g) el(cbind(g - mu))))
lo <- max(sapply(groups, min))
hi <- min(sapply(groups, max))
opt <- optimize(anova_stat, c(lo, hi), tol = 1e-10)
add("anova", c(opt$objective, pchisq(opt$objective, 2, lower.tail = FALSE),
               opt$minimum))
add("anova_mu", c(anova_stat(10), pchisq(anova_stat(10), 3, lower.tail = FALSE)))
g <- rep(1:3, lengths(groups))
stack <- unlist(groups)
fit <- gel_llr(function(theta) outer(g, 1:3, "==") * (stack - theta[1]),
               opt$minimum + 0.1)
add("anova_gel", c(fit$llr, fit$coef))

# ---- ELOriginRegress with two regressors ----------------------------------------------
i <- 1:60
x1 <- 1 + (i * 7) %% 11 / 5
x2 <- 1 + (i * 5) %% 13 / 6
y <- x1 + 2 * x2 + ((i * 17) %% 23 - 11) / 10
moments <- function(b) (y - b[1] * x1 - b[2] * x2) * cbind(1, x1, x2)
nonstochastic <- function(b) cbind(moments(b), x1 - mean(x1), x2 - mean(x2),
                                   x1^2 - mean(x1^2), x2^2 - mean(x2^2))
b0 <- coef(lm(y ~ 0 + x1 + x2))
search <- function(mom, b0) {
  p <- b0
  for (k in 1:3) {
    r <- optim(p, function(b) el(mom(b)),
               control = list(reltol = 1e-15, maxit = 1000, parscale = c(.05, .05)))
    p <- r$par
  }
  r
}
best <- search(moments, b0)
add("origin_fit", c(best$par, best$value, -best$value / 2 - length(y) * log(length(y))))
fit <- gel_llr(moments, b0)
add("origin_gel", c(fit$coef, fit$llr))
# el_test of the first slope: likelihood ratio relative to the fit
slope_stat <- function(mom) function(b1) {
  optimize(function(b2) el(mom(c(b1, b2))), best$par[2] + c(-0.5, 0.5),
           tol = 1e-10)$objective
}
for (name in c("stochastic", "nonstochastic")) {
  mom <- if (name == "stochastic") moments else nonstochastic
  full <- search(mom, b0)
  s <- slope_stat(mom)
  llr <- s(1.05) - full$value
  add(paste0("origin_test_", name), c(llr, pchisq(llr, 1, lower.tail = FALSE)))
  llr <- el(mom(c(1.05, 1.9))) - full$value
  add(paste0("origin_joint_", name), c(llr, pchisq(llr, 2, lower.tail = FALSE)))
  add(paste0("origin_ci_", name),
      interval(function(b) s(b) - full$value, full$par[1] - 0.4, full$par[1],
               full$par[1] + 0.4))
}

# ---- emplikeAFT --------------------------------------------------------------------------
heart <- read.csv("../../../datasets/heart/heart.csv")
time <- log10(heart$survival)
# WRegTest with more and stricter EM iterations
aft_stat <- function(xmat, beta) {
  f <- function(y, xmat, beta) as.vector(y - xmat %*% beta) * xmat
  r <- el.cen.EM2(x = time, d = heart$censors, fun = f, mu = rep(0, ncol(xmat)),
                  xmat = xmat, beta = beta, maxit = 200, error = 1e-11)
  r$"-2LLR"
}
xm <- cbind(1, heart$age)
est <- WRegEst(xm, time, heart$censors)
add("aft_params", est)
aft_profile <- function(b1) {
  # the best intercept moves with the slope; age is about 48 on average
  center <- est[1] - (b1 - est[2]) * mean(heart$age)
  optimize(function(b0) aft_stat(xm, c(b0, b1)), center + c(-0.4, 0.4),
           tol = 1e-7)$objective
}
add("aft_test", aft_profile(-0.04))
add("aft_ci", interval(aft_profile, -0.06, est[2], 0))
xm3 <- cbind(1, heart$age, (heart$age / 10)^2)
est3 <- WRegEst(xm3, time, heart$censors)
add("aft3_params", est3)
b3 <- est3 + c(0.2, -0.01, 0.003)
add("aft3_b0", b3)
add("aft3_test", c(aft_stat(xm3, b3),
                   pchisq(aft_stat(xm3, b3), 3, lower.tail = FALSE)))
r <- WRegTest(xm3, time, heart$censors, b3)
add("aft3_wregtest", r$"-2LLR")

write.csv(out, "emplike_r.csv", row.names = FALSE, quote = FALSE)
