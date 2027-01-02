# Reference values for GMM with HAC, truncated-kernel, heteroskedastic and iid
# weight matrices: two-step, iterated, continuously updated (CUE) and one-step.
# Tests: statsmodels/regression/tests/test_gmm_hac.py
#
# R 4.6.2, gmm 1.9-1, sandwich 3.1-3, AER 1.2-17
# Run in this directory: Rscript generate_results_gmm_hac.R
# It writes results_gmm_hac.csv (one row for each number).
library(gmm)
library(AER)
library(sandwich)

macro <- read.csv("../../../datasets/macrodata/macrodata.csv")
n0 <- nrow(macro)
growth <- function(x) 100 * diff(log(x))
dc <- growth(macro$realcons)
dy <- growth(macro$realdpi)
rr <- macro$realint[-1]
i <- 3:(n0 - 1)
d <- data.frame(dc = dc[i], dy = dy[i], rr = rr[i],
                dc1 = dc[i - 1], dc2 = dc[i - 2],
                dy1 = dy[i - 1], dy2 = dy[i - 2],
                rr1 = rr[i - 1], rr2 = rr[i - 2])
n <- nrow(d)
maxlag <- 4

out <- list()
add <- function(case, params, cov, j) {
  k <- length(params)
  out[[length(out) + 1]] <<- data.frame(
    case = case, stat = c(paste0("b", 1:k), paste0("se", 1:k), "J"),
    value = c(params, sqrt(diag(cov)), j))
}
addgmm <- function(case, r) add(case, coef(r), vcov(r), n * c(r$objective))

# Linear model. The Bartlett weights of sandwich are 1 - lag / bw, those of
# Newey and West with maxlag lags have bw = maxlag + 1. The truncated kernel
# has weight 1 for lag <= bw.
# The CUE objective has no analytical gradient in gmm, nlminb is more precise.
ctrl <- list(rel.tol = 1e-15, x.tol = 1e-12, eval.max = 5000, iter.max = 5000)
f <- dc ~ dy + rr
h <- ~ dc1 + dy1 + dy2 + rr1 + rr2
vc <- list(
  cov = list(vcov = "MDS"),
  iid = list(vcov = "iid"),
  hac = list(vcov = "HAC", kernel = "Bartlett", bw = maxlag + 1),
  truncated = list(vcov = "HAC", kernel = "Truncated", bw = 1))
for (v in names(vc)) for (centered in c(TRUE, FALSE)) {
  # iid weights of gmm are always centered
  if (v == "iid" && !centered) next
  for (type in c("twoStep", "iterative", "cue")) {
    a <- c(list(f, h, data = d, type = type, centeredVcov = centered,
                prewhite = FALSE), vc[[v]])
    if (type == "iterative") a <- c(a, list(crit = 1e-14, itermax = 500))
    if (type == "cue")
      a <- c(a, list(optfct = "nlminb", t0 = coef(tsls(f, h, data = d)),
                     control = ctrl))
    r <- do.call(gmm, a)
    addgmm(paste(v, if (centered) "centered" else "uncentered", type, sep = "_"), r)
  }
}

# J of the model without the instruments rr1 and rr2, for the difference in J
addgmm("hac_centered_twoStep_fewer",
       gmm(f, ~ dc1 + dy1 + dy2, data = d, prewhite = FALSE,
           kernel = "Bartlett", bw = maxlag + 1))

# One-step (2SLS) estimate. The covariance is the sandwich with the 2SLS
# weights (vcov = "HAC") or takes the weight matrix as optimal ("TrueFixed").
Z <- model.matrix(h, d)
w <- solve(crossprod(Z) / n)
addgmm("hac_centered_onestep",
       gmm(f, h, data = d, weightsMatrix = w, vcov = "HAC", prewhite = FALSE,
           kernel = "Bartlett", bw = maxlag + 1))
addgmm("onestep_use_weights",
       gmm(f, h, data = d, weightsMatrix = w, vcov = "TrueFixed"))

# The same estimate by ivreg, with the covariances of sandwich, not centered.
# HC1 has the divisor n - k.
iv <- ivreg(dc ~ dy + rr | dc1 + dy1 + dy2 + rr1 + rr2, data = d)
add("ivreg_HC1", coef(iv), vcovHC(iv, type = "HC1"), NA)
add("ivreg_NeweyWest", coef(iv),
    NeweyWest(iv, lag = maxlag, prewhite = FALSE, adjust = FALSE), NA)

# Weight matrices alone: covariance of the moment conditions at the 2SLS
# estimate from sandwich::vcovHAC with sandwich = FALSE, not centered.
# vcovHAC divides by n, "flatkernel" of statsmodels divides lag i by n - i, so
# its lag weights are n / (n - i).
g <- Z * c(d$dc - model.matrix(f, d) %*% coef(iv))
class(g) <- "gmmFct"
addw <- function(case, lagweights) {
  s <- vcovHAC(g, weights = lagweights, prewhite = FALSE, adjust = FALSE,
               sandwich = FALSE)
  s <- s[lower.tri(s, diag = TRUE)]
  out[[length(out) + 1]] <<- data.frame(
    case = case, stat = paste0("s", seq_along(s)), value = s)
}
addw("S_bartlett", weightsAndrews(g, bw = maxlag + 1, kernel = "Bartlett",
                                  prewhite = FALSE))
addw("S_parzen", weightsAndrews(g, bw = maxlag + 1, kernel = "Parzen",
                                prewhite = FALSE))
addw("S_flat", n / (n - 0:maxlag))

# Nonlinear model: Euler equation with CRRA utility,
# E[z (1 - b1 * (c_t / c_{t-1})^(-b2) * R_t)] = 0
# with the gross return R and the growth of consumption scaled to a year
gc <- d$dc * 4 / 100
R <- 1 + d$rr / 100
Zn <- cbind(1, d$dc1, d$dc2, d$rr1)
x <- cbind(gc, R, Zn)
mom <- function(b, x) x[, 3:6] * c(1 - b[1] * exp(-b[2] * x[, 1]) * x[, 2])
grad <- function(b, x) {
  m <- exp(-b[2] * x[, 1]) * x[, 2]
  crossprod(x[, 3:6], cbind(-m, b[1] * x[, 1] * m)) / nrow(x)
}
nl <- function(...) gmm(mom, x, gradv = grad, method = "BFGS", prewhite = FALSE,
                        control = list(reltol = 1e-16, maxit = 1000), ...)
w <- solve(crossprod(Zn) / n)
r1 <- nl(t0 = c(1, 1), weightsMatrix = w, vcov = "HAC", kernel = "Bartlett",
         bw = maxlag + 1)
addgmm("nonlinear_hac_onestep", r1)
# gmm starts from W = I, statsmodels from W = (Z'Z/n)^-1, so the two-step
# estimate is computed with the weight matrix at the estimate r1. The
# covariance is that of the optimal weight matrix at the final estimate
s1 <- solve(r1$v)
r2 <- nl(t0 = coef(r1), weightsMatrix = s1, vcov = "HAC", kernel = "Bartlett",
         bw = maxlag + 1)
r2$vcov <- solve(crossprod(r2$G, solve(r2$v, r2$G))) / n
addgmm("nonlinear_hac_twoStep", r2)
# iid weights, proportional to (Z'Z/n)^-1
u <- 1 - coef(r1)[1] * exp(-coef(r1)[2] * gc) * R
addgmm("nonlinear_iid_twoStep",
       nl(t0 = coef(r1), weightsMatrix = w / mean((u - mean(u))^2),
          vcov = "TrueFixed"))
addgmm("nonlinear_hac_iterative",
       nl(t0 = coef(r1), type = "iterative", kernel = "Bartlett",
          bw = maxlag + 1, crit = 1e-12, itermax = 500))
addgmm("nonlinear_hac_cue",
       gmm(mom, x, gradv = grad, t0 = coef(r1), type = "cue", prewhite = FALSE,
           kernel = "Bartlett", bw = maxlag + 1, optfct = "nlminb",
           control = ctrl))

res <- do.call(rbind, out)
res$value <- sprintf("%.15g", res$value)
write.csv(res, "results_gmm_hac.csv", row.names = FALSE, quote = FALSE)
