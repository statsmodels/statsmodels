# Reference values for fit_regularized (method "l1") of the discrete models
#
# Run in this directory: Rscript generate_results_l1.R
# Reads results_discrete_data.csv and results_count_data.csv, see the scripts
# generate_results_discrete.R and generate_results_count.R, and writes
# results_l1_r.json.
#
# Created with R 4.6.2, glmnet 5.0, MASS 7.3.66, survival 3.8.12,
# VGAM 1.1.14, numDeriv 2016.8.1.1, jsonlite 2.1.0
library(glmnet)
library(MASS)
library(survival)
library(numDeriv)
library(jsonlite)

d <- read.csv("results_discrete_data.csv")
d2 <- read.csv("results_count_data.csv")
x <- cbind(x1 = d$x1, x2 = d$x2, x3 = d$x3)
xc <- cbind(1, x)
w <- cbind(x1 = d2$x1, x2 = d2$x2)
wc <- cbind(1, w)
offset <- 0.1 * d$x3

# Objective function: -llf(b) + sum(alpha * |b|). glmnet minimizes
# -llf / nobs + lambda * |b|, so lambda = alpha / nobs.
#
# result() adds the standard errors, from the Hessian of the parameters that
# are not zero, and llf to the estimates par. nll is -llf.
result <- function(nll, par, alpha) {
  nonzero <- par != 0
  free <- function(b) {
    full <- par
    full[nonzero] <- b
    nll(full)
  }
  bse <- rep(NA, length(par))
  bse[nonzero] <- sqrt(diag(solve(hessian(free, par[nonzero]))))
  list(params = unname(par), bse = bse[nonzero], llf = -nll(par),
       nnz = sum(nonzero), alpha = alpha)
}
net <- function(x, y, family, alpha, ...) {
  lam <- alpha / NROW(y)
  fit <- glmnet(x, y, family = family, lambda = lam * c(100, 30, 10, 3, 1),
                standardize = FALSE, ...,
                control = list(thresh = 1e-24, maxit = 1e7, epsnr = 1e-15,
                               mxitnr = 1000))
  # fit$a0 is NULL for the Cox model
  c(fit$a0[5], as.matrix(fit$beta)[, 5])
}
# General solver, for the models that glmnet does not have: bounded
# optimization over the positive and negative parts, then Newton steps for the
# parameters that are not zero
solve_l1 <- function(nll, start, alpha) {
  k <- length(start)
  obj <- function(b) {
    v <- nll(b[1:k] - b[k + 1:k]) + sum(alpha * b)
    if (is.finite(v)) v else 1e10
  }
  opt <- optim(c(pmax(start, 0), pmax(-start, 0)), obj, method = "L-BFGS-B",
               lower = 0, control = list(factr = 10, maxit = 5000, pgtol = 0))
  par <- opt$par[1:k] - opt$par[k + 1:k]
  par[abs(par) < 1e-4] <- 0
  nonzero <- par != 0
  free <- function(b) {
    full <- par
    full[nonzero] <- b
    nll(full)
  }
  slope <- (alpha * sign(par))[nonzero]
  for (i in 1:5) {
    b <- par[nonzero]
    par[nonzero] <- b - solve(hessian(free, b), grad(free, b) + slope)
  }
  # optimality conditions
  g <- grad(nll, par)
  stopifnot(abs(g + alpha * sign(par))[nonzero] < 1e-5,
            abs(g[!nonzero]) < alpha[!nonzero])
  par
}
res <- list()

# Binary and Poisson models, all of x penalized, constant not
# -----------------------------------------------------------
a <- c(0, 15, 15, 15)
nll_bin <- function(link) function(b) {
  -sum(dbinom(d$y_bin, 1, make.link(link)$linkinv(drop(xc %*% b)), log = TRUE))
}
res$logit <- result(nll_bin("logit"), net(x, d$y_bin, "binomial", 15), a)
res$probit <- result(nll_bin("probit"), net(x, d$y_bin, binomial("probit"), 15), a)
nll_pois <- function(o) function(b) {
  -sum(dpois(d$y_count, exp(drop(xc %*% b) + o), log = TRUE))
}
a <- c(0, 60, 60, 60)
res$poisson <- result(nll_pois(0), net(x, d$y_count, "poisson", 60), a)
res$poisson_offset <- result(
  nll_pois(offset), net(x, d$y_count, "poisson", 60, offset = offset), a)
nll_geom <- function(b) -sum(dnbinom(d$y_count, mu = exp(drop(xc %*% b)),
                                     size = 1, log = TRUE))
res$geometric <- result(
  nll_geom, net(x, d$y_count, negative.binomial(1), 60 / 3), a / 3)

# Multinomial logit: stratified Cox model with the categories as alternatives
# ---------------------------------------------------------------------------
n <- nrow(d)
long <- expand.grid(id = seq_len(n), cat = 0:2)
z <- cbind((long$cat == 1) * xc[long$id, ], (long$cat == 2) * xc[long$id, ])
case <- as.integer(long$cat == d$y_cat[long$id])
nll_mn <- function(b) {
  eta <- cbind(0, xc %*% b[1:4], xc %*% b[5:8])
  -sum(eta[cbind(seq_len(n), d$y_cat + 1)] - log(rowSums(exp(eta))))
}
pf <- c(0, 1, 1, 1, 0, 1, 1, 1)
# penalty.factor is rescaled to sum to 8
b <- net(z, stratifySurv(Surv(rep(1, nrow(long)), case), long$id), "cox",
         10 * sum(pf) / 8, penalty.factor = pf, cox.ties = "breslow")
res$mnlogit <- result(nll_mn, b, 10 * pf)

# NB2: alternate between glmnet with fixed theta and the MLE of theta
# -------------------------------------------------------------------
nbp <- function(p) function(y, mu, alpha) {
  dnbinom(y, mu = mu, size = mu^(2 - p) / alpha, log = TRUE)
}
gpp <- function(p) function(y, mu, alpha) {
  VGAM::dgenpois2(y, meanpar = mu, disppar = alpha * mu^(p - 2), log = TRUE)
}
count_nll <- function(dens, y, xc) function(b) {
  k <- length(b)
  if (b[k] <= 0) return(1e10)
  -sum(dens(y, exp(drop(xc %*% b[-k])), b[k]))
}
theta <- 2
for (i in 1:60) {
  b <- net(x, d$y_count, negative.binomial(theta), 20)
  old <- theta
  theta <- as.numeric(theta.ml(d$y_count, exp(drop(xc %*% b)), limit = 100,
                               eps = 1e-14))
  if (abs(theta / old - 1) < 1e-13) break
}
a <- c(0, 20, 20, 20, 0)
nll <- count_nll(nbp(2), d$y_count, xc)
res$nb2 <- result(nll, c(b, 1 / theta), a)
# the general solver gives the same estimates
stopifnot(all.equal(solve_l1(nll, c(1, 0.2, -0.1, 0.1, 0.5), a),
                    unname(c(b, 1 / theta)), tolerance = 1e-7))
start <- c(1, 0.2, -0.1, 0.1, 0.3)
general <- function(nll, start, a) result(nll, solve_l1(nll, start, a), a)
res$nb1 <- general(count_nll(nbp(1), d$y_count, xc), start, a)
res$gp1 <- general(count_nll(gpp(1), d$y_count, xc), start, a)
res$gp2 <- general(count_nll(gpp(2), d$y_count, xc), start, a)

# Zero-inflated models, on results_count_data.csv
# -----------------------------------------------
zi <- function(dens, y) function(b) {
  k <- length(b)
  if (k == 6 && b[k] <= 0) return(1e10)
  p <- plogis(drop(wc[, 1:2] %*% b[1:2]))
  l <- dens(y, exp(drop(wc %*% b[3:5])), b[k])
  -sum(ifelse(y == 0, log(p + (1 - p) * exp(l)), log1p(-p) + l))
}
a <- c(0, 10, 0, 40, 40, 0)
start <- c(-1, 0.3, 1, 0.2, -0.2, 0.3)
res$zip <- general(zi(function(y, mu, a) dpois(y, mu, log = TRUE), d2$y_zip),
                   start[1:5], a[1:5])
res$zinb2 <- general(zi(nbp(2), d2$y_zinb2), start, a)
res$zigp1 <- general(zi(gpp(1), d2$y_zigp1), start, a)

# Truncated and hurdle models
# ---------------------------
trunc <- function(dens, y) {
  keep <- y > 0
  function(b) {
    if (length(b) == 4 && b[4] <= 0) return(1e10)
    mu <- exp(drop(wc[keep, ] %*% b[1:3]))
    -sum(dens(y[keep], mu, b[4]) - log1p(-exp(dens(rep(0, sum(keep)), mu, b[4]))))
  }
}
pois <- function(y, mu, a) dpois(y, mu, log = TRUE)
# zero part with a Poisson distribution: binomial with cloglog link
y <- d2$y_hurdle
b_zero <- net(w, as.integer(y > 0), binomial("cloglog"), 40)
nll_zero <- function(b) -sum(dbinom(y > 0, 1, -expm1(-exp(drop(wc %*% b))), log = TRUE))
res$hurdle_zero <- result(nll_zero, b_zero, c(0, 40, 40))
start <- c(1, 0.2, -0.2, 0.4)
res$trunc_poisson <- general(trunc(pois, y), start[1:3], c(0, 40, 40))
res$trunc_nb2 <- general(trunc(nbp(2), y), start, c(0, 40, 40, 0))
res$trunc_gp2 <- general(trunc(gpp(2), y), start, c(0, 40, 40, 0))

write_json(res, "results_l1_r.json", digits = NA, auto_unbox = TRUE,
           pretty = TRUE)
