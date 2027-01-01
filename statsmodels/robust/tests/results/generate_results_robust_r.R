# Reference values for RLM, norms, Huber's proposal 2, scale_trimmed, RLMDetS,
# RLMDetSMM and CovDetMCD, written to results_robust_r.csv.
#
# Run in this directory:  Rscript generate_results_robust_r.R
#
# R 4.6.2, MASS 7.3-66, robustbase 0.99-7, expectreg 0.54. covMcd needs
# robustbase >= 0.99-0, older versions scale the reweighted covariance with the
# observed fraction of observations instead of 0.975.
# Only two functions of expectreg are used, which need base R only. If the
# package is not installed, set EXPECTREG_SRC to its unpacked source.
library(MASS)
library(robustbase)

exp_src <- Sys.getenv("EXPECTREG_SRC")
if (nzchar(exp_src)) {
  source(file.path(exp_src, "R", "iprls.R"))
  source(file.path(exp_src, "R", "asyregpen.lsfit.R"))
} else {
  itpen.lsfit <- expectreg:::itpen.lsfit
  asyregpen.lsfit <- expectreg:::asyregpen.lsfit
}

out <- NULL
add <- function(case, ...) {
  dots <- list(...)
  for (nm in names(dots)) {
    v <- as.numeric(dots[[nm]])
    out <<- rbind(out, data.frame(case = case, stat = nm,
                                  value = sprintf("%.17g", v)))
  }
}

crime <- read.csv("../../../datasets/statecrime/statecrime.csv")
hbk <- as.matrix(read.csv("hbk.csv"))
y <- crime$murder
x <- cbind(const = 1, as.matrix(crime[c("urban", "poverty", "hs_grad", "single")]))
n <- nrow(x)

## M-estimation, MASS::rlm ---------------------------------------------------
# rlm wants psi(u) / u for deriv = 0 and psi'(u) for deriv = 1
psi_t <- function(c, df) function(u, deriv = 0) {
  v <- (u / c)^2 / df
  if (!deriv) 1 / (1 + v) else (1 - v) / (1 + v)^2
}
psi_ramsay <- function(a) function(u, deriv = 0)
  if (!deriv) exp(-a * abs(u)) else (1 - a * abs(u)) * exp(-a * abs(u))
psi_quartic <- function(c, k) function(u, deriv = 0) {
  v <- pmin(1, abs(u) / c)^k
  if (!deriv) (1 - v)^2 else (1 - v)^2 - 2 * k * v * (1 - v)
}
psi_andrew <- function(a) function(u, deriv = 0) {
  inside <- abs(u) <= a * pi
  if (!deriv) inside * ifelse(u == 0, 1, sin(u / a) / (u / a))
  else inside * cos(u / a)
}
psi_trim <- function(c) function(u, deriv = 0) as.numeric(abs(u) <= c)
psi_ls <- function(u, deriv = 0) rep(1, length(u))
psi_mq <- function(q, base, ...) function(u, deriv = 0)
  ifelse(u < 0, 1 - q, q) * base(u, ..., deriv = deriv)

norms <- list(
  huber = psi.huber, hampel = psi.hampel, biweight = psi.bisquare,
  andrew = psi_andrew(1.339), ramsay = psi_ramsay(0.3),
  quartic = psi_quartic(3.61752, 4), t1 = psi_t(2.3849, 1),
  t4 = psi_t(1.5, 4), trimmed = psi_trim(2), ls = psi_ls,
  mq20 = psi_mq(0.2, psi.huber, k = 1.345),
  mq70 = psi_mq(0.7, psi.huber, k = 1.345),
  ex20 = psi_mq(0.2, psi_ls), ex70 = psi_mq(0.7, psi_ls)
)
fit_rlm <- function(x, y, psi, ...)
  rlm(x, y, psi = psi, acc = 1e-13, maxit = 5000, ...)
add_rlm <- function(case, fit) {
  s <- summary(fit)
  add(case, params = coef(fit), scale = fit$s, bse = s$coefficients[, 2])
}
for (nm in names(norms)) add_rlm(paste0("rlm_", nm), fit_rlm(x, y, norms[[nm]]))
for (k2 in c(1.345, 2))
  add_rlm(sprintf("rlm_huber_prop2_%g", k2),
          fit_rlm(x, y, psi.huber, scale.est = "proposal 2", k2 = k2))

# asymptotic efficiency of the mean at the normal distribution, with
# E(psi'(z)) = E(z psi(z)), which includes the jumps of psi
efficiency <- function(psi) {
  e <- function(g) 2 * sum(vapply(split(0:15, 0:15), function(a)
    integrate(function(z) g(z) * z^2 * dnorm(z), a, a + 1, rel.tol = 1e-12,
              subdivisions = 1000L, stop.on.error = FALSE)$value, 1))
  e(psi)^2 / e(function(z) psi(z)^2)
}
for (nm in c("huber", "biweight", "ramsay", "quartic", "t1", "t4", "trimmed"))
  add(paste0("efficiency_", nm), eff = efficiency(norms[[nm]]))

## M-quantiles and expectiles, expectreg -------------------------------------
no_pen <- matrix(0, 1, ncol(x))
for (q in c(0.2, 0.7)) {
  mq <- itpen.lsfit(y, x, q, 0, no_pen, ncol(x), no_pen, 1.345)
  ex <- asyregpen.lsfit(y, x, q, 0, no_pen, ncol(x), no_pen)
  add(sprintf("expectreg_mq%g", 100 * q), params = mq$a)
  add(sprintf("expectreg_ex%g", 100 * q), params = ex$a)
}

## M-estimation with a fixed scale, second stage of lmrob ---------------------
start <- lm.fit(x, y)$coefficients
for (psi in c("bisquare", "hampel")) {
  cc <- if (psi == "bisquare") 4.685 else c(2, 4, 8)
  ctrl <- lmrob.control(psi = psi, tuning.psi = cc, max.it = 5000,
                        rel.tol = 1e-14)
  fit <- lmrob..M..fit(x, y, start, 1.5, ctrl, method = "M")
  stopifnot(fit$converged)
  add(paste0("fixed_scale_", psi), params = fit$coefficients)
}

## Location, and Huber's proposal 2 -------------------------------------------
# rlm on a constant: mu solves sum(psi((x - mu) / s)) = 0 at the final scale s
add("chem", data = chem)
one <- matrix(1, length(chem), 1)
for (nm in c("huber", "hampel", "biweight", "andrew", "ramsay", "quartic", "t1",
             "trimmed", "mq20")) {
  fit <- fit_rlm(one, chem, norms[[nm]])
  add(paste0("location_", nm), mu = coef(fit), scale = fit$s)
}
hm <- huberM(chem, k = 1.345, s = 0.5, tol = 1e-14)
add("location_huberM", mu = hm$mu, scale = hm$s)

for (k in c(1.5, 2, 2.5)) {
  h <- hubers(chem, k = k, mu = 3, tol = 1e-15)
  add(sprintf("hubers_mu_%g", k), mu = h$mu, scale = h$s)
  h <- hubers(chem, k = k, tol = 1e-15)
  add(sprintf("hubers_%g", k), mu = h$mu, scale = h$s)
}
fit <- fit_rlm(one, chem, psi.hampel, scale.est = "proposal 2", k2 = 1.5)
add("hubers_hampel", mu = coef(fit), scale = fit$s)

## Trimmed scale ---------------------------------------------------------------
# c_inv is the second moment of the reference distribution within its alpha and
# 1 - alpha quantiles, for the normal it follows from the MCD factor
trimmed_scale <- function(z, alpha, center, c_inv) {
  m <- floor(length(z) * alpha)
  zt <- sort(z)[(m + 1):(length(z) - m)]
  ctr <- switch(center, median = median(z), mean = mean(z),
                tmean = mean(z, trim = alpha))
  sqrt(((length(zt) - 1) * var(zt) + length(zt) * (mean(zt) - ctr)^2) /
         length(z) / c_inv)
}
for (alpha in c(0.05, 0.2)) {
  p <- 1 - 2 * alpha
  c_norm <- p / robustbase:::.MCDcons(1, p)
  b <- qt(1 - alpha, 4)
  c_t <- integrate(function(u) u^2 * dt(u, 4), -b, b, rel.tol = 1e-13)$value
  for (center in c("median", "mean", "tmean"))
    add(sprintf("trimmed_%s_%g", center, alpha),
        norm = trimmed_scale(chem, alpha, center, c_norm),
        t4 = trimmed_scale(chem, alpha, center, c_t))
  add(sprintf("trimmed_%g", alpha), corr_norm = 1 / c_norm, corr_t4 = 1 / c_t)
}

## S- and MM-regression, robustbase::lmrob -------------------------------------
# constants of statsmodels.robust._tables: c and scale bias by breakdown point,
# c by efficiency
s_const <- list("0.5" = c(1.547645, 0.1996), "0.25" = c(2.937015, 0.359419),
                "0.1" = c(5.182361, 0.447614))
mm_const <- c("0.85" = 3.44369, "0.95" = 4.685065, "0.99" = 7.041392)
# (psi, the H1 covariance of Huber): X'X, empirical moments, Huber's correction
bse_h1 <- function(fit)
  sqrt(diag(robustbase:::.vcov.w(fit, x = fit$x, cov.xwx = FALSE,
                                 cov.hubercorr = TRUE,
                                 cov.corrfact = "empirical",
                                 cov.dfcorr = "mn.vc", cov.resid = NULL)))
data_reg <- list(crime = data.frame(y = y, x[, -1]),
                 stackloss = data.frame(y = stackloss$stack.loss, stackloss[, 1:3]))
fit_lmrob <- function(dat, bp, eff, method) {
  set.seed(123)
  cs <- s_const[[bp]]
  # rho has maximum 1 in lmrob and c^2 / 6 in statsmodels
  ctrl <- lmrob.control(nResample = 5000, best.r.s = 20, tuning.chi = cs[1],
                        bb = cs[2] / (cs[1]^2 / 6), tuning.psi = mm_const[[eff]],
                        k.max = 5000, refine.tol = 1e-13, rel.tol = 1e-13,
                        maxit.scale = 5000, scale.tol = 1e-15, solve.tol = 1e-14,
                        max.it = 5000)
  ctrl$method <- method
  ctrl$cov <- ".vcov.w"
  lmrob(y ~ ., data = dat, control = ctrl, x = TRUE)
}
for (nm in names(data_reg)) {
  for (bp in names(s_const)) {
    fit <- fit_lmrob(data_reg[[nm]], bp, "0.95", "S")
    add(sprintf("lmrob_s_%s_%s", nm, bp), params = coef(fit), scale = fit$scale,
        bse = bse_h1(fit))
  }
  for (cfg in list(c("0.5", "0.95"), c("0.5", "0.85"), c("0.5", "0.99"),
                   c("0.25", "0.95"))) {
    fit <- fit_lmrob(data_reg[[nm]], cfg[1], cfg[2], "MM")
    add(sprintf("lmrob_mm_%s_%s_%s", nm, cfg[1], cfg[2]), params = coef(fit),
        scale = fit$scale, bse = bse_h1(fit))
  }
}

## MCD, robustbase::covMcd ------------------------------------------------------
p <- ncol(hbk)
# scalefn = mad gives the starting sets of statsmodels
mcd <- function(alpha, wgt = "01.original")
  covMcd(hbk, alpha = alpha, nsamp = "deterministic", use.correction = FALSE,
         scalefn = function(z) mad(z), wgtFUN = wgt)
# statsmodels rescales the squared distances by their median before trimming
wgt_median <- function(frac) function(d)
  as.numeric(d <= median(d) * qchisq(frac, p) / qchisq(0.5, p))
for (alpha in c(0.5, 0.6, 0.9)) {
  fit <- mcd(alpha)
  add(sprintf("mcd_%g", alpha), h = fit$quan, center = fit$center, cov = fit$cov,
      raw_center = fit$raw.center, raw_cov = fit$raw.cov,
      nobs_cov = sum(fit$raw.weights))
  for (frac in c(0.9, 0.975, 0.99)) {
    fit <- mcd(alpha, wgt_median(frac))
    # covMcd has the factor for 0.975 hard coded
    fac <- robustbase:::.MCDcons(p, frac) / robustbase:::.MCDcons(p, 0.975)
    add(sprintf("mcd_median_%g_%g", alpha, frac), center = fit$center,
        cov = fit$cov * fac, nobs_cov = sum(fit$raw.weights))
  }
}

write.csv(out, "results_robust_r.csv", row.names = FALSE, quote = FALSE)
