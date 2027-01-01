# Reference values for the components, forecasts and estimates of
# UnobservedComponents (tests in test_structural.py)
#
# Created with R 4.6.2, KFAS 1.6.0, numDeriv 2016.8-1.1
# Run from this directory:  Rscript generate_results_ucm_components.R
# Output: results_ucm_components_R.csv, results_ucm_estimates_R.csv
library(KFAS)
library(numDeriv)

macro <- read.csv("../../../../datasets/macrodata/macrodata.csv")

# --- Components and forecasts at given parameters ---------------------------
# 60 quarters with four missing values, followed by a forecast horizon of 8
nobs <- 60
h <- 8
dta <- data.frame(y = macro$unemp[1:(nobs + h)], x = macro$infl[1:(nobs + h)])
dta$y[c(21, 22, 23, 41, (nobs + 1):(nobs + h))] <- NA

# Every component; damped cycle, AR(2), regression coefficient in the state
full <- SSModel(y ~
  SSMregression(~ x, data = dta) +
  SSMtrend(2, Q = list(matrix(0.02), matrix(0.003))) +
  SSMseasonal(4, Q = matrix(0.01), sea.type = "dummy") +
  SSMcycle(10, Q = matrix(0.04), damping = 0.9) +
  SSMarima(ar = c(0.5, -0.3), Q = matrix(0.05)),
  data = dta, H = matrix(0.1))

# Two trigonometric seasonals, both with fewer than the maximum harmonics
trig <- SSModel(y ~
  SSMtrend(1, Q = matrix(0.05)) +
  SSMseasonal(12, Q = 0.004, sea.type = "trigonometric", harmonics = 1:4) +
  SSMseasonal(7, Q = 0.002, sea.type = "trigonometric", harmonics = 1:2),
  data = dta, H = matrix(0.1))

# Deterministic seasonal and (undamped) cycle
deterministic <- SSModel(y ~
  SSMtrend(2, Q = list(matrix(0.02), matrix(0))) +
  SSMseasonal(4, Q = matrix(0), sea.type = "dummy") +
  SSMcycle(10, Q = matrix(0)),
  data = dta, H = matrix(0.1))

# (Co)variance of the sum of a set of states
var_sum <- function(P, ix) apply(P[ix, ix, , drop = FALSE], 3, sum)

components <- function(prefix, mod, groups) {
  kf <- KFS(mod, filtering = "state", smoothing = c("state", "mean"))
  out <- list(kf$logLik, kf$d, kf$muhat[, 1],
              sqrt(kf$V_mu[1, 1, ] + mod$H[1, 1, 1]))
  names(out) <- c("llf", "d", "muhat", "forecast.se")
  for (g in names(groups)) {
    ix <- groups[[g]]
    att <- rowSums(kf$att[, ix, drop = FALSE])
    Ptt <- var_sum(kf$Ptt, ix)
    if (kf$d > 0) att[1:kf$d] <- Ptt[1:kf$d] <- NA
    out[[paste0(g, ".filtered")]] <- att
    out[[paste0(g, ".filtered_cov")]] <- Ptt
    out[[paste0(g, ".smoothed")]] <- rowSums(kf$alphahat[, ix, drop = FALSE])
    out[[paste0(g, ".smoothed_cov")]] <- var_sum(kf$V, ix)
  }
  names(out) <- paste0(prefix, ".", names(out))
  lapply(out, function(v) c(v, rep(NA, nobs + h - length(v))))
}

ix <- function(mod, name) match(name, rownames(mod$a1))
states <- rownames(trig$a1)
trig12 <- grep("^sea_trig[0-9]", states)[1:4]
trig7 <- grep("^sea_trig[0-9]", states)[5:6]
out <- c(
  components("full", full, list(
    level = ix(full, "level"), trend = ix(full, "slope"),
    seasonal = ix(full, "sea_dummy1"), cycle = ix(full, "cycle"),
    autoregressive = ix(full, "arima1"),
    regression_coefficients = ix(full, "x"))),
  components("trig", trig, list(
    level = ix(trig, "level"), freq_seasonal0 = trig12,
    freq_seasonal1 = trig7)),
  components("deterministic", deterministic, list(
    level = ix(deterministic, "level"), trend = ix(deterministic, "slope"),
    seasonal = ix(deterministic, "sea_dummy1"),
    cycle = ix(deterministic, "cycle")))
)
write.csv(format(as.data.frame(out), digits = 15, trim = TRUE),
          "results_ucm_components_R.csv", row.names = FALSE, quote = FALSE)

# --- Maximum likelihood estimates and standard errors ------------------------
# Exact diffuse initialization. Variances are estimated in logs, then the
# inverse Hessian of the loglikelihood is computed with respect to the
# parameters in the order and scale of statsmodels.
nile <- read.csv("../../../../datasets/nile/nile.csv")$volume
elec <- 100 * log(read.csv("../../../../datasets/elec_equip/elec_equip.csv")[, 2])
gdp <- 100 * log(macro$realgdp)
govt <- 100 * log(macro$realgovt)
infl <- macro$infl
unemp <- macro$unemp
x <- macro$tbilrate

m <- matrix
specs <- list(
  dconstant = list(nile, function(p) SSModel(nile ~ SSMtrend(1, Q = m(0)),
    H = m(p[1])), 20000),
  llevel = list(nile, function(p) SSModel(nile ~ SSMtrend(1, Q = m(p[2])),
    H = m(p[1])), c(15000, 1500)),
  rwalk = list(unemp, function(p) SSModel(unemp ~ SSMtrend(1, Q = m(p[1])),
    H = m(0)), 0.1),
  dtrend = list(nile, function(p) SSModel(nile ~
    SSMtrend(2, Q = list(m(0), m(0))), H = m(p[1])), 20000),
  lldtrend = list(infl, function(p) SSModel(infl ~
    SSMtrend(2, Q = list(m(p[2]), m(0))), H = m(p[1])), c(2, 0.5)),
  rwdrift = list(gdp, function(p) SSModel(gdp ~
    SSMtrend(2, Q = list(m(p[1]), m(0))), H = m(0)), 0.7),
  lltrend = list(govt, function(p) SSModel(govt ~
    SSMtrend(2, Q = list(m(p[2]), m(p[3]))), H = m(p[1])), c(0.6, 2, 0.1)),
  strend = list(unemp, function(p) SSModel(unemp ~
    SSMtrend(2, Q = list(m(0), m(p[2]))), H = m(p[1])), c(0.001, 0.07)),
  rtrend = list(unemp, function(p) SSModel(unemp ~
    SSMtrend(2, Q = list(m(0), m(p[1]))), H = m(0)), 0.08),
  damped_cycle = list(gdp, function(p) SSModel(gdp ~
    SSMtrend(2, Q = list(m(p[1]), m(0))) +
    SSMcycle(2 * pi / p[3], Q = m(p[2]), damping = p[4]), H = m(0)),
    c(0.3, 0.3, 2 * pi / 20, 0.85)),
  seasonal = list(elec, function(p) SSModel(elec ~ SSMtrend(1, Q = m(p[1])) +
    SSMseasonal(12, Q = m(p[2]), sea.type = "dummy"), H = m(0)), c(4, 0.4)),
  ar2_exog = list(infl, function(p) {
    e <- infl - p[4] * x
    SSModel(e ~ -1 + SSMarima(ar = p[2:3], Q = m(p[1])), H = m(0))
  }, c(5, 0.4, 0.2, 0.8))
)

cat("spec,param,estimate,bse,llf\n", file = "results_ucm_estimates_R.csv")
for (name in names(specs)) {
  build <- specs[[name]][[2]]
  start <- specs[[name]][[3]]
  scale <- abs(start)
  nll <- function(p) {
    mod <- tryCatch(build(p), error = function(e) NULL)
    if (is.null(mod)) return(1e10)
    -logLik(mod, check.model = FALSE)
  }
  p <- start
  for (i in 1:3) {
    p <- nlminb(p / scale, function(q) nll(q * scale),
                control = list(rel.tol = 1e-15, x.tol = 1e-12))$par * scale
  }
  for (i in 1:3) {  # Newton steps to polish the optimum
    fn <- function(q) nll(q * p)
    step <- solve(hessian(fn, rep(1, length(p))), grad(fn, rep(1, length(p))))
    p <- p * (1 - step)
  }
  H <- hessian(function(q) nll(q * p), rep(1, length(p)))
  bse <- sqrt(diag(solve(H))) * abs(p)
  write.table(
    data.frame(name, seq_along(p), format(p, digits = 15, trim = TRUE),
               format(bse, digits = 10, trim = TRUE),
               format(-nll(p), digits = 15)),
    "results_ucm_estimates_R.csv", append = TRUE, sep = ",",
    row.names = FALSE, col.names = FALSE, quote = FALSE)
}
