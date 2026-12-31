## Reference values for ARIMA: trends, exog, seasonal and sparse models, fixed
## parameters, forecasts, and feasible GLS with the ARMA estimators
##
## R 4.6.2 (stats, datasets), nlme 3.1-170, itsmr 1.11, jsonlite
## Run from this directory: Rscript generate_results_arima.R
## Writes results_arima_r.json, including the R data sets that are used
suppressPackageStartupMessages(library(nlme))
macro <- read.csv("../../../datasets/macrodata/macrodata.csv")
infl <- macro$infl
unemp <- macro$unemp
gdp <- 100 * log(macro$realgdp)
air <- log(as.numeric(AirPassengers))
drivers <- log(as.numeric(Seatbelts[, "drivers"]))
sb_exog <- cbind(petrol = log(as.numeric(Seatbelts[, "PetrolPrice"])),
                 law = as.numeric(Seatbelts[, "law"]))

## Estimates and forecasts of h periods, with future regressors newx
run <- function(y, order, seasonal = c(0, 0, 0), s = NA, xreg = NULL, newx = NULL,
                mean = TRUE, fixed = NULL, h = 12) {
  m <- arima(y, order = order, seasonal = list(order = seasonal, period = s),
             xreg = xreg, include.mean = mean, fixed = fixed,
             transform.pars = is.null(fixed), method = "ML",
             optim.control = list(maxit = 1000, reltol = 1e-14))
  p <- predict(m, n.ahead = h, newxreg = newx)
  list(names = names(coef(m)), params = unname(coef(m)), sigma2 = m$sigma2,
       bse_names = I(rownames(m$var.coef)), bse = I(unname(sqrt(diag(m$var.coef)))),
       llf = m$loglik, forecast = as.numeric(p$pred), forecast_se = as.numeric(p$se))
}
n <- length(infl)
tt <- 1:n
t2 <- n + 1:12
nd <- length(drivers)
i <- 1:(nd - 12) # the last year is forecast
out <- list(
  data = list(air = air, drivers = drivers, petrol = sb_exog[, 1], law = sb_exog[, 2]),
  arima = list(
    c = run(infl, c(1, 0, 1)),
    t = run(infl, c(1, 0, 1), xreg = tt, newx = t2, mean = FALSE),
    ct = run(infl, c(1, 0, 1), xreg = tt, newx = t2),
    trend_offset = run(infl[51:n], c(1, 0, 1), xreg = 51:n, newx = t2),
    ## a trend with d = 1 is a drift
    drift = run(gdp, c(1, 1, 1), xreg = tt, newx = t2),
    sparse = run(infl, c(3, 0, 0), fixed = c(NA, 0, NA, NA)),
    seasonal = run(air, c(0, 1, 1), c(0, 1, 1), 12),
    seasonal_ar = run(drivers, c(1, 0, 0), c(1, 0, 0), 12),
    seasonal_exog = run(drivers[i], c(1, 0, 0), c(1, 0, 0), 12, xreg = sb_exog[i, ],
                        newx = sb_exog[-i, ]),
    fixed = run(infl, c(1, 0, 1), fixed = c(0.9, NA, NA)),
    fixed_seasonal = run(air, c(0, 1, 1), c(0, 1, 1), 12, fixed = c(NA, -0.5))
  )
)

## A quadratic trend: estimated with t / 100, since the steps of the optimizer and
## of the numerical Hessian do not suit the scale of t^2
s1 <- tt / 100
s2 <- t2 / 100
ctt <- run(infl, c(1, 0, 1), xreg = cbind(s1, s1^2), newx = cbind(s2, s2^2))
scale <- c(1, 1, 1, 100, 100^2)
ctt$params <- ctt$params / scale
ctt$bse <- I(ctt$bse / scale)
out$arima$ctt <- ctt

## Impulse responses, ARMA(1, 1) at the estimates of model c
b <- out$arima$c$params
out$irf <- c(1, ARMAtoMA(ar = b[1], ma = b[2], lag.max = 12))

## Feasible GLS with AR(2) errors, iterated to convergence: the errors are
## estimated by Yule-Walker or by Burg's method (from stats) and the regression
## by nlme::gls with a fixed AR(2) correlation
x <- cbind(1, unemp)
d <- data.frame(infl, unemp)
fgls <- function(ar_est) {
  beta <- coef(lm(infl ~ unemp, d))
  for (it in 1:200) {
    a <- ar_est(infl - x %*% beta)
    m <- gls(infl ~ unemp, d, correlation = corARMA(value = a, p = 2, fixed = TRUE),
             method = "ML")
    if (max(abs(coef(m) - beta)) < 1e-12) break
    beta <- coef(m)
  }
  unname(c(coef(m), a))
}
out$fgls <- list(
  yule_walker = fgls(function(e) {
    ar.yw(as.numeric(e), aic = FALSE, order.max = 2, demean = FALSE)$ar
  }),
  burg = fgls(function(e) {
    ar.burg(as.numeric(e), aic = FALSE, order.max = 2, demean = FALSE)$ar
  })
)

## Hannan-Rissanen with the bias correction, which is one Gauss-Newton step for
## the conditional sum of squares from the estimates of the regression (hannan).
## The leading zeros make the start of the recursions the same in all steps.
## With p > q hannan drops more observations than Brockwell and Davis (2016).
x <- c(0, 0, LakeHuron - mean(LakeHuron))
hr <- function(p, q) {
  start <- itsmr::hannan(x, p, q)
  start <- c(start$phi[seq_len(p)], start$theta)
  css_resid <- function(b) {
    e <- numeric(length(x))
    for (t in 3:length(x)) {
      e[t] <- x[t] - sum(b[1:p] * x[t - 1:p]) - sum(b[p + 1:q] * e[t - 1:q])
    }
    e
  }
  zero <- numeric(length(x))
  step <- nls(zero ~ css_resid(b), start = list(b = start), control = nls.control(
    maxiter = 1, warnOnly = TRUE, nDcentral = TRUE))
  list(step2 = start, step3 = unname(coef(step)))
}
out$hannan_rissanen <- list(x = x, arma11 = suppressWarnings(hr(1, 1)),
                            arma12 = suppressWarnings(hr(1, 2)))
jsonlite::write_json(out, "results_arima_r.json", digits = NA, auto_unbox = TRUE)
