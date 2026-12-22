# Reference values for statsmodels/tsa/statespace/tests/test_tbats.py
#
# Run from this directory with
#   Rscript tbats.R
# R 4.6.2, forecast 9.0.2 (on Windows). Writes results_tbats_R.json, with 13
# significant digits. "components" are the columns of tbats.components()
# without the observed series; its "season" columns are the seasonal component
# of the previous period (the part of the one-step forecast).
# "forecast_biasadj" are the forecasts with biasadj = TRUE, the approximate
# mean instead of the median after the inverse Box-Cox transformation, and
# "seasadj" is seasadj() of the fit (only for seasonal models).
#
# Only the fitted values, parameters and forecasts that forecast::tbats
# produces are used; no code from forecast (GPL) is copied to statsmodels.
# The tests evaluate the statsmodels model at the R parameters, so the
# results do not depend on the optimizer.
library(forecast)
library(jsonlite)

macro <- read.csv("../../../../datasets/macrodata/macrodata.csv")
realgdp <- log(macro$realgdp) * 400

elec <- read.csv("../../../../datasets/elec_equip/elec_equip.csv")
elec <- ts(elec[, 2], frequency = 12, start = c(1995, 1))

co2 <- read.csv("../../../../datasets/co2/co2.csv")
co2 <- tail(co2$co2, 520)

multi <- read.csv("tbats_multiple_seasonal.csv")$y

extract <- function(fit, h = 24) {
  fc <- forecast(fit, h = h, level = c(80, 95))
  comp <- tbats.components(fit)
  list(
    components = lapply(as.data.frame(unclass(comp))[, -1, drop = FALSE],
      as.numeric),
    lambda = if (is.null(fit$lambda)) NA else fit$lambda,
    alpha = fit$alpha,
    beta = if (is.null(fit$beta)) NA else fit$beta,
    damping = if (is.null(fit$damping.parameter)) NA else fit$damping.parameter,
    gamma_one = if (is.null(fit$gamma.one.values)) NA else fit$gamma.one.values,
    gamma_two = if (is.null(fit$gamma.two.values)) NA else fit$gamma.two.values,
    ar = if (is.null(fit$ar.coefficients)) NA else as.numeric(fit$ar.coefficients),
    ma = if (is.null(fit$ma.coefficients)) NA else as.numeric(fit$ma.coefficients),
    seasonal_periods = if (is.null(fit$seasonal.periods)) NA else fit$seasonal.periods,
    k = if (is.null(fit$k.vector)) NA else fit$k.vector,
    seed_states = as.numeric(fit$seed.states),
    likelihood = fit$likelihood,
    aic = fit$AIC,
    variance = fit$variance,
    errors = as.numeric(fit$errors),
    forecast = as.numeric(fc$mean),
    lower80 = as.numeric(fc$lower[, 1]),
    upper80 = as.numeric(fc$upper[, 1]),
    lower95 = as.numeric(fc$lower[, 2]),
    upper95 = as.numeric(fc$upper[, 2]),
    forecast_biasadj = as.numeric(
      forecast(fit, h = h, level = c(80, 95), biasadj = TRUE)$mean),
    seasadj = if (is.null(fit$seasonal.periods)) NA else
      as.numeric(seasadj(fit))
  )
}

res <- list()

# Non-seasonal (BATS without seasonality), damped and undamped trend
res$macro_damped <- extract(tbats(realgdp, use.box.cox = FALSE,
  use.trend = TRUE, use.damped.trend = TRUE, use.arma.errors = FALSE))
res$macro_trend <- extract(tbats(realgdp, use.box.cox = FALSE,
  use.trend = TRUE, use.damped.trend = FALSE, use.arma.errors = FALSE))
res$macro_level <- extract(tbats(realgdp, use.box.cox = FALSE,
  use.trend = FALSE, use.damped.trend = FALSE, use.arma.errors = FALSE))

# Monthly, Box-Cox, trend
res$elec_boxcox <- extract(tbats(elec, use.box.cox = TRUE,
  use.trend = TRUE, use.damped.trend = FALSE, use.arma.errors = FALSE))

# Weekly, non-integer period, damped trend
res$co2_weekly <- extract(tbats(co2, seasonal.periods = 52.18,
  use.box.cox = FALSE, use.trend = TRUE, use.damped.trend = TRUE,
  use.arma.errors = FALSE))

# Two seasonal periods, ARMA errors selected by tbats
res$multi_arma <- extract(tbats(multi, seasonal.periods = c(7, 30.4375),
  use.box.cox = FALSE, use.trend = FALSE, use.damped.trend = FALSE,
  use.arma.errors = TRUE))

# Fixed ARMA orders. tbats chooses the ARMA order itself, so these use the
# internal fitting function with a fixed number of harmonics (k = 2, 3).
fit_fixed <- function(y, periods, k, ar, ma, box_cox = FALSE, trend = FALSE,
                      damped = FALSE) {
  forecast:::fitSpecificTBATS(y, use.box.cox = box_cox, use.beta = trend,
    use.damping = damped, seasonal.periods = periods, k.vector = k,
    ar.coefs = ar, ma.coefs = ma)
}
res$multi_ar2 <- extract(fit_fixed(multi, c(7, 30.4375), c(2, 3),
  ar = c(0, 0), ma = NULL))
res$multi_ma1 <- extract(fit_fixed(multi, c(7, 30.4375), c(2, 3),
  ar = NULL, ma = c(0)))
res$multi_arma11_trend <- extract(fit_fixed(multi, c(7, 30.4375), c(2, 3),
  ar = c(0), ma = c(0), trend = TRUE, damped = TRUE))
res$elec_arma21_boxcox <- extract(fit_fixed(as.numeric(elec), 12, 4,
  ar = c(0, 0), ma = c(0), box_cox = TRUE, trend = TRUE))

writeLines(toJSON(res, digits = I(13), auto_unbox = TRUE, na = "null"),
  "results_tbats_R.json")
for (nm in names(res)) {
  r <- res[[nm]]
  cat(nm, ": lambda", r$lambda, "alpha", r$alpha, "beta", r$beta, "phi",
    r$damping, "g1", r$gamma_one, "g2", r$gamma_two, "ar", r$ar, "ma", r$ma,
    "k", r$k, "lik", r$likelihood, "aic", r$aic, "n_seed",
    length(r$seed_states), "\n")
}
