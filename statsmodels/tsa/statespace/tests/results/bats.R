# Results of forecast::bats (forecast 9.0.2, R 4.6.2) for test_tbats.py.
# Run from this directory: Rscript bats.R
suppressMessages({library(forecast); library(jsonlite)})
multi <- read.csv("tbats_multiple_seasonal.csv")$y
usacc <- as.numeric(USAccDeaths)
cases <- list(
  usacc_trend = list(y = usacc, args = list(use.box.cox = FALSE, use.trend = TRUE, use.damped.trend = FALSE, use.arma.errors = FALSE, seasonal.periods = 12)),
  usacc_bc_damped = list(y = usacc, args = list(use.box.cox = TRUE, use.trend = TRUE, use.damped.trend = TRUE, use.arma.errors = TRUE, seasonal.periods = 12)),
  multi_7_30 = list(y = multi, args = list(use.box.cox = FALSE, use.trend = FALSE, use.arma.errors = FALSE, seasonal.periods = c(7, 30)))
)
out <- list()
for (nm in names(cases)) {
  cs <- cases[[nm]]
  fit <- do.call(bats, c(list(y = cs$y, use.parallel = FALSE), cs$args))
  out[[nm]] <- list(periods = fit$seasonal.periods, lambda = fit$lambda, alpha = fit$alpha,
    beta = fit$beta, phi = fit$damping.parameter, gamma = fit$gamma.values,
    seeds = as.numeric(fit$seed.states), likelihood = fit$likelihood,
    fitted = as.numeric(fit$fitted.values), forecast = as.numeric(forecast(fit, h = 12)$mean),
    name = as.character(fit))
}
# The automatic selection, without the series in the file
auto <- bats(usacc, seasonal.periods = 12, use.parallel = FALSE)
out$usacc <- list(y = usacc, name = as.character(auto), aic = auto$AIC)
write_json(out, "results_bats_R.json", digits = NA, auto_unbox = TRUE, null = "null", na = "null")
