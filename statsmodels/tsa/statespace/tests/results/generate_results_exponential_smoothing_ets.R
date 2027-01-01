# Further reference values for statespace ExponentialSmoothing
# (tests in test_exponential_smoothing.py)
#
# Created with R 4.6.2, forecast 9.1.0
# Run from this directory: Rscript generate_results_exponential_smoothing_ets.R
# Output: results_exponential_smoothing_ets_R.csv, with one row per number
library(forecast)

macro <- read.csv("../../../../datasets/macrodata/macrodata.csv")
elec <- read.csv("../../../../datasets/elec_equip/elec_equip.csv")[1:120, 2]
nile <- ts(read.csv("../../../../datasets/nile/nile.csv")$volume)
gdp <- ts(100 * log(macro$realgdp[1:80]))
elec <- ts(elec, frequency = 12)

file <- "results_exponential_smoothing_ets_R.csv"
cat("case,name,value\n", file = file)
save <- function(case, ...) {
  out <- list(...)
  for (name in names(out)) {
    write.table(data.frame(case, name, format(as.numeric(out[[name]]),
                                              digits = 15, trim = TRUE)),
                file, append = TRUE, sep = ",", row.names = FALSE,
                col.names = FALSE, quote = FALSE)
  }
}

# The initial states that minimize the sum of squared errors at given
# smoothing parameters: the errors of ets are linear in the initial states
concentrated <- function(y, trend, season, damped, par) {
  m <- frequency(y)
  k <- 1 + (trend == "A") + (season == "A") * (m - 1)
  errors <- function(x0) {
    if (season == "A") {
      s <- tail(x0, m - 1)
      x0 <- c(x0, -sum(s))
    }
    par <- as.list(par)
    beta <- if (trend == "A") par$beta else 0
    gamma <- if (season == "A") par$gamma else 0
    phi <- if (damped) par$phi else 1
    forecast:::pegelsresid.C(y, m, x0, "A", trend, season, damped, par$alpha,
                             beta, gamma, phi, 1)$e
  }
  e0 <- errors(rep(0, k))
  X <- sapply(1:k, function(i) e0 - errors(replace(rep(0, k), i, 1)))
  fit <- lm.fit(X, e0)
  list(x0 = fit$coefficients, sse = sum(fit$residuals^2))
}

case <- function(name, y, trend, season, damped = FALSE, h = 26) {
  model <- paste0("A", trend, season)
  fit <- ets(y, model, damped = damped, opt.crit = "lik", nmse = 1)
  fc <- forecast(fit, h, level = 80)
  save(name, par = fit$par, sigma2 = fit$sigma2, mean = fc$mean,
       lower = fc$lower, upper = fc$upper, sse = sum(fit$residuals^2))
  x <- concentrated(y, trend, season, damped, fit$par)
  save(name, concentrated = x$x0, concentrated_sse = x$sse)
  save(name, heuristic = forecast:::initstate(y, trend, season))
}
case("ANN", nile, "N", "N")
case("AAN", gdp, "A", "N")
case("AAdN", gdp, "A", "N", TRUE)
case("ANA", elec, "N", "A")
case("AAA", elec, "A", "A")
