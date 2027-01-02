# Reference values for the forecasts and diagnostics of SARIMAX, and for
# regression coefficients in the state vector and measurement error
# (tests in test_sarimax.py)
#
# Created with R 4.6.2, stats, forecast 9.1.0, KFAS 1.6.0
# Run from this directory:  Rscript generate_results_sarimax_forecast.R
# Output: results_sarimax_forecast_R.csv, with one row per number
library(forecast)
library(KFAS)

macro <- read.csv("../../../../datasets/macrodata/macrodata.csv")
elec <- 100 * log(read.csv("../../../../datasets/elec_equip/elec_equip.csv")[, 2])
gdp <- 100 * log(macro$realgdp)
infl <- macro$infl
infl_missing <- replace(infl, c(11, 50:54, 203), NA)

file <- "results_sarimax_forecast_R.csv"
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

# --- Forecasts, information criteria and roots ------------------------------
control <- list(reltol = 1e-14, maxit = 1000)
arima_case <- function(case, y, order, seasonal = c(0, 0, 0), period = NA,
                       xreg = NULL, newxreg = NULL, include.mean = FALSE,
                       h = 12) {
  fit <- stats::arima(y, order, list(order = seasonal, period = period),
                      xreg = xreg, include.mean = include.mean, method = "ML",
                      optim.control = control)
  # Prediction standard errors, treating the parameters as known
  pred <- predict(fit, n.ahead = h, newxreg = newxreg)
  n <- fit$nobs
  k <- length(fit$coef) + 1
  save(case, coef = fit$coef, sigma2 = fit$sigma2, llf = fit$loglik,
       pred = pred$pred, se = pred$se,
       aic = AIC(fit), bic = AIC(fit, k = log(n)),
       hqic = AIC(fit, k = 2 * log(log(n))))
  # Residual diagnostics
  r <- as.numeric(residuals(fit))
  r <- r[!is.na(r)]
  if (sum(order[2], seasonal[2]) == 0) {
    save(case,
         boxpierce = Box.test(r, 8, "Box-Pierce")$statistic,
         boxpierce_pvalue = Box.test(r, 8, "Box-Pierce")$p.value,
         ljungbox = Box.test(r, 8, "Ljung-Box")$statistic)
    # Break in variance: ratio of the sums of squares of the last and the
    # first third, F(m, m), or the log of it, asymptotically normal with a
    # variance that depends on the kurtosis
    m <- round(length(r) / 3)
    H <- sum(tail(r, m)^2) / sum(head(r, m)^2)
    f <- c(pf(H, m, m, lower.tail = FALSE), pf(H, m, m))
    both <- c(tail(r, m), head(r, m))
    se <- sqrt(2 * (mean(both^4) / mean(both^2)^2 - 1) / m)
    z <- c(pnorm(log(H) / se, lower.tail = FALSE), pnorm(log(H) / se))
    save(case, H = H, H_pvalue_f = c(f, 2 * min(f)),
         H_pvalue_log = c(z, 2 * min(z)))
  }
  fit
}

fit <- arima_case("arma_mean", infl, c(2, 0, 1), include.mean = TRUE)
save("arma_mean", aicc = Arima(infl, c(2, 0, 1), method = "ML",
                               optim.control = control)$aicc,
     ar_modulus = Mod(polyroot(c(1, -fit$coef[1:2]))),
     ma_modulus = Mod(polyroot(c(1, fit$coef[3]))))
invisible(arima_case("arima", gdp, c(1, 1, 1)))
invisible(arima_case("sarima", elec, c(0, 1, 1), c(0, 1, 1), 12, h = 24))
invisible(arima_case("seasonal_ar", infl, c(1, 0, 0), c(1, 0, 1), 4,
                     include.mean = TRUE))
invisible(arima_case("armax", infl[1:191], c(2, 0, 0),
                     xreg = macro$tbilrate[1:191],
                     newxreg = macro$tbilrate[192:203]))
invisible(arima_case("missing", infl_missing, c(1, 0, 1),
                     include.mean = TRUE))

# --- State space forms, exact diffuse regression coefficients ---------------
kfas_case <- function(case, mod, beta = NULL, periods = 1) {
  # Smoothed coefficients that are constant are saved for one period
  kf <- KFS(mod, filtering = "state", smoothing = "state")
  save(case, llf = kf$logLik, d = kf$d)
  if (!is.null(beta)) {
    ix <- match(beta, rownames(mod$a1))
    for (i in seq_along(ix)) {
      out <- list(kf$alphahat[periods, ix[i]],
                  kf$V[ix[i], ix[i], periods])
      names(out) <- paste0(c("beta", "beta_var"), i)
      do.call(save, c(list(case), out))
    }
    save(case, beta_cov = kf$V[ix[1], ix[2], periods])
  }
}
x1 <- macro$tbilrate
x2 <- macro$unemp
kfas_case("measurement_error", SSModel(infl_missing ~
  -1 + SSMarima(ar = c(0.6, 0.3), ma = -0.4, Q = 2), H = matrix(1.5)))
kfas_case("state_regression", SSModel(infl_missing ~
  -1 + SSMregression(~ x1 + x2) + SSMarima(ar = 0.5, ma = 0.2, Q = 5),
  H = matrix(0)), c("x1", "x2"))
kfas_case("time_varying_regression", SSModel(infl_missing ~
  -1 + SSMregression(~ x1 + x2, Q = diag(c(0.01, 0.02))) +
  SSMarima(ar = 0.5, ma = 0.2, Q = 4), H = matrix(0)), c("x1", "x2"),
  periods = 1:203)
kfas_case("seasonal_state_regression", SSModel(infl ~
  -1 + SSMregression(~ x1 + x2) +
  SSMarima(ar = c(0.5, 0, 0, 0.3, -0.15), Q = 5), H = matrix(0)),
  c("x1", "x2"))
