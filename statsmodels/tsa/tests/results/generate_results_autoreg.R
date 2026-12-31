## Reference values for AutoReg and ar_select_order
##
## R 4.6.2, sandwich 3.1-3, vars, leaps, MuMIn, jsonlite
## Run from this directory: Rscript generate_results_autoreg.R
## Writes results_autoreg_r.json
suppressPackageStartupMessages({
  library(sandwich)
  library(vars)
  library(leaps)
})
d <- read.csv("../../../datasets/danish_data/data.csv", fileEncoding = "UTF-8-BOM")
sun <- read.csv("../../../datasets/sunspots/sunspots.csv")$SUNACTIVITY
n <- nrow(d)
q <- (seq_len(n) - 1) %% 4 + 1 # the sample starts in 1974Q1
lagv <- function(x, k) c(rep(NA, k), x[seq_len(length(x) - k)])

## Regressors in the order of the parameters of AutoReg
x <- cbind(const = 1, trend = seq_len(n), trend_squared = seq_len(n)^2,
           "s(1,4)" = 1 * (q == 1), "s(2,4)" = 1 * (q == 2),
           "s(3,4)" = 1 * (q == 3), "s(4,4)" = 1 * (q == 4),
           lrm.L1 = lagv(d$lrm, 1), lrm.L2 = lagv(d$lrm, 2),
           lrm.L3 = lagv(d$lrm, 3), lrm.L4 = lagv(d$lrm, 4), lry = d$lry, ide = d$ide)
specs <- list(
  n = c("lrm.L1", "lrm.L2", "lrm.L3"),
  t = c("trend", "lrm.L1", "lrm.L2"),
  ctt = c("const", "trend", "trend_squared", "lrm.L1", "lrm.L2"),
  full = c("const", "trend", "s(2,4)", "s(3,4)", "s(4,4)", "lrm.L1", "lrm.L2",
           "lrm.L4", "lry", "ide")
)
out <- list(fit = list())
for (nm in names(specs)) {
  cols <- specs[[nm]]
  keep <- complete.cases(x[, cols])
  xs <- x[keep, cols]
  m <- lm(d$lrm[keep] ~ xs - 1)
  se <- function(v) as.numeric(sqrt(diag(v)))
  nobs <- length(resid(m))
  out$fit[[nm]] <- list(
    names = cols, params = as.numeric(coef(m)), bse_ols = se(vcov(m)),
    bse_mle = se(vcov(m) * df.residual(m) / nobs),
    HC0 = se(vcovHC(m, type = "HC0")), HC1 = se(vcovHC(m, type = "HC1")),
    HC2 = se(vcovHC(m, type = "HC2")), HC3 = se(vcovHC(m, type = "HC3")),
    HAC = se(NeweyWest(m, lag = 4, prewhite = FALSE, adjust = FALSE)),
    llf = as.numeric(logLik(m)), aic = AIC(m), bic = BIC(m),
    hqic = AIC(m, k = 2 * log(log(nobs))), aicc = MuMIn::AICc(m)
  )
  if (nm == "full") {
    ## 3 autoregressive lags and 10 regressors
    lb <- function(fitdf) t(sapply((fitdf + 1):15, function(h) {
      b <- Box.test(resid(m), lag = h, type = "Ljung-Box", fitdf = fitdf)
      c(h, b$statistic, b$p.value)
    }))
    out$ljung_box <- list(ar = lb(3), regressors = lb(10))
  }
}

## Roots of the AR(9) polynomial of the sunspots series
sx <- embed(sun, 10)
b <- coef(lm(sx[, 1] ~ sx[, -1]))
r <- polyroot(c(1, -b[-1]))
r <- r[order(round(Mod(r), 8), Arg(r))]
out$roots <- list(abs = Mod(r), freq = Arg(r) / (2 * pi))

## Order selection with a trend, seasonal dummies and exog on a common sample.
## The criteria are log(sigma2) + penalty * nregressors / nobs
v <- VARselect(d$lrm, lag.max = 6, type = "both", season = 4,
               exogen = as.matrix(d[c("lry", "ide")]))
out$varselect <- list(criteria = unname(v$criteria[1:3, ]), selection = unname(v$selection[1:3]))

## All subsets of 10 lags of the sunspots series: the best model of each size,
## and then the best size
sx <- embed(sun, 11)
y <- sx[, 1]
sx <- sx[, -1]
s <- summary(regsubsets(sx, y, nvmax = 10, method = "exhaustive"))$which[, -1]
fits <- lapply(seq_len(nrow(s)), function(i) lm(y ~ sx[, s[i, ]]))
crit <- list(aic = AIC, bic = BIC, hqic = function(m) AIC(m, k = 2 * log(log(length(y)))))
out$subsets <- lapply(crit, function(f) {
  v <- sapply(fits, f)
  i <- which.min(v)
  list(lags = unname(which(s[i, ])), value = v[i], by_size = v)
})
jsonlite::write_json(out, "results_autoreg_r.json", digits = NA, auto_unbox = TRUE)
