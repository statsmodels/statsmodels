# Reference values for the functions in tsa.stattools, seasonal_decompose and
# hamilton_filter, written to results_stattools_r.csv.
# R 4.6.2, urca 1.3-4, tseries 0.10-63, lmtest 0.9-40, ltsa 1.4.6.1,
# bootstrap 2019.6, neverhpfilter 0.5-0.
# Run from the directory of this file: Rscript generate_results_stattools.R
suppressMessages({
  library(urca); library(tseries); library(lmtest); library(ltsa)
  library(bootstrap); library(xts); library(neverhpfilter)
})
macro <- read.csv("../../../datasets/macrodata/macrodata.csv")
nile <- read.csv("../../../datasets/nile/nile.csv")$volume
out <- list()
add <- function(func, case, name, value) {
  out[[length(out) + 1]] <<- data.frame(
    func = func, case = case, name = name, index = seq_along(value) - 1,
    value = sprintf("%.15g", as.numeric(value))
  )
}
nlags_df <- function(res) sum(grepl("z.diff.lag", rownames(coef(res@testreg))))

## adfuller: the lag is selected on the common sample of the longest lag, then
## the test is run again with that lag on the full sample. The AIC of R counts
## the error variance as a parameter.
adf_lm <- function(y, tr, lag, maxlag) {
  e <- embed(diff(y), maxlag + 1)
  level <- y[(maxlag + 1):(length(y) - 1)]
  tm <- seq_along(level)
  det <- list(n = NULL, c = rep(1, length(tm)), ct = cbind(1, tm), ctt = cbind(1, tm, tm^2))[[tr]]
  lm(e[, 1] ~ cbind(level, det, e[, 1 + seq_len(lag)]) - 1)
}
tval <- function(fit) coef(summary(fit))[, 3]
types <- c(n = "none", c = "drift", ct = "trend")
for (s in c("infl", "unemp", "tbilrate")) for (tr in names(types)) {
  for (ic in c("AIC", "BIC")) {
    lag <- nlags_df(ur.df(macro[[s]], types[[tr]], lags = 15, selectlags = ic))
    res <- ur.df(macro[[s]], types[[tr]], lags = lag)
    crit <- AIC(adf_lm(macro[[s]], tr, lag, 15), k = if (ic == "AIC") 2 else log(187))
    case <- paste(s, tr, ic, sep = "|")
    add("adfuller", case, "res", c(res@teststat[1, 1], lag, crit))
  }
}
## "t-stat": the longest lag, on the common sample, whose t-statistic is above
## the 95% quantile of the normal distribution. adf --test-down=tstat of gretl
## uses all the observations that each lag leaves, and can stop at another lag.
last_t <- function(y, tr, maxlag) {
  for (lag in maxlag:1) {
    t <- abs(tail(tval(adf_lm(y, tr, lag, maxlag)), 1))
    if (t >= qnorm(0.95)) return(c(tval(adf_lm(y, tr, lag, lag))[1], lag, t))
  }
}
for (s in c("infl", "unemp", "tbilrate")) for (tr in c("n", "c", "ct", "ctt"))
  add("adfuller", paste(s, tr, "t-stat", sep = "|"), "res", last_t(macro[[s]], tr, 15))
for (tr in c("nc", "c", "ct", "ctt")) {
  add("adfuller_crit", sub("nc", "n", tr), "crit",
      qunitroot(c(0.01, 0.05, 0.1), N = 198, trend = tr))
}

## coint: residuals of lm, then the ADF regression without constant
lt <- function(k) seq_len(k)
lhs <- log(macro$realcons)
rhs <- log(cbind(macro$realdpi, macro$realinv, macro$realgovt))
tt <- seq_along(lhs)
trends <- list(n = NULL, c = rep(1, 203), ct = cbind(1, tt), ctt = cbind(1, tt, tt^2))
for (tr in names(trends)) for (k in 1:3) for (ic in c("AIC", "BIC")) {
  e <- lm.fit(cbind(trends[[tr]], rhs[, lt(k)]), lhs)$residuals
  lag <- nlags_df(ur.df(e, "none", lags = 12, selectlags = ic))
  res <- ur.df(e, "none", lags = lag)
  add("coint", paste(tr, k, ic, sep = "|"), "stat", res@teststat[1, 1])
  if (ic == "AIC") add("coint", paste(tr, k, "t-stat", sep = "|"), "stat", last_t(e, "n", 12)[1])
}

## acovf, acf, pacf, ccf. R divides by n; "adjusted" divides by n - k.
x <- macro$infl
n <- length(x)
k <- 0:20
g <- acf(x, lag.max = 20, type = "covariance", plot = FALSE)$acf[, 1, 1]
add("acovf", "adjusted", "acovf", g * n / (n - k))
add("acovf", "nodemean", "acovf",
    acf(x, lag.max = 20, type = "covariance", demean = FALSE, plot = FALSE)$acf)
r <- g * n / (n - k) / g[1]
add("acf", "adjusted", "acf", r)
add("acf", "none", "acf", g / g[1])
## the bounds of plot.acf
add("acf", "none", "clim", qnorm(0.975) / sqrt(n))
## a series whose p-values are not all below the precision of 1 - pchisq
dn <- diff(nile, lag = 2)
box <- function(v) sapply(1:20, function(m) Box.test(v, m, "Ljung-Box")$p.value)
add("acf", "none", "pvalues", box(dn))
add("acf", "drop", "pvalues", box(dn[-c(1, 5, 6, 40, 41, 77)]))
## With NA, the sum of the available products is divided by nu + k in R, with
## nu the number of products. statsmodels divides by the number of non-missing
## observations, or by nu if adjusted.
z <- x
z[c(1, 5, 6, 40, 41, 77, 120, 180, 181, 182, 203)] <- NA
ok <- !is.na(z)
nu <- sapply(k, function(j) sum(ok[1:(n - j)] & ok[(1 + j):n]))
gz <- acf(z, lag.max = 20, type = "covariance", na.action = na.pass,
          plot = FALSE)$acf[, 1, 1] * (nu + k)
add("acovf", "conservative", "acovf", gz / sum(ok))
add("acovf", "conservative|adjusted", "acovf", gz / nu)
gd <- acf(z[ok], lag.max = 20, type = "covariance", plot = FALSE)$acf[, 1, 1]
add("acovf", "drop", "acovf", gd)
add("acovf", "drop|adjusted", "acovf", gd * sum(ok) / (sum(ok) - k))

add("pacf", "ywadjusted", "pacf", diag(acf2AR(r)))
stopifnot(all.equal(diag(acf2AR(r)), sapply(1:20, function(m) DLAcfToAR(r[2:(m + 1)])[m, 1]),
                    check.attributes = FALSE))
xd <- x - mean(x)
lags <- embed(xd, 21)
add("pacf", "ols-inefficient", "pacf",
    sapply(1:20, function(m) coef(lm(lags[, 1] ~ lags[, 2:(m + 1)] - 1))[m]))
add("pacf", "ols-adjusted", "pacf", sapply(1:20, function(m) {
  e <- embed(x, m + 1)
  coef(lm(e[, 1] ~ e[, -1]))[m + 1] * n / (n - m)
}))

## ccf: lag k of R is cor(x[t + k], y[t])
y <- macro$unemp
cc <- ccf(x, y, lag.max = 20, plot = FALSE)$acf[21:41]
add("ccf", "none", "ccf", cc)
add("ccf", "adjusted", "ccf", cc * n / (n - k))
## y has only the first 150 observations. cor(x[t + k], y[t]) with the means and
## variances of all the observations of each series
yd <- y[1:150] - mean(y[1:150])
sd0 <- function(v) sqrt(mean((v - mean(v))^2))
prods <- sapply(k, function(j) {
  t0 <- 1:min(150, n - j)
  sum(xd[t0 + j] * yd[t0]) / length(t0)
})
add("ccf", "short", "ccf", prods / sd0(x) / sd0(y[1:150]))

## pccf: the partial correlation of x[t] and y[t + s] given both series at
## t + 1, ..., t + s - 1, from the covariance matrix with the autocovariances
## of acf
for (method in c("ywm", "yw")) {
  gg <- acf(cbind(x, y), lag.max = 12, type = "covariance", plot = FALSE)$acf
  if (method == "yw") for (j in 0:12) gg[j + 1, , ] <- gg[j + 1, , ] * n / (n - j)
  ## cov of variable a at t + i and variable b at t + j
  cv <- function(i, a, j, b) if (i >= j) gg[i - j + 1, a, b] else gg[j - i + 1, b, a]
  val <- sapply(1:12, function(s) {
    v <- rbind(c(0, 1), c(s, 2))
    if (s > 1) v <- rbind(v, as.matrix(expand.grid(1:(s - 1), 1:2)))
    S <- outer(seq_len(nrow(v)), seq_len(nrow(v)), Vectorize(function(a, b)
      cv(v[a, 1], v[a, 2], v[b, 1], v[b, 2])))
    P <- solve(S)
    -P[1, 2] / sqrt(P[1, 1] * P[2, 2])
  })
  add("pccf", method, "pccf", val)
}

## grangercausalitytests: does the growth of consumption cause that of GDP
gr <- diff(log(as.matrix(macro[, c("realgdp", "realcons")])))
for (m in 1:4) {
  e <- embed(gr, m + 1)
  dep <- e[, 1]
  own <- e[, 2 * (1:m) + 1]
  oth <- e[, 2 * (1:m) + 2]
  joint <- lm(dep ~ own + oth)
  down <- lm(dep ~ own)
  lr <- lrtest(joint, down)
  add("granger", m, "lr", c(lr$Chisq[2], lr$`Pr(>Chisq)`[2]))
  ## the Wald statistic of R has the residual degrees of freedom in the
  ## variance and statsmodels has the number of observations
  w <- waldtest(joint, down, test = "Chisq")$Chisq[2] * nrow(e) / joint$df.residual
  add("granger", m, "chi2", c(w, pchisq(w, m, lower.tail = FALSE)))
}

## kpss
for (s in c("infl", "unemp", "tbilrate", "realint")) for (tr in c("c", "ct")) {
  for (short in c(TRUE, FALSE)) {
    res <- suppressWarnings(kpss.test(macro[[s]], if (tr == "c") "Level" else "Trend", short))
    add("kpss", paste(s, tr, sep = "|"), if (short) "short" else "long",
        c(res$statistic, res$p.value, res$parameter))
  }
  type <- if (tr == "c") "mu" else "tau"
  ## 9 is the automatic lag length of three of the series, 15 the legacy one
  for (lag in 0:15) {
    u <- ur.kpss(macro[[s]], type, use.lag = lag)
    add("kpss_lag", paste(s, tr, sep = "|"), lag, u@teststat)
  }
  if (s == "infl") add("kpss_crit", tr, "crit", u@cval)
}

## zivot_andrews: the lag is that of the ADF test with trend. The statistics of
## ur.za are for the last observation before the break, for every break; the
## default trim keeps those from 31 to 173 of the 203 observations.
model <- c(c = "intercept", t = "trend", ct = "both")
for (s in c("infl", "unemp", "tbilrate")) for (tr in names(model)) {
  for (ic in c("AIC", "BIC")) {
    lag <- nlags_df(ur.df(macro[[s]], "trend", lags = 15, selectlags = ic))
    ts <- ur.za(macro[[s]], model[[tr]], lag)@tstats
    for (trim in c(0.15, 0.3)) {
      cut <- floor(203 * trim)
      keep <- (cut + 1):(203 - cut)
      ## tstats starts at observation 1
      i <- keep[which.min(ts[keep])]
      add("za", paste(s, tr, ic, trim, sep = "|"), "res", c(ts[i], lag, i))
    }
  }
}
for (tr in names(model)) add("za_crit", tr, "crit", ur.za(macro$infl, model[[tr]])@cval)

## range_unit_root_test: number of new maxima and minima
for (s in c("infl", "unemp", "realgdp")) {
  v <- macro[[s]]
  add("rur", s, "stat", (sum(diff(cummax(v)) > 0) + sum(diff(cummin(v)) < 0)) / sqrt(n))
}

## block_jackknife: delete-a-block is the jackknife of the block numbers
size <- function(b) rep(n %/% b, b) + (seq_len(b) <= n %% b)
stats <- list(
  var = function(v) mean((v - mean(v))^2),
  acf1 = function(v) sum((v[-1] - mean(v)) * (v[-length(v)] - mean(v))) / sum((v - mean(v))^2)
)
for (b in c(203, 10, 7)) for (s in names(stats)) {
  id <- rep(seq_len(b), size(b))
  theta <- function(keep) stats[[s]](x[id %in% keep])
  j <- jackknife(seq_len(b), theta)
  add("jackknife", paste(b, s, sep = "|"), "res", c(theta(seq_len(b)) - j$jack.bias, j$jack.se))
}

## seasonal_decompose, on short samples
gdi <- macro$realinv[1:41]
nl <- nile[1:43]
decomp <- function(case, d) for (nm in c("trend", "seasonal", "random")) add("decompose", case, nm, d[[nm]])
decomp("additive|4", decompose(ts(gdi, frequency = 4)))
decomp("multiplicative|4", decompose(ts(gdi, frequency = 4), "multiplicative"))
decomp("additive|5", decompose(ts(nl, frequency = 5)))
decomp("multiplicative|5", decompose(ts(nl, frequency = 5), "multiplicative"))
## the options that decompose does not have: a one-sided filter, and a trend
## extended at both ends by the regression line of the nearest 4 values
v <- gdi
w <- c(0.5, 1, 1, 1, 0.5) / 4
rest <- function(trend) {
  s <- tapply(v - trend, (seq_along(v) - 1) %% 4, mean, na.rm = TRUE)
  s <- rep_len(s - mean(s), 41)
  list(trend = trend, seasonal = s, random = v - trend - s)
}
decomp("one-sided", rest(as.numeric(stats::filter(v, w, sides = 1))))
trend <- as.numeric(stats::filter(v, w))
for (id in list(3:6, 36:39)) {
  at <- if (id[1] == 3) 1:2 else 40:41
  trend[at] <- predict(lm(b ~ a, data.frame(a = id, b = trend[id])), data.frame(a = at))
}
decomp("extrapolate", rest(trend))

## arma_order_select_ic: log-likelihood and AIC of exact maximum likelihood.
## The best of several starting values, since single fits can stop early.
v <- 100 * diff(log(macro$realgdp))
for (tr in c("c", "n")) for (p in 0:2) for (q in 0:2) {
  fits <- list()
  for (a in c(0, 0.4, -0.4)) for (b in c(0, 0.4, -0.4)) {
    init <- c(rep(a / max(p, 1), p), rep(b / max(q, 1), q), if (tr == "c") mean(v))
    f <- try(suppressWarnings(arima(v, c(p, 0, q), include.mean = tr == "c", method = "ML",
      init = init, optim.control = list(reltol = 1e-15, maxit = 2000))), silent = TRUE)
    if (!inherits(f, "try-error")) fits[[length(fits) + 1]] <- f
  }
  best <- fits[[which.max(sapply(fits, function(f) f$loglik))]]
  add("arma", paste(tr, p, q, sep = "|"), "ic", c(best$loglik, AIC(best), BIC(best)))
}

## hamilton_filter
qs <- as.yearqtr(1959 + (0:79) / 4)
lg <- xts(cbind(y = 100 * log(macro$realgdp[1:80])), order.by = qs)
for (hp in list(c(8, 4), c(4, 2), c(12, 6))) {
  res <- yth_filter(lg, h = hp[1], p = hp[2], output = c("trend", "cycle"))
  add("hamilton", paste(hp, collapse = "|"), "trend", rep_len(coredata(res)[, 1], 80))
  add("hamilton", paste(hp, collapse = "|"), "cycle", rep_len(coredata(res)[, 2], 80))
}

## leybourne: ARIMA(p, 1, 1) by maximum likelihood from several starting values.
## p is the last lag before the first partial autocorrelation, by OLS, within
## 1.96 / sqrt(n) of zero, or 10. UN and SP500 are left out: their likelihoods
## have a second, higher maximum that a fit from the default starting values does
## not reach, in R or in statsmodels.
first_small <- function(x) {
  for (m in 1:10) {
    e <- embed(x, m + 1)
    if (abs(coef(lm(e[, 1] ~ e[, -1]))[m + 1]) < 1.96 / sqrt(length(x))) return(m - 1)
  }
  10
}
for (s in c("BAA", "DBAA", "DSP500", "DUN")) for (tr in c("c", "ct")) {
  x <- scan(paste0(s, ".csv"), skip = 1, quiet = TRUE)
  p <- first_small(x)
  xreg <- if (tr == "ct") seq_along(x) else NULL
  best <- NULL
  for (a in c(0.1, 0.5, 0.9, -0.4)) for (b in c(-1, -0.95, -0.5, 0.3)) {
    init <- c(if (p) c(a, rep(0, p - 1)), b, if (tr == "ct") mean(diff(x)))
    f <- try(suppressWarnings(arima(x, c(p, 1, 1), xreg = xreg, method = "ML",
      transform.pars = FALSE, init = init,
      optim.control = list(reltol = 1e-15, maxit = 2000))), silent = TRUE)
    if (!inherits(f, "try-error") && (is.null(best) || f$loglik > best$loglik)) best <- f
  }
  phi <- coef(best)[seq_len(p)]
  z <- if (p) embed(x, p + 1) %*% c(1, -phi) else x
  tm <- seq_along(z)
  stat <- function(type, res) if (type == "c") res - mean(res) else resid(lm(res ~ tm))
  e <- stat(tr, as.numeric(z))
  eta <- sum(cumsum(e)^2) / length(e)^2
  v99 <- abs(coef(best)[p + 1]) * best$sigma2
  add("leybourne", paste(s, tr, sep = "|"), "res", c(eta / mean(e^2), eta / v99, p, best$loglik))
}
write.csv(do.call(rbind, out), "results_stattools_r.csv", row.names = FALSE, quote = FALSE)
