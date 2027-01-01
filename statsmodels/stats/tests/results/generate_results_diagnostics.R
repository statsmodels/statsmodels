# Reference values for results_diagnostics_R.csv, read by test_diagnostic.py,
# test_dist_dependant_measures.py, test_gof.py, test_nonparametric.py and
# test_statstools.py. Run from this directory: Rscript generate_results_diagnostics.R
# R 4.6.2, lmtest, sandwich, rugarch, tstests, PMCMRplus, TOSTER, energy,
# dcortools (built with base R versions of the Rfast functions that it uses), sn,
# CompQuadForm. The versions are printed at the end
suppressPackageStartupMessages({
  library(lmtest)
  library(sandwich)
})
out <- NULL
add <- function(func, case, statistic, pvalue = NA) {
  out <<- rbind(out, data.frame(
    func, case,
    statistic = sprintf("%.17g", statistic), pvalue = sprintf("%.17g", pvalue)
  ))
}

d <- read.csv("../../../datasets/macrodata/macrodata.csv")
n <- nrow(d) - 1
ginv <- 400 * diff(log(d$realinv))
ggdp <- 400 * diff(log(d$realgdp))
lint <- d$realint[1:n]
fm <- lm(ginv ~ ggdp + lint)

# covariance estimators, the statsmodels name is the name in the list
vcovs <- list(
  nonrobust = function(x, ...) vcov(x),
  HC0 = function(x, ...) vcovHC(x, type = "HC0"),
  HC1 = function(x, ...) vcovHC(x, type = "HC1"),
  HC2 = function(x, ...) vcovHC(x, type = "HC2"),
  HC3 = function(x, ...) vcovHC(x, type = "HC3"),
  HAC = function(x, ...) NeweyWest(x, lag = 4, prewhite = FALSE)
)

# linear_reset. resettest does not standardize the regressors for princomp,
# statsmodels does, so they are standardized here
z <- data.frame(ginv, z1 = as.numeric(scale(ggdp)), z2 = as.numeric(scale(lint)))
types <- c(fitted = "fitted", exog = "regressor", princomp = "princomp")
for (ty in names(types)) for (v in names(vcovs)) for (test in c("Chisq", "F")) {
  fo <- if (ty == "princomp") ginv ~ z1 + z2 else ginv ~ ggdp + lint
  r <- resettest(fo, power = 2:3, type = types[[ty]], data = z,
                 vcov = vcovs[[v]], test = test)
  add("linear_reset", paste(ty, v, test), r$statistic, r$p.value)
}

# linear_rainbow, the half and the 40% closest to the mean of the regressors
for (frac in c(0.5, 0.4)) {
  r <- raintest(fm, fraction = frac, order.by = "mahalanobis")
  add("linear_rainbow", paste("closest", frac), r$statistic, r$p.value)
}

# acorr_lm, regression of the residuals on four lags
lags <- embed(residuals(fm), 5)
y <- lags[, 1]
x <- lags[, -1]
aux <- lm(y ~ x)
lm_stat <- length(y) * summary(aux)$r.squared
add("acorr_lm", "nonrobust Chisq", lm_stat, pchisq(lm_stat, 4, lower.tail = FALSE))
for (v in names(vcovs)) for (test in c("Chisq", "F")) {
  if (v == "nonrobust" && test == "Chisq") next
  w <- waldtest(aux, "x", vcov = vcovs[[v]], test = test)
  add("acorr_lm", paste(v, test), w[[test]][2], w[2, 4])
}

# acorr_ljungbox(period=4) uses lags 1 to 8
for (type in c("Ljung-Box", "Box-Pierce")) for (lag in 1:8) {
  r <- Box.test(ginv, lag = lag, type = type)
  add("acorr_ljungbox", paste(type, lag), r$statistic, r$p.value)
}

# pesaran_timmermann, H1 is positive dependence. chisq.test is Pearson's
# chi-square test of independence in the 2 x 2 table of the signs. The third
# value of actual is 0 in the test. DACTest never counts a 0 as a success,
# statsmodels classifies it with the negative values, so it is negative here
pt <- list(
  small = list(c(1.2, -0.4, -0.1, 0.9, -1.1, 0.5, -0.2, 0.3),
               c(0.6, -0.2, -0.1, 1.0, 0.7, 0.2, -0.4, -0.6)),
  macro = list(ginv[-1], (ggdp - mean(ggdp))[-n])
)
for (case in names(pt)) {
  actual <- pt[[case]][[1]]
  predicted <- pt[[case]][[2]]
  r <- rugarch::DACTest(predicted, actual, test = "PT")
  add("pesaran_timmermann", paste(case, "rugarch"), r$Stat, r$p.value)
  r <- tstests::dac_test(actual, predicted)$table
  add("pesaran_timmermann", paste(case, "tstests"), r[[2]][1], r[[3]][1])
  r <- suppressWarnings(chisq.test(actual > 0, predicted > 0, correct = FALSE))
  add("pesaran_timmermann", paste(case, "chisq.test"), r$statistic, r$p.value)
}

# distance_covariance_test. The asymptotic p-value is that of Szekely, Rizzo and
# Bakirov (2007), "conservativesz" in dcortools
k <- 1:600
dc <- list(
  macro = list(cbind(ggdp, lint)[1:40, ], cbind(d$infl, d$tbilrate)[1:40, ]),
  long = list(cos(k), cos(sqrt(2) * k) + 0.3 * cos(k)^2)
)
set.seed(20261229)
for (case in names(dc)) {
  a <- dc[[case]][[1]]
  b <- dc[[case]][[2]]
  if (case == "macro") {
    r <- energy::dcov.test(a, b, R = 199999)
    add("distance_covariance_test", "macro emp", r$statistic, r$p.value)
  }
  r <- dcortools::distcov.test(a, b, method = "conservativesz", algorithm = "standard")
  add("distance_covariance_test", paste(case, "asym"), NA, r$pvalue)
}

# RankCompareResult.tost_prob_superior, two one-sided tests of
# P(x1 > x2) + 0.5 P(x1 = x2)
lev <- c(-2, -1, 0, 1, 2)
x1 <- rep(lev, c(24, 37, 21, 19, 6))
x2 <- rep(lev, c(11, 51, 22, 21, 7))
for (m in list(c("larger", 0.4, "greater"), c("smaller", 0.6, "less"))) {
  r <- TOSTER::brunner_munzel(x1, x2, mu = as.numeric(m[2]), alternative = m[3])
  add("tost_prob_superior", m[1], r$statistic, r$p.value)
}

# jonckheere_terpstra, by decade: ginv has no ties, unemp has many
decade <- d$year %/% 10
for (alt in c("two.sided", "greater", "less")) {
  r <- PMCMRplus::jonckheereTest(ginv, factor(decade[-1]), alternative = alt)
  add("jonckheere_terpstra", paste("ginv", alt), r$statistic, r$p.value)
  r2 <- suppressWarnings(
    PMCMRplus::jonckheereTest(d$unemp, factor(decade), alternative = alt))
  add("jonckheere_terpstra", paste("unemp", alt), r2$statistic, r2$p.value)
}
add("jonckheere_terpstra", "ginv J", r$estimates)
add("jonckheere_terpstra", "unemp J", r2$estimates)

# robust_skewness and robust_kurtosis. fournum has the measures of Bowley (sk2)
# and Moors (kr2), the others are the definitions in Kim and White (2004) with
# the default (type 7) quantiles of R
r <- sn::fournum(ginv)
add("robust_skewness", "sk2", r[["GaltonBowley"]])
add("robust_skewness", "sk3",
    (mean(ginv) - median(ginv)) / mean(abs(ginv - median(ginv))))
add("robust_skewness", "sk4",
    (mean(ginv) - median(ginv)) / sqrt(mean((ginv - mean(ginv))^2)))
add("robust_kurtosis", "kr2", r[["Moors"]])
spread <- function(x, a) {
  mean(x[x > quantile(x, 1 - a)]) - mean(x[x < quantile(x, a)])
}
band <- function(x, a) diff(quantile(x, c(a, 1 - a)))[[1]]
for (ab in list(c(0.05, 0.5), c(0.1, 0.4))) {
  add("robust_kurtosis", paste("kr3", 100 * ab[1], 100 * ab[2]),
      spread(ginv, ab[1]) / spread(ginv, ab[2]))
}
for (dg in list(c(0.025, 0.25), c(0.1, 0.4))) {
  add("robust_kurtosis", paste("kr4", 100 * dg[1], 100 * dg[2]),
      band(ginv, dg[1]) / band(ginv, dg[2]))
}
# the values of the normal distribution that are subtracted from kr2, kr3, kr4
tail_mean <- function(a) {
  q <- qnorm(1 - a)
  integrate(function(x) x * dnorm(x), q, Inf, rel.tol = 1e-12)$value / a
}
e <- qnorm(1:7 / 8)
add("robust_kurtosis", "normal kr2", (e[7] - e[5] + e[3] - e[1]) / (e[6] - e[2]))
add("robust_kurtosis", "normal kr3 5 50", tail_mean(0.05) / tail_mean(0.5))
add("robust_kurtosis", "normal kr3 10 40", tail_mean(0.1) / tail_mean(0.4))
add("robust_kurtosis", "normal kr4 2.5 25", qnorm(0.975) / qnorm(0.75))
add("robust_kurtosis", "normal kr4 10 40", qnorm(0.9) / qnorm(0.6))

# chisquare_effectsize with correction. sum(p^2 / p0) - 1 is the squared effect
# size, and x (x - 1) / (n (n - 1)) is the unbiased estimator of p^2
unbiased <- function(x, p0) sum(x * (x - 1) / p0) / (sum(x) * (sum(x) - 1)) - 1
p0 <- c(0.5, 0.3, 0.2)
p1 <- c(0.2, 0.3, 0.5)
g <- subset(expand.grid(a = 0:7, b = 0:7), a + b <= 7)
g$c <- 7 - g$a - g$b
prob <- apply(g, 1, dmultinom, prob = p1)
stopifnot(all.equal(sum(prob * apply(g, 1, unbiased, p0)), sum((p1 - p0)^2 / p0)))
add("chisquare_effectsize", "correction",
    unbiased(c(1050, 660, 510, 470, 410), c(1020, 690, 510, 420, 360) / 3000))
add("chisquare_effectsize", "correction small", unbiased(c(1, 2, 7), p0))

# breaks_hansen: the limit is the integral of the sum of m + 1 squared Brownian
# bridges, sum_j chi2(m + 1) / (pi j)^2. The mean of the terms j > 400 is added
for (m in c(2, 6, 15, 19)) {
  w <- 1 / (pi * 1:400)^2
  rest <- (m + 1) * (1 / 6 - sum(w))
  sf <- function(x) {
    CompQuadForm::davies(x - rest, w, rep(m + 1, 400), acc = 1e-9, lim = 1e6)$Qq
  }
  crit <- uniroot(function(x) sf(x) - 0.05, c((m + 1) / 6, m + 1), tol = 1e-8)$root
  add("breaks_hansen", paste("crit", m), crit, sf(crit))
}

write.csv(out, "results_diagnostics_R.csv", row.names = FALSE, quote = FALSE)
for (p in c("lmtest", "sandwich", "rugarch", "tstests", "PMCMRplus", "TOSTER",
            "energy", "dcortools", "sn", "CompQuadForm")) {
  cat(p, format(packageVersion(p)), "\n")
}
