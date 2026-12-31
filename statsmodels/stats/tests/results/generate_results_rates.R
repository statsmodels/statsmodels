# Reference values for tests, confidence intervals and power of Poisson and
# negative binomial rates, used in test_rates_poisson.py
#
# Run in this directory:  Rscript generate_results_rates.R
# It writes rates_tests_r_results.csv and rates_power_r_results.csv and prints
# the confidence limits.
#
# R 4.6.2, epitools 0.5.10.1, exactci 1.4.5, MASS 7.3, MKpower 1.1,
# ratesci 1.1.1, rpact 5.0.0, survival 3.8

suppressMessages({
  library(epitools)
  library(exactci)
  library(MASS)
  library(MKpower)
  library(ratesci)
  library(rpact)
  library(survival)
})
options(digits = 16, warn = 1)

alternatives <- c("two-sided", "larger", "smaller")
r_name <- c("two-sided" = "two.sided", larger = "greater", smaller = "less")
pval <- function(z, alternative) {
  switch(alternative,
    "two-sided" = 2 * pnorm(-abs(z)), larger = pnorm(-z), smaller = pnorm(z)
  )
}
# glm warns about responses that are not integers, which are intended here
quiet_glm <- function(...) {
  call <- match.call(glm, sys.call())
  call[[1]] <- quote(glm)
  call$control <- quote(list(epsilon = 1e-13, maxit = 100))
  suppressWarnings(eval(call, parent.frame()))
}

# ---------------------------------------------------------------- tests
rows <- list()
add <- function(func, y, n, compare, method, value, alternative, statistic, pvalue,
                upp = NA, dispersion = 1) {
  rows[[length(rows) + 1]] <<- data.frame(
    func = func, count1 = y[1], exposure1 = n[1], count2 = y[2], exposure2 = n[2],
    compare = compare, method = method, value = value, upp = upp,
    dispersion = dispersion, alternative = alternative,
    statistic = if (is.na(statistic)) "" else sprintf("%.15g", statistic),
    pvalue = sprintf("%.15g", pvalue)
  )
}

# one sample
for (case in list(c(15, 400, 0.03), c(7, 20, 0.6))) {
  y <- case[1]; n <- case[2]; value <- case[3]
  ident <- poisson("identity")
  wald <- function(y, dispersion) {
    fit <- quiet_glm(y ~ 0 + n, family = ident, offset = value * n,
                     start = y / n - value)
    summary(fit, dispersion = dispersion)$coefficients[1, ]
  }
  fit <- quiet_glm(y ~ 0 + n, family = ident, offset = value * n,
                   start = y / n - value)
  fit0 <- glm(y ~ 0, family = ident, offset = value * n)
  root <- function(y, m) {
    summary(quiet_glm(y ~ 1, family = poisson("sqrt"), offset = sqrt(m)))$
      coefficients[1, "z value"]
  }
  z <- list()
  for (disp in c(1, 1.7)) {
    z[[paste("wald", disp)]] <- wald(y, disp)[["z value"]]
    # half a count is added in the standard error only
    z[[paste("waldccv", disp)]] <-
      (y / n - value) / wald(y + 0.5, disp)[["Std. Error"]]
    p_rao <- anova(fit0, fit, test = "Rao", dispersion = disp)[2, "Pr(>Chi)"]
    z[[paste("score", disp)]] <- sign(y / n - value) * qnorm(p_rao / 2, lower = FALSE)
  }
  z[["sqrt 1"]] <- root(y, n * value)
  z[["sqrt-a 1"]] <- root(y + 3 / 8, n * value + 3 / 8)
  for (nam in names(z)) for (alt in alternatives) {
    m <- strsplit(nam, " ")[[1]]
    add("test_poisson", c(y, NA), c(n, NA), "", m[1], value, alt, z[[nam]],
        pval(z[[nam]], alt), dispersion = as.numeric(m[2]))
  }
  for (alt in alternatives) for (midp in c(FALSE, TRUE)) {
    res <- poisson.exact(y, n, value, r_name[[alt]], midp = midp)
    add("test_poisson", c(y, NA), c(n, NA), "", if (midp) "midp-c" else "exact-c",
        value, alt, NA, res$p.value)
  }
}

# expected counts of two samples under the null hypothesis
null_means <- function(y, n, compare, value) {
  x <- c(1, 0)
  if (compare == "ratio") {
    quiet_glm(y ~ 1, family = poisson, offset = log(n) + log(value) * x)$fitted
  } else {
    r2 <- max(sum(y) / sum(n) - min(value, 0), 1e-3 / sum(n))
    quiet_glm(y ~ 0 + n, family = poisson("identity"), offset = value * n * x,
              start = r2)$fitted
  }
}

# E-test by summing over all pairs of counts up to 200. The statistic is
# (x1 / n1 - r * x2 / n2) / se or (x1 / n1 - x2 / n2 - d) / se, "wald" with the
# observed and "score" with the constrained rates in se.
etest <- function(y, n, compare, value, method, alternative) {
  stat <- function(x1, x2) {
    r1 <- x1 / n[1]; r2 <- x2 / n[2]
    r <- if (compare == "ratio") value else 1
    d <- if (compare == "ratio") 0 else value
    diff <- r1 - r * r2 - d
    if (method == "score" && compare == "ratio") {
      r2 <- (x1 + x2) / (n[1] * value + n[2]); r1 <- value * r2
    } else if (method == "score") {
      # root of x1 / (r2 + d) + x2 / r2 = n1 + n2
      b <- sum(n) * d - x1 - x2
      r2 <- (-b + sqrt(b^2 + 4 * sum(n) * x2 * d)) / (2 * sum(n)); r1 <- r2 + d
    }
    ifelse(diff == 0, 0, diff / sqrt(r1 / n[1] + r^2 * r2 / n[2]))
  }
  mu <- null_means(y, n, compare, value)
  g <- 0:200
  prob <- outer(dpois(g, mu[1]), dpois(g, mu[2]))
  t0 <- stat(y[1], y[2])
  t <- outer(g, g, stat)
  tol <- 1e-11
  reject <- switch(alternative,
    "two-sided" = abs(t) >= abs(t0) - tol, larger = t >= t0 - tol,
    smaller = t <= t0 + tol
  )
  c(t0, sum(prob[reject]))
}

two_sample <- function(y, n, compare, method, value, alt) {
  x <- c(1, 0)
  if (method == "score") {
    z <- scoreci(y[1], n[1], y[2], n[2], distrib = "poi", theta0 = value,
                 contrast = if (compare == "diff") "RD" else "RR",
                 skew = FALSE)$pval[, "scorenull"]
  } else if (method == "wald-log") {
    fit <- quiet_glm(y ~ x, family = poisson, offset = log(n) + log(value) * x)
    fit <- quiet_glm(y ~ x, family = poisson, offset = log(n) + log(value) * x,
                     start = coef(fit))
    z <- summary(fit)$coefficients[2, "z value"]
  } else if (method %in% c("wald", "waldccv")) {
    se <- function(y) {
      nx <- n * x
      fit <- quiet_glm(y ~ 0 + n + nx, family = poisson("identity"),
                       start = c(y[2] / n[2], y[1] / n[1] - y[2] / n[2]))
      summary(fit)$coefficients[2, "Std. Error"]
    }
    # half a count is added in the standard error only
    z <- (y[1] / n[1] - y[2] / n[2] - value) /
      se(y + if (method == "waldccv") 0.5 else 0)
  } else if (method %in% c("exact-cond", "cond-midp")) {
    res <- poisson.exact(y, n, value, r_name[[alt]], midp = method == "cond-midp")
    return(c(NA, res$p.value))
  } else {
    return(etest(y, n, compare, value, sub("etest-", "", method), alt))
  }
  c(z, pval(z, alt))
}

samples <- list(
  # breast cancer study, Ng et al. (2007), and counts below 10
  list(y = c(41, 15), n = c(28010, 19017), diff = c(0, -0.0002, 0.0015),
       ratio = c(1, 0.8, 3)),
  list(y = c(6, 3), n = c(10, 8), diff = c(0, -0.4, 0.8), ratio = c(1, 0.5, 4))
)
methods <- list(
  diff = c("score", "wald", "waldccv", "etest-score", "etest-wald"),
  ratio = c("score", "wald-log", "exact-cond", "cond-midp", "etest-score",
            "etest-wald")
)
for (s in samples) for (compare in names(methods)) for (m in methods[[compare]]) {
  v <- s[[compare]]
  one_sided <- m %in% c("exact-cond", "cond-midp")
  for (value in v) for (alt in alternatives[(1 + one_sided):3]) {
    res <- two_sample(s$y, s$n, compare, m, value, alt)
    add("test_poisson_2indep", s$y, s$n, compare, m, value, alt, res[1], res[2])
  }
  low <- two_sample(s$y, s$n, compare, m, v[2], "larger")
  upp <- two_sample(s$y, s$n, compare, m, v[3], "smaller")
  res <- if (low[2] >= upp[2]) low else upp
  add("tost_poisson_2indep", s$y, s$n, compare, m, v[2], "equivalence", res[1],
      res[2], upp = v[3])
}
write.csv(do.call(rbind, rows), "rates_tests_r_results.csv", row.names = FALSE,
          quote = FALSE, na = "")

# ---------------------------------------------------------------- power
rows <- list()
add_power <- function(source, func, rate1, rate2, nobs1, nobs_ratio, exposure,
                      dispersion, value, upp, alpha, alternative, method_var, power) {
  rows[[length(rows) + 1]] <<- data.frame(
    source, func, rate1, rate2, nobs1, nobs_ratio, exposure, dispersion, value, upp,
    alpha, alternative, method_var, power = sprintf("%.15g", power)
  )
}

# standard error for one observation in sample 1 of the difference or the log
# ratio, with expected counts as data. If value is given, then the rates are
# constrained, restricted maximum likelihood by glm.
std <- function(rate1, rate2, nobs_ratio, exposure = 1, value = NULL,
                compare = "ratio", k = 0, k_rates = k) {
  mu <- c(rate1, rate2) * exposure
  w <- c(1, nobs_ratio)
  x <- c(1, 0)
  if (!is.null(value) && compare == "ratio") {
    fam <- if (k_rates == 0) poisson() else negative.binomial(1 / k_rates)
    mu <- quiet_glm(mu ~ 1, family = fam, weights = w, offset = log(value) * x)$fitted
  } else if (!is.null(value)) {
    mu <- quiet_glm(mu ~ 1, family = poisson("identity"), weights = w,
                    offset = value * x, start = mu[2])$fitted
  }
  var <- if (compare == "ratio") 1 / mu + k else mu
  sqrt(sum(var / w))
}
power_normal <- function(es, s0, s1, nobs1, alpha, alternative) {
  if (alternative == "two-sided") {
    # rejections in both tails
    return(power_normal(es, s0, s1, nobs1, alpha / 2, "larger") +
             power_normal(es, s0, s1, nobs1, alpha / 2, "smaller"))
  }
  if (alternative == "smaller") es <- -es
  pnorm((sqrt(nobs1) * es - qnorm(1 - alpha) * s0) / s1)
}

# Poisson and negative binomial with unequal sample sizes. rate1 is the rate of
# the treatment group and rate2 of the control group in MKpower and rpact. The
# column dispersion is the scale phi for Poisson and k = 1 / theta for negative
# binomial.
for (k in c(0, 0.5)) for (r in c(0.5, 2)) {
  func <- if (k == 0) "power_poisson_ratio_2indep" else "power_negbin_ratio_2indep"
  theta <- if (k == 0) 1e12 else 1 / k
  disp <- if (k == 0) 1 else k
  mk <- function(approach, alternative, phi = 1) {
    power.nb.test(n = r * 60, mu0 = 0.5, mu1 = 0.3, duration = 2 / phi, theta = theta,
                  ssize.ratio = 1 / r, approach = approach,
                  alternative = alternative)$power
  }
  for (alt in c("two-sided", "smaller")) {
    side <- if (alt == "smaller") "one.sided" else "two.sided"
    add_power("MKpower", func, 0.3, 0.5, 60, r, 2, disp, 1, NA, 0.05, alt, "alt",
              mk(2, side))
    add_power("MKpower", func, 0.3, 0.5, 60, r, 2, disp, 1, NA, 0.05, alt,
              if (k == 0) "score" else "ftotal", mk(3, side))
    if (k == 0) {
      # excess dispersion phi has the same variance as an exposure 1 / phi as long
      for (m in 2:3) {
        add_power("MKpower", func, 0.3, 0.5, 60, r, 2, 1.7, 1, NA, 0.05, alt,
                  c("alt", "score")[m - 1], mk(m, side, 1.7))
      }
    }
  }
  # null ratio different from 1
  res <- getPowerCounts(alpha = 0.025, sided = 1, lambda1 = 0.45, lambda2 = 0.5,
                        thetaH0 = 1.5, overdispersion = k, fixedExposureTime = 2,
                        directionUpper = FALSE, allocationRatioPlanned = 1 / r,
                        maxNumberOfSubjects = 80 * (1 + r))
  add_power("rpact", func, 0.45, 0.5, 80, r, 2, disp, 1.5, NA, 0.025, "smaller", "alt",
            res$overallReject)
  for (m in c("score", if (k > 0) "ftotal")) for (value in c(1.5, 1)) {
    s0 <- std(0.45, 0.5, r, 2, value, k = k, k_rates = if (m == "score") k else 0)
    s1 <- std(0.45, 0.5, r, 2, k = k)
    add_power("glm", func, 0.45, 0.5, 80, r, 2, disp, value, NA, 0.025, "smaller", m,
              power_normal(log(0.9 / value), s0, s1, 80, 0.025, "smaller"))
  }
  # equivalence: probability that both one-sided tests reject
  func <- if (k == 0) "power_equivalence_poisson_2indep" else
    "power_equivalence_neginb_2indep"
  for (m in c("alt", "score", if (k > 0) "ftotal")) {
    s1 <- std(0.52, 0.5, r, 2, k = k)
    p <- sapply(c(0.7, 1.4), function(value) {
      s0 <- s1
      if (m != "alt") {
        s0 <- std(0.52, 0.5, r, 2, value, k = k, k_rates = if (m == "score") k else 0)
      }
      power_normal(log(1.04 / value), s0, s1, 400, 0.05,
                if (value < 1) "larger" else "smaller")
    })
    if (m == "alt") {
      # rpact, one margin at a time
      rp <- function(phi) sapply(c(0.7, 1.4), function(value) {
        getPowerCounts(alpha = 0.05, sided = 1, lambda1 = 0.52, lambda2 = 0.5,
                       thetaH0 = value, overdispersion = k,
                       fixedExposureTime = 2 / phi,
                       directionUpper = value < 1, allocationRatioPlanned = 1 / r,
                       maxNumberOfSubjects = 400 * (1 + r))$overallReject
      })
      stopifnot(all.equal(p, rp(1), tolerance = 1e-9))
      p <- rp(1)
      if (k == 0) {
        add_power("rpact", func, 0.52, 0.5, 400, r, 2, 1.7, 0.7, 1.4, 0.05, "", m,
                  sum(rp(1.7)) - 1)
      }
    }
    add_power(if (m == "alt") "rpact" else "glm", func, 0.52, 0.5, 400, r, 2, disp, 0.7,
              1.4, 0.05, "", m, sum(p) - 1)
  }
}

# difference of Poisson rates
for (r in c(1.5, 0.5)) for (value in c(0, 0.3)) for (m in c("score", "alt")) {
  for (alt in c("two-sided", "smaller")) {
    s1 <- std(0.6, 0.7, r, compare = "diff")
    s0 <- if (m == "alt") s1 else std(0.6, 0.7, r, value = value, compare = "diff")
    add_power("glm", "power_poisson_diff_2indep", 0.6, 0.7, 150, r, 1, 1, value, NA,
              0.05, alt, m, power_normal(-0.1 - value, s0, s1, 150, 0.05, alt))
  }
}
write.csv(do.call(rbind, rows), "rates_power_r_results.csv", row.names = FALSE,
          quote = FALSE, na = "")

# ---------------------------------------------------------------- intervals
cat("\n# confint_poisson\n")
for (case in list(c(15, 400), c(7, 20))) for (alpha in c(0.05, 0.1)) {
  y <- case[1]; n <- case[2]; z <- qnorm(1 - alpha / 2)
  root <- function(y) {
    fit <- quiet_glm(y ~ 1, family = poisson("sqrt"))
    confint.default(fit, level = 1 - alpha)^2
  }
  se <- summary(quiet_glm((y + 0.5) ~ 0 + n, family = poisson("identity"),
                          start = y / n))$coefficients[1, "Std. Error"]
  cat("case", y, n, alpha, "\n")
  cat("sqrt     ", root(y) / n, "\n")
  cat("sqrt-a   ", (root(y + 3 / 8) - 3 / 8) / n, "\n")
  cat("waldccv  ", y / n + c(-1, 1) * z * se, "\n")
  cat("cipoisson", cipoisson(y, n, 1 - alpha, "anscombe"), "\n")
}

# reference for sqrt-v, which approximates the mid-p interval
for (alpha in c(0.01, 0.05, 0.2)) {
  cat("exactci mid-p 60 1", alpha,
      poisson.exact(60, 1, conf.level = 1 - alpha, midp = TRUE)$conf.int, "\n")
}

cat("\n# confint_poisson_2indep, 60 / 51477.5 and 30 / 54308.7\n")
y <- c(60, 30); n <- c(51477.5, 54308.7); x <- c(1, 0)
for (alpha in c(0.05, 0.1)) {
  z <- qnorm(1 - alpha / 2)
  ci <- rateratio.wald(y[2:1], n[2:1], conf.level = 1 - alpha)$measure[2, ]
  cat("alpha", alpha, "\nwald-log ", ci[2:3], "\n")
  limits <- function(z_value) {
    est <- y[1] / y[2] * n[2] / n[1]
    f <- function(b) abs(z_value(exp(b))) - z
    exp(c(uniroot(f, log(est) - c(3, 0), tol = 1e-13)$root,
          uniroot(f, log(est) + c(0, 3), tol = 1e-13)$root))
  }
  # log ratio with the standard error at the constrained estimates
  cat("score-log", limits(function(value) {
    mu <- null_means(y, n, "ratio", value)
    log(y[1] / y[2] * n[2] / n[1] / value) / sqrt(sum(1 / mu))
  }), "\n")
  # contrast of the square roots of the means of the counts plus 0.5
  sq <- summary(quiet_glm((y + 0.5) ~ 0 + factor(x), family = poisson("sqrt")))$
    coefficients
  cat("sqrtcc   ", limits(function(value) {
    th <- sqrt(value * n[1] / n[2])
    (sq[2, 1] - th * sq[1, 1]) / sqrt(sq[2, 2]^2 + th^2 * sq[1, 2]^2)
  }), "\n")
  nx <- n * x
  for (add in c(0, 0.5)) {
    fit <- quiet_glm((y + add) ~ 0 + n + nx, family = poisson("identity"),
                     start = c(y[2] / n[2], y[1] / n[1] - y[2] / n[2]))
    cat(if (add == 0) "diff wald   " else "diff waldccv", y[1] / n[1] - y[2] / n[2] +
          c(-1, 1) * z * summary(fit)$coefficients[2, 2], "\n")
  }
}
