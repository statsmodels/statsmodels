# Reference values for oneway Anova, scale and equivalence tests in
# test_oneway.py, written to results_oneway.csv in the working directory.
# Run in this directory: Rscript generate_results_oneway.R
# R 4.6.2, onewaytests 3.1, WRS2 1.1.7, car 3.1-5, metafor 5.0-1,
# TOSTER 0.8.6, effectsize 1.0.3, MBESS 5.0.1
suppressPackageStartupMessages({
  library(onewaytests); library(WRS2); library(car); library(metafor)
  library(TOSTER); library(effectsize); library(MBESS)
})
RNGversion("4.0.0")

out <- NULL
add <- function(case, ...) {
  v <- unlist(list(...))
  out <<- rbind(out, data.frame(case = case, name = names(v),
                                value = sprintf("%.17g", v)))
}

# data of TestOnewayEquivalenc, Jan and Shieh 2019
means <- list(
  c(112.488, 103.738, 86.344, 101.708, 95.108, 105.931, 95.815, 91.864,
    102.479, 102.644),
  c(100.421, 101.966, 99.636, 105.983, 88.377, 102.618, 105.486, 98.662,
    94.137, 98.626, 89.367, 106.204),
  c(84.846, 100.488, 119.763, 103.736, 93.141, 108.254, 99.510, 89.005,
    108.200, 82.209, 100.104, 103.706, 107.067),
  c(100.825, 100.255, 103.363, 93.230, 95.325, 100.288, 94.750, 107.129,
    98.246, 96.365, 99.740, 106.049, 92.691, 93.111, 98.243))
# data of TestOnewayScale
scale3 <- list(
  c(452, 874, 554, 447, 356, 754, 558, 574, 664, 682, 547, 435, 245),
  c(546, 547, 774, 465, 459, 665, 467, 365, 589, 534, 456, 651, 654, 665, 546,
    537),
  c(785, 458, 886, 536, 669, 857, 821, 772, 732, 689, 654, 597, 830, 827))

frame <- function(x) data.frame(
  y = unlist(x), g = factor(rep(letters[seq_along(x)], lengths(x))))

# a sample with exactly the given mean, variance and size, to use functions
# that need data with summary statistics
sample_from <- function(m, v, n) m + sqrt(v) * as.vector(scale(seq_len(n)))

# Statistic, df and p-value of the three methods. No package has the trimmed
# version of all of them. The trimmed tests are the tests for samples of the
# h observations that remain, with the trimmed means and the winsorized
# variances times (n - 1) / (h - 1). WRS2::t1way below checks this for Welch.
anova3 <- function(case, x, tr = 0) {
  if (tr > 0) x <- lapply(x, function(z) {
    n <- length(z); h <- n - 2 * floor(tr * n)
    sample_from(mean(z, trim = tr), winvar(z, tr = tr) * (n - 1) / (h - 1), h)
  })
  d <- frame(x)
  k <- length(x)
  w <- oneway.test(y ~ g, d, var.equal = FALSE)
  e <- oneway.test(y ~ g, d, var.equal = TRUE)
  b <- mbf.test(y ~ g, d, verbose = FALSE)
  # Without the correction the Welch statistic is Cochran's Q / (k - 1)
  q <- rma(yi = sapply(x, mean), vi = sapply(x, var) / lengths(x),
           method = "FE")$QE / (k - 1)
  df2 <- w$parameter[[2]]
  res <- list(
    unequal = c(w$statistic[[1]], w$parameter[[1]], df2, w$p.value),
    uncorrected = c(q, k - 1, df2, pf(q, k - 1, df2, lower.tail = FALSE)),
    equal = c(e$statistic[[1]], e$parameter[[1]], e$parameter[[2]], e$p.value),
    bf = c(b$statistic[[1]], b$parameter, b$p.value))
  for (m in names(res)) {
    v <- setNames(res[[m]], c("statistic", "df1", "df2", "pvalue"))
    add(paste(case, m, sep = "_"), v, equivalence(v, nrow(d)))
  }
}

# Equivalence test with margin f2 = 0.1 and noncentrality nobs * f2. TOSTER
# has the noncentrality (df1 + df2 + 1) * f2 and eta2 = f2 / (1 + f2) as
# bound, so f2 is rescaled. Both agree for the standard Anova.
equivalence <- function(v, nobs, f2 = 0.1) {
  df1 <- v[["df1"]]; df2 <- v[["df2"]]
  f2_toster <- f2 * nobs / (df1 + df2 + 1)
  eqb <- f2_toster / (1 + f2_toster)
  r <- equ_ftest(v[["statistic"]], df1, df2, eqb)
  p <- suppressMessages(power_eq_f(0.05, df1, df2, eqb))
  c(eq_pvalue = r$p.value, eq_crit_f = qf(0.05, df1, df2, ncp = nobs * f2),
    eq_power_zero = p$power)
}

# anova_oneway, equivalence_oneway
anova3("means", means)
anova3("means_trim", means, tr = 0.2)
anova3("scale3", scale3)
set.seed(1)  # t1way bootstraps the effect size, which is not used
t1 <- t1way(y ~ g, frame(means), tr = 0.2)
add("means_t1way", statistic = t1$test, df1 = t1$df1, df2 = t1$df2,
    pvalue = t1$p.value)

# test_scale_oneway, equivalence_scale_oneway: Anova of transformed data
center <- list(median = median, mean = mean,
               trimmed = function(z) mean(z, trim = 0.2))
transform <- list(abs = abs, square = function(z) z^2)
for (ce in names(center)) for (tn in names(transform)) {
  z <- lapply(scale3, function(y) transform[[tn]](y - center[[ce]](y)))
  anova3(paste(ce, tn, sep = "_"), z)
  if (ce == "median" && tn == "abs") {
    anova3("median_abs_trim", z, tr = 0.1)
    lt <- leveneTest(y ~ g, frame(scale3), center = median)
    stopifnot(all.equal(lt[1, 2], oneway.test(y ~ g, frame(z),
                                              var.equal = TRUE)$statistic[[1]]))
    t1 <- t1way(y ~ g, frame(z), tr = 0.1)
    add("median_abs_t1way", statistic = t1$test, df1 = t1$df1, df2 = t1$df2,
        pvalue = t1$p.value)
  }
}

# effectsize_oneway, population means and variances
mu <- c(-0.5, 0, 0, 0.5); s2 <- 1:4; n <- c(10, 12, 13, 15)
d <- frame(mapply(sample_from, mu, s2, n))
# noncentrality / nobs, for Welch the noncentrality is Cochran's Q
add("effectsize", unequal = rma(yi = mu, vi = s2 / n, method = "FE")$QE / sum(n))
b <- mbf.test(y ~ g, d, verbose = FALSE)
add("effectsize", bf = b$statistic[[1]] * b$parameter[[1]] / sum(n))
e <- oneway.test(y ~ g, d, var.equal = TRUE)
add("effectsize", equal = e$statistic[[1]] * e$parameter[[1]] / sum(n))
# sample version, SSB / SSW, has denominator nobs - k_groups
add("effectsize", equal_ddof = F_to_f2(e$statistic[[1]], e$parameter[[1]],
                                       e$parameter[[2]])$Cohens_f2_partial)

# simulated power of the tests for these means and 2 * n observations
set.seed(20261229)
reps <- 20000
g <- factor(rep(1:4, 2 * n))
pv <- replicate(reps, {
  dd <- data.frame(y = rnorm(2 * sum(n), mu[g], sqrt(s2[g])), g = g)
  c(oneway.test(y ~ g, dd)$p.value, mbf.test(y ~ g, dd, verbose = FALSE)$p.value)
})
add("power_sim", unequal = mean(pv[1, ] < 0.05), bf = mean(pv[2, ] < 0.05))

# confint_effectsize_oneway, F = 5 with df = (3, 76) and nobs = 80 or 100
for (nobs in c(80, 100)) {
  r <- ci.omega2(F.value = 5, df.1 = 3, df.2 = 76, N = nobs, conf.level = 0.95)
  add(paste0("ci_omega2_", nobs), lower = r[[1]], upper = r[[2]])
}

# power_equivalence_oneway, margin f2 = 0.1, nobs = 60, for a true effect size
# of f2 = 0.02 and, with TOSTER, of zero
for (df2 in c(57, 30.5)) {
  add(paste0("power_equivalence_", df2),
      power = pf(qf(0.05, 2, df2, ncp = 6), 2, df2, ncp = 60 * 0.02),
      power_zero = equivalence(c(statistic = 1, df1 = 2, df2 = df2),
                               60)[["eq_power_zero"]])
}

write.csv(out, "results_oneway.csv", row.names = FALSE, quote = FALSE)
