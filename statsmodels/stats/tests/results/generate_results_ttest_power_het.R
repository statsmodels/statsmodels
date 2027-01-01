# Reference values for ttest_power_het and ttest_sample_size_one_tail in
# test_power.py. Run: Rscript generate_results_ttest_power_het.R
# R 4.6.2, only package stats
options(digits = 15)

# T * s0 / s1 is noncentral t, T is rejected against the t quantiles
power_het <- function(diff, n, alpha, s0, s1, ddof, alternative) {
  df <- n - ddof
  ncp <- sqrt(n) * diff / s1
  a <- if (alternative == "two.sided") alpha / 2 else alpha
  crit <- qt(a, df, lower.tail = FALSE) * s0 / s1
  up <- pt(crit, df, ncp, lower.tail = FALSE)
  lo <- pt(-crit, df, ncp)
  switch(alternative, greater = up, less = lo, two.sided = up + lo)
}
# columns are diff, nobs, alpha, std_null, std_alternative, ddof
args <- rbind(c(0.3, 40, 0.05, 1, 1.5, 1), c(0.5, 25, 0.1, 2, 1, 2),
              c(-0.4, 60, 0.01, 1, 1.2, 1))
cat("power: larger, smaller, two-sided\n")
for (i in 1:3) {
  a <- args[i, ]
  p <- sapply(c("greater", "less", "two.sided"), function(h)
    power_het(a[1], a[2], a[3], a[4], a[5], a[6], h))
  cat(a, sprintf("%.15g", p), "\n")
}

# columns are diff, power, alpha, std_null, std_alternative, ddof
args <- rbind(c(0.5, 0.8, 0.05, 1, 1, 1), c(0.3, 0.9, 0.025, 2, 2, 1),
              c(0.5, 0.8, 0.05, 1, 1.5, 1), c(0.4, 0.9, 0.05, 2, 1, 2),
              c(0.8, 0.5, 0.01, 1, 2, 2))
cat("sample size\n")
for (i in 1:nrow(args)) {
  a <- args[i, ]
  n <- uniroot(function(n) power_het(a[1], n, a[3], a[4], a[5], a[6],
                                     "greater") - a[2],
               c(8, 2000), tol = 1e-12)$root
  # equal scales, one-sample t-test
  p <- if (a[4] == a[5]) power.t.test(
    delta = a[1], sd = a[4], sig.level = a[3], power = a[2],
    type = "one.sample", alternative = "one.sided", tol = 1e-12)$n else NA
  cat(a, sprintf("%.15g", c(n, p)), "\n")
}
