# Reference values for TrimmedMean.ttest_mean in test_robust_compare.py
# Run: Rscript generate_results_trimmed_mean.R
# R 4.6.2, PairedData 1.1.1, WRS2 1.1.7
suppressPackageStartupMessages({library(PairedData); library(WRS2)})
x <- c(77, 87, 88, 114, 151, 210, 219, 246, 253, 262, 296, 299, 306, 376, 428,
       515, 666, 1310, 2611)
tr <- 1 / 19
for (mu in c(0, 250)) for (alt in c("two.sided", "greater", "less")) {
  r <- yuen.t.test(x, tr = tr, mu = mu, alternative = alt)
  # The t statistic of the winsorized mean, no package has the test. The
  # number of observations that are not winsorized minus 1 is the df
  # (Tukey and McLaughlin 1963, SAS PROC UNIVARIATE).
  t <- (winmean(x, tr = tr) - mu) / winse(x, tr = tr)
  df <- length(x) - 2 * floor(tr * length(x)) - 1
  p <- switch(alt, two.sided = 2 * pt(-abs(t), df), less = pt(t, df),
              greater = pt(t, df, lower.tail = FALSE))
  cat(mu, alt, sprintf("%.15g", c(r$statistic, r$p.value, t, p)), df, "\n")
}
