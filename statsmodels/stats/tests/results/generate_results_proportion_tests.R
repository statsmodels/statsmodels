# Reference values for tests of proportions and 2x2 tables, used in
# test_proportion.py (proportion_tests_r_results.csv) and
# test_contingency_tables.py (values printed at the end).
#
# Run in this directory:  Rscript generate_results_proportion_tests.R
#
# R 4.6.2, contingencytables 3.1.2, epitools 0.5.10.1, gsDesign 3.11.0,
# irr 0.85, ratesci 1.1.1, TOSTER 0.8.6

suppressMessages({
  library(contingencytables)
  library(epitools)
  library(gsDesign)
  library(irr)
  library(ratesci)
  library(TOSTER)
})
options(digits = 16, warn = 2)

pval <- function(z, alternative) {
  switch(alternative,
    "two-sided" = 2 * pnorm(-abs(z)), larger = pnorm(-z), smaller = pnorm(z)
  )
}
tail_name <- c("two-sided" = "two.sided", larger = "greater", smaller = "less")

# estimate and standard error behind a Wald interval, on the log scale for
# ratios, so that the adjustment of the counts is the one of the package
from_ci <- function(ci, log = TRUE) {
  lim <- c(ci$lower, ci$upper)
  if (log) lim <- log(lim)
  c(est = mean(lim), se = diff(lim) / (2 * qnorm(0.975)))
}

# Wald test of the first row in a binomial glm, the null value is an offset. The
# second fit starts at the estimate, so that the standard error uses it too.
wald_glm <- function(tab, link, null) {
  x <- c(1, 0)
  fit <- glm(tab ~ x, family = binomial(link), offset = log(null) * x)
  fit <- glm(tab ~ x, family = binomial(link), offset = log(null) * x,
             start = coef(fit))
  summary(fit)$coefficients[2, ]
}

# z statistic of one method at the null value, sample 1 is the first row
zstat <- function(x1, n1, x2, n2, compare, method, value) {
  tab <- rbind(c(x1, n1 - x1), c(x2, n2 - x2))
  if (startsWith(method, "score")) {
    adj <- as.integer(method == "score")
    scale <- c(diff = "Difference", ratio = "RR", "odds-ratio" = "OR")[[compare]]
    null <- if (compare == "diff") value else log(value)
    z <- testBinomial(x1, x2, n1, n2, delta0 = null, adj = adj, scale = scale)
    # second package
    contrast <- c(diff = "RD", ratio = "RR", "odds-ratio" = "OR")[[compare]]
    z2 <- scoreci(x1, n1, x2, n2, contrast = contrast, theta0 = value,
                  skew = FALSE, or_bias = FALSE, bcf = adj == 1)$pval[, "scorenull"]
    stopifnot(abs(z - z2) < 1e-6)
    return(z)
  }
  if (method %in% c("wald", "log")) {
    es <- c(wald = "difference", log = "risk.ratio")[[method]]
    return(suppressMessages(twoprop_test(
      x1 / n1, x2 / n2, n1, n2, null = value, effect_size = es
    ))$statistic[[1]])
  }
  if (method == "logit") {
    # TOSTER has 0.5 added in the standard error, but not in the estimate
    return(wald_glm(tab, "logit", value)[["z value"]])
  }
  ci <- switch(method,
    "agresti-caffo" = AgrestiCaffo_CI_2x2(tab),
    "log-adjusted" = Adjusted_log_CI_2x2(tab),
    "logit-adjusted" = Gart_adjusted_logit_CI_2x2(tab),
    "logit-smoothed" = Independence_smoothed_logit_CI_2x2(tab)
  )
  w <- from_ci(ci, log = compare != "diff")
  (w[["est"]] - if (compare == "diff") value else log(value)) / w[["se"]]
}

methods <- list(
  diff = c("wald", "agresti-caffo", "score", "score-nocorrection"),
  ratio = c("log", "log-adjusted", "score", "score-nocorrection"),
  "odds-ratio" = c("logit", "logit-adjusted", "logit-smoothed", "score",
                   "score-nocorrection")
)
# null of equality, lower and upper equivalence margin
values <- list(diff = c(0, -0.35, 0.1), ratio = c(1, 0.4, 1.3),
               "odds-ratio" = c(1, 0.2, 1.4))
samples <- list(c(15, 50, 30, 60), c(7, 34, 1, 34), c(90, 200, 41, 120))

rows <- list()
for (s in samples) for (compare in names(methods)) for (m in methods[[compare]]) {
  z <- sapply(values[[compare]], function(v)
    zstat(s[1], s[2], s[3], s[4], compare, m, v))
  for (i in 1:3) for (alt in names(tail_name)) {
    rows[[length(rows) + 1]] <- data.frame(
      count1 = s[1], nobs1 = s[2], count2 = s[3], nobs2 = s[4],
      compare = compare, method = m, low = values[[compare]][i], upp = NA,
      alternative = alt, statistic = z[i], pvalue = pval(z[i], alt)
    )
  }
  # equivalence, the one-sided test with the larger p-value
  p <- c(pval(z[2], "larger"), pval(z[3], "smaller"))
  if (m %in% c("wald", "log")) {
    es <- c(wald = "difference", log = "risk.ratio")[[m]]
    tost <- suppressMessages(twoprop_test(
      s[1] / s[2], s[3] / s[4], s[2], s[4], null = values[[compare]][2:3],
      alternative = "equivalence", effect_size = es
    ))
    stopifnot(all.equal(tost$p.value, max(p), tolerance = 1e-12))
    p <- c(p[1], p[2]) * tost$p.value / max(p)
  }
  rows[[length(rows) + 1]] <- data.frame(
    count1 = s[1], nobs1 = s[2], count2 = s[3], nobs2 = s[4],
    compare = compare, method = m, low = values[[compare]][2],
    upp = values[[compare]][3], alternative = "equivalence",
    statistic = z[1 + which.max(p)], pvalue = max(p)
  )
}
res <- do.call(rbind, rows)
res$statistic <- sprintf("%.15g", res$statistic)
res$pvalue <- sprintf("%.15g", res$pvalue)
write.csv(res, "proportion_tests_r_results.csv", row.names = FALSE, quote = FALSE,
          na = "")

cat("\n# proportions_ztest, one sample, default sample variance\n")
w <- Wald_test_1x2(X = 25, n = 80, pi0 = 0.25)
cat(w$Z, w$Pvalue, "\n")
cat("\n# proportions_ztest: prop.test without continuity correction\n")
for (alt in names(tail_name)) {
  p1 <- prop.test(25, 80, 0.25, tail_name[[alt]], correct = FALSE)
  p2 <- prop.test(c(15, 30), c(50, 60), alternative = tail_name[[alt]],
                  correct = FALSE)
  cat(alt, sqrt(p1$statistic), p1$p.value, -sqrt(p2$statistic), p2$p.value, "\n")
}
cat("\n# proportions_ztost, one sample, variance at the limits\n")
p1 <- prop.test(228, 762, 0.25, "greater", correct = FALSE)
p2 <- prop.test(228, 762, 0.33, "less", correct = FALSE)
cat(sqrt(p1$statistic), p1$p.value, -sqrt(p2$statistic), p2$p.value, "\n")

cat("\n# Table2x2 for [[56, 14], [48, 32]]\n")
tab <- rbind(c(56, 14), c(48, 32))
for (link in c("logit", "log")) for (null in c(1, 1.5)) {
  cat(link, "null", null, wald_glm(tab, link, null), "\n")
}
# reference group and event are the last row and column in epitools
print(oddsratio.wald(tab, rev = "both")$measure[2, ])
print(riskratio.wald(tab, rev = "both")$measure[2, ])
print(riskratio.wald(tab, rev = "both", conf.level = 0.9)$measure[2, ])

cat("\n# SquareTable.homogeneity\n")
tables <- list(
  rbind(c(23, 15), c(19, 31)),
  rbind(c(144, 33, 84, 126), c(2, 4, 14, 29), c(0, 2, 6, 25), c(0, 0, 1, 5)),
  rbind(c(20, 10, 5), c(3, 30, 15), c(0, 5, 40))
)
for (tab in tables) {
  idx <- which(tab > 0, arr.ind = TRUE)
  ratings <- idx[rep(seq_len(nrow(idx)), tab[tab > 0]), ]
  b <- bhapkar(ratings)
  b2 <- Bhapkar_test_paired_cxc(tab)
  stopifnot(all.equal(b$statistic, b2$T, tolerance = 1e-10))
  s <- Stuart_test_paired_cxc(tab)
  cat("bhapkar", b$statistic, b$parameter, b2$Pvalue, "stuart", s$T0, s$P, "\n")
}
