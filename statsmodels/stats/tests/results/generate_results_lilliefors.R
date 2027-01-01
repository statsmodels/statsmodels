# Monte Carlo p-values of the Lilliefors test for test_lilliefors.py.
# R 4.6.2, KScorrect 1.4.2. The standard error of a p-value of 0.05 is 0.0005
# with 200000 replications and 0.0007 with 100000.
library(KScorrect)
set.seed(20261229)
power <- list(
  pnorm = c("75" = 1.61, "150" = 1.42, "300" = 1.29, "1100" = 1.148),
  pexp = c("75" = 1.36, "150" = 1.25, "300" = 1.18, "1100" = 1.092)
)
for (n in c(75, 150, 300, 1100)) {
  for (dist in c("pnorm", "pexp")) {
    # quantiles raised to a power, so that no random numbers are needed
    p <- (seq_len(n) - 0.5) / n
    pw <- power[[dist]][[as.character(n)]]
    q <- if (dist == "pnorm") qnorm(p) else qexp(p)
    x <- sign(q) * abs(q)^pw
    nreps <- if (n > 1000) 100000 else 200000
    res <- LcKS(x, dist, nreps = nreps)
    cat(dist, n, pw, format(res$D.obs, digits = 14), res$p.value, "\n")
  }
}

# p-values of about 0.01 and 0.1, standard errors 0.0002 and 0.0007
set.seed(20261230)
cases <- list(
  c("pnorm", 60, 1.86), c("pnorm", 60, 1.63),
  c("pnorm", 250, 1.38), c("pnorm", 250, 1.29),
  c("pexp", 60, 1.5), c("pexp", 60, 1.36),
  c("pexp", 250, 1.24), c("pexp", 250, 1.18)
)
for (case in cases) {
  n <- as.numeric(case[2])
  p <- (seq_len(n) - 0.5) / n
  q <- if (case[1] == "pnorm") qnorm(p) else qexp(p)
  x <- sign(q) * abs(q)^as.numeric(case[3])
  res <- LcKS(x, case[1], nreps = 200000)
  cat(case, format(res$D.obs, digits = 14), res$p.value, "\n")
}

# exponential: small samples, and a sample beyond the rows of the table
set.seed(20261230)
cases <- list(c(10, 1.9), c(10, 2.2), c(20, 1.7), c(20, 1.9), c(40, 1.5),
              c(2500, 1.06), c(2500, 1.07))
for (case in cases) {
  n <- case[1]
  x <- qexp((seq_len(n) - 0.5) / n)^case[2]
  res <- LcKS(x, "pexp", nreps = if (n > 1000) 20000 else 100000)
  cat("pexp", n, case[2], format(res$D.obs, digits = 14), res$p.value, "\n")
}
