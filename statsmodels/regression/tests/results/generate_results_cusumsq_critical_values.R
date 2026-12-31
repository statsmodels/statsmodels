# Exact critical values of the CUSUM of squares test for
# statsmodels/regression/tests/test_recursive_ls.py
#
# R 4.6.2, base packages. Run:
#   Rscript generate_results_cusumsq_critical_values.R
#
# With m iid normal recursive residuals, m even, the CUSUM of squares at
# r = 2, 4, ..., m - 2 are the order statistics of k = m / 2 - 1 uniform
# variables (Brown, Durbin and Evans, 1975). Durbin (1969) and Edgerton and
# Wells (1994) define the critical value c for the two-sided level alpha by
#   P(max_j (U_(j) - j / (k + 1)) > c) = alpha / 2.
# The probability is computed by a recursion over the number of uniforms
# below each point of the boundary.
prob_below <- function(c, k) {
  # P(U_(j) <= b_j for all j), at least j of the uniforms are below b_j
  b <- pmin((1:k) / (k + 1) + c, 1)
  p <- c(1, rep(0, k))  # distribution of the number of uniforms below 0
  last <- 0
  for (j in 1:k) {
    if (b[j] > last) {
      step <- (b[j] - last) / (1 - last)
      new <- rep(0, k + 1)
      for (i in 0:k) {
        if (p[i + 1] > 0) {
          new[(i:k) + 1] <- new[(i:k) + 1] +
            p[i + 1] * dbinom(0:(k - i), k - i, step)
        }
      }
      p <- new
      last <- b[j]
    }
    p[1:j] <- 0
  }
  sum(p)
}
critical_value <- function(tail, k) {
  uniroot(function(c) 1 - prob_below(c, k) - tail, c(1e-3, 0.9),
          tol = 1e-12)$root
}

# Check the recursion with simulated normal residuals
set.seed(12345)
m <- 42
nsim <- 50000
crit <- critical_value(0.05, m / 2 - 1)
w2 <- matrix(rnorm(nsim * m)^2, nsim)
s <- t(apply(w2, 1, cumsum)) / rowSums(w2)
r <- seq(2, m - 2, by = 2)
share <- mean(apply(sweep(s[, r], 2, r / m), 1, max) > crit)
cat("simulated", share, "expected 0.05, standard error",
    sqrt(0.05 * 0.95 / nsim), "\n")

for (m in c(22, 42, 102, 202, 402)) {
  cv <- sapply(c(0.1, 0.05, 0.025, 0.01, 0.005), critical_value, k = m / 2 - 1)
  cat(sprintf("    (%d, [%s]),\n", m, paste(sprintf("%.10f", cv), collapse = ", ")))
}
