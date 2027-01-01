# Null distributions of the KPSS / Leybourne-McCabe, range unit root and
# Zivot-Andrews statistics, written to results_unit_root_tables.csv.
# R 4.6.2, base packages only. Takes about 5 minutes.
# Run from the directory of this file: Rscript generate_results_unit_root_tables.R
set.seed(20261229)
out <- NULL
add <- function(...) out <<- rbind(out, data.frame(...))

## KPSS, asymptotic and exact. The limit is the integral of a squared Brownian
## bridge ("c") or second-level Brownian bridge ("ct"), a weighted sum of
## independent chi-square(1) variables (Kwiatkowski et al., 1992; MacNeill,
## 1978). The weights are 1 / (k pi)^2 for "c", and 1 / (2 k pi)^2 and
## 1 / (4 r_k^2) for "ct", with r_k the positive roots of tan(r) = r. The tail
## probability is by the inversion formula of Imhof (1961).
k <- 1:3000
root <- sapply(k, function(j) uniroot(function(r) sin(r) - r * cos(r),
                                      c(j * pi, (j + 0.5) * pi), tol = 1e-14)$root)
weights <- list(c = 1 / (k * pi)^2, ct = c(1 / (2 * k * pi)^2, 1 / (4 * root^2)))
means <- c(c = 1 / 6, ct = 1 / 15)
kpss_sf <- function(x, model) {
  w <- sort(weights[[model]], decreasing = TRUE)[1:400]
  ## the omitted terms are replaced by their mean
  x <- x - (means[[model]] - sum(w))
  f <- function(u) sapply(u, function(v)
    sin(0.5 * sum(atan(w * v)) - 0.5 * x * v) / (v * exp(0.25 * sum(log1p((w * v)^2)))))
  0.5 + integrate(f, 0, Inf, rel.tol = 1e-8, subdivisions = 5000)$value / pi
}
## critical values of the Cramer-von Mises statistic, the same limit as "c"
stopifnot(abs(kpss_sf(0.46136, "c") - 0.05) < 1e-5, abs(kpss_sf(0.74346, "c") - 0.01) < 1e-5)
grid <- list(c = c(0.03, 0.05, 0.08, 0.12, 0.2, 0.3, 0.35, 0.46, 0.58, 0.74, 1),
             ct = c(0.02, 0.03, 0.04, 0.055, 0.08, 0.1, 0.12, 0.15, 0.18, 0.22, 0.3))
for (m in names(grid)) for (x in grid[[m]])
  add(test = "kpss", model = m, n = 0, prob = kpss_sf(x, m), stat = x)

## Range unit root statistic: number of new maxima and minima of a Gaussian
## random walk, divided by sqrt(n). 200000 draws. The
## number is an integer, so the quantiles are multiples of 1 / sqrt(n).
for (n in c(25, 100, 250, 500)) {
  reps <- 200000
  count <- unlist(lapply(seq_len(reps / 2000), function(b) {
    hi <- lo <- y <- rnorm(2000)
    cnt <- numeric(2000)
    for (i in 2:n) {
      y <- y + rnorm(2000)
      cnt <- cnt + (y > hi) + (y < lo)
      hi <- pmax(hi, y)
      lo <- pmin(lo, y)
    }
    cnt
  }))
  for (p in c(0.01, 0.025, 0.05, 0.1, 0.9, 0.95)) {
    q <- quantile(count, p, type = 1, names = FALSE)
    ## keep the quantiles that simulation error cannot move to the next integer
    se <- 4 * sqrt(p * (1 - p) / reps)
    if (mean(count <= q) > p + se && mean(count < q) < p - se)
      add(test = "rur", model = "", n = n, prob = p, stat = q)
  }
}

## Zivot-Andrews: minimum over the breaks of the t-statistic of the lagged
## level, for a Gaussian random walk with 1000 observations. 40000 draws. All
## breaks but the first and last 1% are used. The regressions are done for many
## draws at once by partialling out the deterministic terms.
n <- 1000
tm <- 1:n
draw <- function(reps) {
  y <- apply(matrix(rnorm((n + 1) * reps), n + 1), 2, cumsum)
  lev <- y[1:n, ]
  dif <- y[-1, ] - lev
  ll <- colSums(lev^2)
  ld <- colSums(lev * dif)
  dd <- colSums(dif^2)
  ## rows of x'lev and x'dif, with x = 1, t, 1(t > b), t 1(t > b)
  tails <- function(z) z[n:1, ] |> apply(2, cumsum)
  cl <- tails(lev); cd <- tails(dif); tl <- tails(lev * tm); td <- tails(dif * tm)
  best <- matrix(Inf, reps, 3)
  for (b in 10:(n - 10)) {
    r <- n - b
    du <- as.numeric(tm > b)
    x <- cbind(1, tm, du, du * (tm - b))
    xl <- rbind(cl[n, ], tl[n, ], cl[r, ], tl[r, ] - b * cl[r, ])
    xd <- rbind(cd[n, ], td[n, ], cd[r, ], td[r, ] - b * cd[r, ])
    for (m in 1:3) {
      use <- list(1:3, c(1, 2, 4), 1:4)[[m]]
      u <- chol(crossprod(x[, use]))
      a <- backsolve(u, xl[use, ], transpose = TRUE)
      e <- backsolve(u, xd[use, ], transpose = TRUE)
      sl <- ll - colSums(a^2)
      rho <- (ld - colSums(a * e)) / sl
      s2 <- (dd - colSums(e^2) - rho^2 * sl) / (n - length(use) - 1)
      best[, m] <- pmin(best[, m], rho / sqrt(s2 / sl))
    }
  }
  best
}
za <- do.call(rbind, lapply(1:20, function(i) draw(2000)))
for (m in 1:3) for (p in c(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95))
  add(test = "za", model = c("c", "t", "ct")[m], n = n, prob = p,
      stat = quantile(za[, m], p, names = FALSE))

out$prob <- signif(out$prob, 10)
out$stat <- signif(out$stat, 10)
write.csv(out, "results_unit_root_tables.csv", row.names = FALSE, quote = FALSE)
