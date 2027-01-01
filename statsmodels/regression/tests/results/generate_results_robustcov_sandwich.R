# Writes robustcov_sandwich_r.csv, reference values of robust covariances and
# of compare_lm_test, for statsmodels/regression/tests/test_robustcov.py
#
# R 4.6.2, sandwich 3.1.3, lmtest 0.9.40. Run from the root of the repository:
#   Rscript statsmodels/regression/tests/results/generate_results_robustcov_sandwich.R
#
# statsmodels lags L correspond to
#   Bartlett, Quadratic Spectral  bw = L + 1
#   Truncated (uniform)           bw = L, sandwich keeps lags up to bw
library(sandwich)
library(lmtest)

d <- read.csv("statsmodels/datasets/grunfeld/grunfeld.csv")
d <- d[d$firm != "American Steel", ]
d <- d[order(d$firm, d$year), ]
n <- nrow(d)
firm <- d$firm
year <- d$year
w <- 1 + (seq_len(n) - 1) %% 3
y <- d$invest
x <- cbind(1, d$value, d$capital)
colnames(x) <- c("const", "value", "capital")

# AR(1) correlation within a firm. The robust covariances depend on the
# whitening matrix P, P'P = Sigma^-1. As in statsmodels, it is the inverse of
# the lower Cholesky factor, which subtracts the past of the firm.
sigma <- outer(year, year, function(a, b) 0.6^abs(a - b)) * outer(firm, firm, "==")
P <- solve(t(chol(sigma)))
# AR(2) transformation that drops the first two rows, rho = (0.5, 0.2)
ar2 <- function(v) {
  v <- as.matrix(v)
  (v[3:n, ] - 0.5 * v[2:(n - 1), ] - 0.2 * v[1:(n - 2), ])
}
fits <- list(
  ols = list(lm(y ~ x - 1), firm, year),
  wls = list(lm(y ~ x - 1, weights = w), firm, year)
)
yg <- P %*% y
xg <- P %*% x
fits$gls <- list(lm(yg ~ xg - 1), firm, year)
ya <- ar2(y)
xa <- ar2(x)
fits$glsar <- list(lm(ya ~ xa - 1), firm[-(1:2)], year[-(1:2)])

rows <- NULL
add <- function(model, cov, v) {
  rows <<- rbind(rows, data.frame(model, cov, t(v[lower.tri(v, diag = TRUE)])))
}
kernels <- list(bartlett = c("Bartlett", 3), uniform = c("Truncated", 2),
                qs = c("Quadratic Spectral", 3))
for (m in names(fits)) {
  f <- fits[[m]][[1]]
  firm_ <- fits[[m]][[2]]
  year_ <- fits[[m]][[3]]
  add(m, "nonrobust", vcov(f))
  for (h in paste0("HC", 0:3)) add(m, h, vcovHC(f, type = h))
  add(m, "cluster", vcovCL(f, cluster = firm_, type = "HC1"))
  add(m, "cluster2", vcovCL(f, cluster = data.frame(firm_, year_), type = "HC1"))
  for (k in names(kernels)) {
    kernel <- kernels[[k]][1]
    bw <- as.numeric(kernels[[k]][2])
    add(m, paste0("HAC-", k),
        vcovHAC(f, weights = kweights(0:(nobs(f) - 1) / bw, kernel = kernel),
                adjust = TRUE))
    if (m == "glsar") next
    # Newey-West for panels, and Driscoll and Kraay
    add(m, paste0("hac-panel-", k),
        vcovPL(f, cluster = firm_, order.by = year_, kernel = kernel, bw = bw,
               aggregate = FALSE, adjust = TRUE))
    add(m, paste0("hac-groupsum-", k),
        vcovPL(f, cluster = firm_, order.by = year_, kernel = kernel, bw = bw,
               aggregate = TRUE, adjust = TRUE))
  }
}
# All autocovariances with weight 1 are clustering by firm; no lags in the
# Driscoll and Kraay covariance are clustering by year
add("ols", "cluster-year", vcovCL(fits$ols[[1]], cluster = year, type = "HC1"))
rows[-(1:2)] <- lapply(rows[-(1:2)], format, digits = 15, trim = TRUE)
names(rows)[-(1:2)] <- c("v00", "v10", "v20", "v11", "v21", "v22")
write.csv(rows, "statsmodels/regression/tests/results/robustcov_sandwich_r.csv",
          row.names = FALSE, quote = FALSE)

# Estimates of lm, by QR ----------------------------------------------------
options(digits = 15)
for (m in names(fits)) {
  cat(m, format(unname(coef(fits[[m]][[1]])), digits = 15), "\n")
}

# LM test of value = capital = 0 --------------------------------------------
# With S the meat of the scores of the full regressors, at the restricted
# residuals, LM = sum(s_i)' (n S)^-1 sum(s_i)
estfun.scores <- function(x, ...) x$scores
as_scores <- function(s) structure(list(scores = s), class = "scores")
e0 <- resid(lm(y ~ 1))
e1 <- resid(fits$ols[[1]])
s0 <- unname(x) * e0
versions <- list(
  demean = sweep(s0, 2, colMeans(s0)),
  nodemean = s0,
  use_lr = unname(x) * e1
)
cat("\nLM statistics\n")
for (v in names(versions)) {
  s <- as_scores(versions[[v]])
  meats <- list(
    HC0 = meatCL(s, cluster = seq_len(n), type = "HC0", cadjust = FALSE),
    HAC = meatHAC(s, weights = kweights(0:2 / 3, kernel = "Bartlett"),
                  adjust = FALSE),
    cluster = meatCL(s, cluster = firm, type = "HC0", cadjust = FALSE),
    cluster2 = meatCL(s, cluster = data.frame(firm, year), type = "HC0",
                      cadjust = FALSE)
  )
  for (k in names(meats)) {
    total <- colSums(s0)
    cat(sprintf('    ("%s", "%s"): %.15g,', v, k,
                total %*% solve(n * meats[[k]], total)),
        " # smallest eigenvalue", min(eigen(meats[[k]])$values), "\n")
  }
}
# Breusch-Godfrey test for two lags, zeros for the lags before the sample
print(unlist(bgtest(y ~ x - 1, order = 2, type = "Chisq",
                    fill = 0)[c("statistic", "p.value")]), digits = 15)
