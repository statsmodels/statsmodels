# Reference values for the tests of copulas, written to results_copula_r.json.
#
# Run in this directory: Rscript generate_results_copula.R
#
# R 4.6.2 with copula 1.1-7, mvtnorm 1.4-2, cubature 2.1.4-1 and jsonlite 2.1.0
suppressMessages({
  library(copula)
  library(mvtnorm)
})
macro <- read.csv("../../../../datasets/macrodata/macrodata.csv")
growth <- function(name) 100 * diff(log(macro[[name]]))
x <- cbind(growth("realcons"), growth("realinv"), growth("realgdp"))
x_neg <- cbind(growth("realgdp"), diff(macro$unemp))
res <- list()

# Estimates from Kendall's tau. fitCopula requires values in (0, 1), tau
# depends only on the ranks
itau <- function(copula, x) {
  unname(coef(fitCopula(
    copula, pobs(x), method = "itau", estimate.variance = FALSE
  )))
}
families <- list(
  clayton = claytonCopula(), frank = frankCopula(), gumbel = gumbelCopula(),
  gaussian = normalCopula()
)
res$fit_2d <- lapply(families, itau, x[, 1:2])
res$fit_2d_negative <- lapply(families[c(1, 2, 4)], itau, x_neg)
# Parameter at the average tau
res$fit_3d <- lapply(
  c(clayton = "Clayton", frank = "Frank", gumbel = "Gumbel"),
  function(name) {
    etau(x, onacopulaL(name, list(NA_real_, 1:3)), method = "tau.mean")
  }
)
# Average of the pairwise parameters
res$fit_3d_mean_theta <- lapply(
  list(clayton = claytonCopula(dim = 3), frank = frankCopula(dim = 3),
       gumbel = gumbelCopula(dim = 3), gaussian = normalCopula(dim = 3)),
  itau, x
)

# Spearman's rho of the t copula, 12 int int C(u, v) du dv - 3, in two ways.
# (a) the integral of C(u, v) over u is the integral of (1 - u) C(v | u)
rho_cond <- function(corr, df) {
  copula <- tCopula(corr, df = df)
  integrand <- function(x) {
    u <- t(x)
    matrix((1 - u[, 1]) * cCopula(u, copula, indices = 2), 1)
  }
  int <- cubature::hcubature(
    integrand, c(0, 0), c(1, 1), tol = 1e-9, vectorInterface = TRUE
  )
  12 * int$integral - 3
}
# (b) Gauss-Legendre quadrature of the bivariate t cdf, for integer df
rho_cdf <- function(corr, df, n = 60) {
  i <- 1:(n - 1)
  jac <- matrix(0, n, n)
  jac[cbind(i, i + 1)] <- jac[cbind(i + 1, i)] <- i / sqrt(4 * i^2 - 1)
  eig <- eigen(jac, symmetric = TRUE)
  w <- eig$vectors[1, ]^2
  q <- qt((eig$values + 1) / 2, df)
  sigma <- matrix(c(1, corr, corr, 1), 2)
  cdf <- outer(1:n, 1:n, Vectorize(function(i, j) {
    pmvt(upper = q[c(i, j)], corr = sigma, df = df, algorithm = TVPACK(1e-14))
  }))
  12 * drop(w %*% cdf %*% w) - 3
}
res$spearman_t <- lapply(
  list(c(0.5, 4), c(0.9, 1), c(-0.7, 3), c(0.5, 300), c(0.2, 2.5), c(0.95, 1.5)),
  function(a) {
    rho <- rho_cond(a[1], a[2])
    if (a[2] %% 1 == 0) {
      cat("rho_s", a, ":", format(c(rho, rho_cdf(a[1], a[2])), digits = 9), "\n")
    }
    list(corr = a[1], df = a[2], rho = rho)
  }
)

# Cdf of the empirical beta copula of 30 observations
u <- as.matrix(expand.grid(c(0.1, 0.4, 0.8), c(0.2, 0.5, 0.9)))
res$empirical_beta <- list(
  x = u, cdf = C.n(u, x[1:30, 1:2], smoothing = "beta")
)

jsonlite::write_json(
  res, "results_copula_r.json", digits = NA, auto_unbox = TRUE, pretty = 1
)
