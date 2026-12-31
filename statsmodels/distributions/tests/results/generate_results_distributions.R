# Reference values for the tests of the skew t, Edgeworth, discretized count
# and Bernstein distributions, written to results_distributions_r.json.
#
# Run in this directory: Rscript generate_results_distributions.R
#
# R 4.6.2 with sn 2.1.3, PDQutils 0.1.6, EQL 1.0.1, extraDistr 1.10.0.5,
# bde 1.0.1.1, subcopem2D 1.3, copula 1.1-7, numDeriv 2016.8-1.1 and
# jsonlite 2.1.0
suppressMessages({
  library(sn)
  library(copula)
  library(extraDistr)
})
macro <- read.csv("../../../datasets/macrodata/macrodata.csv")
growth <- function(name) 100 * diff(log(macro[[name]]))
res <- list()

# Skew t: pdf, cdf, quantiles, cumulants. The default tolerance of qst is 1e-8
# in the probability, that of pst about 1e-4 if nu is not an integer
x <- c(-6, -0.5, 0.7, 3, 20)
p <- c(0.001, 0.5, 0.99)
xi <- 1.5
omega <- 2
skewt <- lapply(
  list(c(5, -2), c(7.5, 0.5), c(2.5, 4), c(1, -3)),
  function(a) {
    dp <- c(xi, omega, a[2], a[1])
    tol <- list(rel.tol = 1e-13, abs.tol = 1e-15)
    list(
      df = a[1], alpha = a[2], x = x, p = p,
      pdf = dst(x, dp = dp), cdf = do.call(pst, c(list(x, dp = dp), tol)),
      ppf = do.call(qst, c(list(p, dp = dp, tol = 1e-15), tol)),
      cumulants = if (a[1] > 4) st.cumulants(dp = dp) else NULL
    )
  }
)
# large finite nu, qst and pst switch to the skew normal there
x1 <- c(-2, -1, -0.5, 0, 1, 2)
res$skewt <- list(
  loc = xi, scale = omega, cases = skewt, x_large = x1,
  pdf_large = dst(x1, alpha = 10, nu = 1e6)
)
# maximum likelihood without penalty
control <- list(rel.tol = 1e-14, x.tol = 1e-12, iter.max = 1000, eval.max = 2000)
res$skewt_fit <- lapply(c("m1", "realinv"), function(name) {
  fit <- st.mple(y = growth(name), penalty = NULL, control = control)
  dp <- unname(fit$dp)
  # in the order of scipy: df, alpha, loc, scale
  list(name = name, params = dp[c(4, 3, 1, 2)], llf = fit$logL)
})

# Edgeworth expansion from raw cumulants
z <- seq(-2, 3.5, 0.5)
cums <- list(
  c(0.5, 2, 0.3), c(0.5, 2, 0.3, 0.4), c(-1, 0.7, 0.05, 0.03, -0.02),
  c(2, 1.5, 0.1, 0.1, 0.05, 0.02),
  # chi-square with 12 degrees of freedom
  2^(0:5) * factorial(0:5) * 12
)
res$edgeworth <- lapply(cums, function(k) {
  x <- k[1] + sqrt(k[2]) * z
  list(
    cum = k, x = x,
    pdf = PDQutils::dapx_edgeworth(x, k),
    cdf = PDQutils::papx_edgeworth(x, k),
    sf = PDQutils::papx_edgeworth(x, k, lower.tail = FALSE)
  )
})
# standardized third and fourth cumulants, density of the sum for n = 1
res$edgeworth_eql <- list(
  cum = c(0.5, 2, 0.3, 0.4), x = 0.5 + sqrt(2) * z,
  pdf = EQL::edgeworth(
    0.5 + sqrt(2) * z, n = 1, rho3 = 0.3 / 2^1.5, rho4 = 0.4 / 2^2, mu = 0.5,
    sigma2 = 2, deg = 3, type = "sum"
  )$approx
)

# Discretized gamma and Weibull, strike outbreaks. fitdist gives start values,
# Newton steps the exact maximum. Standard errors from the Hessian by
# Richardson extrapolation
y <- rep(0:4, c(46, 76, 24, 9, 1))
mle <- function(name, loglike, start) {
  fit <- fitdistrplus::fitdist(y, name, start = start, discrete = TRUE)
  par <- fit$estimate
  for (i in 1:5) {
    par <- par - solve(
      numDeriv::hessian(loglike, par), numDeriv::grad(loglike, par)
    )
  }
  cov <- solve(-numDeriv::hessian(loglike, par))
  cat(name, "fitdist:", fit$estimate, fit$sd, fit$loglik, fit$aic, "\n")
  cat(name, "newton: ", par, sqrt(diag(cov)), loglike(par), "\n")
  list(params = unname(par), cov = unname(cov), llf = loglike(par),
       aic = 4 - 2 * loglike(par))
}
res$discrete_gamma <- mle(
  "dgamma",
  function(a) sum(ddgamma(y, shape = a[1], scale = a[2], log = TRUE)),
  list(shape = 3, scale = 0.5)
)
# survival function shape1^(y^shape2)
res$discrete_weibull <- mle(
  "dweibull",
  function(a) sum(ddweibull(y, a[1], a[2], log = TRUE)),
  list(shape1 = 0.7, shape2 = 1.5)
)

# Bernstein distribution, univariate: the unemployment rate divided by 12. No
# observation is on the edge of one of the 7 bins
u <- c(0.02, 0.2, 0.35, 0.5, 0.75, 0.99)
vit <- bde::vitale(macro$unemp / 12, m = 7)
res$bernstein_1d <- list(
  k_bins = 7, x = u, pdf = bde::density(vit, u),
  # the class has only a numerical integral of the density for the cdf
  cdf = sapply(u, function(b) {
    integrate(function(v) bde::density(vit, v), 0, b, rel.tol = 1e-12)$value
  })
)
# Bivariate: Bernstein copula of order 10 of the empirical copula of 200
# observations, whose grid is a subset of the grid of the ranks
xy <- cbind(growth("realcons"), growth("realinv"))[1:200, ]
uv <- cbind(c(0.05, 0.3, 0.5, 0.8, 0.9), c(0.1, 0.25, 0.7, 0.4, 0.97))
bc <- subcopem2D::Bcopula(xy, m = 10, both.cont = TRUE)
res$bernstein_2d <- list(
  k_bins = 10, x = uv, pdf = mapply(bc$density, uv[, 1], uv[, 2]),
  cdf = mapply(bc$copula, uv[, 1], uv[, 2])
)
# Trivariate: the empirical beta copula of n observations is the Bernstein
# copula of order n
xyz <- cbind(growth("realcons"), growth("realinv"), growth("realgdp"))[1:30, ]
uvw <- cbind(uv, c(0.2, 0.15, 0.6, 0.5, 0.85))
beta <- empCopula(pobs(xyz), smoothing = "beta")
res$bernstein_3d <- list(
  k_bins = 30, x = uvw, pdf = dCopula(uvw, beta), cdf = pCopula(uvw, beta)
)

jsonlite::write_json(
  res, "results_distributions_r.json", digits = NA, auto_unbox = TRUE,
  pretty = 1
)
