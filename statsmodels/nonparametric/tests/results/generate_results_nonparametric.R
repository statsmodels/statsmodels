# Reference values for the univariate kernel density, its bandwidths, the
# asymmetric kernels, lowess at new points, the tricube kernel regression and
# the regression with censored data, written to results_nonparametric.csv.
# R 4.6.2, evmix 2.12, cNORM 4.0.0, extraDistr 1.10.0.5, statmod 1.5.3,
# locfit 1.5-9.12, survival 3.8-12
# Run in this directory: Rscript generate_results_nonparametric.R
#
# results_nonparametric.csv has one row for each number, the values of a name
# are in the order in which R stores them (matrices by column).
suppressMessages({
  library(evmix)
  library(cNORM)
  library(extraDistr)
  library(statmod)
  library(locfit)
  library(survival)
})

results <- list()
add <- function(name, value) results[[name]] <<- as.numeric(value)

i <- 1:30

## KDEUnivariate --------------------------------------------------------------

z <- 2 * sin(1.3 * i) + 0.05 * i
w <- 1 + i %% 4
w <- w / sum(w)
probs <- c(0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
solve_cdf <- function(cdf, p) {
  uniroot(function(q) cdf(q) - p, c(-10, 10), tol = 1e-15, maxiter = 1000)$root
}
# minus the integral of f log(f), in pieces between the kinks of the density
entropy <- function(density, kinks) {
  integrand <- function(q) {
    f <- density(q)
    ifelse(f > 0, f * log(f), 0)
  }
  kinks <- sort(unique(kinks))
  -sum(mapply(function(lower, upper) {
    integrate(integrand, lower, upper, rel.tol = 1e-10, abs.tol = 1e-14)$value
  }, head(kinks, -1), tail(kinks, -1)))
}
# lambda is the half width of the kernels of evmix, and the bandwidth of
# statsmodels, except for cos2, where the support is one bandwidth wide
evmix_names <- c(gau = "gaussian", uni = "uniform", tri = "triangular",
                 epa = "epanechnikov", biw = "biweight", triw = "triweight",
                 cos = "optcosine", cos2 = "cosine", tric = "tricube")
for (key in names(evmix_names)) {
  kernel <- evmix_names[[key]]
  lambda <- c(gau = 0.5, cos2 = 0.75)[key]
  if (is.na(lambda)) lambda <- 1.5
  lambda <- unname(lambda)
  cdf <- function(q) pkden(q, z, lambda = lambda, kernel = kernel)
  add(paste("kde ppf", key), sapply(probs, function(p) solve_cdf(cdf, p)))
  kinks <- c(z - lambda, z, z + lambda)
  if (key == "gau") kinks <- seq(-12, 12, by = 0.5)
  add(paste("kde entropy", key),
      entropy(function(q) dkden(q, z, lambda = lambda, kernel = kernel), kinks))
  # roughness, variance and two values of the kernel with bandwidth 1
  width <- if (key == "cos2") 0.5 else 1
  k <- function(q) dkden(q, 0, lambda = width, kernel = kernel)
  ends <- if (key == "gau") c(0, 12) else c(0, width)
  moment <- function(f) 2 * integrate(f, ends[1], ends[2], rel.tol = 1e-12)$value
  add(paste("kernel", key),
      c(moment(function(q) k(q)^2), moment(function(q) q^2 * k(q)), k(0), k(0.3)))
}
# the grid of fit(bw=0.5, gridsize=12, cut=3), and cdf values with weights
grid <- seq(min(z) - 1.5, max(z) + 1.5, length.out = 12)
cdf_w <- function(q) sapply(q, function(v) sum(w * pnorm((v - z) / 0.5)))
dens_w <- function(q) sapply(q, function(v) sum(w * dnorm((v - z) / 0.5)) / 0.5)
add("kde cdf gau", pkden(grid, z, lambda = 0.5))
add("kde sf gau", sapply(grid, function(v) mean(pnorm((v - z) / 0.5, lower.tail = FALSE))))
add("kde cdf weights", cdf_w(grid))
add("kde ppf weights", sapply(probs, function(p) solve_cdf(cdf_w, p)))
add("kde entropy weights", entropy(dens_w, seq(-12, 12, by = 0.5)))

## Rules of thumb for the bandwidth -------------------------------------------

# The type 7 quantiles of cNORM with weights have the effective number of
# observations sum(w) / max(w), select_bandwidth has sum(w)^2 / sum(w^2).
type7_cdf <- function(n, p) {
  n <- 1 / sum(w^2)
  h <- p * (n - 1) + 1
  function(probs) pmax((h - 1) / n, pmin(h / n, probs)) * n - h + 1
}
# the standard deviation is the smaller measure of spread of z, the
# interquartile range that of z^3
for (key in c("z", "z3")) {
  v <- if (key == "z") z else z^3
  # bw.nrd is Scott's rule with the constants 1.06 and 1.34
  add(paste("bw.nrd", key), c(bw.nrd(v), sd(v), IQR(v)))
  quartiles <- cNORM:::wquantile.generic(v, c(0.25, 0.75), type7_cdf, w)
  add(paste("bw weights", key),
      c(sqrt(cov.wt(cbind(v), wt = w)$cov), diff(quartiles), 1 / sum(w^2)))
}

## Asymmetric kernels ---------------------------------------------------------

# the mean over the sample of the kernel density at the sample points, and of
# the upper tail probability for the cdf
su <- c(0.05, 0.12, 0.2, 0.27, 0.33, 0.41, 0.5, 0.58, 0.71, 0.9)
sr <- c(0.3, 0.7, 1.1, 1.6, 2.2, 2.9, 3.5, 4.4, 5.8, 8.1)
wa <- (1:10) / 55
chen_rho <- function(v, b) 2 * b^2 + 2.5 - sqrt(4 * b^4 + 6 * b^2 + 2.25 - v^2 - v / b)
beta2_shape <- function(x, b) {
  c(if (x < 2 * b) chen_rho(x, b) else x / b,
    if (x > 1 - 2 * b) chen_rho(1 - x, b) else (1 - x) / b)
}
gamma2_shape <- function(x, b) if (x >= 2 * b) x / b else (x / b)^2 / 4 + 1
kernels <- list(
  beta = list(
    d = function(s, x, b) dbeta(s, x / b + 1, (1 - x) / b + 1),
    p = function(s, x, b) pbeta(s, x / b + 1, (1 - x) / b + 1, lower.tail = FALSE)),
  beta2 = list(
    d = function(s, x, b) dbeta(s, beta2_shape(x, b)[1], beta2_shape(x, b)[2]),
    p = function(s, x, b) {
      pbeta(s, beta2_shape(x, b)[1], beta2_shape(x, b)[2], lower.tail = FALSE)
    }),
  gamma = list(
    d = function(s, x, b) dgamma(s, x / b + 1, scale = b),
    p = function(s, x, b) pgamma(s, x / b + 1, scale = b, lower.tail = FALSE)),
  gamma2 = list(
    d = function(s, x, b) dgamma(s, gamma2_shape(x, b), scale = b),
    p = function(s, x, b) pgamma(s, gamma2_shape(x, b), scale = b, lower.tail = FALSE)),
  bs = list(
    d = function(s, x, b) dfatigue(s, alpha = b, beta = x),
    p = function(s, x, b) pfatigue(s, alpha = b, beta = x, lower.tail = FALSE)),
  invgamma = list(
    d = function(s, x, b) dinvgamma(s, 1 / b + 1, x / b),
    p = function(s, x, b) pinvgamma(s, 1 / b + 1, x / b, lower.tail = FALSE)),
  invgauss = list(
    d = function(s, x, b) dinvgauss(s, mean = x, shape = 1 / b),
    p = function(s, x, b) pinvgauss(s, mean = x, shape = 1 / b, lower.tail = FALSE)),
  lognorm = list(
    d = function(s, x, b) dlnorm(s, log(x), sqrt(4 * log(1 + b))),
    p = function(s, x, b) plnorm(s, log(x), sqrt(4 * log(1 + b)), lower.tail = FALSE)),
  # the reciprocal of a variable with this distribution is inverse Gaussian
  recipinvgauss = list(
    d = function(s, x, b) dinvgauss(1 / s, mean = 1 / (x - b), shape = 1 / b) / s^2,
    p = function(s, x, b) pinvgauss(1 / s, mean = 1 / (x - b), shape = 1 / b)),
  weibull = list(
    d = function(s, x, b) dweibull(s, 1 / b, x / gamma(1 + b)),
    p = function(s, x, b) pweibull(s, 1 / b, x / gamma(1 + b), lower.tail = FALSE))
)
for (key in names(kernels)) {
  unit <- startsWith(key, "beta")
  s <- if (unit) su else sr
  x <- if (unit) c(0.02, 0.1, 0.35, 0.6, 0.97) else c(0.15, 0.5, 1, 2.5, 6)
  b <- if (unit) 0.05 else 0.1
  for (type in c("d", "p")) {
    values <- sapply(x, function(v) kernels[[key]][[type]](s, v, b))
    add(paste("asym", type, key), colMeans(values))
    add(paste("asym weights", type, key), colSums(wa * values))
  }
}

## lowess at new points -------------------------------------------------------

# loess with a span of 10 points and a direct fit at the new points is the
# lowess fit; iterations = 1 is the fit without robustness weights
lx <- i / 3 + 0.2 * sin(i)
ly <- sin(lx) + 0.3 * cos(7 * i) + 2 * (i == 12)
new <- c(0.1, 1.3, 4.05, 7.7, 9.5, 11)
for (it in c(0, 2)) {
  fit <- loess(ly ~ lx, span = 10 / 30, degree = 1,
               family = if (it == 0) "gaussian" else "symmetric",
               control = loess.control(surface = "direct", iterations = it + 1))
  add(paste("lowess", it), predict(fit, data.frame(lx = new)))
}

## KernelReg with the tricube kernel ------------------------------------------

# the data of _np_reference_data in test_kernel_regression.py
x1 <- 2 * sin(1.3 * i)
x2 <- cos(0.7 * i)
u <- (7 * i) %% 4
y <- sin(x1) + 0.5 * x2 + 0.4 * (i %% 3) - 0.3 * (u == 2) + 0.2 * sin(2.9 * i)
fit <- locfit(y ~ lp(x1, nn = 0, h = 1.5, deg = 1), ev = dat(), kern = "tcub")
add("tricube mean", fitted(fit))
fit <- locfit(y ~ lp(x1, nn = 0, h = 1.5, deg = 1), ev = dat(), kern = "tcub", deriv = 1)
add("tricube slope", predict(fit))
fit <- locfit(y ~ lp(x1, x2, nn = 0, h = 1.5, deg = 1), ev = dat(), kern = "tcub",
              kt = "prod")
add("tricube mean cc", fitted(fit))

## KernelCensoredReg ----------------------------------------------------------

# the odd observations are censored at 0.5
censored <- y > 0.5 & i %% 2 == 1
yc <- ifelse(censored, 0.5, y)
km <- survfit(Surv(yc, !censored) ~ 1)
jumps <- -diff(c(1, km$surv))
weights <- ifelse(censored, 0, jumps[match(yc, km$time)])
add("censored weights", weights)
# local linear fit in the continuous variables at row j of the data
local_linear <- function(j, kernel, continuous, leave_out = FALSE) {
  dx <- sweep(continuous, 2, continuous[j, ])
  use <- weights > 0 & !(leave_out & i == j)
  coef(lm(yc ~ dx, weights = weights * kernel, subset = use))
}
kernel_cc <- function(j) dnorm((x1 - x1[j]) / 0.8) * dnorm((x2 - x2[j]) / 0.6)
# the kernel of Li and Racine for the unordered variable
kernel_cu <- function(j) dnorm((x1 - x1[j]) / 0.8) * ifelse(u == u[j], 1, 0.4)
fits <- list(cc = list(kernel_cc, cbind(x1, x2)), cu = list(kernel_cu, cbind(x1)))
for (key in names(fits)) {
  kernel <- fits[[key]][[1]]
  continuous <- fits[[key]][[2]]
  coefs <- sapply(i, function(j) local_linear(j, kernel(j), continuous))
  add(paste("censored fit", key), t(coefs))
  loo <- sapply(i, function(j) local_linear(j, kernel(j), continuous, TRUE)[1])
  add(paste("censored cv", key), mean((yc - loo)^2))
}

write.csv(data.frame(name = rep(names(results), lengths(results)),
                     value = format(unlist(results), digits = 15, trim = TRUE)),
          "results_nonparametric.csv", row.names = FALSE, quote = FALSE)
