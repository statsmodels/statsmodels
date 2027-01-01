# Local FDR and empirical null distribution of Efron, and the step-down FDR of
# Gavrilov, Benjamini and Sarkar, for test_multi.py.
# R 4.6.2, locfdr 1.1.8, mgcv 1.9-4, mutoss 0.1-14. Run in this directory with
#   Rscript generate_results_multitest.R <directory of the mutoss source>
# mutoss imports multtest of Bioconductor. multiple.down does not use it, so that
# the source files with this function are enough.
library(locfdr)
library(mgcv)
options(digits = 16)

set.seed(20241)
z <- round(c(rnorm(700, 0.1, 1.05), rnorm(100, 2.8, 0.8)), 3)
n <- length(z)

# Marginal density of the z-scores at the bin centers. type = 1 is the
# polynomial basis, bre the number of break points (nbins of statsmodels) and
# df the degree. f is the fitted count of the Poisson regression. The null
# density and proportion of locfdr are normalized on the bins, so that the
# comparison uses the density.
out <- NULL
for (k in list(c(7, 30), c(5, 30), c(7, 60))) {
    res <- locfdr(z, bre = k[2], df = k[1], type = 1, nulltype = 0, plot = 0)
    x <- res$mat[, "x"]
    f <- res$mat[, "f"] / (n * (x[2] - x[1]))
    out <- rbind(out, data.frame(deg = k[1], nbins = k[2], alpha = 0, x, f))
}

# Ridge penalty: minimize -loglike / nobs + alpha / 2 * sum(params^2), which is
# the penalized deviance of gam with sp = alpha * nobs. The columns are the
# powers of x divided by their standard deviation (ddof = 0). The constant is
# not divided, but penalized.
counts <- res <- NULL
breaks <- seq(min(z), max(z), length = 30)
x <- (breaks[-1] + breaks[-30]) / 2
y <- as.vector(table(cut(z, breaks, include.lowest = TRUE)))
sd0 <- function(v) sqrt(mean((v - mean(v))^2))
X <- cbind(1, sapply(1:7, function(p) x^p / sd0(x^p)))
for (alpha in c(0.1, 1)) {
    fit <- gam(y ~ X - 1, family = poisson, paraPen = list(X = list(diag(8))),
               sp = alpha * length(y),
               control = gam.control(epsilon = 1e-14, maxit = 500))
    f <- fitted(fit) / (n * (x[2] - x[1]))
    out <- rbind(out, data.frame(deg = 7, nbins = 30, alpha, x, f = as.vector(f)))
}
write.csv(data.frame(z), "local_fdr_zscores.csv", row.names = FALSE)
write.csv(out, "local_fdr_density_r.csv", row.names = FALSE)

# Maximum likelihood estimates (mean, sd, null proportion). xlim is the center
# and the half width of the interval.
for (xlim in list(c(0, 1), c(0.25, 1.25))) {
    cat("bounds", xlim[1] - xlim[2], xlim[1] + xlim[2], "\n")
    print(locfdr:::locmle(z, xlim = xlim, Jmle = 1000, ep = 1e-13)[1:3])
}

# Restricted estimates, not available in locfdr: a z-score in the bounds has the
# density p * dnorm(z, d, s), any other one the probability 1 - p * mass.
lb <- -1
ub <- 1
nll <- function(d, s, p) {
    z0 <- z[z >= lb & z <= ub]
    mass <- pnorm(ub, d, s) - pnorm(lb, d, s)
    -sum(dnorm(z0, d, s, log = TRUE)) - length(z0) * log(p) -
        (n - length(z0)) * log1p(-p * mass)
}
opt <- function(f, start, lower, upper)
    nlminb(start, f, lower = lower, upper = upper,
           control = list(rel.tol = 1e-15, x.tol = 1e-12))$par
print(opt(function(b) nll(b[1], b[2], b[3]), c(0, 1, 0.9), c(-1, 0.1, 0.1), c(1, 5, 1)))
cat("mean, sd\n")
print(opt(function(b) nll(b[1], b[2], 1), c(0, 1), c(-1, 0.1), c(1, 5)))
cat("mean, null proportion\n")
print(opt(function(b) nll(b[1], 1, b[2]), c(0, 0.9), c(-1, 0.1), c(1, 1)))
cat("sd, null proportion\n")
print(opt(function(b) nll(0, b[1], b[2]), c(1, 0.9), c(0.1, 0.1), c(5, 1)))
cat("mean\n")
print(opt(function(b) nll(b, 1, 1), 0, -1, 1))
cat("sd\n")
print(opt(function(b) nll(0, b, 1), 1, 0.1, 5))
cat("null proportion\n")
print(opt(function(b) nll(0, 1, b), 0.9, 0.1, 1))

# fdr_gbs, pval0 in test_multi.py
src <- commandArgs(TRUE)[1]
source(file.path(src, "R", "MuTossObject.R"))
source(file.path(src, "R", "moreSUDprocedures.R"))
pval0 <- c(0.838541367553, 0.642193923795, 0.680845947633, 0.967833824309,
           0.71626938238, 0.177096952723, 5.23656777208e-005, 0.0202732688798,
           0.00028140506198, 0.0149877310796)
cat("fdr_gbs\n")
print(multiple.down(pval0, 0.05)$adjPValues)
for (alpha in c(0.01, 0.03, 0.05, 0.1, 0.4))
    print(c(alpha = alpha, rejected = sum(multiple.down(pval0, alpha)$rejected)))
