# Covariance reducing models of Cook and Forzani (2008) with R package ldr, used
# in tests/test_dimred.py.
#
# Run from this directory: Rscript generate_results_core.R DIR
# DIR contains the sources of ldr, https://github.com/cran/ldr. The function core
# assigns to the base namespace, which R does not allow anymore, so the source
# files are used with an assign that only returns the value.
library(GrassmannOptim)
env <- new.env()
env$assign <- function(x, value, envir) value
for (f in c("core.R", "projection.R", "orthonorm.R"))
  sys.source(file.path(commandArgs(TRUE)[1], "ldr", "R", f), env)

# class labels 0, 1, 2 are in the last column
d <- as.matrix(read.csv("../../../genmod/tests/results/iris.csv", skip = 1, header = FALSE))
x <- d[, 1:4]
n <- as.numeric(table(d[, 5]))
sigmas <- lapply(0:2, function(g) cov(x[d[, 5] == g, ]))
sigma <- Reduce(`+`, Map(`*`, sigmas, n)) / sum(n)
const <- -sum(n) / 2 * log(det(sigma))
show <- function(name, x) cat(name, "=", paste(sprintf("%.12g", x), collapse = ", "), "\n")
for (dim in 1:3) {
  # best of several random starts
  best <- NULL
  for (seed in 1:3) {
    set.seed(seed)
    r <- env$core(Sigmas = sigmas, ns = n, numdir = dim, sim_anneal = TRUE,
                  max_iter = 100, max_iter_sa = 20, eps_conv = 1e-12, eps_grad = 1e-8)
    if (is.null(best) || r$loglik > best$loglik) best <- r
  }
  # GrassmannOptim stops early, it uses numerical derivatives. The likelihood
  # depends only on the subspace, so BFGS can continue from the basis without
  # constraint. const is the term without the subspace in the likelihood of ldr.
  loglike <- function(g) {
    g <- matrix(g, 4)
    logdet <- function(s) log(det(t(g) %*% s %*% g))
    sum(n) / 2 * logdet(sigma) - sum(n / 2 * sapply(sigmas, logdet))
  }
  g <- best$Gammahat
  show("dim, loglik of ldr, const + loglike at its basis", c(dim, best$loglik, const + loglike(g)))
  for (i in 1:5)
    g <- qr.Q(qr(matrix(optim(c(g), loglike, method = "BFGS",
      control = list(fnscale = -1, reltol = 1e-16, maxit = 1000, ndeps = rep(1e-5, 4 * dim)))$par, 4)))
  show("const, loglike after BFGS", c(const, loglike(g)))
  p <- g %*% t(g)
  for (i in 1:4) show("  projection", p[i, ])
}
cat(R.version.string, "\nGrassmannOptim", format(packageVersion("GrassmannOptim")), "\n")
cat(grep("Version", readLines(file.path(commandArgs(TRUE)[1], "ldr", "DESCRIPTION")), value = TRUE), "\n")
