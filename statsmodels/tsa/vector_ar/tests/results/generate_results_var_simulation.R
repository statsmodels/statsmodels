## Reference values for the simulated impulse responses of statsmodels:
## VARResults.irf_resim and irf_errband_mc, IRAnalysis.errband_mc and
## cum_errband_mc, SVARResults.sirf_errband_mc
##
## Parametric bootstrap with normal errors: tsDyn::VAR.sim simulates from the
## estimated VAR(2) with a constant (vars::VAR, 100 times the log differences of
## realgdp, realcons and realinv), vars::VAR or vars::SVAR is fitted to every
## sample, and vars::Phi gives the responses. For every response the script
## writes the mean, the standard deviation and the 5% and 95% quantiles.
## The quantiles of the responses to an SVAR shock use the sign for which the
## diagonal of B is positive.
##
## Python test is: statsmodels/tsa/vector_ar/tests/test_irf.py
## ::test_irf_resim_errband_mc_r and ::test_sirf_errband_mc_r
##
## Run with R 4.6.2, vars 1.6-1 and tsDyn 11.0.7 from this directory:
##   Rscript generate_results_var_simulation.R
suppressMessages({
  library(vars)
  library(tsDyn)
})
set.seed(20261229)
steps <- 4
burn <- 100
repl <- c(var = 5000, svar = 2000)

macro <- read.csv("../../../../datasets/macrodata/macrodata.csv")
names <- c("realgdp", "realcons", "realinv")
y <- 100 * diff(log(as.matrix(macro[, names])))
k <- ncol(y)
fit <- VAR(y, p = 2, type = "const")
coefs <- Bcoef(fit)
B <- cbind(coefs[, "const"], coefs[, 1:(2 * k)]) # intercept first for VAR.sim
root <- chol(summary(fit)$covres)

simulate <- function() {
  n <- nrow(y) + burn
  innov <- matrix(rnorm(n * k), n) %*% root
  sim <- VAR.sim(B, n = n, lag = 2, include = "const", innov = innov)
  colnames(sim) <- names
  sim[(burn + 1):n, ]
}

## over-identified AB model, as in generate_results_irf_stderr.R
A <- diag(3)
A[2, 1] <- A[3, 2] <- NA
impact_svar <- function(est) {
  s <- SVAR(est, estmethod = "scoring", Amat = A, Bmat = diag(NA, 3),
            start = c(-0.5, -0.8, 0.8, 0.5, 4), max.iter = 200, conv.crit = 1e-8)
  solve(s$A) %*% s$B %*% diag(sign(diag(s$B)))
}

multiply <- function(a, P) array(apply(a, 3, function(m) m %*% P), dim(a))

rows <- NULL
for (model in c("var", "svar")) {
  draws <- list()
  for (i in seq_len(repl[model])) {
    est <- VAR(simulate(), p = 2, type = "const")
    phi <- Phi(est, nstep = steps)
    resp <- if (model == "var") {
      list(var = phi, orth = multiply(phi, t(chol(summary(est)$covres))))
    } else {
      list(svar = multiply(phi, impact_svar(est)))
    }
    for (name in names(resp)) {
      draws[[name]] <- cbind(draws[[name]], c(resp[[name]]))
    }
  }
  for (name in names(draws)) {
    dims <- c(k, k, steps + 1, ncol(draws[[name]]))
    single <- array(draws[[name]], dims)
    for (cum in c("False", "True")) {
      x <- if (cum == "True") aperm(apply(single, c(1, 2, 4), cumsum), c(2, 3, 1, 4)) else single
      x <- matrix(x, k^2 * (steps + 1))
      rows <- rbind(rows, data.frame(
        model = name, cum = cum,
        response = rep(seq_len(k), k * (steps + 1)) - 1,
        impulse = rep(rep(seq_len(k), each = k), steps + 1) - 1,
        horizon = rep(0:steps, each = k^2),
        mean = rowMeans(x), sd = apply(x, 1, sd),
        lower = apply(x, 1, quantile, 0.05), upper = apply(x, 1, quantile, 0.95)
      ))
    }
  }
}
num <- c("mean", "sd", "lower", "upper")
rows[num] <- lapply(rows[num], function(x) sprintf("%.6g", x))
write.csv(rows, "results_var_simulation.csv", row.names = FALSE, quote = FALSE)
