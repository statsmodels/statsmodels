## Reference values for statsmodels.tsa.vector_ar.irf.IRAnalysis.err_band_sz1
##
## Symmetric eigenvector bands of Sims and Zha (1999) computed by
## compute.plot.mc.irf(method = "Sims-Zha1") of the R package MSBVAR (archived on
## CRAN) from simulated responses. The simulated responses are those of a VAR(2)
## with a constant for 100 times the log differences of realgdp and realinv,
## fitted to 40 samples simulated from the estimates with normal errors.
## MSBVAR's "Sims-Zha2" and "Sims-Zha3" are not used: they do not follow the
## paper.
##
## results_sims_zha_draws.csv has one row per simulated sample and the columns
## r<response>i<impulse>h<horizon>; results_sims_zha.csv has the 5% and 95% limits
## and the mean of the simulated responses.
##
## Python test is: statsmodels/tsa/vector_ar/tests/test_irf.py
## ::test_err_band_sz1_msbvar
##
## Run with R 4.6.2, vars 1.6-1, tsDyn 11.0.7 and the file R/mc.irf.R of
## MSBVAR 0.9-3 (https://github.com/cran/MSBVAR) from this directory:
##   Rscript generate_results_sims_zha.R <path to mc.irf.R>
suppressMessages({
  library(vars)
  library(tsDyn)
})
source(commandArgs(TRUE)[1])
set.seed(1999)
steps <- 4

macro <- read.csv("../../../../datasets/macrodata/macrodata.csv")
y <- 100 * diff(log(as.matrix(macro[, c("realgdp", "realinv")])))
n <- nrow(y) + 100
fit <- VAR(y, p = 2, type = "const")
B <- cbind(Bcoef(fit)[, "const"], Bcoef(fit)[, 1:4])
root <- chol(summary(fit)$covres)
draws <- array(NA, c(40, steps, 4)) # sample, horizon, vec(response)
for (i in 1:40) {
  innov <- matrix(rnorm(n * 2), n) %*% root
  sim <- VAR.sim(B, n = n, lag = 2, include = "const", innov = innov)[-(1:100), ]
  colnames(sim) <- colnames(y)
  phi <- Phi(VAR(sim, p = 2, type = "const"), nstep = steps)
  draws[i, , ] <- signif(t(matrix(phi[, , -1], 4)), 10)
}
cols <- expand.grid(h = 1:steps, r = 0:1, i = 0:1)
out <- matrix(draws, 40)
colnames(out) <- paste0("r", cols$r, "i", cols$i, "h", cols$h)
write.csv(out, "results_sims_zha_draws.csv", row.names = FALSE, quote = FALSE)

bands <- compute.plot.mc.irf(draws, "Sims-Zha1", component = 1, probs = c(0.05, 0.95))
ci <- matrix(aperm(bands$responses, c(1, 3, 2)), ncol = 3)
ci <- data.frame(horizon = cols$h, response = cols$r, impulse = cols$i, ci)
names(ci)[4:6] <- c("q05", "q95", "mean")
ci[4:6] <- lapply(ci[4:6], function(x) sprintf("%.12g", x))
write.csv(ci, "results_sims_zha.csv", row.names = FALSE, quote = FALSE)
