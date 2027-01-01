## Reference values for VARResults.sample_acov, resid_acov, resid_acorr and
## cov_ybar: a VAR(2) with a constant for 100 times the log differences of
## realgdp, realcons and realinv
##
## Python test is: statsmodels/tsa/vector_ar/tests/test_var.py
## ::test_moments_r
##
## Run with R 4.6.2 and vars 1.6-1 from this directory:
##   Rscript generate_results_var_moments.R
suppressMessages(library(vars))
options(digits = 14)
macro <- read.csv("../../../../datasets/macrodata/macrodata.csv")
y <- 100 * diff(log(as.matrix(macro[, c("realgdp", "realcons", "realinv")])))
fit <- VAR(y, p = 2, type = "const")
lag1 <- function(x, type) acf(x, lag.max = 1, type = type, plot = FALSE)$acf[2, , ]
cat("sample_acov, lag 1, without the 2 initial values\n")
print(lag1(y[-(1:2), ], "covariance"))
cat("resid_acov, lag 1\n")
print(lag1(resid(fit), "covariance"))
cat("resid_acorr, lag 1\n")
print(lag1(resid(fit), "correlation"))
cat("cov_ybar, Luetkepohl (2005), Proposition 3.3\n")
C <- solve(diag(3) - Reduce(`+`, Acoef(fit)))
print(unname(C %*% summary(fit)$covres %*% t(C)))
