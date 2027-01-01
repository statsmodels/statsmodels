## Reference values for statsmodels.tsa.vector_ar.vecm: select_order and
## VECMResults.test_granger_causality for the four Danish series
##
## - information criteria of VARs in levels from vars::VARselect
## - the Wald test of the coefficients of the first k_ar lags in a VAR with
##   k_ar + 1 lags and a constant, from vars::VAR and aod::wald.test
##
## Python test is: statsmodels/tsa/vector_ar/tests/test_vecm.py
## ::test_select_order_values_r and ::test_granger_causality_r
##
## Run with R 4.6.2, vars 1.6-1 and aod 1.3.3 from this directory:
##   Rscript generate_results_vecm_tests.R
suppressMessages({
  library(vars)
  library(aod)
})
options(digits = 15)
y <- as.matrix(read.csv("../../../../datasets/danish_data/data.csv")[
  , c("lrm", "lry", "ibo", "ide")])
k <- ncol(y)

for (type in c("const", "both")) {
  cat("VARselect, type =", type, "\n")
  print(VARselect(y, lag.max = 4, type = type)$criteria)
}

hypotheses <- list(
  list("lrm", "lry"),
  list("lrm", c("lry", "ibo", "ide")),
  list(c("lrm", "ibo"), c("lry", "ide")),
  list(c("lry", "ibo", "ide"), "lrm")
)
for (k_ar in 2:3) {
  fit <- VAR(y, p = k_ar + 1, type = "const")
  mlm <- lm(as.matrix(fit$datamat[, 1:k]) ~ ., data = fit$datamat[, k + 1:(k * (k_ar + 1))])
  df <- mlm$df.residual
  ## residual covariance with divisor T, as in JMulTi (Luetkepohl 2005, p. 198)
  V <- vcov(mlm) * df / fit$obs
  for (h in hypotheses) {
    lags <- outer(h[[2]], seq_len(k_ar), paste, sep = ".l")
    terms <- which(rownames(V) %in% outer(h[[1]], lags, paste, sep = ":"))
    chi2 <- wald.test(V, c(coef(mlm)), Terms = terms)$result$chi2
    f <- chi2[["chi2"]] / chi2[["df"]]
    cat("k_ar", k_ar, ":", h[[1]], "<-", h[[2]], "\n  F =", f, " df =", chi2[["df"]],
        k * df, " p =", pf(f, chi2[["df"]], k * df, lower.tail = FALSE), "\n")
  }
}
