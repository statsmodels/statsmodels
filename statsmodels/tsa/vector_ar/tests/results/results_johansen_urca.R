## Reference values for statsmodels.tsa.vector_ar.vecm.coint_johansen
##
## urca::ca.jo with ecdet = "none" (an unrestricted constant, the same model
## as det_order=0 in coint_johansen) on the Danish data that ships with
## statsmodels as statsmodels/datasets/danish_data/data.csv (identical to
## urca::denmark). K is k_ar_diff + 1. The statistics of ca.jo are ordered from
## the largest rank to the smallest, so they are reversed here. The critical
## values of ca.jo for ecdet = "none" come from a different table than the
## ones of coint_johansen and are not compared.
##
## Python test is: statsmodels/tsa/vector_ar/tests/test_coint.py
## ::test_johansen_urca_danish and ::test_johansen_urca_detrended
##
## Run with R 4.6.1 and urca 1.3.4 (on Windows), the second part with R 4.6.2:
##   Rscript results_johansen_urca.R
## install.packages("urca")
library(urca)
options(digits = 16)

danish <- read.csv("../../../../datasets/danish_data/data.csv")
y <- as.matrix(danish[, c("lrm", "lry", "ibo", "ide")])
data(denmark)
stopifnot(isTRUE(all.equal(unname(y), unname(as.matrix(denmark[, c("LRM", "LRY", "IBO", "IDE")])),
                           tolerance = 1e-12)))

for (K in c(2, 3)) {
  trace <- ca.jo(y, type = "trace", ecdet = "none", K = K)
  eigen <- ca.jo(y, type = "eigen", ecdet = "none", K = K)
  cat("k_ar_diff =", K - 1, "\n")
  cat("eig =", format(trace@lambda[1:4], digits = 16), "\n")
  cat("lr1 =", format(rev(trace@teststat), digits = 16), "\n")
  cat("lr2 =", format(rev(eigen@teststat), digits = 16), "\n")
}

## det_order = 1 and 2: coint_johansen removes a polynomial trend from the
## levels by OLS and then partials out a constant. This is ca.jo with an
## unrestricted constant for the detrended data, not the likelihood ratio test
## of a VECM with a trend (ecdet = "trend" has a restricted trend).
trend <- seq_len(nrow(y))
for (order in c(1, 2)) {
  detrended <- resid(lm(y ~ poly(trend, order)))
  for (K in c(2, 3)) {
    trace <- ca.jo(detrended, type = "trace", ecdet = "none", K = K)
    eigen <- ca.jo(detrended, type = "eigen", ecdet = "none", K = K)
    cat("det_order =", order, "k_ar_diff =", K - 1, "\n")
    cat("lr1 =", format(rev(trace@teststat), digits = 16), "\n")
    cat("lr2 =", format(rev(eigen@teststat), digits = 16), "\n")
  }
}

## The five cases of Johansen (::test_johansen_deterministic_r, R 4.6.2): the
## statistics are -T log(1 - r^2) for the canonical correlations r of the
## residuals of the differences and of the lagged levels. ca.jo has three of
## the cases and gives the same values.
stat <- function(K, out, inside) {
  n <- nrow(y)
  dy <- diff(y)
  t <- (K + 1):n
  i <- t - 1
  Z <- NULL
  if (K > 1) for (j in 1:(K - 1)) Z <- cbind(Z, dy[i - j, ])
  if (out >= 0) Z <- cbind(Z, rep(1, length(t)))
  if (out >= 1) Z <- cbind(Z, t)
  X <- y[i, ]
  if (inside == "const") X <- cbind(X, 1)
  if (inside == "trend") X <- cbind(X, t)
  D <- dy[i, ]
  if (!is.null(Z)) {
    q <- qr(Z)
    X <- qr.resid(q, X)
    D <- qr.resid(q, D)
  }
  -length(t) * log(1 - cancor(D, X, FALSE, FALSE)$cor[1:4]^2)
}
## name: order of the polynomial outside, term within the relation
cases <- list(n = list(-1, "none"), ci = list(-1, "const"), co = list(0, "none"),
              coli = list(0, "trend"), colo = list(1, "none"))
for (K in 1:3) for (name in names(cases)) {
  lr <- stat(K, cases[[name]][[1]], cases[[name]][[2]])
  cat(name, "k_ar_diff =", K - 1, "lr2 =", sprintf("%.10f", lr), "\n")
  if (K > 1 && name %in% c("ci", "co", "coli")) {
    eigen <- ca.jo(y, type = "eigen", ecdet = cases[[name]][[2]], K = K)
    stopifnot(all.equal(rev(eigen@teststat), lr, tolerance = 1e-8))
  }
}
