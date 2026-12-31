## Reference values for the asymptotic standard errors of impulse responses,
## statsmodels.tsa.vector_ar.irf.IRAnalysis: stderr, cum_effect_stderr and
## lr_effect_stderr with orth=False and orth=True, for VAR and VECM results, and
## with svar=True for SVAR results
##
## No R package reports these standard errors (vars and tsDyn have bootstrap
## bands only), so they are the delta method with
## - the estimates and the covariance of the coefficients from vars::VAR, A and B
##   of the SVAR from vars::SVAR, and for the VECM beta from urca::ca.jo and the
##   rest from lm() given beta (beta is superconsistent),
## - the responses from vars::Phi (VAR, SVAR) or the recursion written out (VECM),
## - Richardson derivatives from numDeriv.
## The covariance of vech(Sigma) assumes normal errors.
##
## Python test is: statsmodels/tsa/vector_ar/tests/test_irf.py
## ::test_asymptotic_stderr_r
##
## Run with R 4.6.2, vars 1.6-1, urca 1.3-4 and numDeriv 2016.8-1.1 from this
## directory:
##   Rscript generate_results_irf_stderr.R
## install.packages(c("vars", "numDeriv"))
suppressMessages({
  library(vars)
  library(numDeriv)
})
steps <- 4

vech_index <- function(k) which(lower.tri(diag(k), diag = TRUE), arr.ind = TRUE)

## asymptotic covariance of sqrt(T) vech(S) under normality
cov_vech <- function(S) {
  id <- vech_index(nrow(S))
  outer(seq_len(nrow(id)), seq_len(nrow(id)), Vectorize(function(a, b) {
    i <- id[a, 1]; j <- id[a, 2]; m <- id[b, 1]; n <- id[b, 2]
    S[i, m] * S[j, n] + S[i, n] * S[j, m]
  }))
}

chol_from_vech <- function(v, k) {
  S <- matrix(0, k, k)
  S[vech_index(k)] <- v
  S[upper.tri(S)] <- t(S)[upper.tri(S)]
  t(chol(S))
}

rows <- NULL
add <- function(model, kind, orth, se, k) {
  h <- length(se) / k^2
  rows <<- rbind(rows, data.frame(
    model = model, kind = kind, orth = orth,
    response = rep(seq_len(k), k * h) - 1,
    impulse = rep(rep(seq_len(k), each = k), h) - 1,
    horizon = rep(seq_len(h), each = k^2) - 1,
    stderr = sprintf("%.12g", se)
  ))
}

## resp(theta) returns the array (k, k, steps + 1) of responses
delta <- function(model, resp, theta, cov_theta, S, nobs, long_run = NULL) {
  k <- nrow(S)
  v <- S[vech_index(k)]
  kinds <- list(
    irf = resp,
    cum = function(th) aperm(apply(resp(th), 1:2, cumsum), c(2, 3, 1))
  )
  if (!is.null(long_run)) kinds$lr <- function(th) array(long_run(th), c(k, k, 1))
  for (kind in names(kinds)) {
    f <- kinds[[kind]]
    times <- function(a, P) c(apply(a, 3, function(m) m %*% P))
    J <- jacobian(function(th) c(f(th)), theta)
    add(model, kind, "False", sqrt(rowSums((J %*% cov_theta) * J)), k)
    P <- chol_from_vech(v, k)
    J <- jacobian(function(th) times(f(th), P), theta)
    a <- f(theta)
    JS <- jacobian(function(s) times(a, chol_from_vech(s, k)), v)
    var <- rowSums((J %*% cov_theta) * J) + rowSums((JS %*% cov_vech(S)) * JS) / nobs
    add(model, kind, "True", sqrt(var), k)
  }
}

## VAR(2) with a constant, 100 times the log differences
macro <- read.csv("../../../../datasets/macrodata/macrodata.csv")
y <- 100 * diff(log(as.matrix(macro[, c("realgdp", "realcons", "realinv")])))
fit <- VAR(y, p = 2, type = "const")
k <- ncol(y)
theta <- unlist(lapply(fit$varresult, coef))
resp_var <- function(th) {
  th <- matrix(th, ncol = k)
  for (i in seq_len(k)) fit$varresult[[i]]$coefficients[] <- th[, i]
  Phi(fit, nstep = steps)
}
long_run <- function(th) {
  th <- matrix(th, ncol = k)
  solve(diag(k) - t(th[1:k, ]) - t(th[k + 1:k, ]))
}
## vcov has the constant of each equation first, coef has it last
last <- c(outer(c(2:(2 * k + 1), 1), (2 * k + 1) * (0:(k - 1)), "+"))
delta("var", resp_var, theta, vcov(fit)[last, last], summary(fit)$covres, fit$obs,
  long_run
)

## Over-identified SVAR (AB model) of the VAR(2) above. The covariance of the
## free elements of A and B is the inverse of the expected information of the
## Gaussian likelihood, with the derivative of Sigma from numDeriv.
A <- diag(3)
A[2, 1] <- A[3, 2] <- NA
B <- diag(NA, 3)
svar <- SVAR(fit, estmethod = "scoring", Amat = A, Bmat = B, max.iter = 1000,
             conv.crit = 1e-12, start = rep(0.1, 5))
free <- c(svar$A[c(2, 6)], diag(svar$B))
impact <- function(v) {
  A[c(2, 6)] <- v[1:2]
  solve(A) %*% diag(v[3:5])
}
S <- tcrossprod(impact(free))
J <- jacobian(function(v) c(tcrossprod(impact(v))), free)
cov_free <- solve(fit$obs / 2 * t(J) %*% kronecker(solve(S), solve(S)) %*% J)
kinds <- list(
  irf = resp_var,
  cum = function(th) aperm(apply(resp_var(th), 1:2, cumsum), c(2, 3, 1)),
  lr = function(th) array(long_run(th), c(k, k, 1))
)
for (kind in names(kinds)) {
  f <- kinds[[kind]]
  times <- function(a, P) c(apply(a, 3, function(m) m %*% P))
  Ja <- jacobian(function(th) times(f(th), impact(free)), theta)
  Jb <- jacobian(function(v) times(f(theta), impact(v)), free)
  var <- rowSums((Ja %*% vcov(fit)[last, last]) * Ja) + rowSums((Jb %*% cov_free) * Jb)
  add("svar", kind, "False", sqrt(var), k)
}

## VECM with two relations, one lagged difference and an unrestricted constant,
## 100 times the data, because numDeriv has an absolute step for small arguments
y <- 100 * as.matrix(read.csv("../../../../datasets/danish_data/data.csv")[
  , c("lrm", "lry", "ibo", "ide")])
k <- ncol(y)
V <- ca.jo(y, ecdet = "none", K = 2, spec = "transitory")@V[, 1:2]
beta <- V %*% solve(V[1:2, ])
n <- nrow(y)
dy <- diff(y)
X <- cbind(y[2:(n - 1), ] %*% beta, dy[1:(n - 2), ], 1)
lmfit <- lm(dy[2:(n - 1), ] ~ X - 1)
nobs <- nrow(X)
S <- crossprod(resid(lmfit)) / nobs
theta <- c(coef(lmfit)) # by equation
resp_vecm <- function(th) {
  th <- matrix(th, ncol = k)
  G <- t(th[2 + 1:k, ])
  A1 <- diag(k) + t(th[1:2, ]) %*% t(beta) + G
  out <- array(0, c(k, k, steps + 1))
  out[, , 1] <- diag(k)
  out[, , 2] <- A1
  for (h in 3:(steps + 1)) out[, , h] <- A1 %*% out[, , h - 1] - G %*% out[, , h - 2]
  out
}
delta("vecm", resp_vecm, theta, kronecker(S, solve(crossprod(X))), S, nobs)

write.csv(rows, "results_irf_stderr.csv", row.names = FALSE, quote = FALSE)
