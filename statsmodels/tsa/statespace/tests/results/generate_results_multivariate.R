# Reference values for VARMAX, DynamicFactor and the information matrices of
# MLEModel (tests in test_mlemodel.py)
#
# The system matrices are written out here, with states that differ from
# those of statsmodels where possible, and the filter is that of KFAS.
#
# Created with R 4.6.2, KFAS 1.6.0, numDeriv 2016.8-1.1
# Run from this directory:  Rscript generate_results_multivariate.R
# Output: results_multivariate_R.csv, with one row per number (matrices by
# column, the last dimension is time)
library(KFAS)
library(numDeriv)

macro <- read.csv("../../../../datasets/macrodata/macrodata.csv")
growth <- 100 * diff(log(as.matrix(macro[, c("realgdp", "realcons",
                                             "realinv")])))
n <- 100
h <- 8
endog <- growth[1:n, ]
# x at n + 1, ... are the values in the forecast periods
x <- diff(macro$tbilrate)[1:(n + h)]
endog_missing <- endog
endog_missing[5, 1] <- endog_missing[c(20, 21), 2] <- NA
endog_missing[40, 1:3] <- endog_missing[n, 1] <- NA

file <- "results_multivariate_R.csv"
cat("case,name,value\n", file = file)
save <- function(case, ...) {
  out <- list(...)
  for (name in names(out)) {
    write.table(data.frame(case, name, format(as.numeric(out[[name]]),
                                              digits = 15, trim = TRUE)),
                file, append = TRUE, sep = ",", row.names = FALSE,
                col.names = FALSE, quote = FALSE)
  }
}

# Stationary covariance matrix of a = T a + R e, var(e) = Q
stationary <- function(T, RQR) {
  m <- nrow(T)
  matrix(solve(diag(m^2) - T %x% T, c(RQR)), m, m)
}
model <- function(y, Z, T, R, Q, H) {
  P1 <- stationary(T, R %*% Q %*% t(R))
  SSModel(y ~ -1 + SSMcustom(Z = Z, T = T, R = R, Q = Q, a1 = rep(0, nrow(T)),
                             P1 = (P1 + t(P1)) / 2, P1inf = diag(0, nrow(T))),
          H = H)
}
lower <- function(p, k) {  # Cholesky factor from its rows
  L <- matrix(0, k, k)
  L[upper.tri(L, diag = TRUE)] <- p
  t(L)
}
extend <- function(y, d) rbind(y, matrix(NA, nrow(d) - nrow(y), ncol(y))) - d

# VARMA(1, 1) with the states (y* - mean, e): d is the deterministic part
varma <- function(y, d, A, M, L, H = diag(0, 2)) {
  model(extend(y, d), cbind(diag(2), diag(0, 2)),
        rbind(cbind(A, M), matrix(0, 2, 4)), rbind(diag(2), diag(2)),
        L %*% t(L), H)
}
# The deterministic part follows d[t + 1] = A d[t] + c + B x[t + 1]. The
# first one is the mean that corresponds to the intercept of the second
# period, which is how statsmodels initializes a model with time-varying
# intercepts.
deterministic <- function(A, intercept, B, periods) {
  d <- matrix(0, periods, 2)
  d[1, ] <- solve(diag(2) - A, intercept + B * x[2])
  for (t in 2:periods) d[t, ] <- A %*% d[t - 1, ] + intercept + B * x[t]
  d
}
byrow <- function(p, k) matrix(p, ncol = k, byrow = TRUE)

moments <- function(case, mod, d) {
  kf <- KFS(mod, filtering = c("state", "mean"),
            smoothing = c("state", "mean"))
  ix <- n + 1:h
  Z <- mod$Z[, , 1]
  # V_mu of KFAS has only the variances
  signal_cov <- function(V) apply(V, 3, function(V) Z %*% V %*% t(Z))
  # The signal of the dynamic factor models does not have the intercept d
  signal <- if (ncol(Z) == 4) kf$muhat + d else kf$muhat
  filtered <- kf$att[1:n, ] %*% t(Z) + (if (ncol(Z) == 4) d[1:n, ] else 0)
  # Dynamic predictions from period 81 do not use the observations after 80
  dynamic <- mod
  dynamic$y[81:n, ] <- NA
  dynamic <- KFS(dynamic, filtering = "none", smoothing = c("state", "mean"))
  save(case, filtered_signal = filtered,
       filtered_signal_cov = signal_cov(kf$Ptt[, , c(1, 5, 20, 40, n)]),
       dynamic = (dynamic$muhat + d)[81:n, ],
       dynamic_cov = signal_cov(dynamic$V[, , 81:n]) + c(mod$H[, , 1]))
  save(case, llf = kf$logLik, forecast = (kf$muhat + d)[ix, ],
       forecast_cov = signal_cov(kf$V[, , ix]) + c(mod$H[, , 1]),
       smoothed_signal = signal[1:n, ],
       smoothed_signal_cov = signal_cov(kf$V[, , c(1, 5, 20, 40, n)]))
  kf
}
# Cholesky-standardized one-step-ahead forecast errors
standardized <- function(case, mod) {
  mod$y <- window(mod$y, end = n)
  attr(mod, "n") <- as.integer(n)
  kf <- KFS(mod, filtering = c("state", "mean"), smoothing = "none")
  save(case, rstandard = rstandard(kf, type = "recursive",
                                   standardization_type = "cholesky"))
}

build <- list(
  varma = function(p, y, periods) {
    A <- byrow(p[3:6], 2)
    d <- deterministic(A, p[1:2], c(0, 0), periods)
    list(varma(y[, 1:2], d, A, byrow(p[7:10], 2), lower(p[11:13], 2),
               diag(p[14:15])), d)
  },
  vma_exog = function(p, y, periods) {
    A <- diag(0, 2)
    d <- deterministic(A, p[1:2], p[7:8], periods)
    list(varma(y[, 1:2], d, A, byrow(p[3:6], 2), lower(p[9:11], 2)), d)
  },
  varma_exog = function(p, y, periods) {
    A <- byrow(p[1:4], 2)
    d <- deterministic(A, c(0, 0), p[9:10], periods)
    list(varma(y[, 1:2], d, A, byrow(p[5:8], 2), lower(p[11:13], 2)), d)
  },
  # One AR(2) factor, AR(1) errors
  dfm = function(p, y, periods) {
    T <- diag(c(0, 0, p[12:14]))
    T[1, 1:2] <- p[10:11]
    T[2, 1] <- 1
    d <- outer(x[1:periods], p[4:6])
    list(model(extend(y, d), cbind(p[1:3], 0, diag(3)), T,
               diag(5)[, -2], diag(c(1, p[7:9])), diag(0, 3)), d)
  },
  # Two VAR(1) factors, VAR(2) errors with correlated innovations
  dfm2 = function(p, y, periods) {
    T <- matrix(0, 8, 8)
    T[1:2, 1:2] <- byrow(p[13:16], 2)
    T[3:5, 3:8] <- byrow(p[17:34], 6)
    T[6:8, 3:5] <- diag(3)
    L <- lower(p[7:12], 3)
    Q <- diag(5)
    Q[3:5, 3:5] <- L %*% t(L)
    d <- matrix(0, periods, 3)
    list(model(extend(y, d), cbind(byrow(p[1:6], 2), diag(3), diag(0, 3)), T,
               diag(8)[, 1:5], Q, diag(0, 3)), d)
  },
  # ARMA(1, 1) with a seasonal AR(1) term of period 4 and a regressor, for
  # data without their mean
  sarimax = function(p, y, periods) {
    e <- y[, 1] - mean(y[, 1]) - p[1] * x[1:nrow(y)]
    ar <- c(p[2], 0, 0, p[4], -p[2] * p[4])
    list(SSModel(e ~ -1 + SSMarima(ar = ar, ma = p[3], Q = p[5]),
                 H = matrix(0)))
  }
)
params <- list(
  varma = c(0.5, 0.6, 0.5, -0.2, 0.3, 0.1, -0.3, 0.4, 0.1, 0.2,
            0.9, 0.4, 0.6, 0.1, 0.2),
  vma_exog = c(0.9, 0.9, -0.2, 0.6, 0.1, 0.2, 0.2, -0.1, 1, 0.5, 0.6),
  varma_exog = c(0.5, -0.2, 0.3, 0.1, -0.3, 0.4, 0.1, 0.2, 0.2, -0.1,
                 0.9, 0.4, 0.6),
  dfm = c(0.8, 0.5, 3, 0.2, 0.2, 0.7, 0.3, 0.3, 9, 0.3, 0.2, 0.5, -0.1, 0.1),
  dfm2 = c(0.5, 0.2, 0.4, -0.1, 2, 1, 0.8, 0.3, 0.6, 1, 0.5, 3,
           0.5, 0.1, -0.2, 0.3,
           0.2, 0.1, 0, 0.1, 0, 0.02, 0, 0.3, 0.01, 0.05, 0.1, 0,
           0.3, 0, 0.2, 0, 0.1, -0.1)
)
for (case in names(params)) {
  b <- build[[case]](params[[case]], endog_missing, n + h)
  kf <- moments(case, b[[1]], b[[2]])
  standardized(case, b[[1]])
  if (case %in% c("dfm", "dfm2")) {
    f <- if (case == "dfm") 1 else 1:2
    save(case, filtered = t(kf$att[1:n, f]), filtered_cov = kf$Ptt[f, f, 1:n],
         smoothed = t(kf$alphahat[1:n, f]), smoothed_cov = kf$V[f, f, 1:n])
  }
}

# R^2 of the regressions of the series on each smoothed factor
b <- build$dfm2(params$dfm2, endog, n)
kf <- KFS(b[[1]], smoothing = "state")
save("dfm2", rsquared = sapply(1:2, function(j) sapply(1:3, function(i)
  summary(lm(endog[, i] ~ kf$alphahat[, j]))$r.squared)))

# --- Information matrices ----------------------------------------------------
# From numerical derivatives of the joint forecast errors v and covariance
# matrices F. All are divided by the number of observations.
innovations <- function(mod) {
  kf <- KFS(mod, filtering = "state", smoothing = "none")
  k <- ncol(mod$y)
  Z <- matrix(mod$Z[, , 1], k)
  v <- F <- NULL
  for (t in seq_len(nrow(mod$y))) {
    P <- kf$P[, , t]
    v <- c(v, mod$y[t, ] - Z %*% kf$a[t, ])
    F <- c(F, Z %*% P %*% t(Z) + mod$H[, , 1])
  }
  c(v, F)
}
information <- function(case, p, y) {
  nobs <- nrow(y)
  mod <- build[[case]]
  k <- ncol(mod(p, y, nobs)[[1]]$y)
  parts <- function(p) innovations(mod(p, y, nobs)[[1]])
  split <- function(z) {
    list(v = matrix(z[1:(k * nobs)], k), F = array(z[-(1:(k * nobs))],
                                                   c(k, k, nobs)))
  }
  llf_obs <- function(p) {
    s <- split(parts(p))
    sapply(1:nobs, function(t) {
      -0.5 * (k * log(2 * pi) + log(det(as.matrix(s$F[, , t]))) +
                sum(s$v[, t] * solve(s$F[, , t], s$v[, t])))
    })
  }
  s <- split(parts(p))
  J <- jacobian(parts, p)
  harvey <- matrix(0, length(p), length(p))
  for (t in 1:nobs) {
    Finv <- solve(s$F[, , t])
    ds <- lapply(seq_along(p), function(i) {
      z <- split(J[, i])
      list(v = z$v[, t], A = Finv %*% z$F[, , t])
    })
    for (i in seq_along(p)) for (j in seq_along(p)) {
      harvey[i, j] <- harvey[i, j] + sum(ds[[i]]$v * (Finv %*% ds[[j]]$v)) +
        0.5 * sum(ds[[i]]$A * t(ds[[j]]$A))
    }
  }
  scores <- jacobian(llf_obs, p)
  H <- hessian(function(p) as.numeric(logLik(mod(p, y, nobs)[[1]])), p,
               method.args = list(d = 0.02))
  save(case, oim = harvey / nobs, opg = crossprod(scores) / nobs,
       hessian = H / nobs)
}
information("varma", params$varma, endog)
information("vma_exog", params$vma_exog, endog)
information("dfm", params$dfm, endog)
information("sarimax", c(0.21, 0.61, -0.42, 0.03, 1.02), endog)

# --- Maximum likelihood estimates and standard errors ------------------------
estimate <- function(case, p, y) {
  nll <- function(p) -as.numeric(logLik(build[[case]](p, y, nrow(y))[[1]]))
  p <- optim(p, nll, method = "BFGS",
             control = list(reltol = 1e-14, maxit = 500))$par
  for (i in 1:3) p <- p - solve(hessian(nll, p), grad(nll, p))
  save(case, mle = p, mle_bse = sqrt(diag(solve(hessian(nll, p)))),
       mle_llf = -nll(p))
}
estimate("vma_exog", params$vma_exog, endog)
