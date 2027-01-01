# Reference values for DynamicFactorMQ (tests in test_dynamic_factor_mq.py)
#
# Created with R 4.6.2, KFAS 1.6.0, dfms 1.0.1
# Run from this directory: Rscript generate_results_dynamic_factor_mq.R
# Output: results_dynamic_factor_mq_R.csv, with one row per number
library(KFAS)
library(dfms)

file <- "results_dynamic_factor_mq_R.csv"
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

# Monthly and quarterly growth, January 2008 to May 2016 (n = 101); the
# quarterly variable is observed in the last month of the quarter
raw <- read.csv("frbny_nowcast/Nowcasting/data/US/2016-06-29.csv")
raw <- raw[-nrow(raw), ]
monthly <- cbind(100 * diff(log(raw$CPIAUCSL)), diff(raw$UNRATE),
                 100 * diff(log(raw$PAYEMS)))
gdp <- c(rep(NA, 2), 100 * diff(log(raw$GDPC1), lag = 3))
keep <- 276:376
y <- cbind(monthly, gdp)[keep, ]
y[10, 1] <- y[20, 2] <- NA
mu <- colMeans(y, na.rm = TRUE)
sigma <- apply(y, 2, sd, na.rm = TRUE)
z <- scale(y, mu, sigma)
n <- nrow(z)
h <- 6

stationary <- function(T, RQR) {
  m <- nrow(T)
  P <- matrix(solve(diag(m^2) - T %x% T, c(RQR)), m, m)
  (P + t(P)) / 2
}
smooth <- function(z, s) {
  KFS(SSModel(z ~ -1 + SSMcustom(Z = s$Z, T = s$T, R = s$R, Q = s$Q,
    a1 = rep(0, nrow(s$T)), P1 = s$P1, P1inf = diag(0, nrow(s$T))),
    H = s$H), filtering = "state", smoothing = "state")
}

# --- Mixed-frequency model with one factor, at given parameters --------------
# States: lags of the factor, monthly errors, five lags of the quarterly error
w <- c(1, 2, 3, 2, 1)
mixed <- function(loadings, ar, sd, rho, var, idio_ar1) {
  p <- max(length(ar), 5)
  # Without AR(1) errors those of the monthly variables are in H
  k <- if (idio_ar1) 3 else 0
  m <- p + k + 5
  f <- 1:p
  q <- m - 4:0
  T <- matrix(0, m, m)
  T[1, seq_along(ar)] <- ar
  T[cbind(2:p, 1:(p - 1))] <- 1
  T[cbind(q[-1], q[-5])] <- 1
  T[q[1], q[1]] <- rho[4]
  Z <- matrix(0, 4, m)
  Z[1:3, 1] <- loadings[1:3]
  Z[4, 1:5] <- loadings[4] * w
  Z[4, q] <- w
  shocks <- c(1, q[1])
  Q <- c(sd^2, var[4])
  H <- diag(c(var[1:3], 0))
  if (idio_ar1) {
    e <- p + 1:3
    T[cbind(e, e)] <- rho[1:3]
    Z[cbind(1:3, e)] <- 1
    shocks <- c(1, e, q[1])
    Q <- c(sd^2, var)
    H <- diag(0, 4)
  }
  R <- diag(m)[, shocks]
  Q <- diag(Q)
  list(Z = Z, T = T, R = R, Q = Q, H = H, P1 = stationary(T, R %*% Q %*% t(R)))
}
loadings <- c(0.4, -0.6, 0.65, 0.06)
rho <- c(0.3, -0.1, 0.2, -0.2)
var <- c(0.8, 0.6, 0.3, 0.04)
systems <- list(
  ar1 = mixed(loadings, 0.8, 0.8, rho, var, TRUE),
  ar1_lags6 = mixed(loadings, c(0.5, 0.1, 0.1, 0, 0.05, 0.1), 0.8, rho, var,
                    TRUE),
  white = mixed(loadings, 0.8, 0.8, 0 * rho, var, FALSE)
)
extended <- rbind(z, matrix(NA, h, 4))
for (case in names(systems)) {
  s <- systems[[case]]
  kf <- smooth(extended, s)
  ix <- n + 1:h
  mean <- kf$alphahat[ix, ] %*% t(s$Z)
  se <- t(apply(kf$V[, , ix], 3, function(V)
    sqrt(diag(s$Z %*% V %*% t(s$Z) + s$H))))
  save(case, llf = kf$logLik, filtered = kf$att[1:n, 1],
       filtered_cov = kf$Ptt[1, 1, 1:n], smoothed = kf$alphahat[1:n, 1],
       smoothed_cov = kf$V[1, 1, 1:n], forecast = mean, se = se,
       # In the original scale
       forecast_original = t(t(mean) * sigma + mu), se_original = t(t(se) * sigma),
       rsquared = sapply(1:4, function(i)
         summary(lm(z[, i] ~ kf$alphahat[1:n, 1]))$r.squared))
}

# Contributions of single observations to the smoothed signal in the last
# period: each is the output of the smoother if all others are zero
zero <- 0 * z
weights <- sapply(1:4, function(i) sapply(1:n, function(j) {
  if (is.na(z[j, i])) return(rep(0, 4))
  zj <- zero
  zj[j, i] <- z[j, i]
  s <- systems$ar1
  c(s$Z %*% smooth(zj, s)$alphahat[n, ])
}, simplify = "array"), simplify = "array")
save("ar1", contributions = weights)

# --- Estimates of the EM algorithm --------------------------------------------
# Two factors, no quarterly variable and errors that are white noise. The EM
# steps of dfms from the starting values of DFM, 100 times.
macro <- read.csv("../../../../datasets/macrodata/macrodata.csv")
g <- 100 * diff(log(as.matrix(macro[1:121, c("realgdp", "realcons", "realinv",
                                             "realdpi", "cpi", "m1")])))
g[7, 1] <- g[30:31, 4] <- NA
start <- DFM(g, r = 2, p = 1, em.method = "none", rQ = "none")$ss_full
X <- scale(g)
dimnames(X) <- NULL
TT <- nrow(X)
N <- ncol(X)
W <- is.na(X)
XW0 <- replace(X, W, 0)
r <- 2
dnkron <- matrix(1, r, r) %x% diag(N)
s <- c(start[c("A", "C", "Q", "R")], list(F_0 = rep(0, r)))
s$P_0 <- stationary(s$A, s$Q)
params <- function(s) c(t(s$C), t(s$A), t(chol(s$Q))[c(1, 2, 4)], diag(s$R))
save("em", start = params(s))
llf <- NULL
for (i in 1:100) {
  R0 <- s$R
  s <- dfms:::EMstepBMOPT(X, s$A, s$C, s$Q, s$R, s$F_0, s$P_0, XW0, W, N, r,
                          1:r, TT, 0:(N - 1) * N + 1:N, dnkron,
                          which(dnkron == 1), 2L, 1L)
  # With init_t0=True statsmodels treats the initial period as a period with
  # missing observations, also in the average that is the estimate of R
  s$R <- (TT * s$R + R0) / (TT + 1)
  llf <- c(llf, s$loglik)
}
kf <- dfms:::SKFS(X, s$A, s$C, s$Q, s$R, s$F_0, s$P_0, TRUE)
# The loglikelihood of dfms has the constant also for missing observations
llf <- c(llf, kf$loglik) + sum(W) * 0.5 * log(2 * pi)
save("em", estimate = params(s), llf = llf, factors = kf$F_smooth)
