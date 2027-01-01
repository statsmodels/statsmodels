# Reference values for functions of the smoother: decompositions, impacts of
# data revisions and autocovariances of the smoothed state (tests in
# test_decompose.py, test_news.py and test_smoothing.py)
#
# Created with R 4.6.2, KFAS 1.6.0, MARSS 3.11.10
# Run from this directory:  Rscript generate_results_smoother.R
# Output: results_smoother_R.csv, with one row per number
library(KFAS)
library(MARSS)

macro <- read.csv("../../../../datasets/macrodata/macrodata.csv")
growth <- 100 * diff(log(as.matrix(macro[, c("realgdp", "realcons")])))
x <- diff(macro$tbilrate)
n <- 12
y <- growth[1:n, ]
y[2, 1] <- y[5, 2] <- y[7, 1:2] <- NA

file <- "results_smoother_R.csv"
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

stationary <- function(T, RQR) {
  m <- nrow(T)
  P <- matrix(solve(diag(m^2) - T %x% T, c(RQR)), m, m)
  (P + t(P)) / 2
}
# Smoothed state for data y, with initial mean a1 and no intercepts
smooth <- function(y, s, a1 = rep(0, nrow(s$T))) {
  mod <- SSModel(y ~ -1 + SSMcustom(Z = s$Z, T = s$T, R = s$R, Q = s$Q,
    a1 = a1, P1 = s$P1, P1inf = diag(0, nrow(s$T))), H = s$H)
  KFS(mod, filtering = "state", smoothing = "state")
}
unit <- function(k, i) replace(rep(0, k), i, 1)

# The smoother is linear, so the contribution of one element (an observation,
# an intercept or an element of the initial mean) is what the smoother returns
# if all others are zero. The output is [m, t, ...] by column.
decompose <- function(case, y, s, c, d, a1) {
  n <- nrow(y)
  p <- ncol(y)
  m <- nrow(s$T)
  zero <- 0 * y  # keeps the missing values
  data <- obs <- array(0, c(m, n, p, n))
  state <- array(0, c(m, n, m, n))
  for (j in 1:n) {
    for (i in 1:p) if (!is.na(y[j, i])) {
      yj <- zero
      yj[j, i] <- y[j, i]
      data[, , i, j] <- t(smooth(yj, s)$alphahat)
      yj[j, i] <- -d[j, i]
      obs[, , i, j] <- t(smooth(yj, s)$alphahat)
    }
    # An intercept in the state equation shifts the later states by delta
    if (j < n) for (l in 1:m) {
      delta <- matrix(0, n, m)
      delta[j + 1, ] <- c[l] * unit(m, l)
      if (j + 1 < n) for (t in (j + 2):n) delta[t, ] <- s$T %*% delta[t - 1, ]
      yj <- zero - delta %*% t(s$Z)
      state[, , l, j] <- t(delta + smooth(yj, s)$alphahat)
    }
  }
  prior <- sapply(1:m, function(l) t(smooth(zero, s, a1 * unit(m, l))$alphahat))
  save(case, data = data, obs_intercept = obs, state_intercept = state,
       prior = prior)
}

# VAR(1) with intercepts and measurement errors
A <- matrix(c(0.5, -0.2, 0.3, 0.1), 2, byrow = TRUE)
L <- matrix(c(0.9, 0.4, 0, 0.6), 2)
var1 <- list(Z = diag(2), T = A, R = diag(2), Q = L %*% t(L),
             H = diag(c(0.1, 0.2)))
var1$P1 <- stationary(A, var1$Q)
c1 <- c(0.5, 0.6)
decompose("var", y, var1, c1, 0 * y + 0, solve(diag(2) - A, c1))

# Dynamic factor model with a regressor, which is in the observation intercept
dfm <- list(Z = matrix(c(0.8, 0.5, 0, 0), 2),
            T = matrix(c(0.3, 1, 0.2, 0), 2), R = matrix(c(1, 0), 2),
            Q = matrix(1), H = diag(c(0.3, 0.4)))
dfm$P1 <- stationary(dfm$T, dfm$R %*% t(dfm$R))
decompose("dfm", y, dfm, c(0, 0), outer(x[1:n], c(0.2, -0.3)), c(0, 0))

# --- Autocovariances ----------------------------------------------------------
# Cov(alpha[t], alpha[t - 1] | y) of MARSS
fixed <- function(a) matrix(as.list(a), nrow(a))
fit <- MARSS(t(y), model = list(
  Z = fixed(var1$Z), B = fixed(A), U = fixed(matrix(0, 2, 1)),
  Q = fixed(var1$Q), A = fixed(matrix(0, 2, 1)), R = fixed(var1$H),
  x0 = fixed(matrix(0, 2, 1)), V0 = fixed(var1$P1), tinitx = 1),
  silent = TRUE)
save("autocov", lag1_marss = MARSSkfss(fit)$Vtt1T)
# Lags 1 to 3 from KFAS, with the lags of the state in the state vector
k <- 4
m <- 2 * k
T <- matrix(0, m, m)
T[1:2, 1:2] <- A
T[3:m, 1:(m - 2)] <- diag(m - 2)
R <- rbind(diag(2), matrix(0, m - 2, 2))
lags <- list(Z = cbind(diag(2), matrix(0, 2, m - 2)), T = T, R = R,
             Q = var1$Q, H = var1$H)
lags$P1 <- stationary(T, R %*% var1$Q %*% t(R))
V <- smooth(y, lags)$V
save("autocov", lag1 = V[1:2, 3:4, ], lag2 = V[1:2, 5:6, ],
     lag3 = V[1:2, 7:8, ])

# --- Impacts of revisions -------------------------------------------------------
# Change of the smoothed signal and forecasts of the VAR(1) without
# measurement errors, if one value of the first vintage is revised at a time
news <- var1
news$H <- diag(0, 2)
previous <- rbind(y, matrix(NA, 2, 2))
revised <- data.frame(t = c(3, 6, 11, 12), i = c(1, 1, 2, 1),
                      value = c(1.5, -0.5, 1, 2))
base <- smooth(previous, news)$alphahat
impact <- sapply(1:nrow(revised), function(r) {
  new <- previous
  new[revised$t[r], revised$i[r]] <- revised$value[r]
  t(smooth(new, news)$alphahat - base)
})
save("revisions", impact = impact)
