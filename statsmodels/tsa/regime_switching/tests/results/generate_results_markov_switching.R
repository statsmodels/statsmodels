# Maximum likelihood estimates, regime probabilities and covariance matrices of
# Markov switching regressions and autoregressions
#
# Run with: Rscript generate_results_markov_switching.R
# R 4.6.2, depmixS4 1.5-3, numDeriv 2016.8-1.1
#
# Writes the simulated data, markov_switching_data.csv, the results for each
# observation, markov_switching_probabilities.csv, and the estimates and
# standard errors, results_markov_switching.py.
#
# The likelihood and the probabilities come from the forward-backward algorithm
# of depmixS4. An autoregression of order p, in which the mean of each lag
# depends on its regime, is a hidden Markov model with k^(p + 1) states, one
# for each combination of the current and the last p regimes.
suppressMessages({library(depmixS4); library(numDeriv)})
fb <- depmixS4:::fb

# Transition matrices, [t, to, from]. The parameters are ordered by
# coefficient, then by destination, then by origin as in statsmodels, or
# are probabilities if there are no covariates.
transitions <- function(par, k, w) {
  n <- nrow(w)
  out <- array(0, c(n, k, k))
  if (ncol(w) == 1) {
    p <- matrix(par, k - 1, k, byrow = TRUE)
    p <- rbind(p, 1 - colSums(p))
    for (t in 1:n) out[t, , ] <- p
    return(out)
  }
  coefs <- array(par, c(k, ncol(w), k - 1))  # from, covariate, to
  for (from in 1:k) {
    eta <- cbind(sapply(1:(k - 1), function(to) w %*% coefs[from, , to]), 0)
    out[, , from] <- exp(eta) / rowSums(exp(eta))
  }
  out
}

# mean and ar: matrices with a row for each regime. The rows of w after the
# first p are for the observations y[p + 1], ..., as in statsmodels.
hmm <- function(y, X, beta, ar, s2, trans) {
  k <- length(s2); p <- if (is.null(ar)) 0 else ncol(ar); n <- length(y)
  mu <- X %*% t(beta)
  states <- as.matrix(expand.grid(rep(list(1:k), p + 1)))  # current first
  K <- nrow(states); t1 <- (p + 1):n; N <- length(t1)
  B <- sapply(1:K, function(j) {
    s <- states[j, ]
    m <- mu[t1, s[1]]
    for (l in seq_len(p)) m <- m + ar[s[1], l] * (y[t1 - l] - mu[t1 - l, s[l + 1]])
    dnorm(y[t1], m, sqrt(s2[s[1]]))
  })
  # The initial distribution, p + 1 periods before the first of y[t1], is the
  # ergodic distribution of the first transition matrix
  init <- qr.solve(rbind(diag(k) - trans[1, , ], 1), c(rep(0, k), 1))
  for (l in 0:p) {
    prev <- trans[l + 1, , ]
    if (l == 0) joint <- array(prev %*% init, k)
    else joint <- as.vector(sapply(seq_along(joint), function(j) {
      prev[, (j - 1) %% k + 1] * joint[j]
    }))
  }
  A <- array(0, c(N, K, K))
  for (from in 1:K) for (to in 1:K) {
    if (p == 0 || all(states[to, -1] == states[from, -(p + 1)])) {
      lead <- c(if (N > 1) (p + 2):n, n)
      A[, to, from] <- trans[lead, states[to, 1], states[from, 1]]
    }
  }
  r <- fb(matrix(joint, 1), A, array(B, c(N, 1, K)), homogeneous = FALSE,
          return.all = TRUE)
  marginal <- function(q) sapply(1:k, function(i) rowSums(q[, states[, 1] == i, drop = FALSE]))
  list(llobs = -log(r$sca), filtered = marginal(r$alpha), smoothed = marginal(r$gamma))
}

set.seed(20261229)
n <- 500
x <- as.numeric(arima.sim(list(ar = 0.5), n)); z <- rnorm(n)
simulate <- function(k, mu, s2, ar, trans) {
  s <- numeric(n); y <- numeric(n); s[1] <- 1; y[1] <- mu[1, 1]
  for (t in 2:n) {
    s[t] <- sample(k, 1, prob = trans[t, , s[t - 1]])
    y[t] <- mu[t, s[t]] + ar[s[t]] * (y[t - 1] - mu[t - 1, s[t - 1]]) +
      rnorm(1, 0, sqrt(s2[s[t]]))
  }
  y
}
w <- cbind(1, x); one <- cbind(rep(1, n))
b3 <- c(1.5, 0.1, 0.1, 0.5, -0.4, 0.3, 0.1, 1.4, -0.2, -0.3, 0.6, 0.4)
p3 <- c(0.7, 0.15, 0.1, 0.2, 0.7, 0.2)
c3 <- cbind(rep(-3, n), 0, 3); c2 <- cbind(rep(-1.5, n), 1.5)
b2 <- c(1.2, -1, 0.8, 0.6)
d <- round(data.frame(
  x = x, z = z,
  y1 = simulate(3, c3, rep(1, 3), rep(0, 3), transitions(b3, 3, w)),
  y2 = simulate(3, c3 + 0.5 * z, c(0.5, 1, 1.5), rep(0, 3), transitions(p3, 3, one)),
  y3 = simulate(3, c3, c(0.5, 1, 1.5), c(0.2, 0.5, 0.7), transitions(p3, 3, one)),
  y4 = simulate(2, c2 + 0.5 * z + 0.01 * (1:n), c(0.5, 1.5), c(0.6, 0.2),
                transitions(c(0.8, 0.3), 2, one)),
  y5 = simulate(2, c2, rep(1, 2), c(0.5, 0.2), transitions(b2, 2, w))), 4)
write.csv(d, "markov_switching_data.csv", row.names = FALSE)

# Each case maps the parameters, ordered as in statsmodels, to the model
cases <- list(
  # MarkovRegression, 3 regimes, exog_tvtp
  regression_tvtp = list(p0 = 0, start = c(b3, -3, 0, 3, 1), f = function(b) {
    hmm(d$y1, one, cbind(b[13:15]), NULL, rep(b[16], 3),
        transitions(b[1:12], 3, cbind(1, d$x)))
  }),
  # MarkovRegression, 3 regimes, trend "ct" that does not switch and exog,
  # switching variance
  regression_trend = list(start = c(p3, -3, 0, 3, 0, 0.5, 0.5, 1, 1.5), f = function(b) {
    hmm(d$y2, cbind(1, 1:n, d$z), cbind(b[7:9], b[10], b[11]), NULL, b[12:14],
        transitions(b[1:6], 3, one))
  }),
  # MarkovAutoregression, 3 regimes, order 1, switching variance
  autoregression_variance = list(
    start = c(p3, -3, 0, 3, 0.5, 1, 1.5, 0.2, 0.5, 0.7), f = function(b) {
      hmm(d$y3, one, cbind(b[7:9]), cbind(b[13:15]), b[10:12],
          transitions(b[1:6], 3, one))
  }),
  # MarkovAutoregression, order 2, the second lag does not switch, trend "ct",
  # exog, switching variance
  autoregression_trend = list(
    start = c(0.8, 0.3, -1.5, 1.5, 0.01, 0.5, 0.5, 1.5, 0.6, 0.2, 0), f = function(b) {
      hmm(d$y4, cbind(1, 1:n, d$z), cbind(b[3:4], b[5], b[6]), cbind(b[9:10], b[11]),
          b[7:8], transitions(b[1:2], 2, one))
  }),
  # MarkovAutoregression, order 1, exog_tvtp
  autoregression_tvtp = list(start = c(b2, -1.5, 1.5, 1, 0.5, 0.2), f = function(b) {
    hmm(d$y5, one, cbind(b[5:6]), cbind(b[8:9]), rep(b[7], 2),
        transitions(b[1:4], 2, cbind(1, d$x)))
  })
)

# The parametrization of the time-varying probabilities agrees with that of a
# depmix model. There, the first regime is the baseline and the covariate in t
# is for the transition from t to t + 1.
b <- cases$regression_tvtp$start
mod <- depmix(y1 ~ 1, data = transform(d, x = c(x[-1], 0)), nstates = 3,
              transition = ~x, family = gaussian())
A <- transitions(b[1:12], 3, cbind(1, d$x))
gam <- array(b[1:12], c(3, 2, 2))
par <- qr.solve(rbind(diag(3) - A[1, , ], 1), c(0, 0, 0, 1))
for (from in 1:3) par <- c(par, rbind(0, gam[from, , 2] - gam[from, , 1], -gam[from, , 1])[
  cbind(rep(1:3, 2), rep(1:2, each = 3))])
par <- c(par, rbind(b[13:15], 1))
stopifnot(all.equal(as.numeric(logLik(setpars(mod, par))),
                    sum(cases$regression_tvtp$f(b)$llobs)))

fmt <- function(x) paste0("[", paste(sprintf("%.12g", x), collapse = ", "), "]")
out <- c("# Generated by generate_results_markov_switching.R, do not edit", "", "MLE = {")
prob <- list()
for (name in names(cases)) {
  case <- cases[[name]]
  nll <- function(b) {
    v <- suppressWarnings(try(-sum(case$f(b)$llobs), silent = TRUE))
    if (inherits(v, "try-error") || !is.finite(v)) 1e10 else v
  }
  b <- optim(case$start, nll, method = "BFGS", control = list(
    maxit = 500, reltol = 1e-12, parscale = pmax(abs(case$start), 0.01)))$par
  for (i in 1:10) {
    H <- hessian(nll, b); step <- solve(H, grad(nll, b)); b <- b - step
    if (max(abs(step)) < 1e-10) break
  }
  H <- hessian(nll, b)
  opg <- crossprod(jacobian(function(b) case$f(b)$llobs, b))
  r <- case$f(b)
  prob[[name]] <- data.frame(filtered = r$filtered, smoothed = r$smoothed)
  message(name, " ", sum(r$llobs), " ", i, " min eigenvalue ", min(eigen(H)$values))
  out <- c(out, paste0("    \"", name, "\": {"),
    paste0("        \"params\": ", fmt(b), ","),
    sprintf("        \"llf\": %.12g,", sum(r$llobs)),
    paste0("        \"approx\": ", fmt(sqrt(diag(solve(H)))), ","),
    paste0("        \"opg\": ", fmt(sqrt(diag(solve(opg)))), ","),
    paste0("        \"robust\": ", fmt(sqrt(diag(solve(H) %*% opg %*% solve(H)))), ","),
    "    },")
}
writeLines(c(out, "}"), "results_markov_switching.py")
pad <- lapply(prob, function(p) p[c(rep(NA, n - nrow(p)), seq_len(nrow(p))), ])
write.csv(round(do.call(cbind, pad), 10), "markov_switching_probabilities.csv",
          row.names = FALSE, na = "")
