# Reference values for the standard errors of statsmodels TreatmentEffect
# from stacked estimating equations (M-estimation) in R geex.
#
# R 4.6.2, geex 1.1.1. Run from this directory, takes a few minutes:
#   Rscript generate_results_teffects_geex.R
#
# The regression and probit parameters come from lm.wfit and glm. geex only
# computes the empirical sandwich covariance inv(A) B inv(A)' at the roots, with
# numerical derivatives by Richardson extrapolation, without a small sample
# correction. The parameters are (POM0, POM1, outcome 0, outcome 1, selection).
suppressMessages(library(geex))
dta <- read.csv("cataneo2.csv")
dta$mage2s <- dta$mage2 / 1000  # scale for the numerical derivatives

y <- dta$bweight
tr <- dta$mbsmoke_
x <- cbind(1, dta$prenatal1_, dta$mmarried_, dta$mage, dta$fbaby_)
z <- cbind(1, dta$mmarried_, dta$mage, dta$mage2s, dta$fbaby_, dta$medu)
kx <- ncol(x)
kz <- ncol(z)
gamma <- glm.fit(z, tr, family = binomial("probit"),
                 control = list(epsilon = 1e-14, maxit = 100))$coefficients
units <- data.frame(id = seq_along(y), y = y, tr = tr, x = I(x), z = I(z))

# weights of the outcome regressions
wreg <- function(meth, p, h) {
  switch(meth,
         ra = c(1, 1), aipw = c(1, 1),
         ipw_ra = c(h / (1 - p), h / p),
         aipw_wls = c(1 / (1 - p) * (1 / (1 - p) - 1), 1 / p * (1 / p - 1)))
}

estimate <- function(meth, group, bounds) {
  # h defines the target population, s is the indicator of its members
  hfun <- switch(group, all = function(p) 1, "1" = function(p) p,
                 "0" = function(p) 1 - p)
  sfun <- switch(group, all = function(t) 1, "1" = function(t) t,
                 "0" = function(t) 1 - t)
  clip <- function(p) min(max(p, bounds[1]), bounds[2])
  reg <- meth != "ipw"
  sel <- meth != "ra"

  psi <- function(data) {
    yi <- data$y
    ti <- data$tr
    xi <- as.numeric(data$x)
    zi <- as.numeric(data$z)
    s <- sfun(ti)
    function(theta) {
      i <- 2
      if (reg) {
        b0 <- theta[i + 1:kx]
        b1 <- theta[i + kx + 1:kx]
        i <- i + 2 * kx
        m0 <- sum(xi * b0)
        m1 <- sum(xi * b1)
      }
      msel <- NULL
      if (sel) {
        eta <- sum(zi * theta[i + 1:kz])
        q <- 2 * ti - 1
        msel <- q * dnorm(eta) / pnorm(q * eta) * zi
        p <- clip(pnorm(eta))
        h <- hfun(p)
      }
      mreg <- NULL
      if (reg) {
        w <- wreg(meth, p, h)
        mreg <- c((1 - ti) * w[1] * (yi - m0) * xi, ti * w[2] * (yi - m1) * xi)
      }
      mu <- if (meth == "ipw") {
        c((1 - ti) * h / (1 - p) * (yi - theta[1]),
          ti * h / p * (yi - theta[2]))
      } else if (meth %in% c("ra", "ipw_ra")) {
        s * c(m0 - theta[1], m1 - theta[2])
      } else {
        c(s * (m0 - theta[1]) + (1 - ti) * h / (1 - p) * (yi - m0),
          s * (m1 - theta[2]) + ti * h / p * (yi - m1))
      }
      c(mu, mreg, msel)
    }
  }

  p <- pmin(pmax(pnorm(drop(z %*% gamma)), bounds[1]), bounds[2])
  h <- hfun(p) + 0 * p
  s <- sfun(tr) + 0 * p
  b0 <- b1 <- NULL
  if (reg) {
    w <- sapply(seq_along(y), function(i) wreg(meth, p[i], h[i]))
    b0 <- lm.wfit(x[tr == 0, ], y[tr == 0], w[1, tr == 0])$coefficients
    b1 <- lm.wfit(x[tr == 1, ], y[tr == 1], w[2, tr == 1])$coefficients
    m0 <- drop(x %*% b0)
    m1 <- drop(x %*% b1)
  }
  if (meth == "ipw") {
    w0 <- (1 - tr) * h / (1 - p)
    w1 <- tr * h / p
    mu <- c(sum(w0 * y) / sum(w0), sum(w1 * y) / sum(w1))
  } else if (meth %in% c("ra", "ipw_ra")) {
    mu <- c(sum(s * m0), sum(s * m1)) / sum(s)
  } else {
    mu <- c(sum(s * m0 + (1 - tr) * h / (1 - p) * (y - m0)),
            sum(s * m1 + tr * h / p * (y - m1))) / sum(s)
  }
  theta <- unname(c(mu, b0, b1, if (sel) gamma))
  res <- m_estimate(psi, units, units = "id", compute_roots = FALSE,
                    roots = theta)
  cv <- vcov(res)[1:2, 1:2]
  c(ate = mu[2] - mu[1], pom0 = mu[1], pom1 = mu[2],
    se_ate = sqrt(cv[1, 1] + cv[2, 2] - 2 * cv[1, 2]),
    se_pom0 = sqrt(cv[1, 1]), se_pom1 = sqrt(cv[2, 2]))
}

out <- NULL
for (bounds in list(c(0, 1), c(0.1, 0.3))) {
  for (meth in c("ipw", "ra", "aipw", "aipw_wls", "ipw_ra")) {
    if (meth == "ra" && bounds[1] > 0) next  # does not use the selection model
    for (group in c("all", "1", "0")) {
      est <- estimate(meth, group, bounds)
      out <- rbind(out, data.frame(meth, group, lower = bounds[1],
                                   upper = bounds[2], t(est)))
      write.csv(format(out, digits = 15, trim = TRUE), "teffects_geex.csv",
                row.names = FALSE, quote = FALSE)
    }
  }
}
