# Reference values for QIF in test_qif.py.
# R 4.6.2, qif 1.5.1, gmm 1.9-1.
# Run in this directory:  Rscript generate_results_qif.R
# It reads gee_fg_mbn.csv and gee_small_sample.csv and writes
# qif_r_reference.csv with the columns case, stat, value.
#
# The QIF of Qu, Lindsay and Li (2000) is the objective function of the
# continuously updated GMM with one moment vector for each cluster and the
# uncentred second moments as the weight, which is what gmm minimizes. The qif
# package solves G' C^-1 g = 0 instead, that is without the derivative of C,
# so its estimates are not the minimum, but the QIF statistic and the
# covariance at its estimates have the same definition.
suppressMessages({library(gmm); library(qif)})

rows <- list()
put <- function(case, ...) {
  stats <- list(...)
  for (s in names(stats)) {
    rows[[length(rows) + 1]] <<- data.frame(case = case, stat = s,
      value = sprintf("%.15e", as.vector(stats[[s]])))
  }
}
# 24 clusters of 3 to 6 observations: those of gee_fg_mbn.csv with ids up to
# 12, and those of gee_small_sample.csv with more than 2 observations
a <- subset(read.csv("gee_fg_mbn.csv"), id <= 12)
b <- read.csv("gee_small_sample.csv")
b <- b[ave(b$id, b$id, FUN = length) > 2, ]
b$id <- b$id + 100
dat <- rbind(a, b)
fams <- list(gauss = gaussian(), pois = poisson(), bin = binomial())
form <- function(y) as.formula(paste0("y_", y, " ~ x1 + x2"))

for (y in names(fams)) for (cs in c("independence", "exchangeable")) {
  fit <- qif(form(y), id = id, data = dat, family = fams[[y]], corstr = cs,
             tol = 1e-13, maxiter = 1000)
  put(paste("qif", cs, y, sep = "/"), params = fit$coefficients,
      bse = sqrt(diag(fit$covariance)), statistic = fit$statistics)
}

basis <- list(
  exchangeable = function(m) list(diag(m), matrix(1, m, m)),
  autoregressive = function(m) {
    list(diag(m), (abs(outer(1:m, 1:m, "-")) == 1) * 1,
         diag(c(1, rep(0, m - 2), 1)))
  })
index <- split(seq_len(nrow(dat)), dat$id)
X <- cbind(1, dat$x1, dat$x2)
for (y in c("gauss", "pois", "bin")) for (cs in names(basis)) {
  # with an intercept, the Gaussian moments of this basis are collinear, and
  # gmm has no generalized inverse
  if (y == "gauss" && cs == "autoregressive") next
  fam <- fams[[y]]
  endog <- dat[[paste0("y_", y)]]
  moments <- function(theta, x) {
    eta <- as.vector(X %*% theta)
    mu <- fam$linkinv(eta)
    sd <- sqrt(fam$variance(mu))
    D <- X * fam$mu.eta(eta) / sd
    r <- (endog - mu) / sd
    t(sapply(index, function(ix) {
      unlist(lapply(basis[[cs]](length(ix)), function(M) {
        crossprod(D[ix, ], M %*% r[ix])
      }))
    }))
  }
  start <- coef(glm(form(y), data = dat, family = fam))
  fit <- gmm(moments, x = X, t0 = start, type = "cue", vcov = "iid",
             centeredVcov = FALSE, optfct = "nlminb",
             control = list(rel.tol = 1e-14, x.tol = 1e-12, eval.max = 5000,
                            iter.max = 5000))
  put(paste("gmm", cs, y, sep = "/"), params = coef(fit),
      bse = sqrt(diag(vcov(fit))), statistic = specTest(fit)$test[1])
}
write.csv(do.call(rbind, rows), "qif_r_reference.csv", row.names = FALSE,
          quote = FALSE)
