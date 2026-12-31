# Reference values for the tests of the Poisson model in
# statsmodels/discrete/_diagnostics_count.py, used in tests/test_diagnostic.py
#
# Run from this directory: Rscript generate_results_count_diagnostics.R
#
# Needs R packages vcdExtra, VGAM, sandwich, pscl and AER. DeanB is in
# DCluster and zero.excess in glmtoolbox. DCluster and glmtoolbox need many
# other packages, so only the two functions are used here: pass a directory with
# the package sources (https://github.com/cran) as argument if they are not
# installed.
suppressPackageStartupMessages({
  library(vcdExtra); library(VGAM); library(sandwich); library(pscl); library(AER)
})
options(digits = 15)
src <- commandArgs(TRUE)
from_package <- function(pkg, file, fun) {
  if (requireNamespace(pkg, quietly = TRUE)) return(getExportedValue(pkg, fun))
  env <- new.env()
  sys.source(file.path(src[1], pkg, "R", file), env)
  get(fun, env)
}
show <- function(name, x) cat(name, "=", paste(sprintf("%.15g", x), collapse = ", "), "\n")

# physician visits in the first trimester, birth weight data of Hosmer and Lemeshow
d <- read.csv("../../../genmod/tests/results/stata_lbw_glm.csv")
ctl <- glm.control(epsilon = 1e-15, maxit = 100)
m0 <- glm(ftv ~ 1, poisson, d, control = ctl)
m <- glm(ftv ~ age + lwt + smoke, poisson, d, control = ctl)
y <- d$ftv
mu <- fitted(m)
n <- length(y)

## zero inflation, constant only
z <- zero.test(y)
show("zero.test", c(z$statistic, z$prob))

## zero inflation with regressors: score test with the derivatives and the
## expected information of the zero-inflated Poisson model of VGAM at zero
## inflation probability 0. The link of that probability is the identity.
fam <- zipoisson(lpstr0 = "identitylink", llambda = "loglink",
                 type.fitted = "mean")
zip_score <- function(zmat) {
  # eta: columns pstr0 and log(lambda)
  env <- list(y = matrix(y), w = matrix(1, n), n = n, M = 2,
              eta = cbind(0, log(mu)), mu = matrix(mu), extra = list(),
              misc = list())
  ev <- list2env(env, parent = asNamespace("VGAM"))
  dl <- eval(fam@deriv, ev)
  ev$deriv.mu <- dl
  wz <- eval(fam@weight, ev)      # columns (1,1), (2,2), (1,2)
  x <- model.matrix(m)
  score <- c(crossprod(zmat, dl[, 1]), crossprod(x, dl[, 2]))
  info <- rbind(cbind(crossprod(zmat, wz[, 1] * zmat), crossprod(zmat, wz[, 3] * x)),
                cbind(crossprod(x, wz[, 3] * zmat), crossprod(x, wz[, 2] * x)))
  stat <- drop(score %*% solve(info, score))
  c(stat, pchisq(stat, ncol(zmat), lower.tail = FALSE))
}
show("zip score, constant", zip_score(cbind(rep(1, n))))
show("zip score, constant and smoke", zip_score(cbind(1, d$smoke)))
show("zip score, constant, smoke and age", zip_score(cbind(1, d$smoke, d$age)))

## number of zeros (He et al.): zero.excess of glmtoolbox compares the number of
## zeros minus its estimated expectation with the mean and the standard deviation
## of a parametric bootstrap. It returns only the z value, so the same bootstrap
## is repeated here for the mean and the standard deviation.
zero_excess <- from_package("glmtoolbox", "data.R", "zero.excess")
rep <- if (length(src) > 1) as.integer(src[2]) else 20000
set.seed(8351)
sink(tempfile())
ze <- zero_excess(m, "both", "boot", rep = rep, verbose = FALSE)
sink()
show("zero.excess boot (observed, expected, z, p)", ze)
set.seed(8351)
x <- model.matrix(m)
e <- replicate(rep, {
  yb <- rpois(n, mu)
  fb <- glm.fit(x, yb, family = poisson(), start = coef(m))
  sum(yb == 0) - sum(exp(-fitted(fb)))
})
show("bootstrap mean, sd, z", c(mean(e), sd(e), (ze[1] - ze[2] - mean(e)) / sd(e)))

## dispersion
DeanB <- from_package("DCluster", "dean_test.R", "DeanB")
b <- DeanB(m, "two.sided")
show("DeanB", c(b$statistic, b$p.value))
a1 <- dispersiontest(m, trafo = 1, alternative = "two.sided")
a2 <- dispersiontest(m, trafo = 2, alternative = "two.sided")
show("dispersiontest trafo 1 (z, p, alpha)", c(a1$statistic, a1$p.value, a1$estimate))
show("dispersiontest trafo 2 (z, p, alpha)", c(a2$statistic, a2$p.value, a2$estimate))

## chi-square test of the predicted probabilities, OPG regression, with the
## score contributions of sandwich::estfun and the probabilities of the models
opg_test <- function(score, probs) {
  # probs: columns are the counts 0, 1, ..., the last cell is the remainder
  k <- ncol(probs)
  ind <- outer(y, 0:(k - 1), "==")
  aux <- cbind(score, ind - probs)
  r <- residuals(lm(rep(1, n) ~ 0 + aux))
  stat <- n - sum(r^2)
  c(stat, k, pchisq(stat, k, lower.tail = FALSE))
}
show("chisquare poisson, 0-2 and 3+", opg_test(estfun(m), outer(mu, 0:2, function(a, b) dpois(b, a))))
zi <- zeroinfl(ftv ~ age + lwt + smoke | smoke, d, reltol = 1e-15,
               control = zeroinfl.control(reltol = 1e-15, maxit = 5000))
show("zeroinfl coef", coef(zi))
show("chisquare zip, 0-2 and 3+", opg_test(estfun(zi), predict(zi, type = "prob", at = 0:20)[, 1:3]))
cat(R.version.string, "\n")
for (p in c("vcdExtra", "VGAM", "sandwich", "pscl", "AER"))
  cat(p, format(packageVersion(p)), "\n")
