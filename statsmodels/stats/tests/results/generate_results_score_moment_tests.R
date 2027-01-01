# Reference values for score tests and conditional moment tests, used in
# stats/tests/test_diagnostic_other.py and base/tests/test_parameter_inference.py
#
# Run from this directory: Rscript generate_results_score_moment_tests.R
#
# Omitted variables in a Poisson and a probit model, birth weight data of Hosmer
# and Lemeshow. survey::svyscoretest centers the score contributions and uses
# n / (n - 1), mmmgee::mmmgee.test uses the uncentered outer product. Both use the
# expected information, as statsmodels does with observed=False.
suppressPackageStartupMessages({
  library(survey); library(mmmgee); library(statmod); library(numDeriv)
})
show <- function(name, x) cat(name, "=", paste(sprintf("%.15g", x), collapse = ", "), "\n")

d <- read.csv("../../../genmod/tests/results/stata_lbw_glm.csv")
d$obs <- seq_len(nrow(d))
n <- nrow(d)
ctl <- glm.control(epsilon = 1e-15, maxit = 100)
extra <- c("ptl", "ht", "ui")

for (case in c("poisson", "probit")) {
  if (case == "poisson") {
    f0 <- ftv ~ age + lwt + smoke
    fam <- poisson()
  } else {
    f0 <- low ~ age + lwt + smoke
    fam <- binomial("probit")
  }
  f1 <- update(f0, . ~ . + ptl + ht + ui)
  m0 <- glm(f0, fam, d, control = ctl)
  m1 <- glm(f1, fam, d, control = ctl)
  cat("##", case, "\n")
  a <- anova(m0, m1, test = "Rao", dispersion = 1)
  show("Rao", c(a$Rao[2], a$`Pr(>Chi)`[2]))
  # dispersion estimated in the restricted model with divisor n
  phi <- sum(residuals(m0, "pearson")^2) / n
  a <- anova(m0, m1, test = "Rao", dispersion = phi)
  # anova reports the unscaled statistic, only the p-value uses the dispersion
  show("Rao, dispersion (stat / dispersion, p)", c(a$Rao[2] / phi, a$`Pr(>Chi)`[2]))
  show("glm.scoretest", glm.scoretest(m0, as.matrix(d[, extra]), dispersion = 1))

  des <- svydesign(ids = ~1, weights = ~1, data = d)
  s0 <- svyglm(f0, des, family = fam, control = ctl)
  st <- svyscoretest(s0, add.terms = ~ ptl + ht + ui, method = "pseudoscore", ddf = Inf)
  show("svyscoretest (X2, df, ddf, p)", st)

  gee_score <- function(f, k) {
    g1 <- geem2(f, id = obs, data = d, family = fam, corstr = "independence",
                scale.fix = TRUE, tol = 1e-12, maxit = 100)
    L <- cbind(matrix(0, k, 4), diag(k))
    unlist(mmmgee.test(g1, L = list(L), statistic = "score", type = "quadratic",
                       maxit = 200, tol = 1e-13)$test$global)
  }
  show("mmmgee.test (Chisq, df, p)", gee_score(f1, 3))
  # each variable alone
  show("mmmgee.test ptl", gee_score(update(f0, . ~ . + ptl), 1))
  show("mmmgee.test ht", gee_score(update(f0, . ~ . + ht), 1))
  show("mmmgee.test ui", gee_score(update(f0, . ~ . + ui), 1))

  if (case == "probit") {
    # observed information by numerical derivatives of the log-likelihood
    # the statistic is invariant to the scale of the regressors, columns with
    # mean square 1 make the numerical derivatives more precise
    x <- model.matrix(m1)
    x_norm <- sqrt(colMeans(x^2))
    x <- sweep(x, 2, x_norm, "/")
    ll <- function(b) sum(pnorm((2 * d$low - 1) * drop(x %*% b), log.p = TRUE))
    b0 <- c(coef(m0), 0, 0, 0) * x_norm
    g <- grad(ll, b0)
    h <- hessian(ll, b0, method.args = list(d = 0.1, eps = 0.1, r = 6))
    show("score test, observed information", drop(-g %*% solve(h, g)))
  }
}
cat(R.version.string, "\n")
for (p in c("survey", "mmmgee", "statmod", "numDeriv"))
  cat(p, format(packageVersion(p)), "\n")
