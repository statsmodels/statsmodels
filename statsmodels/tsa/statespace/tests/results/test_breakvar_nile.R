# Test for a break in the variance of the standardized residuals of the local
# level model of the Nile data, with the variances of Durbin and Koopman (2012)
#
# R 4.6.2, KFAS 1.6.0, lmtest 0.9-40
# Python test is: test_mlemodel::test_heteroskedasticity_nile_r
library(KFAS)
library(lmtest)
options(digits = 15)

model <- SSModel(Nile ~ SSMtrend(1, Q = 1469.1), H = 15099)
resid <- as.numeric(na.omit(rstandard(KFS(model), type = "recursive")))
n <- length(resid) # 99, after the diffuse observation

# Goldfeld-Quandt test without regressors: the ratio of the sums of squares of
# the last and the first h residuals, which has h and h degrees of freedom
for (h in c(33, 20)) {
  gq <- function(alternative) {
    gqtest(resid ~ 0, point = (n + 1) / 2, fraction = n - 2 * h, alternative = alternative)
  }
  stat <- gq("two.sided")$statistic
  stopifnot(gq("two.sided")$parameter == h)
  cat(h, stat, sapply(c("two.sided", "greater", "less"), function(a) gq(a)$p.value), "\n")
}
