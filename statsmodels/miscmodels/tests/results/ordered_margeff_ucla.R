# Reference values for OrderedResults.get_margeff in test_ordinal_model.py.
# R 4.6.2, MASS 7.3.66, marginaleffects 0.32.0.
# The data are ologit_ucla.csv. The marginal effects are those of the
# probability of each level of apply. They are evaluated at the estimates
# and the covariance of polr, which ordered_margeff_ucla_params.csv stores,
# so that test_ordinal_model.py compares them at the same parameters and
# covariance. polr models P(y <= j) = F(zeta_j - x'beta), as OrderedModel.
# The derivatives with respect to gpa are central differences with step
# 1e-4, written as comparisons: slopes uses forward differences, whose
# error changes the standard errors in the fourth digit, and it returns the
# change from 0 to 1 of the binary variables pared and public whatever the
# slope. Those changes are the effects of get_margeff with dummy = TRUE. The
# derivatives with respect to the parameters use Richardson extrapolation.
suppressMessages({
  library(MASS)
  library(marginaleffects)
})
d <- read.csv("ologit_ucla.csv")
levels <- c("unlikely", "somewhat likely", "very likely")
d$apply <- factor(d$apply, levels = levels, ordered = TRUE)
vars <- c("pared", "public", "gpa")
# the explanatory variables at their means. newdata = "mean" would use the
# mode of the binary variables pared and public.
at_mean <- as.data.frame(lapply(d[vars], mean))
fmt <- function(v) sprintf("%.15e", v)
# the change of the log probabilities, as get_margeff with method "eydx"
log_diff <- function(hi, lo) log(hi) - log(lo)
# the derivatives with respect to gpa for each method of get_margeff
h <- 1e-4
gpa_step <- list(gpa = function(x) data.frame(lo = x - h, hi = x + h))
gpa_deriv <- list(
  dydx = function(hi, lo) (hi - lo) / (2 * h),
  eyex = function(hi, lo, newdata) newdata$gpa * log_diff(hi, lo) / (2 * h),
  dyex = function(hi, lo, newdata) newdata$gpa * (hi - lo) / (2 * h),
  eydx = function(hi, lo) log_diff(hi, lo) / (2 * h)
)
params <- NULL
effects <- NULL
add <- function(out, distr, at, method, dummy) {
  out <- as.data.frame(out)
  rbind(effects, data.frame(
    distr = distr, at = at, method = method, dummy = dummy,
    level = match(out$group, levels) - 1, term = out$term,
    estimate = fmt(out$estimate), std_error = fmt(out$std.error)
  ))
}
# cloglog has an asymmetric density, unlike logit and probit, and is
# OrderedModel with distr=scipy.stats.gumbel_l
methods <- c(logit = "logistic", probit = "probit", cloglog = "cloglog")
for (distr in names(methods)) {
  fit <- polr(apply ~ pared + public + gpa, data = d, Hess = TRUE,
              method = methods[[distr]])
  coefs <- c(coef(fit), fit$zeta)
  cov <- vcov(fit)
  params <- rbind(params, data.frame(
    distr = distr, name = names(coefs), param = fmt(coefs),
    matrix(fmt(cov), nrow(cov), dimnames = list(NULL, paste0("cov", 1:5)))
  ))
  for (method in names(gpa_deriv)) {
    out <- avg_comparisons(fit, variables = gpa_step,
                           comparison = gpa_deriv[[method]],
                           numderiv = "richardson")
    effects <- add(out, distr, "overall", method, FALSE)
  }
  for (method in c("dydx", "eydx")) {
    out <- comparisons(fit, variables = gpa_step, newdata = at_mean,
                       comparison = gpa_deriv[[method]],
                       numderiv = "richardson")
    effects <- add(out, distr, "mean", method, FALSE)
    comparison <- if (method == "dydx") "difference" else log_diff
    out <- avg_comparisons(fit, variables = c("pared", "public"),
                           comparison = comparison, numderiv = "richardson")
    effects <- add(out, distr, "overall", method, TRUE)
    out <- comparisons(fit, variables = c("pared", "public"),
                       newdata = at_mean, comparison = comparison,
                       numderiv = "richardson")
    effects <- add(out, distr, "mean", method, TRUE)
  }
}
write.csv(params, "ordered_margeff_ucla_params.csv", row.names = FALSE,
          quote = FALSE)
write.csv(effects, "ordered_margeff_ucla.csv", row.names = FALSE,
          quote = FALSE)
