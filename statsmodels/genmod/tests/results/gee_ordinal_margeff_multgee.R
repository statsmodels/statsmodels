# Reference values for the marginal effects of OrdinalGEE in test_gee.py.
# R 4.6.2, multgee 1.9.0, marginaleffects 0.32.0.
# gee_ordinal_margeff_multgee.csv is simulated clustered data: 100 clusters
# of 4 observations of an ordinal response with 4 categories, with a random
# effect per cluster, and a continuous covariate x, a dummy d and a count c.
# It is stored so the reference values do not depend on an RNG.
# The fits are ordLORgee with the uniform and the time exchangeable local
# odds ratios and the logit link, and with the time exchangeable ones and the
# probit link. Their estimates and robust covariance are stored in
# gee_ordinal_margeff_multgee_params.csv.
# marginaleffects does not support ordLORgee. The methods below add it as
# described in the marginaleffects documentation on extensions, so that the
# effects are those of marginaleffects on the ordLORgee fits, with their
# estimates and robust covariance. ordLORgee models
# F^-1(P(y <= j)) = beta_j0 + x'beta, and get_predict computes the
# probabilities of the categories from it, which the script checks against
# the fitted values of ordLORgee. OrdinalGEE models
# F^-1(P(y > j)) = a_j + x'b, so that a_j = -beta_j0 and b = -beta.
# The effects of x are those of slopes, which differentiates x by forward
# differences. The dummy changes from 0 to 1. The count has the effect of
# get_margeff with count = True, half the change from c - 1 to c + 1. The
# derivatives with respect to the parameters use Richardson extrapolation.
suppressMessages({
  library(multgee)
  library(marginaleffects)
})
set.seed(20261217)
n_clust <- 100
n_obs <- 4
n <- n_clust * n_obs
id <- rep(seq_len(n_clust), each = n_obs)
x <- round(rnorm(n), 6)
d <- rbinom(n, 1, 0.5)
c <- rpois(n, 2)
u <- rnorm(n_clust)
latent <- 0.8 * x - 0.6 * d + 0.3 * c + u[id] + rlogis(n)
y <- findInterval(latent, c(-0.5, 0.8, 2)) + 1
data <- data.frame(id = id, time = rep(seq_len(n_obs), n_clust), x = x,
                   d = d, c = c, y = y)
write.csv(data, "gee_ordinal_margeff_multgee.csv", row.names = FALSE,
          quote = FALSE)

data$y <- ordered(data$y)
vars <- c("x", "d", "c")
at_mean <- as.data.frame(lapply(data[vars], mean))
fmt <- function(v) sprintf("%.15e", v)

# ordLORgee in marginaleffects
options(marginaleffects_model_classes = "LORgee")
get_coef.LORgee <- function(model, ...) model$coefficients
set_coef.LORgee <- function(model, coefs, ...) {
  model$coefficients[] <- coefs
  model
}
get_vcov.LORgee <- function(model, ...) model$robust.variance
get_predict.LORgee <- function(model, newdata, ...) {
  coefs <- model$coefficients
  cdf <- if (model$link == "Cumulative probit") pnorm else plogis
  exog <- as.matrix(as.data.frame(newdata)[vars])
  lin_pred <- outer(drop(exog %*% coefs[vars]), coefs[1:3], "+")
  cum <- cbind(0, cdf(lin_pred), 1)
  prob <- cum[, -1] - cum[, -5]
  data.frame(rowid = rep(seq_len(nrow(newdata)), 4),
             group = rep(1:4, each = nrow(newdata)),
             estimate = as.vector(prob))
}

# The dummy from 0 to 1, and half the change of the count from c - 1 to
# c + 1. For eydx, get_margeff averages the changes of the log
# probabilities. The comparison "lnratio" of avg_comparisons is the log of
# the ratio of the average probabilities instead.
count_step <- list(c = function(x) data.frame(lo = x - 1, hi = x + 1))
log_change <- function(hi, lo) log(hi) - log(lo)
count_change <- list(
  dydx = function(hi, lo) (hi - lo) / 2,
  eydx = function(hi, lo) log_change(hi, lo) / 2
)
dummy_change <- list(dydx = "difference", eydx = log_change)

fits <- list(
  logit_uniform = list(link = "logit", lorstr = "uniform"),
  logit_time.exch = list(link = "logit", lorstr = "time.exch"),
  probit_time.exch = list(link = "probit", lorstr = "time.exch")
)
params <- NULL
effects <- NULL
add <- function(out, fit, at, method, discrete) {
  out <- as.data.frame(out)
  rbind(effects, data.frame(
    fit = fit, at = at, method = method, discrete = discrete,
    category = as.integer(as.character(out$group)) - 1, term = out$term,
    estimate = fmt(out$estimate), std_error = fmt(out$std.error)
  ))
}
for (key in names(fits)) {
  spec <- fits[[key]]
  fit <- ordLORgee(y ~ x + d + c, data = data, id = id, repeated = time,
                   link = spec$link, LORstr = spec$lorstr)
  coefs <- coef(fit)
  cov <- fit$robust.variance
  params <- rbind(params, data.frame(
    fit = key, name = names(coefs), param = fmt(coefs),
    matrix(fmt(cov), nrow(cov), dimnames = list(NULL, paste0("cov", 1:6)))
  ))
  prob <- matrix(get_predict.LORgee(fit, data)$estimate, ncol = 4)
  stopifnot(isTRUE(all.equal(prob, unname(fit$fitted.values),
                             tolerance = 1e-12)))

  for (m in c("dydx", "eyex", "dyex", "eydx")) {
    out <- avg_slopes(fit, variables = "x", slope = m, newdata = data,
                      numderiv = "richardson")
    effects <- add(out, key, "overall", m, FALSE)
    out <- slopes(fit, variables = "x", slope = m, newdata = at_mean,
                  numderiv = "richardson")
    effects <- add(out, key, "mean", m, FALSE)
  }
  for (m in c("dydx", "eydx")) {
    for (at in c("overall", "mean")) {
      newdata <- if (at == "overall") data else at_mean
      out <- avg_comparisons(fit, variables = list(d = c(0, 1)),
                             comparison = dummy_change[[m]],
                             newdata = newdata, numderiv = "richardson")
      effects <- add(out, key, at, m, TRUE)
      out <- avg_comparisons(fit, variables = count_step,
                             comparison = count_change[[m]],
                             newdata = newdata, numderiv = "richardson")
      effects <- add(out, key, at, m, TRUE)
    }
  }
}
write.csv(params, "gee_ordinal_margeff_multgee_params.csv", row.names = FALSE,
          quote = FALSE)
write.csv(effects, "gee_ordinal_margeff_multgee_effects.csv",
          row.names = FALSE, quote = FALSE)
