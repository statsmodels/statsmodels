# Reference values for BetaModel: links, robust covariances, predictions and
# influence measures.
#
# R 4.6.2, betareg 3.2.6, sandwich 3.1.3, numDeriv 2016.8.1.1,
# marginaleffects 1.0.0. Run from this directory:
#   Rscript generate_results_betareg.R
# writes results_betareg_links.csv with the columns link, link_phi, stat,
# index, value.
suppressMessages({
  library(betareg); library(sandwich); library(numDeriv)
  library(marginaleffects)
})
d <- read.csv("foodexpenditure.csv")
d$share <- d$food / d$income
n <- nrow(d)

out <- NULL
for (case in list(c("logit", "log"), c("probit", "log"), c("cloglog", "log"),
                  c("loglog", "log"), c("cauchit", "log"),
                  c("logit", "identity"), c("logit", "sqrt"))) {
  add <- function(stat, x) {
    out <<- rbind(out, data.frame(
      link = case[1], link_phi = case[2], stat, index = seq_along(x) - 1,
      value = sprintf("%.15g", as.numeric(x))))
  }
  m <- betareg(share ~ income + persons | persons, data = d, link = case[1],
               link.phi = case[2],
               control = betareg.control(fstol = 1e-12, reltol = 1e-15))
  k <- length(coef(m))
  score <- function(b) {
    m1 <- m
    m1$coefficients <- list(mean = b[1:3], precision = b[4:5])
    colSums(estfun(m1))
  }
  # covariance from the observed information, from the analytic score
  vobs <- solve(-jacobian(score, coef(m)))
  add("params", coef(m))
  add("llf", logLik(m))
  add("aic", AIC(m))
  add("bic", BIC(m))
  add("eim", sqrt(diag(vcov(m))))
  add("nonrobust", sqrt(diag(vobs)))
  rob <- function(meat) sqrt(diag(sandwich(m, bread. = vobs * n, meat. = meat)))
  add("HC0", rob(meat(m)))
  add("cluster", rob(meatCL(m, cluster = (seq_len(n) - 1) %/% 4, type = "HC1")))
  add("HAC", rob(meatHAC(m, weights = 1 - 0:2 / 3, prewhite = FALSE,
                         adjust = FALSE)))
  # Cox-Snell pseudo R-squared with the constant mean and precision model
  m0 <- betareg(share ~ 1, data = d, link = case[1], link.phi = case[2])
  add("prsquared", 1 - exp(2 * (logLik(m0) - logLik(m)) / n))

  add("fitted", fitted(m)[1:5])
  add("precision", predict(m, type = "precision")[1:5])
  pears <- residuals(m, type = "pearson")
  add("pearson", pears[1:5])
  dimnames(vobs) <- list(names(coef(m)), names(coef(m)))
  for (type in c("response", "link", "precision")) {
    p <- predictions(m, newdata = d[1:5, ], type = type, vcov = vobs,
                     numderiv = "richardson")
    add(paste0("se_", type), p$std.error)
  }

  # Generalized leverage of betareg, and one-step deletion diagnostics from
  # the scores and the observed information. cooks.distance of betareg is
  # another definition, with Pearson residuals and the leverage of a linear
  # approximation, for the mean parameters only.
  h <- gleverage(m)
  add("gleverage", h[1:5])
  dparams <- estfun(m) %*% vobs / (1 - h)
  add("dfbetas", dparams[1:5, ] %*% diag(1 / sqrt(diag(vobs))))
  add("cooks", (rowSums((dparams %*% solve(vobs)) * dparams) / k)[1:5])
}
write.csv(out, "results_betareg_links.csv", row.names = FALSE, quote = FALSE)
