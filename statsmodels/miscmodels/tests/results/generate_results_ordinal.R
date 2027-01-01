# Reference values for OrderedModel: robust covariances, offset, aic, bic and
# probability scale residuals.
#
# R 4.6.2, ordinal 2026.7.26, sandwich 3.1.3, MASS 7.3.66, PResiduals 1.0.2.
# Run from this directory: Rscript generate_results_ordinal.R
# writes results_ordinal_robust.csv with the columns link, stat, index, value.
suppressMessages({
  library(ordinal); library(sandwich); library(MASS); library(PResiduals)
})
d <- read.csv("ologit_ucla.csv")
d$apply <- factor(d$apply, levels = c("unlikely", "somewhat likely",
                                      "very likely"), ordered = TRUE)
n <- nrow(d)
d$cluster <- (seq_len(n) - 1) %/% 10
ctrl <- clm.control(gradTol = 1e-12, maxIter = 200)

out <- NULL
add <- function(link, stat, x) {
  out <<- rbind(out, data.frame(link, stat, index = seq_along(x) - 1,
                                value = sprintf("%.15g", as.numeric(x))))
}

for (link in c("logit", "probit", "cloglog")) {
  m <- clm(apply ~ pared + public + gpa, data = d, link = link, control = ctrl)
  # parameters of OrderedModel: slopes, first threshold, log of the increment
  # to the second threshold. J is the derivative with respect to the
  # parameters of clm, threshold 1 and 2 and slopes.
  tr <- function(b) unname(c(b[3:5], b[1], log(b[2] - b[1])))
  b <- coef(m)
  J <- rbind(cbind(matrix(0, 3, 2), diag(3)), c(1, 0, 0, 0, 0),
             c(-1, 1, 0, 0, 0) / (b[2] - b[1]))
  se <- function(v) sqrt(diag(J %*% v %*% t(J)))
  add(link, "params", tr(b))
  add(link, "nonrobust", se(vcov(m)))
  add(link, "HC0", se(sandwich(m)))
  # HC0 times n / (n - 1), as in Stata
  add(link, "HC0_scaled", se(vcovCL(m, cluster = seq_len(n), type = "HC0")))
  add(link, "cluster", se(vcovCL(m, cluster = d$cluster, type = "HC1")))
  add(link, "HAC", se(NeweyWest(m, lag = 3, prewhite = FALSE,
                                adjust = FALSE)))
  add(link, "aic", AIC(m))
  add(link, "bic", BIC(m))

  # an offset of the linear predictor
  mo <- clm(apply ~ pared + public + offset(0.5 * gpa), data = d, link = link,
            control = ctrl)
  b <- coef(mo)
  J <- rbind(cbind(matrix(0, 2, 2), diag(2)), c(1, 0, 0, 0),
             c(-1, 1, 0, 0) / (b[2] - b[1]))
  add(link, "params_offset", c(b[3:4], b[1], log(b[2] - b[1])))
  add(link, "bse_offset", se(vcov(mo)))
  add(link, "llf_offset", logLik(mo))

  p <- polr(apply ~ pared + public + gpa, data = d, Hess = TRUE,
            method = if (link == "logit") "logistic" else link,
            control = list(reltol = 1e-15))
  r <- presid(p)
  add(link, "resid_prob", r[1:20])
  add(link, "resid_prob_stats", c(mean(r), min(r), max(r), var(r)))
}
write.csv(out, "results_ordinal_robust.csv", row.names = FALSE, quote = FALSE)
