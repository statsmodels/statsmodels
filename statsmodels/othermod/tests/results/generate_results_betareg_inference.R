# Reference values for the OPG and sandwich covariance matrices and the
# predictions of BetaModel, and for average predictions of OrderedModel.
# Tests: statsmodels/othermod/tests/test_beta.py and
# statsmodels/miscmodels/tests/test_ordinal_model.py
#
# R 4.6.2, betareg 3.2-6, sandwich 3.1-3, marginaleffects 1.0.0, ordinal
# 2026.7-26, numDeriv 2016.8-1.1
# Run in this directory: Rscript generate_results_betareg_inference.R
# It writes results_betareg_inference.csv and results_ordinal_prediction.csv.
library(betareg)
library(sandwich)
library(marginaleffects)

d <- read.csv("foodexpenditure.csv")
d$share <- d$food / d$income
fit <- betareg(share ~ income + persons | persons, d,
               control = betareg.control(reltol = 1e-16, fstol = 1e-10))
b <- coef(fit)
# standard errors of the observed information as in BetaModel, betareg uses the
# expected information by default
X <- model.matrix(~ income + persons, d)
Z <- model.matrix(~ persons, d)
nll <- function(b) {
  mu <- plogis(c(X %*% b[1:3]))
  phi <- exp(c(Z %*% b[4:5]))
  -sum(dbeta(d$share, mu * phi, (1 - mu) * phi, log = TRUE))
}
V <- solve(numDeriv::hessian(nll, b))
se <- function(v) sqrt(diag(v))
out <- NULL
add <- function(case, value)
  out <<- rbind(out, data.frame(case = case, i = seq_along(value), value = value))
add("params", b)
add("bse", se(V))
# without the small-sample factor n / (n - k)
add("opg", se(vcovOPG(fit, adjust = FALSE)))
add("sandwich", se(V %*% crossprod(estfun(fit)) %*% V))

# delta method predictions, each with estimate, se and interval; the averages
# with weights, which marginaleffects normalizes
dimnames(V) <- dimnames(vcov(fit))
frame <- function(p) c(p$estimate, p$std.error, p$conf.low, p$conf.high)
new <- d[c(1, 10, 30), ]
types <- c(mean = "response", linear = "link", precision = "precision",
           var = "variance")
for (which in names(types)) {
  add(paste0(which, "_new"),
      frame(predictions(fit, newdata = new, type = types[which], vcov = V)))
  add(paste0(which, "_average"),
      frame(avg_predictions(fit, type = types[which], vcov = V)))
  add(paste0(which, "_weighted"),
      frame(avg_predictions(fit, type = types[which], vcov = V, wts = d$persons)))
}
# interval of the mean from the interval of the linear predictor
p <- predictions(fit, newdata = new, type = "link", vcov = V)
add("mean_new_endpoint", c(plogis(p$conf.low), plogis(p$conf.high)))
write <- function(x, file) {
  x$value <- sprintf("%.13g", x$value)
  write.csv(x, file, row.names = FALSE, quote = FALSE)
}
write(out, "results_betareg_inference.csv")

# ordered logit, probabilities by category
d <- read.csv("../../../miscmodels/tests/results/ologit_ucla.csv")
d$apply <- factor(d$apply, levels = c("unlikely", "somewhat likely", "very likely"))
fit <- ordinal::clm(apply ~ pared + public + gpa, data = d,
                    control = ordinal::clm.control(gradTol = 1e-10))
out <- NULL
add("average", frame(avg_predictions(fit, type = "prob")))
add("weighted", frame(avg_predictions(fit, type = "prob", wts = d$gpa)))
write(out, "../../../miscmodels/tests/results/results_ordinal_prediction.csv")
