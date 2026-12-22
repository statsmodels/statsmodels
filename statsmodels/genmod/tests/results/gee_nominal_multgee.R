# Reference values for NominalGEE.predict in test_gee.py.
# R 4.6.2, multgee 1.9.0.
# gee_nominal_multgee.csv is simulated clustered data: 100 clusters of 4
# observations of a nominal response with 3 categories, with a random
# effect per cluster, so that the observations of a cluster are associated.
# It is stored so the reference values do not depend on an RNG.
# The probabilities are the fitted values of nomLORgee at its coefficients,
# which test_gee.py passes to NominalGEE.predict, so the comparison does not
# depend on where the estimation stops. nomLORgee and NominalGEE both use
# the largest category as the reference, and the same order of the
# coefficients. The offset is added to the logits of all categories except
# the largest, as in NominalGEE.
library(multgee)
set.seed(20261212)
n_clust <- 100
n_obs <- 4
id <- rep(seq_len(n_clust), each = n_obs)
x <- round(rnorm(n_clust * n_obs), 6)
off <- round(0.3 * cos(seq_along(x)), 6)
u <- matrix(rnorm(2 * n_clust), n_clust, 2)
eta <- cbind(0.3 + 0.8 * x + u[id, 1], -0.4 - 0.6 * x + u[id, 2], 0)
prob <- exp(eta) / rowSums(exp(eta))
y <- apply(prob, 1, function(p) sample(1:3, 1, prob = p))
d <- data.frame(id = id, time = rep(seq_len(n_obs), n_clust), x = x,
                off = off, y = y)
write.csv(d, "gee_nominal_multgee.csv", row.names = FALSE, quote = FALSE)

d$y <- factor(d$y)
fmt <- function(v) sprintf("%.15e", v)
coefs <- NULL
probs <- NULL
for (lorstr in c("time.exch", "RC")) {
  for (offset in c(FALSE, TRUE)) {
    fml <- if (offset) y ~ x + offset(off) else y ~ x
    fit <- nomLORgee(fml, data = d, id = id, repeated = time, LORstr = lorstr)
    key <- paste0(lorstr, if (offset) "_offset" else "")
    coefs <- rbind(coefs, c(key, fmt(coef(fit))))
    probs <- rbind(probs, cbind(key, 0:9, matrix(fmt(fit$fitted.values[1:10, ]), 10)))
  }
}
colnames(coefs) <- c("fit", "beta10", "x1", "beta20", "x2")
colnames(probs) <- c("fit", "row", "p1", "p2", "p3")
write.csv(coefs, "gee_nominal_multgee_coef.csv", row.names = FALSE,
          quote = FALSE)
write.csv(probs, "gee_nominal_multgee_probs.csv", row.names = FALSE,
          quote = FALSE)
