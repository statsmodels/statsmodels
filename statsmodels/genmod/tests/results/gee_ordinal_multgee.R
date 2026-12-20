# Reference values for OrdinalGEE.predict in test_gee.py.
# R 4.6.2, multgee 1.9.0.
# gee_ordinal_multgee.csv is simulated clustered data: 100 clusters of 4
# observations of an ordinal response with 4 categories, with a random
# effect per cluster, so that the observations of a cluster are associated.
# It is stored so the reference values do not depend on an RNG.
# The probabilities are the fitted values of ordLORgee at its coefficients,
# which test_gee.py passes to OrdinalGEE.predict, so the comparison does not
# depend on where the estimation stops. ordLORgee models
# logit P(y <= j) = beta_j0 + x * beta + offset, and OrdinalGEE models
# logit P(y > j) = a_j + x * b + offset, so that a_j = -beta_j0, b = -beta,
# and the offset of OrdinalGEE is minus the offset of ordLORgee.
library(multgee)
set.seed(20261214)
n_clust <- 100
n_obs <- 4
id <- rep(seq_len(n_clust), each = n_obs)
x <- round(rnorm(n_clust * n_obs), 6)
off <- round(0.3 * cos(seq_along(x)), 6)
u <- rnorm(n_clust)
latent <- 0.8 * x + u[id] + rlogis(n_clust * n_obs)
y <- findInterval(latent, c(-1, 0.5, 1.5)) + 1
d <- data.frame(id = id, time = rep(seq_len(n_obs), n_clust), x = x,
                off = off, y = y)
write.csv(d, "gee_ordinal_multgee.csv", row.names = FALSE, quote = FALSE)

d$y <- ordered(d$y)
fmt <- function(v) sprintf("%.15e", v)
coefs <- NULL
probs <- NULL
for (lorstr in c("uniform", "time.exch")) {
  for (offset in c(FALSE, TRUE)) {
    fml <- if (offset) y ~ x + offset(off) else y ~ x
    fit <- ordLORgee(fml, data = d, id = id, repeated = time, LORstr = lorstr)
    key <- paste0(lorstr, if (offset) "_offset" else "")
    coefs <- rbind(coefs, c(key, fmt(coef(fit))))
    probs <- rbind(probs, cbind(key, 0:9, matrix(fmt(fit$fitted.values[1:10, ]), 10)))
  }
}
colnames(coefs) <- c("fit", "beta10", "beta20", "beta30", "x")
colnames(probs) <- c("fit", "row", "p1", "p2", "p3", "p4")
write.csv(coefs, "gee_ordinal_multgee_coef.csv", row.names = FALSE,
          quote = FALSE)
write.csv(probs, "gee_ordinal_multgee_probs.csv", row.names = FALSE,
          quote = FALSE)
