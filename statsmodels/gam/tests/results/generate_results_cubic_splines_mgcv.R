# GAMs with the cubic spline basis of Wood (2006), Generalized Additive Models,
# section 3.2.1, fitted by mgcv with fixed smoothing parameters. The basis is not
# one of the bases of mgcv, so it is passed as parametric term with paraPen.
#
# Used in tests/test_gam.py. Run from this directory:
# Rscript generate_results_cubic_splines_mgcv.R
library(mgcv)
rk <- function(x, z) {
  ((z - 0.5)^2 - 1 / 12) * ((x - 0.5)^2 - 1 / 12) / 4 -
    ((abs(x - z) - 0.5)^4 - (abs(x - z) - 0.5)^2 / 2 + 7 / 240) / 24
}
# x and the cubic spline at each knot, without the constant. The columns have
# mean zero, which only changes the constant of the model.
basis <- function(x, knots) {
  x <- (x - min(x)) / (max(x) - min(x))
  scale(cbind(x, outer(x, knots, rk)), center = TRUE, scale = FALSE)
}
penalty <- function(knots) {
  k <- length(knots) + 1
  s <- matrix(0, k, k)
  s[-1, -1] <- outer(knots, knots, rk)
  s
}
# df - 2 equally spaced knots, CubicSplines does not use the last one
get_knots <- function(df) head(seq(0, 1, length.out = df - 2), -1)

autos <- na.omit(read.csv("autos.csv")[, c("city_mpg", "weight", "hp")])
k1 <- get_knots(10)
k2 <- get_knots(8)
x1 <- basis(autos$weight, k1)
x2 <- basis(autos$hp, k2)
out <- data.frame(row = seq_len(nrow(autos)))
for (family in c("gaussian", "poisson")) {
  sp <- if (family == "gaussian") c(0.02, 0.5) else c(0.001, 0.02)
  m <- gam(city_mpg ~ x1 + x2, family = family, data = autos,
           paraPen = list(x1 = list(penalty(k1), sp = sp[1]),
                          x2 = list(penalty(k2), sp = sp[2])),
           control = gam.control(epsilon = 1e-13, maxit = 200))
  p <- predict(m, se.fit = TRUE)
  out[[paste0(family, "_linpred")]] <- sprintf("%.12g", p$fit)
  out[[paste0(family, "_se")]] <- sprintf("%.12g", p$se.fit)
  i1 <- grep("^x1", names(coef(m)))
  i2 <- grep("^x2", names(coef(m)))
  cat(family, "edf", sprintf("%.12g", c(sum(m$edf), sum(m$edf[i1]), sum(m$edf[i2]))),
      "scale", sprintf("%.12g", m$sig2), "deviance", sprintf("%.12g", deviance(m)), "\n")
}
write.csv(out[, -1], "results_cubic_splines_mgcv.csv", row.names = FALSE, quote = FALSE)
cat(R.version.string, "\nmgcv", format(packageVersion("mgcv")), "\n")
