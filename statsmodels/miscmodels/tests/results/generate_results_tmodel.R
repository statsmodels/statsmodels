# Reference values for TLinearModel with estimated and with fixed df.
#
# R 4.6.2, hett 0.3.3, glmmTMB 1.1.14. Run: Rscript generate_results_tmodel.R
# The printed values are in test_tmodel.py. The data, mm in hett, are the
# arrays in test_tmodel.py.
#
# tlm has standard errors from the expected information, glmmTMB from the
# observed information (automatic differentiation) of log(scale) and log(df).
suppressMessages({library(hett); library(glmmTMB)})
data(mm, package = "hett")
prt <- function(name, x) {
  cat(name, sprintf("%.12g", as.numeric(x)), "\n")
}

for (df in c(NA, 3)) {
  cat("--- fix_df", df, "\n")
  est <- is.na(df)
  start <- list(psi = log(3))
  map <- if (est) list() else list(psi = factor(NA))
  m <- glmmTMB(m.marietta ~ CRSP, data = mm, family = t_family(),
               start = start, map = map,
               control = glmmTMBControl(optCtrl = list(
                 rel.tol = 1e-15, x.tol = 1e-12, eval.max = 1e4,
                 iter.max = 1e4)))
  par <- m$fit$par
  h <- m$obj$he(par)
  # one Newton step to remove the remaining optimization error
  par <- par - solve(h, drop(m$obj$gr(par)))
  h <- m$obj$he(par)
  se <- sqrt(diag(solve(h)))
  trans <- names(par) != "beta"
  # delta method for log(scale), log(df), exact at the maximum
  prt(paste(names(par), collapse = " "), ifelse(trans, exp(par), par))
  prt("bse (observed information)", ifelse(trans, exp(par), 1) * se)
  prt("llf", -m$obj$fn(par))

  f <- tlm(m.marietta ~ CRSP, data = mm, start = list(dof = 3), estDof = est,
           control = tlm.control(epsilon = 1e-13, maxit = 1000))
  s <- summary(f)
  prt("tlm coef", coef(f$loc.fit))
  prt("tlm bse (expected information)", s$loc.summary$coefficients[, 2])
  prt("tlm scale", sqrt(f$scale.fit$fitted.values[1]))
  prt("tlm bse log scale**2", s$scale.summary$coefficients[, 2])
  prt("tlm dof, dofse", c(f$dof, f$dofse))
  prt("tlm llf", f$logLik)
}
