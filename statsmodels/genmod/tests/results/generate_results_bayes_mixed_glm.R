# Reference values for BinomialBayesMixedGLM and PoissonBayesMixedGLM in
# test_bayes_mixed_glm.py.
# R 4.6.2, rstan 2.32.7, numDeriv 2016.8-1.1. rstan also needs the package BH.
# Run in this directory:  Rscript generate_results_bayes_mixed_glm.R
# It reads gee_small_sample.csv and writes bayes_mixed_glm_rstan.csv.
# The parameters are the fixed effects, the log standard deviations of the two
# variance components and the random effects. The priors are on these, so that
# there is no Jacobian and the log density is that of statsmodels.
# The prior standard deviation of the log standard deviations is 0.2. With a
# wide prior the joint mode has random effects near zero (each group adds
# -log(sd) to the log density).
# - map: rstan::optimizing, the joint mode, and the standard errors from the
#   inverse of its negative Hessian (Laplace approximation).
# - vb: rstan::vb(algorithm = "meanfield"), which has the same Gaussian mean
#   field family. It is a stochastic optimizer: the values are the average of
#   n_vb runs, with the simulation standard error of the average.
suppressMessages(library(rstan))
code <- "
data {
  int n; int p; int q; int k;
  array[n] int y; matrix[n, p] X; matrix[n, q] Z; array[q] int ident;
  int poisson; real vcp_p; real fe_p;
}
parameters { vector[p] fe; vector[k] vcp; vector[q] vc; }
model {
  fe ~ normal(0, fe_p);
  vcp ~ normal(0, vcp_p);
  vc ~ normal(0, exp(vcp[ident]));
  if (poisson) y ~ poisson_log(X * fe + Z * vc);
  else y ~ bernoulli_logit(X * fe + Z * vc);
}"
dat <- read.csv("gee_small_sample.csv")
id <- factor(dat$id)
X <- cbind(1, dat$x1, dat$x2)
dummies <- model.matrix(~ 0 + id)
Z <- unname(cbind(dummies, dummies * dat$x1))
ident <- rep(1:2, each = nlevels(id))
model <- stan_model(model_code = code)
fmt <- function(v) sprintf("%.12e", v)
out <- NULL
n_vb <- 10
for (y in c("y_bin", "y_pois")) {
  data <- list(n = nrow(dat), p = 3, q = ncol(Z), k = 2, y = dat[[y]], X = X,
               Z = Z, ident = ident, poisson = as.integer(y == "y_pois"),
               vcp_p = 0.2, fe_p = 2)
  # The optimizer stops at a relative precision of about 1e-5; Newton steps
  # with the gradient of Stan take it to the mode.
  fit <- optimizing(model, data = data, hessian = TRUE, init = 0, seed = 1)
  stopifnot(fit$return_code == 0)
  capture.output(inst <- suppressWarnings(sampling(model, data = data,
                                                   chains = 1, iter = 2)))
  par <- fit$par
  grad <- function(v) as.vector(grad_log_prob(inst, v))
  hess <- function(v) {
    h <- numDeriv::jacobian(grad, v)
    (h + t(h)) / 2
  }
  for (it in 1:5) par <- par - solve(hess(par), grad(par))
  stopifnot(max(abs(grad(par))) < 1e-10)
  se <- sqrt(diag(solve(-hess(par))))
  est <- replicate(n_vb, {
    v <- NULL
    capture.output(v <- suppressWarnings(vb(model, data = data, init = 0,
      algorithm = "meanfield", iter = 20000, grad_samples = 20,
      elbo_samples = 500, tol_rel_obj = 1e-4, output_samples = 20000,
      importance_resampling = FALSE)))
    m <- as.matrix(v)[, seq_len(5 + ncol(Z))]
    cbind(colMeans(m), apply(m, 2, sd))
  })
  avg <- apply(est, 1:2, mean)
  err <- apply(est, 1:2, sd) / sqrt(n_vb)
  out <- rbind(out, data.frame(endog = y, name = names(fit$par),
    map = fmt(par), map_se = fmt(se), vb_mean = fmt(avg[, 1]),
    vb_sd = fmt(avg[, 2]), vb_mean_err = fmt(err[, 1]), vb_sd_err = fmt(err[, 2])))
}
write.csv(out, "bayes_mixed_glm_rstan.csv", row.names = FALSE, quote = FALSE)
