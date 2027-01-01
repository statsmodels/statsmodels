# Reference values for GLMGam, LogitGam and the k-fold cross-validation from
# R mgcv.
#
# R 4.6.2, mgcv 1.9.4. Run from this directory:
#   Rscript generate_results_gam_mgcv.R
# writes results_gam_mgcv.csv with the columns case, stat, index, value.
#
# The B-spline bases have the knots of BSplines(x, df=[12, 10], degree=[3, 3],
# constraints="center", include_intercept=True). mgcv minimizes
# deviance + sp * b'Sb and statsmodels deviance / 2 + alpha * b'Sb, so that
# sp = 2 * alpha. scalePenalty=FALSE keeps mgcv from rescaling S.
suppressMessages(library(mgcv))
ctrl <- gam.control(scalePenalty = FALSE, epsilon = 1e-13, mgcv.tol = 1e-13,
                    maxit = 500, scale.est = "pearson",
                    newton = list(conv.tol = 1e-11, maxNstep = 5, maxSstep = 2,
                                  maxHalf = 30, use.svd = FALSE))

d <- read.csv("autos.csv")
d <- d[complete.cases(d[, c("city_mpg", "fuel", "drive", "weight", "hp")]), ]
n <- nrow(d)
d$high <- as.numeric(d$hw_mpg > 30)
d$w <- rep_len(1:3, n)
d$off <- log(d$wb / 100)

bs_knots <- function(x, k) {
  inner <- quantile(x, seq(0, 1, length.out = k - 2))[2:(k - 3)]
  c(rep(min(x), 4), unname(inner), rep(max(x), 4))
}
kn <- list(weight = bs_knots(d$weight, 12), hp = bs_knots(d$hp, 10))
smooths <- 's(weight, bs = "bs", k = 12) + s(hp, bs = "bs", k = 10)'

out <- list()
add <- function(case, stat, value) {
  value <- unname(as.numeric(value))
  out[[length(out) + 1]] <<- data.frame(
    case, stat, index = seq_along(value) - 1, value)
}

fit <- function(lhs, linear, family, alpha, data = d, ...) {
  args <- list(as.formula(paste(lhs, "~", linear, smooths)), family = family,
               data = data, knots = kn, sp = 2 * alpha, control = ctrl, ...)
  do.call(gam, args)
}

save_fit <- function(case, m, rows = 1:5) {
  lp <- predict(m, type = "lpmatrix")
  add(case, "params", coef(m))
  add(case, "bse", sqrt(diag(m$Vp)))
  add(case, "edf", m$edf)
  # linear predictor, without offset, of the first 5 distinct rows
  add(case, "linpred", (lp %*% coef(m))[rows])
  add(case, "linpred_se", sqrt(rowSums((lp %*% m$Vp) * lp))[rows])
  add(case, "scale", m$sig2)
  add(case, "deviance", deviance(m))
  add(case, "aic", AIC(m))
  add(case, "bic", BIC(m))
  add(case, "nobs", nobs(m))
  add(case, "scale_estimated", m$scale.estimated)
  # HC0 sandwich, sandwich = TRUE has the factor n / (n - edf)
  vs <- try(vcov(m, sandwich = TRUE, freq = TRUE), silent = TRUE)
  if (!inherits(vs, "try-error")) {
    add(case, "bse_hc0", sqrt(diag(vs) * (1 - sum(m$edf) / nobs(m))))
  }
  add(case, "gcv", nobs(m) * deviance(m) / (nobs(m) - sum(m$edf))^2)
  add(case, "cv", mean((residuals(m, "pearson") / (1 - m$hat))^2))
  add(case, "hat", m$hat[1:5])
  s <- summary(m)
  tm <- predict(m, type = "terms", se.fit = TRUE)
  for (i in 1:2) {
    sm <- m$smooth[[i]]
    idx <- sm$first.para:sm$last.para
    lab <- sm$label
    # the smooth term test of summary.gam: edf, reference df, statistic (F
    # is divided by the reference df), p-value
    add(case, paste0("s_table", i - 1), s$s.table[i, ])
    # the same Wald statistic with the full rank of the term
    wald <- drop(coef(m)[idx] %*% solve(m$Vp[idx, idx], coef(m)[idx]))
    add(case, paste0("wald", i - 1), wald)
    if (!case %in% c("gaussian", "poisson", "binomial")) next
    add(case, paste0("term", i - 1), tm$fit[1:5, lab])
    add(case, paste0("term_se", i - 1), tm$se.fit[1:5, lab])
    # with the intercept: predict() with the other columns set to zero
    x <- lp
    x[, -c(1, idx)] <- 0
    add(case, paste0("term_const", i - 1), (x %*% coef(m))[1:5])
    add(case, paste0("term_const_se", i - 1),
        sqrt(rowSums((x %*% m$Vp) * x))[1:5])
  }
}

# fits at given smoothing parameters
a1 <- c(1e6, 1e4)
lin <- "fuel + drive +"
save_fit("gaussian", fit("city_mpg", lin, gaussian(), c(1e5, 1e4)))
save_fit("poisson", fit("city_mpg", lin, poisson(), a1 * 100))
save_fit("binomial", fit("high", "", binomial(), a1))
save_fit("binomial_counts",
         fit("cbind(city_mpg, 60 - city_mpg)", lin, binomial(), a1 * 100))
save_fit("gamma_log", fit("city_mpg", lin, Gamma("log"), a1 * 1000))
save_fit("gamma_inverse", fit("city_mpg", lin, Gamma(), a1 * 1e5))
ctrl$scale.est <- "deviance"
m <- fit("city_mpg", lin, Gamma(), a1 * 1e5)
add("gamma_inverse", "scale_dev", m$sig2)
add("gamma_inverse", "bse_dev", sqrt(diag(m$Vp)))
ctrl$scale.est <- "pearson"
save_fit("inverse_gaussian_log",
         fit("city_mpg", lin, inverse.gaussian("log"), a1 * 100))
save_fit("negbin", fit("city_mpg", lin, negbin(10), a1 * 100))
save_fit("tweedie", fit("city_mpg", lin, Tweedie(1.5, "log"), a1 * 100))
save_fit("gaussian_var_weights",
         fit("city_mpg", lin, gaussian(), c(1e5, 1e4), weights = d$w))
save_fit("poisson_offset",
         fit("city_mpg", lin, poisson(), a1 * 100, offset = d$off))
k_rep <- rep(seq_len(n), d$w)
dr <- d[k_rep, ]  # frequency weights
save_fit("gaussian_freq_weights",
         fit("city_mpg", lin, gaussian(), c(1e5, 1e4), data = dr), match(1:5, k_rep))
save_fit("poisson_freq_weights",
         fit("city_mpg", lin, poisson(), a1 * 100, data = dr), match(1:5, k_rep))

# LogitGam: no intercept and no constraint on the basis
sms <- lapply(list(s(hp, bs = "bs", k = 10)), function(x)
  smoothCon(x, data = d, knots = kn, absorb.cons = FALSE,
            scale.penalty = FALSE)[[1]])
xb <- sms[[1]]$X
m <- gam(high ~ xb - 1, family = binomial(), data = d, control = ctrl,
         paraPen = list(xb = list(sms[[1]]$S[[1]], sp = 2 * 1e3)))
add("logitgam", "params", coef(m))
add("logitgam", "bse", sqrt(diag(m$Vp)))
add("logitgam", "llf", sum(dbinom(d$high, 1, fitted(m), log = TRUE)))
add("logitgam", "fitted", fitted(m)[1:5])

# Penalty selection with one smooth term: minimum over log(alpha) of the
# criterion.
crit <- list(
  aic = AIC, bic = BIC,
  gcv = function(m) nobs(m) * deviance(m) / (nobs(m) - sum(m$edf))^2,
  cv = function(m) mean((residuals(m, "pearson") / (1 - m$hat))^2))
grid <- seq(4, 24, by = 0.5)
for (fam in c("gaussian", "poisson")) {
  family <- if (fam == "gaussian") gaussian() else poisson()
  shift <- if (fam == "gaussian") 0 else 5
  f1 <- function(la) gam(price ~ s(hp, bs = "bs", k = 10), family = family,
                         data = dp, knots = kn, sp = 2 * exp(la),
                         control = ctrl)
  dp <- d[!is.na(d$price), ]
  dp$price <- round(dp$price / 1000)
  for (cr in names(crit)) {
    # the minimum is at an infinite penalty
    if (fam == "gaussian" && cr == "bic") next
    val <- sapply(grid - 4 + shift, function(la) crit[[cr]](f1(la)))
    i <- which.min(val)
    local_min <- sum(diff(sign(diff(val))) > 0)
    cat(fam, cr, "grid minimum", i, "of", length(grid), "local minima",
        local_min, "\n")
    o <- optimize(function(la) crit[[cr]](f1(la)),
                  (grid - 4 + shift)[c(max(i - 1, 1), min(i + 1, length(grid)))],
                  tol = 1e-9)
    add(paste0("select_", fam), cr, c(exp(o$minimum), o$objective))
  }
  # the optimizer of mgcv for GCV
  m <- gam(price ~ s(hp, bs = "bs", k = 10), family = family, data = dp,
           knots = kn, control = ctrl, method = "GCV.Cp", scale = -1)
  add(paste0("select_", fam), "gcv_mgcv", m$sp / 2)
}

# k-fold cross-validation, refitting on contiguous folds, and
# cost = sqrt(sum(resid^2)) / n of each left out fold
fold <- rep(0:3, lengths(split(0:(n - 1), (0:(n - 1)) %/% ceiling(n / 4))))
for (fam in c("gaussian", "poisson")) {
  family <- if (fam == "gaussian") gaussian() else poisson("log")
  scale_a <- if (fam == "gaussian") 1 else 1000
  err <- NULL
  for (aw in c(1e5, 1e7)) for (ah in c(1e2, 1e4, 1e6)) {
    cost <- sapply(0:3, function(k) {
      m <- fit("city_mpg", lin, family, c(aw, ah) * scale_a,
               data = d[fold != k, ])
      test <- d[fold == k, ]
      r <- test$city_mpg - predict(m, test, type = "response")
      sqrt(sum(r^2)) / nrow(test)
    })
    err <- rbind(err, c(mean(cost), sqrt(mean((cost - mean(cost))^2))))
  }
  add(paste0("kfold_", fam), "cv_error", err[, 1])
  add(paste0("kfold_", fam), "cv_std", err[, 2])
}

out <- do.call(rbind, out)
out$value <- sprintf("%.15g", out$value)
write.csv(out, "results_gam_mgcv.csv", row.names = FALSE, quote = FALSE)
