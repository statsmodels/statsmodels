# Reference values for GEE working correlations, covariances, tests and
# diagnostics in test_gee.py and test_cov_struct.py.
# R 4.6.2, gee 4.13-30, geepack 1.3.13, glmtoolbox 0.1.12, mmmgee 1.20,
# geeCRT 1.1.5, PGEE 1.5, emmeans 2.0.5. glmtoolbox was installed without its
# imports from Rfast, which its GEE functions do not use.
# Run in this directory:  Rscript generate_results_gee.R
# It reads gee_fg_mbn.csv, gee_small_sample.csv, gee_nested_linear_1.csv and
# writes gee_r_reference.csv with the columns case, stat, value (the elements
# of a statistic in order, matrices by row).
suppressMessages({
  library(gee); library(geepack); library(glmtoolbox); library(mmmgee)
  library(geeCRT); library(PGEE); library(emmeans)
})

rows <- list()
put <- function(case, ...) {
  stats <- list(...)
  for (s in names(stats)) {
    v <- stats[[s]]
    if (is.matrix(v)) v <- t(v)
    rows[[length(rows) + 1]] <<- data.frame(case = case, stat = s,
                                            value = sprintf("%.15e", as.vector(v)))
  }
}
se <- function(v) sqrt(diag(as.matrix(v)))
quiet <- function(expr) {
  capture.output(out <- suppressWarnings(suppressMessages(expr)))
  out
}

# equal: 12 clusters of 4. unequal: 15 clusters of 2 to 6. three: those of
# the latter with at least 3 observations, as gee needs more than Mv.
equal <- subset(read.csv("gee_fg_mbn.csv"), id <= 12)
unequal <- read.csv("gee_small_sample.csv")
three <- unequal[ave(unequal$id, unequal$id, FUN = length) > 2, ]
frames <- list(equal = equal, unequal = unequal, three = three)
# positive responses for the gamma and inverse Gaussian families
for (k in names(frames)) {
  frames[[k]]$y_pos <- exp(frames[[k]]$y_gauss / 2)
  frames[[k]]$pos <- ave(frames[[k]]$id, frames[[k]]$id, FUN = seq_along)
}
fams <- list(gauss = gaussian(), pois = poisson(), bin = binomial())
form <- function(y) as.formula(paste0("y_", y, " ~ x1 + x2"))

fit_gee <- function(y, d, corstr, R = NULL, Mv = 1, fixed = y != "gauss") {
  quiet(gee(form(y), id = id, data = d, family = fams[[y]], corstr = corstr,
            R = R, Mv = Mv, tol = 1e-13, maxiter = 1000, scale.fix = fixed,
            scale.value = 1))
}
put_gee <- function(case, fit, ...) {
  put(case, params = coef(fit), robust = se(fit$robust.variance),
      naive = se(fit$naive.variance), ...)
}

# 1. Structures of R gee. gee estimates the correlation with an estimated
# scale also when the scale is fixed at 1 for the standard errors.
specs <- list(c("exchangeable", 1), c("AR-M", 1), c("stat_M_dep", 2))
for (s in specs) for (dn in c("equal", "unequal", "three")) for (y in names(fams)) {
  if ((s[1] == "stat_M_dep") != (dn == "three") && dn != "equal") next
  Mv <- as.integer(s[2])
  fit <- fit_gee(y, frames[[dn]], s[1], Mv = Mv)
  x2 <- fit_gee(y, frames[[dn]], s[1], Mv = Mv, fixed = FALSE)
  put_gee(paste(s[1], dn, y, sep = "/"), fit, scale = x2$scale,
          naive_x2 = se(x2$naive.variance),
          corr = fit$working.correlation[1, 1 + seq_len(Mv)])
}

# 2. A given correlation matrix without any pattern
R6 <- crossprod(matrix(c(2, 1, .5, 0, 1, .3, 0, 2, 1, 1, 0, .2, 0, 0, 2, 1, .5, 1,
                         0, 0, 0, 2, 1, -1, 0, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 2), 6))
R6 <- cov2cor(R6)
put("matrix", corr = R6)
for (dn in c("equal", "unequal")) for (y in names(fams)) {
  m <- max(table(frames[[dn]]$id))
  put_gee(paste("fixed", dn, y, sep = "/"),
          fit_gee(y, frames[[dn]], "fixed", R = R6[1:m, 1:m]))
}

# 3. exchangeable correlation held at 0 and 0.5, for sensitivity_params
for (rho in c(0, 0.5)) {
  R <- matrix(rho, 6, 6); diag(R) <- 1
  put_gee(paste0("hold/", rho), fit_gee("gauss", unequal, "fixed", R = R))
}

# 4. Unstructured. statsmodels scales the residual cross products of each
# pair of times by the mean squares of the two times, the correlation matrix
# cov2cor(E'E), and gee by a common scale. No package has the former, so the
# estimate is iterated here: gee at a fixed R, and R from its residuals.
for (y in names(fams)) {
  R <- diag(4)
  for (it in 1:500) {
    fit <- fit_gee(y, equal, "fixed", R = R)
    res <- (fit$y - fit$fitted.values) / sqrt(fams[[y]]$variance(fit$fitted.values))
    new <- cov2cor(crossprod(matrix(res, ncol = 4, byrow = TRUE)))
    if (max(abs(new - R)) < 1e-14) break
    R <- new
  }
  stopifnot(it < 500)
  put_gee(paste0("unstructured/equal/", y), fit, corr = R)
}

# 5. Irregular integer times. glmtoolbox takes the correlation matrix over
# all times and the time of each observation (waves). The dependence is
# iterated: for the autoregressive structure weighted nonlinear least squares
# (nls) of each residual on all earlier ones, with the weights of Rosner and
# Munoz (1988) (1 - rho^2) / (1 - rho^(2 d)); for the stationary structure the
# mean over the clusters of their mean product at each lag, divided by the
# mean square of all residuals.
irregular <- frames$three
irregular$time <- with(irregular, pos + (pos > 2) + (pos > 3) * (id %% 2))
tmax <- max(irregular$time)
fit_corr <- function(y, d, R, family = fams[[y]]) {
  quiet(glmgee(form(y), id = id, waves = time, data = d, family = family,
               corstr = "User-defined", corr = R, toler = 1e-14, maxit = 1000,
               scale.fix = y != "gauss", scale.value = 1))
}
pairs_of <- function(d, res) {
  do.call(rbind, lapply(split(data.frame(res, time = d$time, id = d$id), d$id),
    function(b) {
      ij <- which(lower.tri(diag(nrow(b))), arr.ind = TRUE)
      data.frame(id = b$id[1], late = b$res[ij[, 1]], early = b$res[ij[, 2]],
                 lag = b$time[ij[, 1]] - b$time[ij[, 2]])
    }))
}
lags <- abs(outer(seq_len(tmax), seq_len(tmax), "-"))
estimators <- list(
  ar = function(pr, res, rho) {
    w <- if (is.null(rho)) rep(1, nrow(pr)) else
      (1 - rho^2) / (1 - rho^(2 * pr$lag))
    coef(nls(late ~ r^lag * early, data = pr, weights = w,
             start = list(r = if (is.null(rho)) 0.3 else rho),
             control = nls.control(maxiter = 500, tol = 1e-9,
                                   scaleOffset = 1)))[[1]]
  },
  stationary = function(pr, res, rho) {
    sapply(1:2, function(l) mean(sapply(split(pr, pr$id), function(b) {
      mean((b$late * b$early)[b$lag == l])
    }), na.rm = TRUE)) / mean(res^2)
  })
corr_of <- list(ar = function(a) a^lags,
                stationary = function(a) matrix(c(1, a, rep(0, tmax))[lags + 1], tmax))
for (kind in names(estimators)) for (y in c("gauss", "pois")) {
  a <- NULL
  R <- diag(tmax)
  for (it in 1:500) {
    fit <- fit_corr(y, irregular, R)
    mu <- as.vector(fit$fitted.values)
    res <- (as.vector(fit$y) - mu) / sqrt(fams[[y]]$variance(mu))
    new <- estimators[[kind]](pairs_of(irregular, res), res, a)
    if (!is.null(a) && max(abs(new - a)) < 1e-9) break
    a <- new
    R <- corr_of[[kind]](a)
  }
  stopifnot(it < 500)
  put(paste("irregular", kind, y, sep = "/"), params = coef(fit),
      robust = se(vcov(fit)), naive = se(vcov(fit, type = "model")), corr = a)
}

# 6. Two levels of nesting: 5 and 2 or 3 rows in clusters of 10. geese with
# one correlation for the pairs that share 0, 1 and 2 levels. The scale is
# held at SSR / (n - p), which statsmodels uses, and iterated; geese itself
# divides by n. geepack 1.3.13 ignores scale.value and holds the scale at gm.
nested <- read.csv("gee_nested_linear_1.csv", header = FALSE)
names(nested) <- c("id", "y", "x1", "x2", "x3")
lev1 <- rep(0:1, each = 5)
lev2 <- c(0, 0, 1, 1, 1, 2, 2, 3, 3, 3)
ij <- which(lower.tri(diag(10)), arr.ind = TRUE)
shared <- (lev1[ij[, 1]] == lev1[ij[, 2]]) + (lev2[ij[, 1]] == lev2[ij[, 2]])
zcor <- outer(shared, 0:2, "==") * 1
zcor <- zcor[rep(seq_len(45), 200), ]
phi <- 1
for (it in 1:200) {
  fit <- geese(y ~ x1 + x2 + x3, id = id, data = nested, corstr = "userdefined",
               zcor = zcor, scale.fix = TRUE, gm = phi,
               control = geese.control(epsilon = 1e-13, maxit = 200))
  res <- nested$y - model.matrix(~ x1 + x2 + x3, nested) %*% fit$beta
  new <- sum(res^2) / (nrow(nested) - 4)
  if (abs(new - phi) < 1e-13) break
  phi <- new
}
stopifnot(it < 200)
put("nested", params = fit$beta, robust = se(fit$vbeta),
    naive = se(fit$vbeta.naiv), corr = fit$alpha, scale = phi)

# 7. glmtoolbox: more families, cluster weights, small-sample covariance of
# Mancl and DeRouen, influence, CIC and quasi-likelihood, predictions.
tight <- function(formula, d, family, corstr, ...) {
  quiet(glmgee(formula, id = id, data = d, family = family, corstr = corstr,
               toler = 1e-14, maxit = 2000, ...))
}
# CIC at scale 1. glmgee divides by its scale estimate also with scale.fix, and
# keeps that estimate only without.
cic1 <- function(formula, d, family, corstr) {
  fit <- tight(formula, d, family, corstr)
  fit$CIC * fit$phi
}
more <- list(gamma = Gamma("log"), invgauss = inverse.gaussian("log"),
             negbin = MASS::negative.binomial(2))
for (cs in c("Exchangeable", "AR-M-dependent")) for (f in names(more)) {
  y <- if (f == "negbin") "pois" else "pos"
  fit <- tight(form(y), frames$equal, more[[f]], cs, scale.fix = f == "negbin")
  put(paste("family", tolower(cs), f, sep = "/"), params = coef(fit),
      robust = se(vcov(fit)), naive = se(vcov(fit, type = "model")),
      corr = fit$corr[1, 2], md = se(vcov(fit, type = "bias-corrected")),
      cic = cic1(form(y), frames$equal, more[[f]], cs),
      ql = fit$logLik * fit$phi)
}
cw <- 0.5 + (frames$equal$id %% 4) / 2
for (y in names(fams)) {
  fit <- quiet(glmgee(form(y), id = id, data = cbind(frames$equal, cw = cw),
                      family = fams[[y]], corstr = "Exchangeable",
                      weights = cw, toler = 1e-14, maxit = 2000))
  put(paste0("weighted/", y), params = coef(fit), robust = se(vcov(fit)),
      corr = fit$corr[1, 2])
}
new <- data.frame(x1 = c(-1, 0, 2), x2 = c(0.5, 0, -0.5))
for (cs in c("Exchangeable", "AR-M-dependent")) for (y in names(fams)) {
  # clusters of equal size, where the pooled lag 1 moment of glmtoolbox is
  # that of gee except for the count of parameters
  dn <- if (cs == "Exchangeable") "unequal" else "equal"
  fit <- tight(form(y), frames[[dn]], fams[[y]], cs, scale.fix = y != "gauss")
  small <- tight(as.formula(paste0("y_", y, " ~ x1")), frames[[dn]], fams[[y]], cs,
                 scale.fix = y != "gauss")
  pr <- predict(fit, newdata = new, type = "response", se.fit = TRUE)
  put(paste("glmgee", tolower(cs), y, sep = "/"), params = coef(fit),
      robust = se(vcov(fit)), corr = fit$corr[1, 2],
      md = se(vcov(fit, type = "bias-corrected")),
      d_params = unname(dfbeta(fit)),
      cooks = cooks.distance(fit, varest = "model"),
      leverage = leverage(fit), cic = cic1(form(y), frames[[dn]], fams[[y]], cs),
      ql = fit$logLik * fit$phi, ql_small = small$logLik * small$phi,
      pred = pr[, 1], pred_se = pr[, 2])
}

# 8. Generalized score tests. anova.glmgee uses the correlation of the null
# model, as statsmodels does. The offset version tests x1 + x2 = 0.2 and
# x2 = 0.1, that is x1 = x2 = 0.1. mmmgee takes the linear hypothesis itself;
# it uses the parameter count of the full model in the correlation of the
# null fit, so it is compared for independence only.
for (cs in c("Independence", "Exchangeable")) for (dn in c("equal", "unequal")) {
  for (y in names(fams)) {
    d <- frames[[dn]]
    d$off <- 0.1 * d$x1 + 0.1 * d$x2
    f <- function(rhs) tight(as.formula(paste0("y_", y, " ~ ", rhs)), d,
                             fams[[y]], cs, scale.fix = y != "gauss")
    t1 <- anova(f("x1"), f("x1 + x2"), test = "score", verbose = FALSE)
    t2 <- anova(f("1"), f("x1 + x2"), test = "score", verbose = FALSE)
    t3 <- anova(f("1 + offset(off)"), f("x1 + x2 + offset(off)"), test = "score",
                verbose = FALSE)
    case <- paste("score", tolower(cs), dn, y, sep = "/")
    put(case, one = t1[1, ], two = t2[1, ], linear = t3[1, ])
    if (cs == "Independence") {
      full <- geem2(form(y), id = id, data = d, family = fams[[y]],
                    tol = 1e-13, maxit = 500, scale.fix = y != "gauss")
      mm <- mmmgee.test(full, L = rbind(c(0, 1, 1), c(0, 0, 1)), r = c(0.2, 0.1),
                        statistic = "score", type = "quadratic", tol = 1e-13,
                        maxit = 500)
      put(case, mmmgee = unlist(mm$test$global))
    }
  }
}

# 9. geeCRT: covariances of Kauermann-Carroll (BC1), Mancl-DeRouen (BC2) and
# Fay-Graubard (BC3) with an exchangeable correlation, and the correlation by
# matrix-adjusted estimating equations (MAEE, alpadj = TRUE). makevone = FALSE
# because geeCRT 1.1.5 stops with its default; all pairs have the same weight
# either way. geeCRT takes the pairs j < k of a cluster in one order and
# statsmodels the mean of both, so MAEE uses data in which each cluster also
# occurs with its rows reversed, where the two are the same.
crt <- function(y, d, alpadj) {
  n <- as.vector(table(d$id))
  quiet(geemaee(y = d[[paste0("y_", y)]], X = cbind(1, d$x1, d$x2), id = d$id,
                Z = matrix(1, sum(choose(n, 2)), 1),
                family = c(gauss = "continuous", bin = "binomial")[[y]],
                maxiter = 2000, epsilon = 1e-13, alpadj = alpadj,
                printrange = FALSE, makevone = FALSE))
}
for (y in c("gauss", "bin")) {
  fit <- crt(y, unequal, FALSE)
  put(paste0("geecrt/", y), params = fit$beta, corr = fit$alpha,
      kc = se(fit$BC1)[1:3], md = se(fit$BC2)[1:3], fg = se(fit$BC3)[1:3])
}
reversed <- unequal[order(unequal$id, -seq_len(nrow(unequal))), ]
reversed$id <- reversed$id + 100
fit <- crt("gauss", rbind(unequal, reversed), TRUE)
put("maee", params = fit$beta, corr = fit$alpha, robust = se(fit$BC0)[1:3])

# 10. Penalized GEE with the SCAD penalty at a given correlation. PGEE needs
# clusters of equal size for it.
for (y in names(fams)) for (rho in c(0, 0.3)) {
  R <- matrix(rho, 4, 4); diag(R) <- 1
  start <- coef(glm(form(y), data = equal, family = fams[[y]]))
  fit <- quiet(PGEE(form(y), id = id, data = equal, family = fams[[y]],
                    corstr = "fixed", R = R, beta_int = as.vector(start),
                    lambda = 0.1, eps = 1e-6, maxiter = 5000, tol = 1e-14))
  put(paste("pgee", y, rho, sep = "/"), params = coef(fit),
      robust = se(fit$robust.variance))
}

# 11. QIC of geepack. It has the quasi-likelihood at scale 1, and the CIC with
# the information and the scale gamma of the independence fit, not of the fit.
# gamma is stored to undo that.
for (y in names(fams)) for (cs in c("independence", "exchangeable")) {
  q <- function(rhs) {
    fml <- as.formula(paste0("y_", y, " ~ ", rhs))
    fits <- lapply(c(cs, "independence"), function(corstr) {
      do.call(geeglm, list(fml, id = quote(id), data = equal,
        family = fams[[y]], corstr = corstr,
        control = geese.control(epsilon = 1e-13, maxit = 500)))
    })
    c(geepack::QIC(fits[[1]])[c("QICu", "Quasi Lik", "CIC")],
      fits[[2]]$geese$gamma, fits[[1]]$geese$alpha)
  }
  put(paste("qic", cs, y, sep = "/"), full = q("x1 + x2"), small = q("x1"))
}

# 12. Predicted means and intervals of emmeans from the gee fit
for (y in names(fams)) {
  fit <- fit_gee(y, unequal, "exchangeable")
  em <- summary(emmeans(fit, ~ x1, at = list(x1 = c(-1, 0, 2), x2 = 0.5),
                        type = "response", data = unequal))
  put(paste0("emmeans/", y), pred = em[[2]], pred_se = em$SE,
      ci = as.matrix(em[, 5:6]))
}

write.csv(do.call(rbind, rows), "gee_r_reference.csv", row.names = FALSE,
          quote = FALSE)
