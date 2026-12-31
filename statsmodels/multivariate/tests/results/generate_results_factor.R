# Reference values for Factor, FactorResults and rotate_factors, written to
# results_factor_r.json. Run from this directory:
#     Rscript generate_results_factor.R
# R 4.6.2 with psych 2.6.9, GPArotation 2026.8-2, lavaan 0.7-2 and
# jsonlite 2.1.0 (only for the output).
suppressMessages({
    library(psych)
    library(GPArotation)
    library(lavaan)
    library(jsonlite)
})

# ---------------------------------------------------------------------------
# Maximum likelihood: stats::factanal with a tight convergence criterion
ctl <- list(opt = list(factr = 10, pgtol = 0, maxit = 100000))
ml <- function(corr, k, ...) {
    f <- factanal(covmat = corr, factors = k, rotation = "none", control = ctl, ...)
    list(corr = unname(corr), n_factor = k, loadings = unname(unclass(f$loadings))[, ],
         uniqueness = unname(f$uniquenesses), discrepancy = unname(f$criteria[1]))
}
ability <- cov2cor(ability.cov$cov)
harman <- Harman74.cor$cov
ar1 <- function(p) 0.4^abs(outer(1:p, 1:p, "-"))
ml_fits <- list(
    ability = ml(ability, 2),
    harman = ml(harman, 4),
    ar1_2factor = ml(ar1(6), 2),
    # With the default start, factanal stays in the subspace of solutions that
    # are symmetric in the order of the variables, and stops at a saddle point.
    ar1_1factor_default = ml(ar1(4), 1),
    ar1_1factor = ml(ar1(4), 1, start = c(0.85, 0.6, 0.55, 0.82))
)

# ---------------------------------------------------------------------------
# Standard errors of the ML estimates: lavaan, with the unrotated loadings
# identified by diagonal L' diag(U)^-1 L, for the standardized solution
fit <- ml_fits$ability
load <- fit$loadings
uniq <- fit$uniqueness
p <- 6
v <- paste0("v", 1:p)
dimnames(ability) <- list(v, v)
loading <- function(f, lab, x) paste0(
    f, " =~ ", paste0("NA*", v, " + ", lab, 1:p, "*", v, " + start(",
                      sprintf("%.15f", x), ")*", v, collapse = " + "))
model <- paste(c(
    loading("f1", "a", load[, 1]), loading("f2", "b", load[, 2]),
    "f1 ~~ 1*f1", "f2 ~~ 1*f2", "f1 ~~ 0*f2",
    paste0(v, " ~~ u", 1:p, "*", v, " + start(", sprintf("%.15f", uniq), ")*", v),
    paste("0 ==", paste0("a", 1:p, "*b", 1:p, "/u", 1:p, collapse = " + "))),
    collapse = "\n")
se <- function(...) {
    # divisor n, not n - 1
    res <- lavaan(model, sample.cov = ability, sample.nobs = ability.cov$n.obs,
                  likelihood = "normal", sample.cov.rescale = FALSE,
                  information = "expected", ...)
    s <- standardizedSolution(res)
    list(implied = unname(unclass(lavInspect(res, "implied")$cov[v, v])),
         load = matrix(s$se[s$op == "=~"], p),
         uniq = s$se[s$op == "~~" & s$lhs %in% v])
}
# Unique errors with excess kurtosis: robust standard errors with the
# asymptotic covariance of the sample covariances, which is that of normal
# data plus kurt * U^2 for the variances
kurt <- c(1.5, -0.8, 2, 0, 3, -0.5)
sigma <- load %*% t(load) + diag(uniq)
d_inv <- lav_matrix_duplication_ginv(p)
gamma <- 2 * d_inv %*% (sigma %x% sigma) %*% t(d_inv)
idx <- lav_matrix_diagh_idx(p)
diag(gamma)[idx] <- diag(gamma)[idx] + kurt * uniq^2
normal <- se()
robust <- se(se = "robust.sem", NACOV = unname(gamma))
stderr_ml <- list(nobs = ability.cov$n.obs, implied = normal$implied,
                  load = normal$load, uniq = normal$uniq,
                  kurt = kurt, uniq_kurt = robust$uniq)

# ---------------------------------------------------------------------------
# Principal axis method and scores: the six numeric variables of mvreg.csv
y <- as.matrix(read.csv("mvreg.csv")[, 1:6])
f <- fa(y, nfactors = 2, fm = "pa", rotate = "none", SMC = TRUE,
        min.err = 1e-14, max.iter = 100000)
A <- unname(unclass(f$loadings))[, ]
pa <- list(loadings = A, communality = unname(f$communality),
           eigenvals = unname(f$values))

z <- scale(y)
eps <- 1e-12
sgn <- function(L) sign(colSums(L))
# quartimin, oblimin in Factor.rotate
q <- quartimin(A, eps = eps, maxit = 100000)
s <- diag(sgn(q$loadings))
Tq <- unname(q$Th) %*% s
Lq <- unname(unclass(q$loadings)) %*% s
Phi <- s %*% q$Phi %*% s
# regression of each standardized observation on the loadings
ols <- function(L) unname(t(lm.fit(L, t(z))$coefficients))
# regression scores with the model-implied covariance matrix, all parameters
# fixed: lavPredict
gls <- function(L, Phi) {
    nm <- colnames(y)
    u <- 1 - diag(L %*% Phi %*% t(L))
    num <- function(x) sprintf("%.16g", x)
    m <- c(paste("f1 =~", paste0(num(L[, 1]), "*", nm, collapse = " + ")),
           paste("f2 =~", paste0(num(L[, 2]), "*", nm, collapse = " + ")),
           "f1 ~~ 1*f1", "f2 ~~ 1*f2", paste0("f1 ~~ ", num(Phi[1, 2]), "*f2"),
           paste0(nm, " ~~ ", num(u), "*", nm))
    fit <- lavaan(paste(m, collapse = "\n"), data = as.data.frame(z))
    unname(unclass(lavPredict(fit, method = "regression")))[, ]
}
# without rotation psych has the same scores
harman_scores <- factor.scores(y, A, method = "Harman")$scores
stopifnot(max(abs(harman_scores - gls(A, diag(2)))) < 1e-9)
first <- 1:10
scores <- list(loadings_oblimin = Lq, rotation_oblimin = Tq,
               ols = ols(A)[first, ], gls = gls(A, diag(2))[first, ],
               ols_oblimin = ols(Lq)[first, ],
               gls_oblimin = gls(Lq, Phi)[first, ])

# ---------------------------------------------------------------------------
# Rotations: GPArotation, without Kaiser normalization, from the identity.
# Columns are signed so that the loadings have positive sums.
rotation <- function(f, A, ...) {
    r <- f(A, normalize = FALSE, eps = eps, maxit = 100000, ...)
    s <- diag(sgn(r$loadings))
    list(L = unname(unclass(r$loadings)) %*% s, T = unname(r$Th) %*% s)
}
# loadings A_GPA and target H_GPA of test_rotation.py
A8 <- matrix(c(.830, .818, .777, .798, .786, .672, .594, .647,
               -.396, -.469, -.470, -.401, .500, .458, .444, .333), 8)
H8 <- matrix(c(.8, .8, .7, .9, .8, .6, .5, .6,
               -.3, -.4, -.4, -.4, .5, .4, .4, .3), 8)
# loadings A_HARMAN of test_rotation.py
A12 <- matrix(c(
    0.533920, 0.021689, 0.515228,
    0.311498, -0.040654, 0.290004,
    0.371682, -0.170958, 0.477645,
    0.448598, -0.106962, 0.325092,
    0.735752, -0.180715, -0.146433,
    0.737169, -0.341571, -0.125117,
    0.780252, -0.333125, -0.205189,
    0.714238, -0.138575, 0.000351,
    0.502391, 0.605858, -0.307984,
    0.530734, 0.371486, 0.002790,
    0.471127, 0.592617, 0.082140,
    0.632183, 0.327187, 0.285625), 12, byrow = TRUE)
rot <- list(
    parsimax = rotation(parsimax, A12),
    parsimony = rotation(cfT, A12, kappa = 1),
    cf_oblique_varimax = rotation(cfQ, A12, kappa = 1 / 12),
    cf_oblique_0.3 = rotation(cfQ, A12, kappa = 0.3),
    oblimin_oblique_m0.5 = rotation(oblimin, A12, gam = -0.5),
    oblimin_oblique_0.3 = rotation(oblimin, A12, gam = 0.3),
    target_oblique = rotation(targetQ, A8, Target = H8)
)
# Factor.rotate: the exact structure LOAD3 of test_factor.py
load3 <- matrix(c(.8, .7, .6, .2, .3, .1, .2, -.1, .4,
                  .2, .3, .1, .7, .6, .8, .1, .3, .2,
                  .1, -.1, .3, .2, -.2, .1, .7, .6, .5), 9)
corr3 <- load3 %*% t(load3)
diag(corr3) <- 1
A3 <- unname(unclass(fa(corr3, nfactors = 3, fm = "pa", rotate = "none", SMC = TRUE,
                        min.err = 1e-14, max.iter = 100000)$loadings))[, ]
rot_factor <- list(
    parsimax = rotation(parsimax, A3),
    parsimony = rotation(cfT, A3, kappa = 1),
    # orthomax with gamma = 1/2 is Crawford-Ferguson with kappa = 1 / (2 p)
    biquartimax = rotation(cfT, A3, kappa = 1 / 18)
)

write_json(list(ml = ml_fits, stderr = stderr_ml, pa = pa, scores = scores,
                rotate_factors = rot, factor_rotate = rot_factor),
           "results_factor_r.json", digits = I(14), auto_unbox = TRUE)
