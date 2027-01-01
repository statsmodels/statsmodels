# Reference values for CanCorr.corr_test, select_cancorr_penalty,
# MultivariateLS and PCA, written to results_multivariate_r.json.
# Run from this directory:
#     Rscript generate_results_multivariate.R
# R 4.6.2 with CCP 1.2, CCA 1.2.2, multcomp 1.4-32, car 3.1-5, dfms 1.0.1,
# softImpute 1.4-3, FactoMineR 2.17 and jsonlite 2.1.0 (only for the output).
suppressMessages({
    library(CCP)
    library(CCA)
    library(multcomp)
    library(dfms)
    library(softImpute)
    library(FactoMineR)
    library(jsonlite)
})
mvreg <- read.csv("mvreg.csv")
read_matrix <- function(...) unname(as.matrix(read.csv(file.path("ridge_cca", ...),
                                                       header = FALSE)))

# ---------------------------------------------------------------------------
# CanCorr.corr_test, sets of different sizes: CCP::p.asym, Rao's F
rao <- function(x, y) {
    rho <- cancor(x, y)$cor
    capture.output(r <- p.asym(rho, nrow(x), ncol(x), ncol(y), tstat = "Wilks"))
    # the p-value from pf(lower.tail = FALSE), as p.asym computes 1 - pf()
    p <- pf(r$approx, r$df1, r$df2, lower.tail = FALSE)
    stopifnot(max(abs(p - r$p.value)) < 1e-14)
    list(cancorr = rho, wilks = r$stat, F = r$approx, df1 = r$df1, df2 = r$df2,
         pvalue = p)
}
x <- read_matrix("classical", "x.csv")
y <- read_matrix("classical", "y.csv")
corr_test <- list(
    `6x4` = rao(x, y),
    `5x2` = rao(x[, 1:5], y[, 1:2]),
    `3x4` = rao(as.matrix(mvreg[, 4:6]), cbind(as.matrix(mvreg[, 1:3]),
                                               mvreg$prog == "general"))
)

# ---------------------------------------------------------------------------
# select_cancorr_penalty: CCA::rcc on each training fold, and the correlation
# of the first pair of scores of the held-out rows. The rows are shuffled with
# numpy.random.RandomState(0).permutation(72), zero based:
perm <- c(
    26, 27, 48, 22, 30, 51, 7, 59, 34, 71, 56, 28, 31, 42, 33, 55, 70, 62,
    43, 4, 65, 50, 2, 40, 11, 3, 54, 45, 10, 41, 49, 53, 57, 32, 14, 69,
    19, 29, 52, 35, 18, 0, 15, 5, 16, 20, 66, 8, 13, 25, 37, 17, 60, 46,
    63, 39, 38, 1, 58, 12, 61, 24, 6, 23, 36, 21, 9, 68, 67, 64, 47, 44)
fold <- rep(1:3, each = 24)
x <- read_matrix("ridge_lowdim", "x.csv")
y <- read_matrix("ridge_lowdim", "y.csv")
grid <- rbind(c(0.01, 0.1), c(0.3, 1.2), c(2, 0.05), c(5, 10))
cv <- function(grid, standardize) apply(grid, 1, function(pen) sapply(1:3, function(j) {
    test <- perm[fold == j] + 1
    xs <- if (standardize) apply(x[-test, ], 2, sd) else rep(1, ncol(x))
    ys <- if (standardize) apply(y[-test, ], 2, sd) else rep(1, ncol(y))
    xt <- sweep(x, 2, xs, "/")
    yt <- sweep(y, 2, ys, "/")
    # penalties relative to the mean variance of the training data
    fit <- rcc(xt[-test, ], yt[-test, ], pen[1] * mean(diag(var(xt[-test, ]))),
               pen[2] * mean(diag(var(yt[-test, ]))))
    cor(xt[test, ] %*% fit$xcoef[, 1], yt[test, ] %*% fit$ycoef[, 1])[1]
}))
# a zero penalty uses other code in statsmodels
grid0 <- rbind(c(0, 0), c(0, 1), c(1, 0), c(0.3, 1.2))
cv_scores <- list(
    list(permutation = perm, grid = grid, standardize = FALSE, scores = t(cv(grid, FALSE))),
    list(permutation = perm, grid = grid, standardize = TRUE, scores = t(cv(grid, TRUE))),
    list(permutation = perm, grid = grid0, standardize = FALSE, scores = t(cv(grid0, FALSE)))
)

# ---------------------------------------------------------------------------
# MultivariateLS: lm with a matrix response. Tests of coefficients of several
# equations: multcomp::glht (t tests) and car::linearHypothesis (F test)
fit <- lm(cbind(locus_of_control, self_concept, motivation) ~
              read + write + science + prog, data = mvreg)
V <- vcov(fit)
b <- setNames(c(coef(fit)), rownames(V))
s2 <- crossprod(resid(fit)) / fit$df.residual
K <- matrix(0, 3, length(b), dimnames = list(NULL, names(b)))
K[1, c("locus_of_control:read", "self_concept:read")] <- c(1, -1)
K[2, c("self_concept:read", "motivation:read")] <- c(1, -1)
K[3, c("locus_of_control:write", "motivation:science")] <- c(1, -2)
test <- glht(parm(b, V, df = fit$df.residual), linfct = K)
uni <- summary(test, test = univariate())$test
# the default method: the mlm method tests the same contrasts of every equation
ftest <- car:::linearHypothesis.default(fit, K, coef. = b, vcov. = V, test = "F",
                                        singular.ok = FALSE)
mv <- list(params = unname(coef(fit)), cov_params = unname(V), cov_resid = unname(s2),
           df_resid = fit$df.residual, K = unname(K),
           resid_distance = unname(mahalanobis(resid(fit), 0, s2))[1:10],
           effect = unname(c(uni$coefficients)), sd = unname(uni$sigma),
           tvalue = unname(uni$tstat),
           pvalue = unname(2 * pt(abs(uni$tstat), fit$df.residual, lower.tail = FALSE)),
           F = ftest$F[2], F_pvalue = ftest$`Pr(>F)`[2], F_df = ftest$Df[2],
           F_df_resid = ftest$Res.Df[2])

# ---------------------------------------------------------------------------
# PCA
# Bai and Ng criteria for r = 1, 2, ...: dfms::ICr
wide <- read_matrix("ridge_wide", "x.csv")
fd <- as.matrix(read.csv("factor_data.csv"))
icr <- function(x, max_r) {
    r <- ICr(x, max.r = max_r)
    list(ic = unname(unclass(r$IC)), ncomp = unname(r$r.star))
}
ic <- list(wide = icr(wide, 10), factor_data = icr(fd, 4))
# Missing values: softImpute without shrinkage (hard rank 2), on the data
# standardized with the mean and the 1/n standard deviation of the observed
# values, starting from the means
x <- read_matrix("classical", "x.csv")
missing <- outer(1:nrow(x) - 1, 1:ncol(x) - 1, function(i, j) (7 * i + 3 * j) %% 17 == 0)
xm <- x
xm[missing] <- NA
mu <- colMeans(xm, na.rm = TRUE)
sdn <- sqrt(colMeans(sweep(xm, 2, mu)^2, na.rm = TRUE))
z <- sweep(sweep(xm, 2, mu), 2, sdn, "/")
hard_impute <- function(...) softImpute(z, rank.max = 2, lambda = 0, type = "svd",
                                        thresh = 1e-30, maxit = 10000, ...)
si <- hard_impute()
# its criterion, a relative squared change, is 0 up to rounding when the values
# still change by 1e-8: continue from there
for (i in 1:300) si <- hard_impute(warm.start = si)
full <- complete(z, si)
full <- sweep(sweep(full, 2, sdn, "*"), 2, mu, "+")
# Weights: FactoMineR::PCA with col.w, which uses the 1/n standard deviation
# all components, since PCA uses the iterative irlba for fewer
fm <- function(w) PCA(x, scale.unit = TRUE, ncp = ncol(x), col.w = w, graph = FALSE)
norm_w <- function(w) w / sqrt(mean(w^2))
summ <- function(w, ncp) {
    r <- fm(w)
    list(weights = w, eigenvals = unname(r$eig[1:ncp, 1]) * nrow(x),
         rsquare = unname(r$eig[1:ncp, 3]) / 100,
         factors = unname(r$ind$coord)[1:5, 1:ncp])
}
colnames(x) <- paste0("x", 1:ncol(x))
w <- norm_w(c(1, 2, 0.5, 3, 1, 0.25))
# gls: the inverse residual variances of the standardized data after a first
# unweighted PCA with 2 components
first <- fm(rep(1, ncol(x)))
sdx <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
res <- sweep(as.matrix(x - reconst(first, ncp = 2)), 2, sdx, "/")
pca <- list(ic = ic, em = list(missing = which(t(missing)) - 1, filled = t(full)[t(missing)]),
            unweighted = summ(rep(1, ncol(x)), 4), weights = summ(w, 4),
            gls = summ(norm_w(1 / colMeans(res^2)), 2))

write_json(list(corr_test = corr_test, cv = cv_scores, mv = mv, pca = pca),
           "results_multivariate_r.json", digits = I(14), auto_unbox = TRUE)
