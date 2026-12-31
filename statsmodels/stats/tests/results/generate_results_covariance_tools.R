# Reference values for the correlation, covariance and canonical correlation
# functions in statsmodels.stats, written to covariance_tools_R.json.
# Run in this directory: Rscript generate_results_covariance_tools.R
# R 4.6.2, CCP 1.2, ccaPP 0.3.6, copula 1.1.7, cragg 0.0.1, glmnet 5.0, np
# 0.70.5, pbivnorm 0.6.0, psych 2.6.9, rococo 1.1.10, sfsmisc 1.1.26
library(jsonlite)
library(CCP)
library(ccaPP)
library(copula)
library(cragg)
library(glmnet)
library(np)
library(pbivnorm)
library(psych)
library(rococo)
library(sfsmisc)
options(np.messages = FALSE)

dta <- read.csv("covariance_tools_data.csv")
y <- as.matrix(dta[c("y1", "y2", "y3")])
x <- as.matrix(dta[c("x1", "x2")])
n <- nrow(y)
all <- cbind(y, x)
res <- list()

# ---- cc_ranktest and cc_stats -------------------------------------------
cc_results <- function(y, x, demean) {
  n <- nrow(y)
  cc <- cancor(x, y, xcenter = demean, ycenter = demean)$cor
  fit <- if (demean) lm(y ~ x) else lm(y ~ x + 0)
  man <- function(test) summary(manova(fit), test = test, intercept = FALSE)
  sph <- anova(fit, test = "Spherical")["x", ]
  # The Hotelling and Pillai statistics of CCP are the sums over the smallest
  # canonical correlations, from all of them to the last one only
  capture.output({
    wald <- p.asym(cc, n, ncol(y), ncol(x), tstat = "Hotelling")
    lm_ <- p.asym(cc, n, ncol(y), ncol(x), tstat = "Pillai")
    wilks <- p.asym(cc, n, ncol(y), ncol(x), tstat = "Wilks")
  })
  # df1 of Wilks' lambda for each rank
  df <- wilks$df1
  list(
    ccorr = cc,
    eigenvalues = man("Pillai")$Eigenvalues["x", seq_along(cc)],
    pillai = man("Pillai")$stats["x", "Pillai"],
    wilks = man("Wilks")$stats["x", "Wilks"],
    hotelling = man("Hotelling-Lawley")$stats["x", "Hotelling-Lawley"],
    roy = man("Roy")$stats["x", "Roy"],
    df_hyp = sph[["num Df"]], df_resid = sph[["den Df"]],
    rank_df = df,
    rank_lm = n * lm_$stat, rank_lm_pvalue = pchisq(n * lm_$stat, df, lower = FALSE),
    rank_wald = n * wald$stat,
    rank_wald_pvalue = pchisq(n * wald$stat, df, lower = FALSE)
  )
}
res$cc_demean <- cc_results(y, x, TRUE)
res$cc_raw <- cc_results(y, x, FALSE)
# Cragg-Donald F statistic of the first stage: x endogenous, y instruments
cd <- cragg_donald(X = ~1, D = ~ x1 + x2, Z = ~ y1 + y2 + y3, data = dta)
res$cragg_donald <- list(statistic = cd$cd_stat, k_instr = cd$K2, df_resid = cd$df)

# ---- rank based correlations, the data have ties -------------------------
pairwise <- function(z, f) {
  k <- ncol(z)
  m <- diag(k)
  for (i in seq_len(k)) for (j in seq_len(k)) if (i != j) m[i, j] <- f(z[, i], z[, j])
  m
}
odd <- all[seq_len(n - 1), ]
res$gauss_rank <- pairwise(all, rococo::gauss.cor)
res$quadrant <- pairwise(all, corQuadrant)
res$quadrant_odd <- pairwise(odd, corQuadrant)
for (m in c("Kendall", "Spearman", "Quadrant")) {
  f <- getExportedValue("ccaPP", paste0("cor", m))
  res[[paste0(tolower(m), "_raw")]] <- pairwise(odd, f)
  res[[paste0(tolower(m), "_consistent")]] <-
    pairwise(odd, function(a, b) f(a, b, consistent = TRUE))
}
# transform other than sign: second moments about zero of tanh(x - median)
tr <- tanh(sweep(all, 2, apply(all, 2, median)))
wt <- cov.wt(tr, center = FALSE, cor = TRUE, method = "ML")
res$tanh_cov <- unname(wt$cov)
res$tanh_corr <- unname(wt$cor)

# ---- transform_corr_normal -----------------------------------------------
rho <- c(-0.5, 0.2, 0.8)
nc <- normalCopula(dim = 2)
res$transform <- list(
  corr = rho,
  kendall = iTau(nc, rho), spearman = iRho(nc, rho)
)
# Asymptotic variance of the consistent estimators at the bivariate normal
# with correlation r: 2-dimensional numerical integration of the squared
# influence function, times the squared derivative of the transformation. The
# conditional means in the influence functions are bivariate normal
# probabilities.
avar <- function(r) {
  h <- 0.05
  g <- seq(-8.5, 8.5, by = h)
  gr <- expand.grid(u = g, v = g)
  a <- gr$u
  b <- r * gr$u + sqrt(1 - r^2) * gr$v
  w <- dnorm(gr$u) * dnorm(gr$v) * h^2
  cc <- pbivnorm(a, b, r)
  tau <- 2 / pi * asin(r)
  # concordance probability of a random point with (a, b)
  if_k <- 2 * (2 * (1 - pnorm(a) - pnorm(b) + 2 * cc) - 1 - tau)
  # E[1(X > a) G(Y)] and E[F(X) 1(Y > b)], G(Y) = P(Z < Y | Y)
  rs <- r / sqrt(2)
  e1 <- pnorm(0) - pbivnorm(a, rep(0, length(a)), -rs)
  e2 <- pnorm(0) - pbivnorm(b, rep(0, length(b)), -rs)
  rhos <- 6 / pi * asin(r / 2)
  if_s <- 12 * (pnorm(a) * pnorm(b) + e1 + e2) - 3 * (rhos + 3)
  c(
    kendall = sum(w * if_k^2) * (pi / 2)^2 * (1 - r^2),
    spearman = sum(w * if_s^2) * (pi / 3)^2 * (1 - r^2 / 4),
    mean_kendall = sum(w * if_k), mean_spearman = sum(w * if_s)
  )
}
v <- sapply(rho, avar)
res$transform$var_kendall <- unname(v["kendall", ])
res$transform$var_spearman <- unname(v["spearman", ])

# ---- eigenvalue clipping, corr_clipped and cov_nearest --------------------
cm <- matrix(c(
  1, 0.477, 0.644, 0.478, 0.651, 0.826,
  0.477, 1, 0.516, 0.233, 0.682, 0.75,
  0.644, 0.516, 1, 0.599, 0.581, 0.742,
  0.478, 0.233, 0.599, 1, 0.741, 0.8,
  0.651, 0.682, 0.581, 0.741, 1, 0.798,
  0.826, 0.75, 0.742, 0.8, 0.798, 1
), 6)
clip <- function(m, threshold) {
  posdefify(m, method = "someEVadd", eps.ev = threshold / max(eigen(m)$values))
}
sd6 <- c(0.5, 1, 1.5, 2, 3, 10)
res$clip <- list(
  corr = cm, sd = sd6, threshold = c(1e-15, 0.05),
  corr0 = clip(cm, 1e-15), corr1 = clip(cm, 0.05),
  cov1 = clip(cm, 0.05) * outer(sd6, sd6)
)
# variances below min_diag are raised to min_diag
cv <- cm * outer(sd6, sd6)
cv[2, 2] <- -0.1
cv_up <- cv
diag(cv_up) <- pmax(diag(cv), 2)
s_up <- sqrt(diag(cv_up))
res$clip$cov_neg <- cv
res$clip$cov_min_diag <- clip(cov2cor(cv_up), 0.05) * outer(s_up, s_up)

# ---- factor structures ---------------------------------------------------
# corr_nearest_factor: the minimum residual (unweighted least squares) factor
# analysis has the same objective if no communality is at the bound of 1
harman <- unname(Harman74.cor$cov[1:12, 1:12])
res$factor <- list(corr = harman)
for (k in 1:3) {
  f <- fa(harman, k, n.obs = 145, fm = "minres", rotate = "none", covar = FALSE)
  stopifnot(max(f$communality) < 0.8)
  res$factor[[paste0("fit", k)]] <- tcrossprod(unname(unclass(f$loadings)))
}
# cov_nearest_factor_homog: probabilistic PCA (Tipping and Bishop 1999), the
# noise variance is the mean of the discarded eigenvalues
for (k in 1:2) {
  pc <- prcomp(all)
  s2 <- mean(pc$sdev[-seq_len(k)]^2)
  load <- pc$rotation[, 1:k, drop = FALSE] %*% diag(sqrt(pc$sdev[1:k]^2 - s2), k)
  res[[paste0("ppca", k)]] <- list(noise = s2, cov = tcrossprod(load) + s2 * diag(ncol(all)))
}

# ---- kernel_covariance ----------------------------------------------------
pairs <- do.call(rbind, lapply(split(seq_len(n), dta$group), function(i) expand.grid(i, i)))
loc <- as.matrix(dta[c("loc1", "loc2")])
kcov <- function(bw, pt, z = y[, 1:2]) {
  k <- length(bw)
  ex <- as.data.frame(t(pt))
  tx <- data.frame(loc[pairs[, 1], seq_len(k)], loc[pairs[, 2], seq_len(k)])
  names(tx) <- names(ex) <- paste0("v", seq_len(2 * k))
  m <- matrix(0, 2, 2)
  for (a in 1:2) for (b in 1:2) {
    m[a, b] <- fitted(npreg(
      bws = c(bw, bw), txdat = tx, tydat = z[pairs[, 1], a] * z[pairs[, 2], b],
      exdat = ex, regtype = "lc", ckertype = "gaussian"
    ))
  }
  m
}
res$kernel <- list(
  # rule of thumb for columns with the smaller spread from sd and from iqr
  nrd0_mixed = c(bw.nrd0(loc[, 1]), bw.nrd0(y[, 2])),
  bw = c(1.5, 0.7), pt1 = c(3, 1.5, 5, 2), cov1 = kcov(c(1.5, 0.7), c(3, 1.5, 5, 2)),
  bw_uni = 0.8, pt_uni = c(4, 6), cov_uni = kcov(0.8, c(4, 6)),
  # bandwidth of statsmodels: sd with divisor n, iqr / 1.349
  bw_default = 0.9 * n^-0.2 * unname(pmin(
    apply(loc, 2, sd) * sqrt((n - 1) / n), apply(loc, 2, IQR) / 1.349
  ))
)
res$kernel$cov_default <- kcov(res$kernel$bw_default, c(3, 1.5, 5, 2))
res$kernel$cov_scaled <- kcov(2 * res$kernel$bw_default, c(3, 1.5, 5, 2))

# ---- RegularizedInvCovariance --------------------------------------------
nodewise <- function(z, lambda, weights = NULL) {
  n <- nrow(z)
  k <- ncol(z)
  theta <- diag(k)
  for (j in seq_len(k)) {
    pf <- if (is.null(weights)) rep(1, k - 1) else weights[-j]
    # glmnet rescales penalty.factor to sum to the number of variables
    lam <- if (is.null(weights)) lambda else mean(pf)
    fit <- glmnet(z[, -j], z[, j],
      lambda = lam, penalty.factor = pf, intercept = FALSE,
      standardize = FALSE, thresh = 1e-22, maxit = 1e7
    )
    g <- as.numeric(fit$beta)
    pen <- if (is.null(weights)) lambda * sum(abs(g)) else sum(pf * abs(g))
    tau2 <- sum((z[, j] - z[, -j] %*% g)^2) / n + pen
    theta[j, -j] <- -g
    theta[j, ] <- theta[j, ] / tau2
  }
  theta
}
zc <- scale(all, scale = FALSE)
w <- c(0.05, 0.3, 0.1, 0.2, 0.15)
res$nodewise <- list(
  alpha = 0.2, inv = nodewise(zc, 0.2), weights = w, inv_weights = nodewise(zc, NULL, w)
)

pkgs <- c(
  "CCP", "ccaPP", "copula", "cragg", "glmnet", "np", "pbivnorm", "psych", "rococo",
  "sfsmisc"
)
res$versions <- as.list(c(
  R = as.character(getRversion()),
  sapply(pkgs, function(p) as.character(packageVersion(p)))
))
write_json(lapply(res, function(z) if (is.list(z)) lapply(z, unname) else unname(z)),
  "covariance_tools_R.json",
  digits = NA, auto_unbox = TRUE, pretty = FALSE
)
