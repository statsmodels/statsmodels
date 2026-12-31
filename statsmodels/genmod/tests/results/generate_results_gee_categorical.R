# Reference values for OrdinalGEE, NominalGEE and get_margeff in test_gee.py.
# R 4.6.2, multgee 1.9.0, geepack 1.3.13, marginaleffects 1.0.0, VGAM 1.1-14,
# metafor 5.0-1.
# Run in this directory:  Rscript generate_results_gee_categorical.R
# It reads gee_ordinal_multgee.csv, gee_nominal_multgee.csv and
# gee_ordinal_margeff_multgee.csv, which other scripts here simulate, and
# writes gee_r_categorical.csv in the format of gee_r_reference.csv.
suppressMessages({
  library(multgee); library(geepack); library(marginaleffects); library(VGAM)
  library(metafor)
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
se <- function(v) sqrt(diag(v))
ordinal <- read.csv("gee_ordinal_multgee.csv")
nominal <- read.csv("gee_nominal_multgee.csv")

# 1. Independence working structure. cic is the trace of the inverse of the
# naive covariance times the robust one.
ctrl <- LORgee_control(tolerance = 1e-13, maxiter = 200)
fits <- list()
for (off in c("", "_offset")) {
  fml <- if (off == "") y ~ x else y ~ x + offset(off)
  o <- ordinal; o$y <- ordered(o$y)
  n <- nominal; n$y <- factor(n$y)
  fits[[paste0("ordinal", off)]] <- ordLORgee(fml, data = o, id = id,
    repeated = time, LORstr = "independence", control = ctrl)
  fits[[paste0("nominal", off)]] <- nomLORgee(fml, data = n, id = id,
    repeated = time, LORstr = "independence", control = ctrl)
}
for (key in names(fits)) {
  f <- fits[[key]]
  put(key, params = coef(f), robust = se(f$robust.variance),
      naive = se(f$naive.variance),
      cic = sum(solve(f$naive.variance) * f$robust.variance))
}

# 2. Marginal effects of the nominal fit. marginaleffects does not support
# nomLORgee; the methods below add it as in gee_ordinal_margeff_multgee.R.
options(marginaleffects_model_classes = "LORgee")
get_coef.LORgee <- function(model, ...) model$coefficients
set_coef.LORgee <- function(model, coefs, ...) {
  model$coefficients[] <- coefs
  model
}
get_vcov.LORgee <- function(model, ...) model$robust.variance
get_predict.LORgee <- function(model, newdata, ...) {
  b <- matrix(model$coefficients, 2)
  e <- exp(cbind(1, as.data.frame(newdata)$x) %*% b)
  prob <- cbind(e, 1) / (1 + rowSums(e))
  data.frame(rowid = rep(seq_len(nrow(newdata)), 3),
             group = rep(1:3, each = nrow(newdata)), estimate = as.vector(prob))
}
fit <- fits$nominal
stopifnot(all.equal(matrix(get_predict.LORgee(fit, nominal)$estimate, ncol = 3),
                    unname(fit$fitted.values), tolerance = 1e-12))
methods <- c("dydx", "eyex", "dyex", "eydx")
for (m in methods) {
  a <- avg_slopes(fit, variables = "x", slope = m, newdata = nominal,
                  numderiv = "richardson")
  b <- slopes(fit, variables = "x", slope = m, numderiv = "richardson",
              newdata = data.frame(x = mean(nominal$x)))
  put(paste0("nominal_margins/overall/", m), effect = a$estimate, se = a$std.error)
  put(paste0("nominal_margins/mean/", m), effect = b$estimate, se = b$std.error)
}

# 3. Marginal effects of binomial and Poisson models with independence and the
# robust covariance: a continuous x, a dummy d and a count k. The effect of the
# count is half the change from k - 1 to k + 1, as get_margeff(count = True).
# There are no derivatives for d, as slopes takes the difference for a dummy.
marg <- read.csv("gee_ordinal_margeff_multgee.csv")
names(marg)[names(marg) == "c"] <- "k"
marg$bin <- as.numeric(marg$y > 2)
log_change <- function(hi, lo) log(hi) - log(lo)
step <- list(k = function(x) data.frame(lo = x - 1, hi = x + 1))
dummy_fun <- list(dydx = "difference", eydx = log_change)
count_fun <- list(dydx = function(hi, lo) (hi - lo) / 2,
                  eydx = function(hi, lo) log_change(hi, lo) / 2)
for (fam in c("bin", "pois")) {
  fit <- if (fam == "bin") {
    geeglm(bin ~ x + d + k, id = id, data = marg, family = binomial)
  } else geeglm(y ~ x + d + k, id = id, data = marg, family = poisson)
  put(paste0("margins/", fam), params = coef(fit), robust = se(vcov(fit)))
  frames <- list(overall = marg,
                 mean = as.data.frame(lapply(marg[c("x", "d", "k")], mean)))
  for (at in names(frames)) for (m in methods) {
    s <- as.data.frame(avg_slopes(fit, slope = m, newdata = frames[[at]],
                                  variables = c("x", "k"),
                                  numderiv = "richardson"))
    s <- s[match(c("x", "k"), s$term), ]
    put(paste("margins", fam, at, m, sep = "/"), effect = s$estimate,
        se = s$std.error, pvalue = s$p.value, ci = cbind(s$conf.low, s$conf.high))
    if (!m %in% names(dummy_fun)) next
    a <- avg_comparisons(fit, variables = list(d = c(0, 1)),
      comparison = dummy_fun[[m]], newdata = frames[[at]], numderiv = "richardson")
    b <- avg_comparisons(fit, variables = step, comparison = count_fun[[m]],
      newdata = frames[[at]], numderiv = "richardson")
    put(paste("discrete", fam, at, m, sep = "/"),
        effect = c(a$estimate, b$estimate), se = c(a$std.error, b$std.error))
  }
}

# 4. Global odds ratio. No package fits GEE with one odds ratio pooled over the
# cut points: geepack::ordgee has a second estimating equation for it, and
# geepack 1.3.13 does not reproduce MASS::polr or multgee even with
# independence. The estimating equations are solved here with the joint
# probabilities of VGAM (dbinom2.or) and the inverse variance pooled log odds
# ratio of metafor (rma, equal effects).
pooled <- function(tab) {
  as.vector(rma(ai = tab[, "11"], bi = tab[, "10"], ci = tab[, "01"],
                di = tab[, "00"], measure = "OR", method = "EE")$beta)
}
id <- ordinal$id
ncut <- 3
Y <- outer(ordinal$y, seq_len(ncut), ">") * 1
clusters <- split(seq_along(id), id)
beta <- c(-coef(fits$ordinal))
# all ordered pairs of different rows of a cluster and pairs of cut points
pr <- do.call(rbind, lapply(clusters, function(ix) {
  g <- expand.grid(i = ix, j = ix)
  g[g$i != g$j, ]
}))
cuts <- expand.grid(k = seq_len(ncut), l = seq_len(ncut))
cuts <- cuts[cuts$k >= cuts$l, ]
tables <- function(joint) t(mapply(joint, cuts$k, cuts$l))
crude <- pooled(tables(function(k, l) {
  a <- Y[pr$i, k]; b <- Y[pr$j, l]
  c("11" = sum(a * b), "10" = sum(a * (1 - b)), "01" = sum((1 - a) * b),
    "00" = sum((1 - a) * (1 - b)))
}))
log_or <- crude
equations <- function(beta, log_or) {
  bread <- meat <- matrix(0, 4, 4)
  score <- numeric(4)
  for (ix in clusters) {
    D <- cbind(diag(ncut)[rep(seq_len(ncut), length(ix)), ],
               rep(ordinal$x[ix], each = ncut))
    p <- plogis(as.vector(D %*% beta))
    m <- length(p)
    g <- expand.grid(a = seq_len(m), b = seq_len(m))
    joint <- matrix(dbinom2.or(p[g$a], p[g$b], oratio = exp(log_or))[, "11"], m)
    obs <- rep(seq_along(ix), each = ncut)
    same <- outer(obs, obs, "==")
    joint[same] <- outer(p, p, pmin)[same]
    V <- joint - tcrossprod(p)
    D <- D * p * (1 - p)
    u <- crossprod(D, solve(V, as.vector(t(Y[ix, ])) - p))
    bread <- bread + crossprod(D, solve(V, D))
    score <- score + u
    meat <- meat + tcrossprod(u)
  }
  list(score = score, bread = bread, meat = meat)
}
for (it in 1:200) {
  eq <- equations(beta, log_or)
  delta <- as.vector(solve(eq$bread, eq$score))
  beta <- beta + delta
  P <- plogis(outer(ordinal$x * beta[4], beta[1:3], "+"))
  fitted <- pooled(tables(function(k, l) {
    colSums(dbinom2.or(P[pr$i, k], P[pr$j, l], oratio = exp(log_or)))
  }))
  if (max(abs(delta), abs(crude - fitted)) < 1e-12) break
  log_or <- log_or + crude - fitted
}
stopifnot(it < 200)
eq <- equations(beta, log_or)
bi <- solve(eq$bread)
put("global_odds_ratio", params = beta, odds_ratio = exp(log_or),
    crude = exp(crude), robust = se(bi %*% eq$meat %*% bi), naive = se(bi))

write.csv(do.call(rbind, rows), "gee_r_categorical.csv", row.names = FALSE,
          quote = FALSE)
