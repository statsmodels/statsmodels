# Reference values for test_mice.py and test_bayes_mi.py
#
# Written with R 4.6.2, mice 3.20.0, norm2 2.0.4, glmnet 5.0 and survival
# 3.8.12.  Run from this directory:
#   Rscript generate_results_imputation.R
# It writes imputation_data.csv and imputation_r.csv.
library(mice)
library(norm2)
library(glmnet)
library(survival)

out <- NULL
add <- function(name, x) {
  x <- as.vector(x)
  out <<- rbind(out, data.frame(name = name, k = seq_along(x) - 1,
                                value = sprintf("%.17g", x)))
}

# ---- data --------------------------------------------------------------------
set.seed(1229)
n <- 150
x2 <- rnorm(n)
x1 <- 0.5 * x2 + rnorm(n)
y <- 1 + x1 - 0.5 * x2 + rnorm(n)
b <- as.numeric(runif(n) < plogis(0.5 * x1 + 0.3 * y))
time <- rexp(n) * exp(-0.4 * x1 + 0.3 * x2)
status <- as.numeric(runif(n) < 0.8)
dat <- round(data.frame(y, x1, x2, b, time, status), 4)
dat$bmis <- dat$b
dat$tmis <- dat$time
dat$x1[runif(n) < plogis(-1 + 0.5 * y)] <- NA
dat$x2[runif(n) < 0.2] <- NA
dat$bmis[runif(n) < 0.2] <- NA
dat$tmis[runif(n) < 0.2] <- NA
write.csv(dat, "imputation_data.csv", row.names = FALSE, na = "", quote = FALSE)
dat <- read.csv("imputation_data.csv")

# ---- one deterministic step ------------------------------------------------------
# MICEData starts from the observed value that is closest to the mean.
fill <- function(d) {
  for (v in names(d)) {
    m <- which.min(abs(d[[v]] - mean(d[[v]], na.rm = TRUE)))
    d[[v]][is.na(d[[v]])] <- d[[v]][m]
  }
  d
}
# All donors that mice can draw for each missing value, from repeated calls
donors <- function(obs, mis, value, k) {
  draws <- replicate(40 * k, mice:::matchindex(obs, mis, k))
  apply(draws, 1, function(i) sort(value[unique(i)]))
}
k <- 5

cur <- fill(dat[c("y", "x1", "x2", "b", "time", "status")])
ry <- !is.na(dat$x1)
xm <- as.matrix(cbind(1, cur[c("y", "x2", "b", "time", "status")]))
p <- mice:::estimice(xm[ry, ], dat$x1[ry])
s2 <- sum(p$r^2) / p$df
add("ols_params", p$c)
add("ols_cov", p$v * s2)
yhat <- drop(xm %*% p$c)
add("ols_donors", donors(yhat[ry], yhat[!ry], dat$x1[ry], k))
add("ols_match", dat$x1[ry][mice:::matchindex(yhat[ry], yhat[!ry], 1L)])

# mice draws the residual variance too, which statsmodels does not
draws <- t(replicate(1e5, drop(norm.draw(dat$x1, ry, xm)$beta)))
add("draw_mean", colMeans(draws))
add("draw_cov", cov(draws))

# a resample of the observed rows, as in mice.impute.norm.boot
n1 <- sum(ry)
s <- (7 * (seq_len(n1) - 1)) %/% 2 %% n1 + 1
p <- mice:::estimice(xm[ry, ][s, ], dat$x1[ry][s])
add("boot_params", p$c)
g <- glmnet(xm[ry, -1][s, ], dat$x1[ry][s], lambda = c(0.4, 0.2, 0.1),
            standardize = FALSE,
            control = list(thresh = 1e-20, maxit = 1e6))
add("lasso_params", as.matrix(coef(g))[, 3])

# binomial GLM
cur <- fill(dat[c("y", "x1", "x2", "bmis")])
ry <- !is.na(dat$bmis)
f <- glm(bmis ~ y + x1 + x2, data = cur[ry, ], family = binomial,
         control = glm.control(epsilon = 1e-14, maxit = 100))
add("glm_params", coef(f))
add("glm_cov", vcov(f))
pr <- predict(f, cur, type = "response")
nn <- which(!ry)
# the donors are zeros and ones, so their number of ones is compared
add("glm_ones", colSums(donors(pr[ry], pr[!ry], seq_len(sum(ry)), k) |>
                        apply(2, function(i) dat$bmis[ry][i])))

# proportional hazards
cur <- fill(dat[c("y", "x1", "x2", "tmis", "status")])
ry <- !is.na(dat$tmis)
f <- coxph(Surv(tmis, status) ~ y + x1 + x2, data = cur[ry, ], ties = "breslow",
           control = coxph.control(eps = 1e-12, toler.chol = 1e-13,
                                   iter.max = 50))
add("ph_params", coef(f))
add("ph_cov", vcov(f))
lp <- drop(as.matrix(cur[c("y", "x1", "x2")]) %*% coef(f))
add("ph_donors", donors(lp[ry], lp[!ry], dat$tmis[ry], k))

# ---- pooling of GLM and proportional hazards fits ----------------------------------
imp5 <- read.csv("mi_imputed_datasets.csv")
sets <- lapply(1:5, function(j)
  data.frame(y = imp5$y, x1 = imp5[[paste0("x1_", j)]], x2 = imp5$x2,
             status = as.numeric(seq_len(nrow(imp5)) %% 4 != 0)))
fits <- list(
  glm = lapply(sets, function(d)
    glm(I(y > 1) ~ x1 + x2, data = d, family = binomial,
        control = glm.control(epsilon = 1e-14, maxit = 100))),
  ph = lapply(sets, function(d)
    coxph(Surv(exp(y), status) ~ x1 + x2, data = d, ties = "breslow",
          control = coxph.control(eps = 1e-12, toler.chol = 1e-13,
                                  iter.max = 50))))
for (name in names(fits)) {
  # n - p for both; the default of mice for coxph is events - p
  df <- if (name == "glm") 57 else 58
  s <- summary(pool(as.mira(fits[[name]]), dfcom = df), conf.int = TRUE)
  add(paste0("pool_", name), as.matrix(s[c("estimate", "std.error", "statistic",
                                           "df", "p.value", "conf.low",
                                           "conf.high")]))
}

# ---- multiple imputation from start to end --------------------------------------------
# 20 donors with predictions from the drawn coefficients for both groups
m <- 2000
imp <- mice(dat[c("y", "x1", "x2", "b", "time", "status")], m = m, maxit = 10,
            method = "pmm", donors = 20, matchtype = 2L, printFlag = FALSE,
            seed = 77)
analyses <- list(
  ols = with(imp, lm(y ~ x1 + x2)),
  glm = with(imp, glm(b ~ x1 + x2, family = binomial)),
  ph = with(imp, coxph(Surv(time, status) ~ x1 + x2, ties = "breslow")))
for (name in names(analyses)) {
  q <- pool(analyses[[name]])$pooled
  add(paste0("mi_estimate_", name), q$estimate)
  add(paste0("mi_within_", name), q$ubar)
  add(paste0("mi_between_", name), q$b)
}

# ---- data augmentation for the multivariate normal model ----------------------------------
# Flat prior for the mean and an inverse Wishart prior for the covariance
xx <- as.matrix(dat[c("y", "x1", "x2")])
sscp <- diag(3) * 2
em <- emNorm(xx, prior = "invwish", prior.df = 4, prior.sscp = sscp)
mc <- mcmcNorm(em, iter = 400000, seeds = c(1229, 77))
burn <- -(1:1000)
beta <- as.matrix(mc$series.beta)[burn, ]
sigma <- as.matrix(mc$series.sigma)[burn, ]
print(colnames(sigma))
add("norm2_mean", colMeans(beta))
add("norm2_mean_sd", apply(beta, 2, sd))
add("norm2_cov", colMeans(sigma))
add("norm2_cov_sd", apply(sigma, 2, sd))

write.csv(out, "imputation_r.csv", row.names = FALSE, quote = FALSE)
