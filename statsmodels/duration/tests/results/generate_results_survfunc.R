# Reference values for test_survfunc.py and PHReg.get_distribution
#
# Written with R 4.6.2, survival 3.8.12, survMisc 0.5.6 and km.ci 0.5.6.  Run
# from this directory:
#   Rscript generate_results_survfunc.R
# It writes survfunc_r.csv.
library(survival)
library(survMisc)
library(km.ci)

out <- NULL
add <- function(name, x) {
  x <- as.vector(x)
  out <<- rbind(out, data.frame(name = name, k = seq_along(x) - 1,
                                value = sprintf("%.17g", x)))
}

bmt <- read.csv("bmt.csv")
n <- nrow(bmt)
time <- bmt$T
status <- bmt$Status
group <- match(bmt$Group, sort(unique(bmt$Group)))
strata <- (seq_len(n) - 1) %% 3
entry <- ifelse((seq_len(n) - 1) %% 2 == 0, 0, floor(time / 3))

# ---- survdiff --------------------------------------------------------------
# survMisc::comp has the weighted tests without strata and entry times.
invisible(capture.output({
  tests <- ten(Surv(time, status) ~ group, data = data.frame(time, status, group))
  comp(tests)
}))
lrt <- attr(tests, "lrt")
add("comp", lrt$chiSq[2:3])

# With strata and entry times: coxph.detail returns, for each stratum and
# event time, the score and the information of the Cox model at beta = 0, which
# are the observed minus expected events and, times (n - d) / (n - 1), the
# hypergeometric variance of the logrank test.
weighted <- function(y, st, wfun) {
  z <- outer(group, 2:3, "==") + 0
  md <- coxph(y ~ z + strata(st), ties = "breslow", init = c(0, 0),
              control = coxph.control(iter.max = 0))
  dt <- coxph.detail(md)
  nr <- dt$nrisk
  d <- dt$nevent
  sid <- if (is.null(dt$strata)) rep(1, length(d)) else
    rep(seq_along(dt$strata), dt$strata)
  # Kaplan-Meier estimate just before each event time, in each stratum
  km <- ave(1 - d / nr, sid, FUN = cumprod)
  km <- ave(km, sid, FUN = function(s) c(1, s[-length(s)]))
  w <- wfun(nr, km)
  # A risk set of one subject has no variance
  f <- ifelse(nr > 1, (nr - d) / (nr - 1), 0)
  u <- colSums(w * matrix(dt$score, ncol = 2))
  v <- apply(dt$imat, 1:2, function(x) sum(w^2 * f * x))
  stat <- drop(u %*% solve(v, u))
  c(stat, pchisq(stat, 2, lower.tail = FALSE))
}
wts <- list(lr = function(nr, km) rep(1, length(nr)),
            gb = function(nr, km) nr,
            tw = function(nr, km) sqrt(nr),
            fh = function(nr, km) km^0.5)
one <- rep(0, n)
for (w in names(wts)) {
  add(paste0("none_", w), weighted(Surv(time, status), one, wts[[w]]))
  add(paste0("strata_", w), weighted(Surv(time, status), strata, wts[[w]]))
  add(paste0("entry_", w), weighted(Surv(entry, time, status), one, wts[[w]]))
  add(paste0("strata_entry_", w),
      weighted(Surv(entry, time, status), strata, wts[[w]]))
}
sd <- survdiff(Surv(time, status) ~ group + strata(strata))
add("survdiff_strata_lr", c(sd$chisq, sd$pvalue))
sd <- survdiff(Surv(time, status) ~ group + strata(strata), rho = 0.5)
add("survdiff_strata_fh", c(sd$chisq, sd$pvalue))

# ---- quantiles ---------------------------------------------------------------
all <- bmt[bmt$Group == "ALL", ]
fit <- survfit(Surv(T, Status) ~ 1, data = all)
probs <- c(0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6)
add("quantile", quantile(fit, probs, conf.int = FALSE))
# S(t) = 1/2 exactly at t = 6: R returns the midpoint of 6 and 7
add("quantile_tie", quantile(survfit(Surv(1:12, rep(1, 12)) ~ 1), 0.5,
                             conf.int = FALSE))
# with entry times, and with weights
fit <- survfit(Surv(entry, time, status) ~ 1)
add("quantile_entry", quantile(fit, probs[1:5], conf.int = FALSE))
fit <- survfit(Surv(time, status) ~ 1, weights = 1 + strata)
add("quantile_weights", quantile(fit, probs[1:5], conf.int = FALSE))

# ---- Hall-Wellner band ---------------------------------------------------------
band <- function(fit, name) {
  b <- km.ci(fit, method = "loghall")
  k <- match(b$time[b$n.event > 0], fit$time)
  add(paste0(name, "_time"), b$time[b$n.event > 0])
  add(paste0(name, "_lower"), b$lower[b$n.event > 0])
  add(paste0(name, "_upper"), b$upper[b$n.event > 0])
}
# km.ci interpolates the critical value in a table: 1.3364 for these data
band(survfit(Surv(T, Status) ~ 1, data = all), "band_bmt")
# and 1.3581 where the band covers almost the whole range of the curve
btime <- 1:100
bstatus <- as.numeric(btime %% 7 != 0)
band(survfit(Surv(btime, bstatus) ~ 1), "band_full")
bentry <- ifelse(btime %% 3 == 0, btime %/% 2, 0)
band(survfit(Surv(bentry, btime, bstatus) ~ 1), "band_entry")

# ---- cumulative incidence with frequency weights ---------------------------------
cause <- ifelse(status == 0, 0, 1 + (seq_len(n) %% 3 == 0))
fw <- 1 + (seq_len(n) - 1) %% 4
fit <- survfit(Surv(time, factor(cause)) ~ 1, weights = fw)
add("cinc_time", fit$time)
add("cinc_1", fit$pstate[, 2])
add("cinc_2", fit$pstate[, 3])

# ---- kernel estimates --------------------------------------------------------------
# The local estimate around a subject is survfit with the kernel weights as
# case weights.  The marginal estimate averages them.
dat <- read.table("survival_data_50_2.csv")
ktime <- dat[, 1]
kstatus <- dat[, 2]
kx <- as.matrix(dat[, 4:5])
m <- length(ktime)
psd <- function(x) sqrt(mean((x - mean(x))^2))
scores <- function(event) {
  predict(coxph(Surv(ktime, event) ~ kx, ties = "breslow",
                control = coxph.control(eps = 1e-12, toler.chol = 1e-13,
                                        iter.max = 50)), type = "lp")
}
kweights <- function(z, i, kernel, bw) {
  p <- ncol(z)
  d <- sweep(z, 2, z[i, ])
  if (kernel == "sum")
    rowSums(exp(-d^2 / (m^(-1 / 3) * bw)^2))
  else
    exp(-rowSums(d^2) / (m^(-1 / (4 + p)) * bw)^2)
}
kfw <- 1 + (seq_len(m) - 1) %% 3
kfw <- kfw / sum(kfw)

z <- cbind(scores(kstatus), scores(1 - kstatus))
etime <- sort(unique(ktime[kstatus == 1]))
add("ksurv_time", etime)
for (kernel in c("sum", "product")) for (bw in c(1, 2)) {
  zz <- if (kernel == "sum") z else sweep(z, 2, apply(z, 2, psd), "/")
  s <- sapply(seq_len(m), function(i) {
    f <- survfit(Surv(ktime, kstatus) ~ 1, weights = kweights(zz, i, kernel, bw))
    summary(f, times = etime, extend = TRUE)$surv
  })
  add(sprintf("ksurv_%s_%d", kernel, bw), rowMeans(s))
  add(sprintf("ksurv_%s_%d_fw", kernel, bw), s %*% kfw)
}

kcause <- ifelse(kstatus == 0, 0, 1 + (seq_len(m) %% 3 == 0))
add("kcinc_time", sort(unique(ktime)))
for (dimred in c(TRUE, FALSE)) for (kernel in c("sum", "product")) for (bw in c(1, 2)) {
  zz <- if (dimred) z else kx
  if (dimred || kernel == "product") zz <- sweep(zz, 2, apply(zz, 2, psd), "/")
  s <- sapply(seq_len(m), function(i) {
    w <- kweights(zz, i, kernel, bw)
    f <- survfit(Surv(ktime, factor(kcause)) ~ 1, weights = w)
    est <- f$pstate[, 2:3]
    # statsmodels carries the local estimate forward once the sum of the
    # weights at risk is below 1
    risk <- sapply(f$time, function(t) sum(w[ktime >= t]))
    last <- sum(risk >= 1)
    if (last < nrow(est))
      est[(last + 1):nrow(est), ] <- rep(est[last, ], each = nrow(est) - last)
    est
  })
  add(sprintf("kcinc_%s_%s_%d", if (dimred) "dimred" else "exog", kernel, bw),
      rowMeans(s))
}

# ---- PHReg.get_distribution -----------------------------------------------------------
# The mean of the distribution is the restricted mean at the last failure time.
dat <- read.table("survival_data_100_5.csv")
y <- Surv(dat[, 1], dat[, 2])
x <- as.matrix(dat[, 4:8])
colnames(x) <- paste0("x", 1:5)
ph <- cbind(data.frame(st = rep(1:2, 50)), x)
ctl <- coxph.control(eps = 1e-12, toler.chol = 1e-13, iter.max = 50)
for (ties in c("breslow", "efron")) {
  md <- coxph(y ~ x1 + x2 + x3 + x4 + x5, data = ph, ties = ties, control = ctl)
  tau <- max(dat[dat[, 2] == 1, 1])
  sf <- survfit(md, newdata = ph[1:20, ])
  add(paste0("dist_mean_", ties), summary(sf, rmean = tau)$table[, "rmean"])
  ev <- sf$n.event > 0
  add(paste0("dist_times_", ties), sf$time[ev])
  add(paste0("dist_surv_", ties), sf$surv[ev, 1:3])
}

write.csv(out, "survfunc_r.csv", row.names = FALSE, quote = FALSE)
