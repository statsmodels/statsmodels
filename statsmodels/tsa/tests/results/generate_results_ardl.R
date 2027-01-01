## Reference values for ARDL, UECM and ardl_select_order
##
## R 4.6.2, ARDL 0.2.5, dynlm 0.3-6, sandwich 3.1-3, msm, jsonlite
## Run from this directory: Rscript generate_results_ardl.R
## Writes results_ardl_r.json and results_ardl_bounds_r.csv
##
## The data are the Danish money demand data of statsmodels. The frequency is
## set to 1 so that trend() is 1, 2, ..., as in statsmodels.
suppressPackageStartupMessages({
  library(ARDL)
  library(dynlm)
  library(sandwich)
})

d <- read.csv("../../../datasets/danish_data/data.csv", fileEncoding = "UTF-8-BOM")
nobs <- nrow(d)
q <- (seq_len(nobs) - 1) %% 4 + 1 # the sample starts in 1974Q1
d <- cbind(d[c("lrm", "lry", "lpy", "ibo", "ide")],
           s2 = 1 * (q == 2), s3 = 1 * (q == 3), s4 = 1 * (q == 4))
z <- ts(d, start = 1, frequency = 1)

## Names of the parameters in statsmodels
sm_names <- function(x) {
  x <- sub("^L\\((\\w+), (\\d)\\)$", "\\1.L\\2", x)
  x <- sub("^(lry|ibo|ide)$", "\\1.L0", x)
  x <- sub("^d\\(L\\((\\w+), (\\d)\\)\\)$", "D.\\1.L\\2", x)
  x <- sub("^d\\((\\w+)\\)$", "D.\\1.L0", x)
  x <- sub("^s(\\d)$", "s(\\1,4)", x)
  x[x == "(Intercept)"] <- "const"
  x[x %in% c("trend(lrm)", "t1")] <- "trend"
  x[x == "t2"] <- "trend_squared"
  x
}
est <- function(m, ar) {
  names(m$coefficients) <- sm_names(names(m$coefficients))
  s <- summary(m)$coefficients
  n <- length(resid(m))
  list(
    params = as.list(coef(m)), bse = as.list(s[, 2]), pvalues = as.list(s[, 4]),
    lower = as.list(confint(m)[, 1]), upper = as.list(confint(m)[, 2]),
    bse_hc1 = as.list(setNames(sqrt(diag(vcovHC(m, type = "HC1"))), rownames(s))),
    llf = as.numeric(logLik(m)), aic = AIC(m), bic = BIC(m),
    hqic = AIC(m, k = 2 * log(log(n))),
    roots_abs = sort(Mod(polyroot(c(1, -unname(coef(m)[ar])))))
  )
}
order <- c(3, 1, 3, 2)
formulas <- list(
  n = lrm ~ lry + ibo + ide - 1,
  c = lrm ~ lry + ibo + ide,
  ct = lrm ~ lry + ibo + ide + trend(lrm),
  fixed_seasonal = lrm ~ lry + ibo + ide | s2 + s3 + s4 + lpy
)
ar <- list(n = 1:3, c = 2:4, ct = 3:5, fixed_seasonal = 2:4)

out <- list(ardl = list(), forecast = list(), lr = list(), bounds_robust = list())
for (nm in names(formulas)) {
  m <- ardl(formulas[[nm]], data = z, order = order)
  out$ardl[[nm]] <- est(m, ar[[nm]])
  # The last 5 periods are forecast with their observed regressors
  xvars <- c("lry", "ibo", "ide", if (nm == "fixed_seasonal") c("s2", "s3", "s4", "lpy"))
  m50 <- ardl(formulas[[nm]], data = window(z, 1, 50), order = order)
  out$forecast[[nm]] <- as.numeric(predict(m50, newdata = d[51:55, xvars]))
}

## Models that ARDL does not offer: no contemporaneous regressors (causal) and
## a quadratic trend, estimated with dynlm
z2 <- cbind(z, t1 = seq_len(nobs), t2 = seq_len(nobs)^2)
colnames(z2) <- c(colnames(z), "t1", "t2")
out$ardl$causal <- est(
  dynlm(lrm ~ L(lrm, 1) + L(lrm, 2) + L(lry, 1) + L(lry, 2) + L(ibo, 1) +
          L(ibo, 2) + L(ibo, 3) + L(ide, 1), data = z2), 2:3)
out$ardl$ctt <- est(
  dynlm(lrm ~ t1 + t2 + L(lrm, 1) + L(lrm, 2) + lry + L(lry, 1) + L(lry, 2) + ibo +
          L(ibo, 1) + ide + L(ide, 1),
        data = z2), 4:5)

## Long-run (levels) multipliers and their delta method covariance
for (nm in c("n", "c", "ct")) {
  u <- uecm(formulas[[nm]], data = z, order = order)
  kw <- u$parsed_formula$kw
  lr <- multipliers(u, type = "lr")
  hc1 <- multipliers(u, type = "lr", vcov_matrix = vcovHC(u, type = "HC1"))
  ## The covariance of use_t=False divides the sum of squares by nobs
  n <- length(resid(u))
  df <- df.residual(u)
  mle <- multipliers(u, type = "lr", vcov_matrix = vcov(u) * df / n)
  num <- setdiff(1:(kw + 4), kw + 1)
  g <- lapply(num, function(i) as.formula(sprintf("~ -x%d / x%d", i, kw + 1)))
  stopifnot(all.equal(msm::deltamethod(g, coef(u), vcov(u)), lr[["Std. Error"]]))
  out$lr[[nm]] <- list(
    term = lr$Term, estimate = lr$Estimate, bse = lr[["Std. Error"]],
    tvalues = lr[["t value"]], pvalues = lr[["Pr(>|t|)"]],
    bse_hc1 = hc1[["Std. Error"]],
    conf_int_t = cbind(lr$Estimate - qt(0.975, df) * lr[["Std. Error"]],
                       lr$Estimate + qt(0.975, df) * lr[["Std. Error"]]),
    conf_int_z = cbind(lr$Estimate - qnorm(0.975) * mle[["Std. Error"]],
                       lr$Estimate + qnorm(0.975) * mle[["Std. Error"]]),
    cov = msm::deltamethod(g, coef(u), vcov(u), ses = FALSE)
  )
  levels <- summary(u)$coefficients
  rownames(levels) <- sm_names(rownames(levels))
  out$uecm[[nm]] <- list(params = as.list(levels[, 1]), bse = as.list(levels[, 2]))
  case <- c(n = 1, c = 2, ct = 4)[[nm]]
  out$lr[[nm]]$coint_eq <- as.numeric(coint_eq(u, case = case))
}

## Bounds F statistic with a robust covariance
for (case in 1:5) {
  u <- uecm(formulas[[c("n", "c", "c", "ct", "ct")[case]]], data = z, order = order)
  f <- function(v) as.numeric(bounds_f_test(u, case = case, vcov_matrix = v)$statistic)
  out$bounds_robust[[as.character(case)]] <- list(
    HC0 = f(vcovHC(u, type = "HC0")), HC3 = f(vcovHC(u, type = "HC3")),
    HAC = f(NeweyWest(u, lag = 4, prewhite = FALSE, adjust = FALSE))
  )
}

## Order selection over the complete grid, common sample of observations 4, ..., 55
for (sel in c("AIC", "BIC")) {
  a <- auto_ardl(lrm ~ lry + ibo + ide, data = z, max_order = 3, grid = TRUE,
                 selection = sel, start = 4)
  top <- as.data.frame(a$top_orders)
  out$select[[tolower(sel)]] <- list(order = unname(as.matrix(top[, 1:4])), value = top[, 5])
}

## Critical values: those of ARDL (simulated) and of Pesaran, Shin and Smith
## (2001), Tables CI(i)-CI(v), as reported by bounds_f_test. The data only set k.
set.seed(0)
tab <- NULL
x <- ts(cbind(y = cumsum(rnorm(100)), apply(matrix(rnorm(1000), 100), 2, cumsum)))
colnames(x) <- c("y", paste0("x", 1:10))
for (k in 1:10) {
  rhs <- paste(paste0("x", 1:k), collapse = " + ")
  for (case in 1:5) {
    f <- as.formula(paste("y ~", rhs, c("- 1", "", "", "+ trend(y)", "+ trend(y)")[case]))
    m <- ardl(f, data = x, order = rep(1, k + 1))
    for (alpha in c(0.1, 0.05, 0.025, 0.01)) {
      b <- bounds_f_test(m, case = case, alpha = alpha, pvalue = FALSE)
      tab <- rbind(tab, data.frame(
        k = k, case = case, alpha = alpha,
        lower = b$parameters[[1]], upper = b$parameters[[2]],
        pss_lower = b$PSS2001parameters[[1]], pss_upper = b$PSS2001parameters[[2]]))
    }
  }
}
write.csv(tab, "results_ardl_bounds_r.csv", row.names = FALSE)

## Finite-sample critical values (exact = TRUE), k = 3 and 40,000 replications.
## bounds_f_test runs this simulation for one alpha at a time.
alpha <- c(0.1, 0.05, 0.01)
out$exact <- lapply(1:5, function(case) {
  b <- ARDL:::f_bounds_sim(case = case, k = 3, alpha = alpha, T = 52, R = 40000)
  list(lower = b$f_bounds$I0[1:3], upper = b$f_bounds$I1[1:3])
})
jsonlite::write_json(out, "results_ardl_r.json", digits = NA, auto_unbox = TRUE)
