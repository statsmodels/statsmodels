# Reference values of the np package for KDEMultivariate,
# KDEMultivariateConditional and KernelReg, written to results_np.csv.
# R 4.6.2, np 0.70.5
# Run in this directory: Rscript generate_results_np.R
#
# results_np.csv has one row for each number, the values of a name are in the
# order in which R stores them (matrices by column).
suppressMessages(library(np))
options(np.messages = FALSE)

results <- list()
add <- function(name, value) results[[name]] <<- as.numeric(value)

# the data of _np_reference_data in test_kernel_regression.py
n <- 30
i <- 1:n
x1 <- 2 * sin(1.3 * i)
x2 <- cos(0.7 * i)
o <- i %% 3
u <- (7 * i) %% 4
y <- sin(x1) + 0.5 * x2 + 0.4 * o - 0.3 * (u == 2) + 0.2 * sin(2.9 * i)
X <- data.frame(x1, x2, o = ordered(o), u = factor(u))
bws <- c(x1 = 0.6, x2 = 0.5, o = 0.3, u = 0.4)
types <- c(x1 = "c", x2 = "c", o = "o", u = "u")

## Densities at fixed bandwidths ----------------------------------------------

# leave-one-out criteria of npudensbw at the bandwidths above
udens_bw <- function(vars, method = "cv.ls") {
  npudensbw(dat = X[vars], bws = bws[vars], bandwidth.compute = FALSE,
            bwmethod = method, ckertype = "gaussian",
            okertype = "wangvanryzin", ukertype = "aitchisonaitken")
}
udens_sets <- list(cc = c("x1", "x2"), u = "u", o = "o", co = c("x1", "o"),
                   cu = c("x1", "u"), ccou = names(X))
for (key in names(udens_sets)) {
  vars <- udens_sets[[key]]
  for (method in c("cv.ls", "cv.ml")) {
    bw <- npudensbw(dat = X[vars], bws = udens_bw(vars, method),
                    eval.only = TRUE)
    add(paste("udens", method, key), bw$fval)
  }
}

# The levels of a discrete variable, and a grid with its spacing for the
# trapezoidal rule of a continuous variable.  The rule is exact to rounding
# for the smooth integrands here, which are 0 at the ends.
support <- function(var) {
  if (types[var] == "c") {
    grid <- seq(-8, 8, by = 0.05)
    return(list(points = data.frame(grid), step = 0.05))
  }
  f <- X[[var]]
  list(points = data.frame(factor(levels(f), levels(f), ordered = is.ordered(f))),
       step = 1)
}

# The integrated squared density of an ordered variable.  npudensbw sums the
# squares over all integers, here they are summed over the observed levels.
o_support <- setNames(support("o")$points, "o")
o_dens <- npudens(bws = udens_bw("o"), tdat = X["o"], edat = o_support)$dens
add("udens squared o", sum(o_dens^2))
g <- support("x1")
squared <- 0
for (level in 0:2) {
  edat <- data.frame(x1 = g$points[[1]], o = o_support[rep(level + 1, nrow(g$points)), ])
  dens <- npudens(bws = udens_bw(c("x1", "o")), tdat = X[c("x1", "o")], edat = edat)$dens
  squared <- squared + sum(dens^2) * g$step
}
add("udens squared co", squared)

# The cdf of an ordered or unordered variable: the sum over the observed levels
# up to the evaluation point of the kernel estimates, with the normal cdf for
# x1.  See test_cdf_discrete_np for npudist.
for (var in c("o", "u")) {
  vars <- c("x1", var)
  cdf <- numeric(n)
  for (level in levels(X[[var]])) {
    edat <- X[vars]
    edat[[var]][] <- level
    part <- npksum(bws = as.numeric(bws[vars]), txdat = X[vars], exdat = edat,
                   operator = c("integral", "normal"),
                   bandwidth.divide = TRUE, ckertype = "gaussian",
                   okertype = "wangvanryzin", ukertype = "aitchisonaitken")
    cdf <- cdf + part$ksum / n * (as.numeric(level) <= as.numeric(as.character(X[[var]])))
  }
  add(paste("udist c", var, sep = ""), cdf)
}

# conditional density and cdf, and the leave-one-out criteria from the fits
cdens <- function(dep, indep, train, edep, eindep) {
  bw <- npcdensbw(ydat = X[dep], xdat = X[indep], bws = bws[c(dep, indep)],
                  bandwidth.compute = FALSE,
                  cxkertype = "gaussian", cykertype = "gaussian",
                  oxkertype = "wangvanryzin", oykertype = "wangvanryzin",
                  uxkertype = "aitchisonaitken", uykertype = "aitchisonaitken")
  npcdens(bws = bw, txdat = X[train, indep, drop = FALSE],
          tydat = X[train, dep, drop = FALSE], exdat = eindep, eydat = edep)$condens
}
cdens_sets <- list(c_u = c("x1", "u"), c_o = c("x1", "o"), c_c = c("x1", "x2"),
                   u_c = c("u", "x1"), o_c = c("o", "x1"),
                   u_co = c("u", "x1", "o"), o_uc = c("o", "u", "x1"))
for (key in names(cdens_sets)) {
  dep <- cdens_sets[[key]][1]
  indep <- cdens_sets[[key]][-1]
  add(paste("cdens", key), cdens(dep, indep, i, X[dep], X[indep]))
  g <- support(dep)
  points <- setNames(g$points, dep)
  # npcdensbw takes the squared density of cv.ls from all observations, Hall,
  # Racine and Li (2004) and statsmodels leave out observation j also there
  ls <- ml <- 0
  for (j in i) {
    at <- X[j, indep, drop = FALSE]
    dens <- cdens(dep, indep, -j, points, at[rep(1, nrow(points)), , drop = FALSE])
    fj <- cdens(dep, indep, -j, X[j, dep, drop = FALSE], at)
    ls <- ls + (sum(dens^2) * g$step - 2 * fj) / n
    ml <- ml + log(fj)
  }
  add(paste("cdens cv.ls", key), ls)
  add(paste("cdens cv.ml", key), ml)
  if (dep %in% c("o", "u")) {
    cdf <- numeric(n)
    for (level in levels(X[[dep]])) {
      edat <- X[dep]
      edat[[dep]][] <- level
      cdf <- cdf + cdens(dep, indep, i, edat, X[indep]) *
        (as.numeric(level) <= as.numeric(as.character(X[[dep]])))
    }
    add(paste("cdist", key), cdf)
  }
}
bw <- npcdistbw(ydat = X["x1"], xdat = X["u"], bws = bws[c("x1", "u")],
                bandwidth.compute = FALSE, uxkertype = "aitchisonaitken")
add("cdist c_u", npcdist(bws = bw, txdat = X["u"], tydat = X["x1"])$condist)

add("normal-reference", npudensbw(dat = X[1:2], bwmethod = "normal-reference")$bw)

# standard error of the density estimate, for density_var
for (kernel in c("gaussian", "epanechnikov", "uniform")) {
  bw <- npudensbw(dat = x1, bws = 0.4, bandwidth.compute = FALSE,
                  ckertype = kernel)
  fit <- npudens(bws = bw, tdat = x1, edat = c(-1.5, -0.2, 0.9))
  add(paste("se dens", kernel), fit$dens)
  add(paste("se derr", kernel), fit$derr)
}

## Bandwidth criteria of the regression ---------------------------------------

# the criterion of npregbw at the bandwidths that it selects
reg_sets <- list(cc = c("x1", "x2"), cu = c("x1", "u"), ccou = names(X))
for (key in names(reg_sets)) {
  for (regtype in c("lc", "ll")) {
    for (method in c("cv.ls", "cv.aic")) {
      # the local linear bandwidths with all variables are infinite
      if (key == "ccou" && regtype == "ll") next
      bw <- npregbw(xdat = X[reg_sets[[key]]], ydat = y, regtype = regtype,
                    bwmethod = method, nmulti = 3, ckertype = "gaussian",
                    okertype = "liracine", ukertype = "liracine")
      add(paste("reg", method, regtype, key), c(bw$fval, bw$bw))
    }
  }
}

## Significance tests ---------------------------------------------------------

reg_bw <- function(xdat, regtype) {
  npregbw(xdat = xdat, ydat = y, bws = bws[names(xdat)],
          bandwidth.compute = FALSE, regtype = regtype, ckertype = "gaussian",
          okertype = "wangvanryzin", ukertype = "aitchisonaitken")
}
reg_fit <- function(xdat, ydat, regtype, exdat = xdat) {
  npreg(bws = reg_bw(xdat, regtype), txdat = xdat, tydat = ydat, exdat = exdat,
        gradients = TRUE)
}
# the statistic of continuous variables, the sum over the variables of the mean
# squared gradients
stat_c <- function(xdat, ydat, regtype, tested) {
  grad <- gradients(reg_fit(xdat, ydat, regtype))
  sum(colMeans(grad[, tested, drop = FALSE]^2))
}
# the statistic of a discrete variable, the mean of the sum over the levels of
# the squared differences to the first level (Racine, Hart and Li 2006)
level_fits <- function(ydat, regtype, tested) {
  sapply(levels(X[[tested]]), function(level) {
    exdat <- X
    exdat[[tested]][] <- level
    reg_fit(X, ydat, regtype, exdat)$mean
  })
}
stat_d <- function(ydat, regtype, tested) {
  fits <- level_fits(ydat, regtype, tested)
  mean(rowSums((fits - fits[, 1])^2))
}
# the bootstrap draws, the same as in _SigTestDraws of the tests
draw_index <- function(b) (i^2 + 3 * b * i + b) %% n + 1
draw_uniform <- function(b) ((i * (7 * b + 3)) %% 31) / 31

nboot <- 9
for (regtype in c("lc", "ll")) {
  # npsigtest gives the mean over the tested variables, for one variable it is
  # compared in test_kernelreg_continuous_np
  bw <- reg_bw(X, regtype)
  test <- npsigtest(bws = bw, xdat = X, ydat = y, pivot = FALSE, joint = TRUE,
                    index = 1:2, boot.num = 9)
  add(paste("sig In joint", regtype), test$In)
  for (tested in list(1, 1:2)) {
    # the restricted fit has the other variables only, without a continuous
    # variable the local linear fit is the local constant fit
    fit <- reg_fit(X[-tested], y, if (length(tested) == 2) "lc" else regtype)$mean
    resid <- y - fit
    resid <- resid - mean(resid)
    dist <- sapply(1:nboot, function(b) {
      stat_c(X, fit + resid[draw_index(b)], regtype, tested)
    })
    add(paste("sig c", regtype, length(tested)),
        c(stat_c(X, y, regtype, tested), dist))
  }
  for (tested in c("o", "u")) {
    fit <- rowMeans(level_fits(y, regtype, tested))
    resid <- y - fit
    resid <- resid - mean(resid)
    dist <- sapply(1:nboot, function(b) {
      low <- draw_uniform(b) < (1 + sqrt(5)) / (2 * sqrt(5))
      stat_d(fit + resid * ifelse(low, (1 - sqrt(5)) / 2, (1 + sqrt(5)) / 2),
             regtype, tested)
    })
    add(paste("sig", tested, regtype), c(stat_d(y, regtype, tested), dist))
  }
}

# pivot=True: the statistic divided by its standard deviation in nres pairs
# bootstrap samples, drawn before the residuals of the next sample
nres <- 3
count <- 0
next_index <- function() {
  count <<- count + 1
  draw_index(count)
}
X12 <- X[1:2]
stat_pivot <- function(ydat) {
  lambda <- replicate(nres, {
    index <- next_index()
    stat_c(X12[index, ], ydat[index], "lc", 1)
  })
  stat_c(X12, ydat, "lc", 1) / sqrt(mean((lambda - mean(lambda))^2))
}
stat <- stat_pivot(y)
fit <- reg_fit(X12[2], y, "lc")$mean
resid <- y - fit - mean(y - fit)
dist <- numeric(3)
for (b in 1:3) {
  ydat <- fit + resid[next_index()]
  dist[b] <- stat_pivot(ydat)
}
add("sig pivot", c(stat, dist))

write.csv(data.frame(name = rep(names(results), lengths(results)),
                     value = format(unlist(results), digits = 15, trim = TRUE)),
          "results_np.csv", row.names = FALSE, quote = FALSE)
