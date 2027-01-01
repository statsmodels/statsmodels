# Writes dimred_r.csv, the reference values of the dr and Li and Zhu tests in
# statsmodels/regression/tests/test_dimred.py
#
# R 4.6.2, dr 3.0.11. Run from the root of the statsmodels repository:
#   Rscript statsmodels/regression/tests/results/generate_results_dimred.R
#
# star98 data: share of pupils above the national median in mathematics on
# four district characteristics. Districts with a share that occurred before
# are dropped, so that dr.slices.arc gives the slices of numpy.array_split:
# 295 observations in 6 slices for slice_n=45.
library(dr)

d <- read.csv("statsmodels/datasets/star98/star98.csv")
d$y <- d$PR50M / d$MATHTOT
d <- d[!duplicated(d$y), ]
d <- d[order(d$y), ]
form <- y ~ LOWINC + PERASIAN + PERBLACK + PERHISP
xnames <- all.vars(form)[-1]
n <- nrow(d)
nslices <- n %/% 45

# Columns of unit length with a positive largest element
normalize <- function(evectors) {
  apply(evectors, 2, function(v) {
    v <- v / sqrt(sum(v^2))
    v * sign(v[which.max(abs(v))])
  })
}
rows <- NULL
add <- function(name, evalues, evectors) {
  b <- t(normalize(evectors))
  colnames(b) <- xnames
  rows <<- rbind(rows, data.frame(method = name, eig = evalues, b))
}

# dr ------------------------------------------------------------------------
f <- list()
for (method in c("sir", "save", "phdy", "phdres")) {
  f[[method]] <- dr(form, data = d, method = method, nslices = nslices,
                    slice.function = dr.slices.arc)
}
for (method in c("sir", "phdy", "phdres")) {
  add(method, f[[method]]$evalues, f[[method]]$evectors)
}

# SAVE ----------------------------------------------------------------------
whiten <- function(x) {
  x <- sweep(x, 2, colMeans(x))
  e <- eigen(crossprod(x) / nrow(x), symmetric = TRUE)
  root <- e$vectors %*% diag(1 / sqrt(e$values)) %*% t(e$vectors)
  list(z = x %*% root, root = root)
}
save_kernel <- function(z, slice, ddof) {
  M <- 0
  for (h in unique(slice)) {
    zh <- z[slice == h, ]
    nh <- nrow(zh)
    M <- M + nh / nrow(z) *
      crossprod(diag(ncol(z)) - var(zh) * (nh - 1) / (nh - ddof))
  }
  M
}
w <- whiten(as.matrix(d[, xnames]))
slice <- f$save$slice.info$slice.indicator
# dr divides the covariance within a slice by n_h
e <- eigen(save_kernel(w$z, slice, 0), symmetric = TRUE)
stopifnot(all.equal(e$values, f$save$evalues, tolerance = 1e-12),
          all.equal(normalize(w$root %*% e$vectors),
                    unname(normalize(f$save$evectors)), tolerance = 1e-10))
# statsmodels and equation (2.1) of Li and Zhu (2007) divide it by n_h - 1
e <- eigen(save_kernel(w$z, slice, 1), symmetric = TRUE)
add("save", e$values, w$root %*% e$vectors)

# Bias-corrected SAVE, section 3.2 of Li and Zhu (2007) in their notation:
# c observations in each of H slices. The paper has slices of equal size.
c <- 50
H <- 5
w <- whiten(as.matrix(d[1:(c * H), xnames]))
p <- length(xnames)
Sigma <- Lambda <- V <- matrix(0, p, p)
for (h in 1:H) {
  zh <- w$z[(c * (h - 1) + 1):(c * h), ]
  Sigma <- Sigma + var(zh) / H
  Lambda <- Lambda + var(zh) %*% var(zh) / H
  r <- sweep(zh, 2, colMeans(zh))
  for (j in 1:c) {
    V <- V + tcrossprod(r[j, ]) %*% tcrossprod(r[j, ]) / (H * c)
  }
}
den <- (c - 1)^2 + 1
Lambda <- c * (c - 1) / den * Lambda - (c - 1) / den * V
e <- eigen(diag(p) - 2 * Sigma + Lambda, symmetric = TRUE)
add("csave", e$values, w$root %*% e$vectors)

# Regularized SIR with one direction a of unit length: the slice means are
# projected on S a, S the covariance of the covariates, and sum((P a)^2) is
# added. General purpose minimizer from several starts. The covariates are
# standardized so that the penalty has one scale. eig is the minimum.
x <- scale(as.matrix(d[, xnames]))
S <- cov(x)
m <- apply(x, 2, function(v) tapply(v, slice, mean))
prop <- table(slice) / n
P <- 0.5 * rbind(c(1, -2, 1, 0), c(0, 1, -2, 1))
objective <- function(a, P) {
  a <- a / sqrt(sum(a^2))
  b <- S %*% a
  r <- m - (m %*% b) %*% t(b) / sum(b^2)
  sum(prop * rowSums(r^2)) + sum((P %*% a)^2)
}
for (k in 0:1) {
  set.seed(1)
  best <- list(value = Inf)
  for (i in 1:20) {
    o <- optim(rnorm(p), objective, P = k * P, method = "BFGS",
               control = list(reltol = 1e-15, maxit = 1000))
    if (o$value < best$value) best <- o
  }
  add(paste0("sir_penalty", k), best$value, cbind(best$par))
}

rows[-1] <- lapply(rows[-1], format, digits = 15, trim = TRUE)
write.csv(rows, "statsmodels/regression/tests/results/dimred_r.csv",
          row.names = FALSE, quote = FALSE)
