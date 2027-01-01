# Reference values for banddepth, fboxplot, hdrboxplot and mean_diff_plot in
# ../test_functional.py and ../test_agreement.py
# R 4.6.2, fda 6.3.0, roahd 1.4.3, ddalpha 1.3.16, ks 1.15.4,
# BlandAltmanLeh 0.3.1, blandr 0.6.0
# Run in this directory: Rscript generate_results_functional.R
# Writes functional_curves.csv, functional_elnino.csv, functional_hdr.csv and
# prints the values that are in the test modules.
options(digits = 15)
write <- function(x, name) {
  write.csv(format(x, digits = 15, trim = TRUE), name, row.names = FALSE, quote = FALSE)
}

# Band depth BD2: ddalpha counts the pairs of curves that enclose a curve.
# fda::fbplot(method = "BD2") and roahd::BD use shortcuts that need curves that
# do not cross (the smallest rank, and the curves that are above or below at all
# points), and differ from this count and from each other for the data here.
bd2 <- function(x) {
  grid <- seq_len(ncol(x))
  curves <- lapply(seq_len(nrow(x)), function(i) list(args = grid, vals = unname(x[i, ])))
  depth <- ddalpha::depthf.BD(curves, curves, range = range(grid), d = ncol(x))
  # the count is divided by the number of pairs in single precision
  npairs <- choose(nrow(x), 2)
  round(depth * npairs) / npairs
}

# Curves without ties (one curve in each row), with an even number of curves
set.seed(90211)
npts <- 8
curves <- t(replicate(24, 3 * rnorm(1) + 0.8 * cumsum(rnorm(npts))))
curves <- round(curves, 6)
stopifnot(all(apply(curves, 2, function(x) !anyDuplicated(x))))
colnames(curves) <- paste0("t", 1:npts)
fb <- fda::fbplot(t(curves), method = "MBD", plot = FALSE)
stopifnot(all.equal(fb$depth, roahd::MBD(curves)))
write(data.frame(curves, mbd = fb$depth, bd2 = bd2(curves)), "functional_curves.csv")

# El Nino data. Many values are tied: fda uses average ranks, roahd counts a
# value that is equal to a bounding curve as inside the band.
elnino <- read.csv("../../../datasets/elnino/elnino.csv")
sst <- as.matrix(elnino[, -1])
nobs <- nrow(sst)
mbd <- roahd::MBD(sst, manage_ties = TRUE)

# HDR boxplot: principal components of the standardized data, scores with sum
# of squares 1 and the sign of the loading of January positive, density
# estimate with a diagonal normal kernel
pc <- prcomp(sst, scale. = TRUE)
sgn <- sign(pc$rotation[1, 1:2])
len <- sqrt(colSums(pc$x[, 1:2]^2))
scores <- sweep(pc$x[, 1:2], 2, sgn / len, "*")
bw <- c(0.05, 0.06)
density <- ks::kde(scores, H = diag(bw^2), eval.points = scores, binned = FALSE)$estimate
# the same estimate at one point, ks::kde is slow for the searches below
kde <- function(u) {
  mean(dnorm(u[1], scores[, 1], bw[1]) * dnorm(u[2], scores[, 2], bw[2]))
}
stopifnot(all.equal(density, unname(apply(scores, 1, kde)), tolerance = 1e-12))
write(data.frame(year = elnino$YEAR, mbd = mbd, bd2 = bd2(sst)), "functional_elnino.csv")

# Outliers of the functional boxplot, as indices from 0
for (f in c(0.5, 0.79, 1, 1.25, 1.5, 2)) {
  cat("fbplot El Nino, factor", f, ":",
      fda::fbplot(t(sst), depth = mbd, factor = f, plot = FALSE)$outpoint - 1, "\n")
}
for (f in c(0.25, 0.5, 1, 1.5)) {
  cat("fbplot curves, factor", f, ":",
      fda::fbplot(t(curves), factor = f, plot = FALSE)$outpoint - 1, "\n")
}

curve <- function(u) {
  drop(pc$center + pc$scale * (pc$rotation[, 1:2] %*% (u * sgn * len)))
}
# median curve: the mode of the density
start <- scores[which.max(density), ]
mode <- optim(start, function(u) -log(kde(u)), method = "BFGS",
              control = list(reltol = 1e-16, parscale = bw))$par

# HDR with coverage p: density above its (1 - p) quantile at the data. The
# extremes of a linear function over the region are on its boundary, which is
# found on rays from the mode.
extremes <- function(p) {
  # 60 * (1 - p) is an integer: the quantile is an order statistic
  level <- sort(density)[round((nobs - 1) * (1 - p)) + 1]
  radius <- function(a) {
    ray <- c(cos(a), sin(a))
    grid <- seq(0, 1, length.out = 101)
    above <- sapply(grid, function(r) kde(mode + r * ray)) >= level
    last <- max(which(above)) # outermost crossing
    uniroot(function(r) kde(mode + r * ray) - level, grid[last + 0:1], tol = 1e-13)$root
  }
  angles <- seq(0, 2 * pi, length.out = 361)
  radii <- sapply(angles, radius)
  boundary <- sweep(radii * cbind(cos(angles), sin(angles)), 2, mode, "+")
  values <- apply(boundary, 1, curve)
  one <- function(j, sgn) {
    a <- angles[which.max(sgn * values[j, ])]
    f <- function(a) sgn * curve(mode + radius(a) * c(cos(a), sin(a)))[j]
    sgn * optimize(f, a + c(-1, 1) * 0.03, maximum = TRUE, tol = 1e-9)$objective
  }
  cbind(sup = sapply(1:ncol(sst), one, 1), inf = sapply(1:ncol(sst), one, -1))
}
hdr <- data.frame(median = curve(mode), hdr_50 = extremes(0.5),
                  hdr_75 = extremes(0.75), hdr_90 = extremes(0.9))
write(hdr, "functional_hdr.csv")
for (alpha in c(0.05, 0.07, 0.1)) {
  cat("outliers, coverage", 1 - alpha, ":",
      elnino$YEAR[density < quantile(density, alpha)], "\n")
}

# Bland-Altman statistics of the peak expiratory flow rates of
# Bland and Altman (1986), first readings of the two meters
pefr <- BlandAltmanLeh::bland.altman.PEFR
cat("large:", pefr$bigger.first, "\nmini:", pefr$smaller.first, "\n")
for (two in c(1.96, 2)) {
  print(BlandAltmanLeh::bland.altman.stats(pefr$bigger.first, pefr$smaller.first, two = two)$lines)
}
blandr <- blandr::blandr.statistics(pefr$bigger.first, pefr$smaller.first)
print(c(blandr$lowerLOA, blandr$bias, blandr$upperLOA))
