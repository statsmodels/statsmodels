# Knockoff designs, statistics, FDR estimates and thresholds for test_knockoff.py.
# R 4.6.2, knockoff 0.3.6. Run in this directory with
#   Rscript generate_results_knockoff.R
library(knockoff)
options(digits = 16, warn = -1)

set.seed(20242)
n <- 40
p <- 6
unit <- function(x) {
    x <- sweep(x, 2, colMeans(x))
    sweep(x, 2, sqrt(colSums(x^2)), "/")
}
common <- rnorm(n)
x <- round(unit(matrix(rnorm(n * p), n) + common * rep(c(0.5, 2), each = n * p / 2)), 6)
y <- as.vector(round(4 * x[, 1] - 3 * x[, 4] + 0.8 * rnorm(n), 4))
write.table(cbind(y, x), "knockoff_data.csv", sep = ",", row.names = FALSE,
            col.names = c("y", paste0("x", 1:p)))

# The knockoffs differ by a rotation, but t(X) %*% Xk = Sigma - diag(s) does not
for (method in c("equi", "sdp")) {
    kn <- create.fixed(x, method = method)
    cat(method, "s =", format(1 - diag(t(kn$X) %*% kn$Xk), digits = 16), "\n")
}

# Forward selection statistics for x and an arbitrary second design, the
# reversed columns of x with the rows shifted by one.
xk <- x[c(2:n, 1), p:1]
z <- scale(cbind(x, xk)) / sqrt(n - 1)
yc <- y - mean(y)
W <- function(path) {
    rank <- 2 * p + 1 - order(path)
    pmax(rank[1:p], rank[p + 1:p]) * sign(rank[1:p] - rank[p + 1:p])
}
cat("omp=TRUE ", stat.forward_selection(x, xk, yc, omp = TRUE), "\n")
stopifnot(W(knockoff:::fs(z, yc, omp = TRUE)) ==
          stat.forward_selection(x, xk, yc, omp = TRUE))
# With omp=FALSE, stat.forward_selection does not use projections, because its
# columns have the norm sqrt(n - 1). The internal function is called for
# columns with unit norm.
cat("omp=FALSE", W(knockoff:::fs(z, yc, omp = FALSE)), "\n")

# The smallest target FDR that selects each variable, for given statistics.
# The candidates are all values that the estimated FDR can take.
w <- c(5.1, 4.2, 3.9, 3.3, 3.3, -3, 2.8, 2.5, -2.5, 2.2, 1.9, -1.7, 1.4, 1.1,
       -0.9, -0.8, 0.7, 0.4, -0.3, -0.2)
m <- length(w)
targets <- sort(unique(as.vector(outer(0:(m + 1), 1:m, "/"))))
smallest <- function(offset) {
    thresholds <- sapply(targets, function(q) knockoff.threshold(w, q, offset))
    sapply(w, function(v) targets[v >= thresholds][1])
}
print(data.frame(w, fdr = smallest(0), fdrp = smallest(1)))
for (q in c(0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5))
    cat("target", q, "threshold", knockoff.threshold(w, q, 0), "\n")
