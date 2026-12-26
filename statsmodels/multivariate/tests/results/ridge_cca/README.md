# R ridge CCA reference values

The fixtures contain raw unstandardized observations and independently computed
R CCA 1.2.2 `rcc` results (R 4.6.2). Inputs are stored at float64 precision;
regeneration needs R, but the Python tests only read the committed values.

Cases:

| Directory | n | p | q | Trace-relative penalties |
|---|---:|---:|---:|---|
| classical | 72 | 6 | 4 | (0, 0) |
| ridge_lowdim | 72 | 6 | 4 | (0.3, 1.2) |
| ridge_wide | 24 | 40 | 31 | (0.3, 1.2) |

`r_results.csv` contains the first three penalized roots and Pearson score
correlations. `r_x_weights.csv` and `r_y_weights.csv` contain the corresponding
coefficients. The tests compare subspaces because signs and score normalization
can differ. The tolerance on R results is 1e-6 relative and 1e-8 absolute for
near-zero numerical quantities.

To regenerate from the inputs in one case directory:

```r
library(CCA) # version 1.2.2
case <- "ridge_lowdim"
x <- as.matrix(read.csv(file.path(case, "x.csv"), header = FALSE))
y <- as.matrix(read.csv(file.path(case, "y.csv"), header = FALSE))
alpha <- if (case == "classical") c(0, 0) else c(0.3, 1.2)
fit <- rcc(x, y, lambda1 = alpha[1] * mean(diag(cov(x))),
           lambda2 = alpha[2] * mean(diag(cov(y))))
fit$cor[1:3]
diag(cor(fit$scores$xscores[, 1:3], fit$scores$yscores[, 1:3]))
fit$xcoef[, 1:3]
fit$ycoef[, 1:3]
```
