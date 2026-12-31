# Options of MSTL, written to mstl_options_results.csv. The first six weeks
# of the hourly data in mstl_elec_vic.csv; every 25th observation is saved.
# R 4.6.2, forecast 9.1.0.
# Run from the directory of this file: Rscript generate_results_mstl.R
suppressMessages(library(forecast))
v <- read.csv("mstl_elec_vic.csv")$y
data <- function(n) msts(v[1:n], seasonal.periods = c(24, 168))
jumps <- list(s.jump = 1, t.jump = 1, l.jump = 1)
fit <- function(..., n = 1008) do.call(mstl, c(list(data(n), ...), jumps))
res <- list(
  lambda = fit(lambda = 0.5),
  `lambda-negative` = fit(lambda = -0.3),
  `iterate-1` = fit(iterate = 1),
  `iterate-4` = fit(iterate = 4),
  windows = fit(s.window = c(7, 35)),
  ## The stl of R sorts with the original Fortran code, whose median of the
  ## absolute residuals is wrong if the sample size is even, see STL
  robust = fit(robust = TRUE, n = 1007)
)
keep <- seq(1, 1001, by = 25)
out <- do.call(rbind, lapply(names(res), function(nm) data.frame(
  case = nm, index = keep - 1,
  apply(res[[nm]][keep, -1], 2, function(v) sprintf("%.15g", v))
)))
write.csv(out, "mstl_options_results.csv", row.names = FALSE, quote = FALSE)
