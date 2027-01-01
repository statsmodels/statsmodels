# Average marginal effects of GLMs with frequency weights, used in
# tests/test_margins.py. Each observation is repeated as often as its weight.
#
# Run from this directory: Rscript generate_results_margins_weights.R
library(marginaleffects)
d <- read.csv("../../../genmod/tests/results/stata_lbw_glm.csv")
d$bwt <- d$bwt / 1000
# frequency weights between 1 and 4
d$w <- 1 + d$ptl
dx <- d[rep(seq_len(nrow(d)), d$w), ]
ctl <- glm.control(epsilon = 1e-15, maxit = 100)
formulas <- list(poisson = ftv ~ age + lwt + smoke, gamma = bwt ~ age + lwt + smoke,
                 invgauss = bwt ~ age + lwt + smoke)
families <- list(poisson = poisson(), gamma = Gamma("log"), invgauss = inverse.gaussian("log"))
richardson <- list("richardson")
rows <- NULL
# smoke is binary, its effect is the discrete change from 0 to 1
add <- function(case, option, r) {
  r <- r[match(c("age", "lwt", if (grepl("dydx", option)) "smoke"), r$term), ]
  rows <<- rbind(rows, data.frame(case = case, option = option, term = r$term,
    effect = sprintf("%.10g", r$estimate), se = sprintf("%.10g", r$std.error)))
}
for (case in names(formulas)) {
  m <- glm(formulas[[case]], families[[case]], dx, control = ctl)
  for (slope in c("dydx", "eyex"))
    add(case, slope, as.data.frame(avg_slopes(m, variables = c("age", "lwt", "smoke"),
      slope = slope, eps = 1e-4, numderiv = richardson)))
  # at the mean of the regressors
  at <- as.data.frame(as.list(colMeans(dx[, c("age", "lwt", "smoke")])))
  add(case, "mean", as.data.frame(slopes(m, newdata = at, eps = 1e-4,
      variables = c("age", "lwt"), numderiv = richardson)))
  if (case == "poisson") {
    # the same with weights in glm and wts in marginaleffects
    mw <- glm(formulas[[case]], families[[case]], d, weights = w, control = ctl)
    r <- avg_slopes(mw, wts = "w", eps = 1e-4, numderiv = richardson)
    r <- r[match(c("age", "lwt", "smoke"), r$term), ]
    print(all.equal(r$estimate, as.numeric(rows$effect[1:3]), tolerance = 1e-8))
    print(all.equal(r$std.error, as.numeric(rows$se[1:3]), tolerance = 1e-8))
  }
}
write.csv(rows, "results_margins_weights.csv", row.names = FALSE, quote = FALSE)
cat(R.version.string, "\nmarginaleffects", format(packageVersion("marginaleffects")), "\n")
