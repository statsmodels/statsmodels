# Reference values for test_anova.py, Anova tables of WLS and GLS models.
# Run in this directory: Rscript generate_results_anova_weighted.R
# R 4.6.2, car 3.1-5, nlme 3.1-170
suppressPackageStartupMessages({library(car); library(nlme)})
options(digits = 15, contrasts = c("contr.sum", "contr.poly"))

d <- read.table("data.dat", header = TRUE)
d$Duration <- factor(d$Duration); d$Weight <- factor(d$Weight)
d$logDays <- log(d$Days + 1)
# without rows 1 to 3 the design is unbalanced
d <- d[4:60, ]
d$obs <- seq_len(nrow(d))
show <- function(name, x) {
  cat("\n#", name, "\n"); print(as.data.frame(x), digits = 15)
}

m <- lm(logDays ~ Duration * Weight, d, weights = ID)
show("WLS typ 2", Anova(m, type = 2))
show("WLS typ 3", Anova(m, type = 3))

# GLS with known correlation 0.5^|i - j|. sigma^2 is the REML estimate, the
# residual sum of squares divided by nobs - k_vars, as in statsmodels.
fit <- gls(logDays ~ Duration * Weight, d, method = "REML",
           correlation = corAR1(0.5, ~ obs, fixed = TRUE))
cat("\nsigma^2", fit$sigma^2, "\n")
show("GLS typ 1", anova(fit, type = "sequential"))
show("GLS typ 3", anova(fit, type = "marginal"))
show("GLS typ 2 Chisq", Anova(fit, type = 2))
show("GLS typ 3 Chisq", Anova(fit, type = 3))

# GLSAR with rho = 0.5 drops the first observation: OLS of the
# quasi-differenced data, each term is a matrix
y <- d$logDays; x <- model.matrix(m); a <- attr(x, "assign"); n <- nrow(d)
qd <- function(z) z[-1, , drop = FALSE] - 0.5 * z[-n, , drop = FALSE]
xs <- qd(x)
term <- lapply(0:3, function(j) xs[, a == j, drop = FALSE])
mar <- lm(qd(cbind(y)) ~ 0 + term[[1]] + term[[2]] + term[[3]] + term[[4]])
show("GLSAR typ 1", anova(mar))
