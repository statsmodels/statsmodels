# Reference results for the tests of fit_collinear in test_fit_collinear.py
#
# Run with Rscript from this directory, R 4.6.2. The data are in
# fit_collinear_data.csv, created by generate_fit_collinear_data.py. The script
# writes results_fit_collinear.py.
#
# lm omits the columns that are aliased with preceding columns, and reports NA
# for their coefficients, standard errors, t values, p values and confidence
# limits. NA is written as np.nan.

d <- read.csv("fit_collinear_data.csv")
d$fa <- factor(d$a)
d$fb <- factor(d$b)

out <- file("results_fit_collinear.py", "w")
cat("\"\"\"Results of lm in R for the tests of fit_collinear, created by fit_collinear.R\"\"\"\n\n", file = out)
cat("import numpy as np\n\nnan = np.nan\n\n", file = out)

vec <- function(x) {
  x <- as.numeric(x)
  s <- ifelse(is.na(x), "nan", sprintf("%.15g", x))
  paste0("np.array([", paste(s, collapse = ", "), "])")
}

emit <- function(name, f, newdata = NULL) {
  s <- summary(f)
  cf <- s$coefficients
  full <- matrix(NA_real_, nrow = length(coef(f)), ncol = 4,
                 dimnames = list(names(coef(f)), NULL))
  full[rownames(cf), ] <- cf
  ci <- confint(f)
  cat(sprintf("%s = {\n", name), file = out)
  cat(sprintf("    \"names\": %s,\n", paste0("[", paste0("\"", names(coef(f)), "\"", collapse = ", "), "]")), file = out)
  cat(sprintf("    \"params\": %s,\n", vec(full[, 1])), file = out)
  cat(sprintf("    \"bse\": %s,\n", vec(full[, 2])), file = out)
  cat(sprintf("    \"tvalues\": %s,\n", vec(full[, 3])), file = out)
  cat(sprintf("    \"pvalues\": %s,\n", vec(full[, 4])), file = out)
  cat(sprintf("    \"conf_int\": np.column_stack((%s, %s)),\n",
              vec(ci[, 1]), vec(ci[, 2])), file = out)
  v <- vcov(f, complete = TRUE)
  cat(sprintf("    \"cov_params\": %s.reshape(%d, %d),\n", vec(v), nrow(v), ncol(v)), file = out)
  cat(sprintf("    \"df_resid\": %d,\n", df.residual(f)), file = out)
  cat(sprintf("    \"rank\": %d,\n", f$rank), file = out)
  cat(sprintf("    \"sigma\": %.15g,\n", s$sigma), file = out)
  cat(sprintf("    \"rsquared\": %.15g,\n", s$r.squared), file = out)
  cat(sprintf("    \"rsquared_adj\": %.15g,\n", s$adj.r.squared), file = out)
  cat(sprintf("    \"fvalue\": %.15g,\n", s$fstatistic[1]), file = out)
  cat(sprintf("    \"llf\": %.15g,\n", as.numeric(logLik(f))), file = out)
  cat(sprintf("    \"aic\": %.15g,\n", AIC(f)), file = out)
  cat(sprintf("    \"bic\": %.15g,\n", BIC(f)), file = out)
  a <- anova(f)
  cat(sprintf("    \"anova_rows\": [%s],\n", paste0("\"", rownames(a), "\"", collapse = ", ")), file = out)
  cat(sprintf("    \"anova_df\": %s,\n", vec(a[["Df"]])), file = out)
  cat(sprintf("    \"anova_sumsq\": %s,\n", vec(a[["Sum Sq"]])), file = out)
  cat(sprintf("    \"anova_F\": %s,\n", vec(a[["F value"]])), file = out)
  cat(sprintf("    \"anova_p\": %s,\n", vec(a[["Pr(>F)"]])), file = out)
  if (!is.null(newdata)) {
    p <- suppressWarnings(predict(f, newdata, se.fit = TRUE))
    cat(sprintf("    \"predict\": %s,\n", vec(p$fit)), file = out)
    cat(sprintf("    \"predict_se\": %s,\n", vec(p$se.fit)), file = out)
  }
  cat("}\n\n", file = out)
}

# 1. x3 = x1 + x2 is aliased, the design y ~ x1 + x2 + x3 + x4
f1 <- lm(y ~ x1 + x2 + x3 + x4, data = d)
new1 <- data.frame(x1 = c(1, 2, -0.5), x2 = c(0.5, 0.1, 0.3),
                   x3 = c(1.5, 2.1, -0.2), x4 = c(0, 1, 0.5))
emit("ols_collinear", f1, new1)

# 2. the same with positive weights
f2 <- lm(y ~ x1 + x2 + x3 + x4, data = d, weights = w)
emit("wls_collinear", f2, new1)

# 3. the order of the columns, x3 first: x1 is dropped, not x3
f3 <- lm(y ~ x3 + x2 + x1 + x4, data = d)
emit("ols_reordered", f3)

# 4. two factors with an empty cell
f4 <- lm(yb ~ fa * fb, data = d)
emit("ols_empty_cell", f4)

# 5. a constant and a full set of dummy variables
f5 <- lm(yd ~ d1 + d2 + d3 + z, data = d)
emit("ols_dummies", f5)

close(out)
