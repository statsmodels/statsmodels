# I2, H2 and study weights for the Paule-Mandel estimate, and effect sizes with
# a zero cell correction, for test_meta.py.
# R 4.6.2, metafor 5.0.1, meta 8.5.0. Run in this directory with
#   Rscript generate_results_meta.R
library(metafor)
library(meta)
options(digits = 16)

# TestMetaK1
y <- c(61.00, 61.40, 62.21, 62.30, 62.34, 62.60, 62.70, 62.84, 65.90)
v <- c(0.2025, 1.2100, 0.0900, 0.2025, 0.3844, 0.5625, 0.0676, 0.0225, 1.8225)
control <- list(tol = 1e-12)
# method.I2 = "Q" is the default of meta, "tau2" is the definition of metafor
for (method.I2 in c("Q", "tau2")) {
    res <- metagen(y, sqrt(v), method.tau = "PM", method.I2 = method.I2,
                   control = control)
    print(c(tau2 = res$tau2, I2 = res$I2, H = res$H))
}
res <- rma(y, v, method = "PM", control = control)
print(c(tau2 = res$tau2, I2 = res$I2, H2 = res$H2))
print(as.vector(weights(rma(y, v, method = "FE"))))
print(as.vector(weights(res)))

# Zero cell corrections. metafor does not correct RD and AS by default, and has
# no treatment arm correction. meta has it for OR and RR; for RD it corrects
# only the standard error and for ASD nothing.
dat <- data.frame(count1 = c(0, 3, 0, 20, 9, 7), nobs1 = c(20, 40, 25, 20, 45, 30),
                  count2 = c(3, 0, 0, 12, 1, 30), nobs2 = c(60, 40, 50, 31, 15, 30))
out <- NULL
stat <- c(RD = "diff", RR = "risk-ratio", OR = "odds-ratio", AS = "arcsin")
for (m in names(stat)) {
    es <- escalc(m, ai = count1, n1i = nobs1, ci = count2, n2i = nobs2,
                 data = dat, to = "only0", add = 0.5)
    out <- rbind(out, data.frame(statistic = stat[[m]], correction = "0.5", dat,
                                 eff = as.vector(es$yi), var_eff = es$vi))
}
for (m in c("RR", "OR")) {
    es <- metabin(count1, nobs1, count2, nobs2, data = dat, sm = m,
                  method = "Inverse", incr = "TACC", allstudies = TRUE,
                  RR.Cochrane = TRUE)
    out <- rbind(out, data.frame(statistic = stat[[m]], correction = "tac", dat,
                                 eff = es$TE, var_eff = es$seTE^2))
}
write.csv(out, "effectsize_zero_correction_r.csv", row.names = FALSE)
