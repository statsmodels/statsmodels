# Bootstrap standard errors of the Oaxaca-Blinder decomposition.
# R 4.6.2, oaxaca 0.1.5. Run in this directory after writing the credit card
# data of statsmodels with
#   statsmodels.api.datasets.ccard.load_pandas().data.to_csv("ccard.csv")
#   Rscript generate_results_oaxaca.R
# oaxaca draws its bootstrap samples with sample(1:n, n, replace=TRUE) and
# nothing else uses the generator, so that the same seed gives the rows.
library(oaxaca)
data <- read.csv("ccard.csv")
# group A of oaxaca, the first one, has indicator 0. The owners have the
# larger mean, which is the first group in statsmodels.
data$RENTER <- 1 - data$OWNRENT
R <- 40
set.seed(20240)
res <- oaxaca(AVGEXP ~ AGE + INCOME + INCOMESQ | RENTER, data = data,
              group.weights = 0.3, R = R)
set.seed(20240)
rows <- t(sapply(1:R, function(i) sample(1:nrow(data), nrow(data), TRUE)))
# 0-based rows, one line for each replication
write.table(rows - 1, "oaxaca_bootstrap_rows.csv", sep = ",",
            row.names = FALSE, col.names = FALSE)
options(digits = 15)
print(res$threefold$overall)
# group.weight: 0.5 reimers, -1 neumark, -2 pooled, 0.3 self_submitted. The
# standard errors of the cotton weight use the share of the other group.
print(res$twofold$overall[, 1:5])
print(res$twofold$overall)
