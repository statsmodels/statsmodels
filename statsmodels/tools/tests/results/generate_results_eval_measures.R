# Reference values for iqr and rmspe in ../test_eval_measures.py
# R 4.6.2, MLmetrics 1.1.3
# Run: Rscript generate_results_eval_measures.R
options(digits = 16)
y <- c(12.1, 8.4, -3.7, 5.2, 9.9, 14.3, -1.8, 7.7, 2.6, 11.5, 4.1, 6.8, 10.4)
y_hat <- c(11.2, 9.1, -3.1, 5.9, 9.2, 15.8, -2.3, 7.1, 3.3, 11.9, 3.2, 7.5, 9.6)
# sample sizes with n = 1 (mod 4), where the quartiles are order statistics
for (n in c(5, 9, 13)) cat("IQR", n, IQR((y - y_hat)[1:n], type = 7), "\n")
cat("RMSPE", MLmetrics::RMSPE(y_pred = y_hat, y_true = y), "\n")
