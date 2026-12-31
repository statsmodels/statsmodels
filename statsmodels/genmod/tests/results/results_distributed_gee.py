"""
Reference values for ``DistributedGEE`` from R ``geepack`` 1.3.13.

The data are deterministic, so that R and ``make_reference_data`` in
``test_distributed_gee.py`` build the same values. The model is
``y ~ x1 + x2`` with an independence working correlation, for which the
estimate and the robust covariance of ``DistributedGEE`` converge to those
of the full-data GEE. The values are the "Estimate" and "Std.err" columns of
``summary(geeglm(...))``, the sandwich standard errors of ``geeglm``, which
``DistributedGEE`` reproduces. The scale is not compared, since R divides the
Pearson sum by the number of observations and GEE by that number minus the
number of parameters.

R code, run with R 4.6.2::

    library(geepack)
    n <- 240
    i <- 0:(n - 1)
    id <- i %/% 4
    x1 <- sin(0.7 * i)
    x2 <- cos(0.3 * i)
    wiggle <- ((13 * i + 5 * id) %% 7) / 7
    eta <- 0.35 + 0.4 * x1 - 0.3 * x2
    dat <- data.frame(
      id = id, x1 = x1, x2 = x2,
      ygauss = eta + 2 * wiggle - 1 + 0.5 * sin(0.9 * id),
      ypois = floor(exp(eta) * (1 + 2 * wiggle)),
      ybin = as.numeric(wiggle + 0.3 * sin(0.9 * id) > 0.45)
    )
    cases <- list(
      gaussian = list(ygauss ~ x1 + x2, gaussian()),
      poisson = list(ypois ~ x1 + x2, poisson()),
      binomial = list(ybin ~ x1 + x2, binomial())
    )
    for (nm in names(cases)) {
      fit <- geeglm(cases[[nm]][[1]], id = id, data = dat,
                    family = cases[[nm]][[2]], corstr = "independence")
      co <- summary(fit)$coefficients
      cat(nm, "\n")
      cat("params", sprintf("%.15g", co[, "Estimate"]), "\n")
      cat("bse   ", sprintf("%.15g", co[, "Std.err"]), "\n")
    }
"""

import numpy as np

# params and bse, in the order (Intercept), x1, x2
geepack = {
    "gaussian": dict(
        params=np.array([0.218117743646525, 0.407433094327519, -0.309412781896508]),
        bse=np.array([0.0390133902462798, 0.0632298214598723, 0.0571035110148552]),
    ),
    "poisson": dict(
        params=np.array([0.743959482656713, 0.485214004914441, -0.383200230923466]),
        bse=np.array([0.0250106558442591, 0.042815524949115, 0.0380244908418855]),
    ),
    "binomial": dict(
        params=np.array([-0.546699089282131, 0.0354491712119117, -0.0535325802513442]),
        bse=np.array([0.144511213047837, 0.227911669268866, 0.210522544987287]),
    ),
}
