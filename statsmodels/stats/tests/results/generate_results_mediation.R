# Causal mediation effects for test_mediation.py.
# R 4.6.2, mediation 4.5.1, regmedint 1.0.2. Run in this directory with
#   Rscript generate_results_mediation.R
#
# mediation_r.json has a few replications of mediate() together with the random
# numbers that it used, which are drawn again from the same seed. mediate()
# draws, for boot = FALSE, all parameters of the mediator model, all parameters
# of the outcome model and the mediators. For boot = TRUE it draws all rows,
# and then the mediators of the original data and of each replication. A normal
# mediator has the same error in both treatment arms.
library(mediation)
library(regmedint)
library(jsonlite)
options(digits = 16)

set.seed(20243)
n <- 40
treat <- rep(0:1, n / 2)
x <- round(rnorm(n), 3)
m <- round(0.6 * treat + 0.4 * x + rnorm(n), 3)
mbin <- rbinom(n, 1, plogis(-0.4 + treat + 0.3 * x))
mcount <- rpois(n, exp(0.2 + 0.5 * treat + 0.2 * x))
y <- round(0.5 * m + 0.4 * mbin + 0.3 * treat + 0.3 * treat * m + 0.2 * x + rnorm(n), 3)
ybin <- rbinom(n, 1, pnorm(-0.3 + 0.4 * m + 0.2 * mcount + 0.2 * treat))
data <- data.frame(treat, x, m, mbin, mcount, y, ybin)

# iterate until the deviance does not change
ctrl <- glm.control(epsilon = 1e-30, maxit = 100)
models <- list(
    linear = list(lm(m ~ treat + x, data), lm(y ~ treat + m + x + treat:m, data)),
    probit = list(lm(m ~ treat + x, data),
                  glm(ybin ~ treat + m + x, binomial("probit"), data, control = ctrl)),
    moderated = list(lm(m ~ treat * x, data), lm(y ~ treat + x + m + treat:x + x:m, data)))
effects <- c("d0", "d1", "z0", "z1", "tau", "n0", "n1", "d.avg", "z.avg", "n.avg")

run <- function(name, boot, sims = 10) {
    model.m <- models[[name]][[1]]
    model.y <- models[[name]][[2]]
    covariates <- if (name == "moderated") list(x = 1)
    call <- function(level)
        suppressMessages(suppressWarnings(mediate(
            model.m, model.y, sims = sims, boot = boot, treat = "treat",
            mediator = "m", covariates = covariates, conf.level = level)))
    set.seed(5)
    res <- call(0.95)
    set.seed(5)
    res90 <- call(0.9)
    out <- list(d0 = as.vector(res$d0.sims), d1 = as.vector(res$d1.sims),
                z0 = as.vector(res$z0.sims), z1 = as.vector(res$z1.sims),
                point = sapply(effects, function(e)
                    unname(res[[if (e == "tau") "tau.coef" else e]])),
                ci95 = t(sapply(effects, function(e) unname(res[[paste0(e, ".ci")]]))),
                ci90 = t(sapply(effects, function(e) unname(res90[[paste0(e, ".ci")]]))),
                pvalue = sapply(effects, function(e) unname(res[[paste0(e, ".p")]])))

    # the random numbers of the call
    set.seed(5)
    if (boot) {
        out$rows <- matrix(sample.int(n, n * sims, replace = TRUE), sims) - 1
    } else {
        out$params_m <- mvtnorm::rmvnorm(sims, coef(model.m), vcov(model.m))
        out$params_y <- mvtnorm::rmvnorm(sims, coef(model.y), vcov(model.y))
    }
    if (boot) rnorm(n)
    out$error <- matrix(rnorm(sims * n), sims, byrow = boot)
    out
}

# Natural effects of the linear model at the mean of x, in closed form: pnie and
# tnie are the mediated effects without and with treatment, pnde and tnde the
# direct effects.
closed <- regmedint(data, yvar = "y", avar = "treat", mvar = "m", cvar = "x",
                    a0 = 0, a1 = 1, m_cde = 0, c_cond = mean(x), mreg = "linear",
                    yreg = "linear", interaction = TRUE, casecontrol = FALSE)
closed <- coef(closed)[c("pnie", "tnie", "pnde", "tnde", "te")]

out <- list(data = data, closed = as.list(closed),
            linear = run("linear", FALSE), linear_boot = run("linear", TRUE),
            probit = run("probit", FALSE), probit_boot = run("probit", TRUE),
            moderated = run("moderated", FALSE))
write(toJSON(out, digits = NA, dataframe = "columns"), "mediation_r.json")
print(closed)

# Estimates of the framing data, vignette of the mediation package, with many
# replications: d0, d1, z0, z1, tau
framing <- read.csv("framing.csv", stringsAsFactors = TRUE)
med <- lm(emo ~ treat + age + educ + gender + income, framing)
outc <- glm(cong_mesg ~ emo + treat + age + educ + gender + income,
            binomial("probit"), framing)
medx <- lm(emo ~ treat * age + educ + gender + income, framing)
outx <- glm(cong_mesg ~ emo + treat * age + emo * age + educ + gender + income,
            binomial("probit"), framing)
estimates <- function(res) print(unlist(res[c("d0", "d1", "z0", "z1", "tau.coef")]))
set.seed(1)
estimates(mediate(med, outc, sims = 5000, treat = "treat", mediator = "emo"))
# mean of the replications, as in statsmodels; res$d0 is the original sample
res <- mediate(med, outc, sims = 5000, boot = TRUE, treat = "treat", mediator = "emo")
print(sapply(res[c("d0.sims", "d1.sims", "z0.sims", "z1.sims", "tau.sims")], mean))
estimates(mediate(medx, outx, sims = 5000, treat = "treat", mediator = "emo",
                  covariates = list(age = 20)))
