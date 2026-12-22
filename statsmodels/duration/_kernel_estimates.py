import numpy as np

from statsmodels.duration.hazard_regression import PHReg


def _kernel_function(kernel, nobs, ndim, bw_factor):
    """
    The kernel function of the kernel survival estimators

    Parameters
    ----------
    kernel : {"sum", "product"}
        The kernel.  "sum" is the sum of a Gaussian kernel in each
        predictor with bandwidth ``nobs**(-1/3) * bw_factor``.  "product"
        is the product of these kernels (the multivariate Gaussian
        kernel) with bandwidth ``nobs**(-1/(4 + ndim)) * bw_factor``.
    nobs : int
        The number of observations.
    ndim : int
        The number of predictors the kernel is applied to.
    bw_factor : float
        The bandwidth multiplier.

    Returns
    -------
    callable
        The kernel function.  It takes the differences of the predictors,
        an array with ndim columns, and returns the kernel weight of each
        row.
    """
    if kernel == "sum":
        kw = nobs**(-1/3.0) * bw_factor

        def kfunc(x):
            return np.exp(-x ** 2 / kw ** 2).sum(1)

        return kfunc

    kw = nobs**(-1 / (4.0 + ndim)) * bw_factor

    def kfunc(x):
        return np.exp(-(x ** 2 / kw ** 2).sum(1))

    return kfunc


def _kernel_cumincidence(time, status, exog, freq_weights, dimred=True,
                         kernel="sum", bw_factor=1.0):
    """
    Calculates cumulative incidence functions using kernels

    Parameters
    ----------
    time : array_like
        The observed time values
    status : array_like
        The status values.  status == 0 indicates censoring,
        status == 1, 2, ... are the events.
    exog : array_like
        Covariates such that censoring becomes independent of
        outcome times conditioned on the covariate values.
    freq_weights : array_like
        Optional frequency weights
    dimred : bool, optional
        If True, proportional hazards regression models are used to
        reduce exog to two columns by predicting overall events and
        censoring in two separate models.  If False, exog is used
        directly for calculating kernel weights without dimension
        reduction.
    kernel : {"sum", "product"}, optional
        The kernel, see `_kernel_function`.  With "product", the columns
        of exog are divided by their standard deviations if dimred is
        False (the risk scores are always standardized).
    bw_factor : float, optional
        The bandwidth multiplier.

    Returns
    -------
    utime : ndarray
        The unique times at which the cumulative incidence functions
        are estimated.
    ip : list of ndarray
        ip[k-1] contains the estimated cumulative incidence rates
        for outcome k=1, 2, ...
    """

    # Reorder so time is ascending
    ii = np.argsort(time)
    time = time[ii]
    status = status[ii]
    exog = exog[ii, :]
    if freq_weights is not None:
        freq_weights = freq_weights[ii]
    nobs = len(time)

    # Convert the unique times to ranks (0, 1, 2, ...)
    utime, rtime = np.unique(time, return_inverse=True)

    ngrp = int(status.max())

    # All-cause status
    statusa = (status >= 1).astype(np.float64)

    if freq_weights is not None:
        freq_weights = freq_weights / freq_weights.sum()

    # The kernel uses the two risk scores, or the columns of exog
    kfunc = _kernel_function(
        kernel, nobs, 2 if dimred else exog.shape[1], bw_factor
    )

    # Dimension reduction step: the risk scores of all-cause events and of
    # censoring, the same for every cause
    if dimred:
        sfe = PHReg(time, exog, statusa).fit()
        fitval_e = sfe.predict().predicted_values
        sfc = PHReg(time, exog, (status == 0).astype(np.float64)).fit()
        fitval_c = sfc.predict().predicted_values
        exog2d = np.hstack((fitval_e[:, None], fitval_c[:, None]))
        exog2d -= exog2d.mean(0)
        exog2d /= exog2d.std(0)
    elif kernel == "product":
        exog2d = exog / exog.std(0)
    else:
        exog2d = exog

    ip = []
    sp = [None] * nobs
    n_risk = [None] * nobs
    kd = [None] * nobs
    for k in range(ngrp):
        status0 = (status == k + 1).astype(np.float64)

        ip0 = 0
        for i in range(nobs):

            if k == 0:
                kd1 = exog2d - exog2d[i, :]
                kd1 = kfunc(kd1)
                kd[i] = kd1

            # Get the local all-causes survival function from the weighted
            # numbers at risk and of failures at each unique time
            if k == 0:
                denom = np.bincount(rtime, weights=kd[i])
                denom = np.cumsum(denom[::-1])[::-1]
                num = np.bincount(rtime, weights=kd[i] * statusa)
                # The hazard is 0 where all kernel weights are (almost) 0
                tr = 1e-15
                rat = np.divide(
                    num, denom, out=np.zeros_like(num),
                    where=(denom >= tr) | (num >= tr)
                )
                ratc = 1 - rat
                ratc = np.clip(ratc, 1e-10, np.inf)
                lrat = np.log(ratc)
                prat = np.cumsum(lrat)
                sf = np.exp(prat)
                sp[i] = np.r_[1, sf[:-1]]
                n_risk[i] = denom

            # Number of cause-specific deaths at each unique time.
            d0 = np.bincount(rtime, weights=status0*kd[i],
                             minlength=len(utime))

            # The cumulative incidence function probabilities.  Carry
            # forward once the effective sample size drops below 1, which
            # includes the times where no weight is at risk.
            ip1 = np.cumsum(
                np.divide(
                    sp[i] * d0, n_risk[i], out=np.zeros_like(d0),
                    where=n_risk[i] > 0
                )
            )
            jj = len(ip1) - np.searchsorted(n_risk[i][::-1], 1)
            if jj < len(ip1):
                ip1[jj:] = ip1[jj - 1]
            if freq_weights is None:
                ip0 += ip1
            else:
                ip0 += freq_weights[i] * ip1

        if freq_weights is None:
            ip0 /= nobs

        ip.append(ip0)

    return utime, ip


def _kernel_survfunc(time, status, exog, freq_weights, kernel="sum",
                     bw_factor=1.0):
    """
    Estimate the marginal survival function under dependent censoring

    Parameters
    ----------
    time : array_like
        The observed times for each subject
    status : array_like
        The status for each subject (1 indicates event, 0 indicates
        censoring)
    exog : array_like
        Covariates such that censoring is independent conditional on
        exog
    freq_weights : array_like
        Optional frequency weights
    kernel : {"sum", "product"}, optional
        The kernel, see `_kernel_function`.  With "product", the two risk
        scores are divided by their standard deviations.
    bw_factor : float, optional
        The bandwidth multiplier.

    Returns
    -------
    probs : ndarray
        The estimated survival probabilities
    times : ndarray
        The times at which the survival probabilities are estimated

    References
    ----------
    Zeng, Donglin 2004. Estimating Marginal Survival Function by
    Adjusting for Dependent Censoring Using Many Covariates. The
    Annals of Statistics 32 (4): 1533-55.
    doi:10.1214/009053604000000508.
    https://arxiv.org/pdf/math/0409180.pdf
    """

    # Dimension reduction step
    sfe = PHReg(time, exog, status).fit()
    fitval_e = sfe.predict().predicted_values
    sfc = PHReg(time, exog, 1 - status).fit()
    fitval_c = sfc.predict().predicted_values
    exog2d = np.hstack((fitval_e[:, None], fitval_c[:, None]))
    if kernel == "product":
        exog2d = exog2d / exog2d.std(0)

    n = len(time)
    kfunc = _kernel_function(kernel, n, 2, bw_factor)
    ixd = np.flatnonzero(status == 1)

    # For consistency with standard KM, only compute the survival
    # function at the times of observed events.
    utime = np.unique(time[ixd])

    # Reorder everything so time is ascending
    ii = np.argsort(time)
    time = time[ii]
    status = status[ii]
    exog2d = exog2d[ii, :]
    if freq_weights is not None:
        freq_weights = freq_weights[ii]

    # Last index where each evaluation time occurs.
    ie = np.searchsorted(time, utime, side="right") - 1

    if freq_weights is not None:
        freq_weights = freq_weights / freq_weights.sum()

    # Ranks of the times among the unique times, and the ranks of the
    # evaluation times
    rtime = np.unique(time, return_inverse=True)[1]
    je = rtime[ie]

    sprob = 0.
    for i in range(n):

        kd = exog2d - exog2d[i, :]
        kd = kfunc(kd)

        # The weighted numbers at risk and of failures at each unique time
        denom = np.bincount(rtime, weights=kd)
        denom = np.cumsum(denom[::-1])[::-1]
        num = np.bincount(rtime, weights=kd * status)
        # The hazard is 0 where all kernel weights are (almost) 0
        tr = 1e-15
        rat = np.divide(
            num, denom, out=np.zeros_like(num), where=(denom >= tr) | (num >= tr)
        )
        ratc = 1 - rat
        ratc = np.clip(ratc, 1e-12, np.inf)
        lrat = np.log(ratc)
        prat = np.cumsum(lrat)[je]
        prat = np.exp(prat)

        if freq_weights is None:
            sprob += prat
        else:
            sprob += prat * freq_weights[i]

    if freq_weights is None:
        sprob /= n

    return sprob, utime
