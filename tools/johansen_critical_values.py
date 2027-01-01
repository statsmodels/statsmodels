"""
Simulate the critical values of the Johansen cointegration rank tests with a
restricted constant or a restricted linear trend

The distributions depend on n, the number of variables minus the rank in the
null hypothesis. Each replication is a Gaussian random walk with 12 variables
and 1000 steps, and the first n variables give the statistics for n. The sums
of 2 and of 4 steps give the same path with 500 and 250 steps, and a quadratic
in 1 / steps extrapolates the quantiles to infinitely many steps. The tests
without deterministic terms and with an unrestricted constant are simulated as
a check, since their tables are known.

Usage: python tools/johansen_critical_values.py [replications] [processes]
"""

from concurrent.futures import ProcessPoolExecutor
import sys

import numpy as np

N_MAX = 12
STEPS = 1000
BATCH = 250
CASES = ("n", "co", "ci", "coli")
SCALES = (1, 2, 4)


def _cross(z, d):
    """L11^-1 S10 L00^-T, whose leading blocks belong to fewer variables"""
    l11 = np.linalg.cholesky(z.transpose(0, 2, 1) @ z)
    l00 = np.linalg.cholesky(d.transpose(0, 2, 1) @ d)
    out = np.linalg.solve(l11, z.transpose(0, 2, 1) @ d)
    return np.linalg.solve(l00, out.transpose(0, 2, 1)).transpose(0, 2, 1)


def batch(seed):
    """Trace and maximum eigenvalue statistics, float32 to save memory"""
    rng = np.random.default_rng([135, seed])
    steps = rng.standard_normal((BATCH, STEPS, N_MAX))
    out = np.empty((len(SCALES), len(CASES), N_MAX, 2, BATCH), np.float32)
    for i, scale in enumerate(SCALES):
        nobs = STEPS // scale
        d = steps.reshape(BATCH, nobs, scale, N_MAX).sum(2)
        w = np.cumsum(d, axis=1) - d
        const = np.ones((BATCH, nobs, 1))
        trend = np.broadcast_to(np.linspace(-1, 1, nobs)[:, None], const.shape)
        d_dm = d - d.mean(1, keepdims=True)
        w_dm = w - w.mean(1, keepdims=True)
        restricted_trend = _cross(np.concatenate((trend, w_dm), 2), d_dm)
        # the number of rows minus n. A drift makes one of the variables a
        # trend in the test with an unrestricted constant.
        cross = {
            "n": (_cross(w, d), 0),
            "co": (restricted_trend, 0),
            "ci": (_cross(np.concatenate((const, w), 2), d), 1),
            "coli": (restricted_trend, 1),
        }
        for j, case in enumerate(CASES):
            mat, extra = cross[case]
            for n in range(1, N_MAX + 1):
                b = mat[:, : n + extra, :n]
                eig = np.linalg.eigvalsh(b.transpose(0, 2, 1) @ b)
                lr = -nobs * np.log1p(-eig)
                out[i, j, n - 1] = lr.sum(1), lr[:, -1]
    return out


def main(nreps=1_000_000, processes=10):
    with ProcessPoolExecutor(processes) as executor:
        res = np.concatenate(
            list(executor.map(batch, range(nreps // BATCH), chunksize=8)), axis=-1
        )
    probs = [0.9, 0.95, 0.99]
    x = np.vander([1 / (STEPS // s) for s in SCALES], 3)
    weights = np.linalg.inv(x)[-1]

    def limit(draws):
        return np.tensordot(weights, np.quantile(draws, probs, axis=-1), (0, 1))

    # standard errors from 10 parts of the sample
    parts = [limit(part) for part in np.array_split(res, 10, axis=-1)]
    std_err = np.std(parts, axis=0, ddof=1) / np.sqrt(10)
    values = limit(res)
    for k, stat in enumerate(("trace", "maxeig")):
        for j, case in enumerate(CASES):
            print(stat, case)
            for n in range(N_MAX):
                row = np.r_[values[:, j, n, k], std_err[:, j, n, k]]
                print(f"{n + 1:3d} " + " ".join(f"{v:9.4f}" for v in row))


if __name__ == "__main__":
    main(*(int(arg) for arg in sys.argv[1:]))
