""" Pickand's dependence functions as generators for EV-copulas


Created on Wed Jan 27 14:33:40 2021

Author: Josef Perktold
License: BSD-3

"""

import numpy as np
from scipy import special, stats

from statsmodels.tools._validation import array_like
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.numdiff import (
    _approx_fprime_cs_scalar,
    _approx_fprime_scalar,
    approx_hess,
)


class PickandDependence:
    """Base class for Pickands dependence functions for EV-copulas.

    Subclasses implement ``evaluate`` (the dependence function itself) and
    may override ``deriv`` and ``deriv2`` with closed-form derivatives;
    otherwise these fall back to numerical differentiation.
    """

    def __call__(self, *args, **kwargs):
        return self.evaluate(*args, **kwargs)

    def evaluate(self, t, *args):
        """Evaluate the Pickands dependence function.

        Parameters
        ----------
        t : array_like
            Value(s) in [0, 1] at which the dependence function is
            evaluated.
        *args
            Shape parameters of the dependence function. The number and
            meaning of these depends on the specific dependence function.

        Returns
        -------
        ndarray or float
            Value(s) of the Pickands dependence function at `t`.
        """
        raise NotImplementedError

    def deriv(self, t, *args):
        """First derivative of the dependence function

        implemented through numerical differentiation
        """
        if not args:
            t = np.atleast_1d(t)
            return _approx_fprime_cs_scalar(t, self.evaluate)
        # Complex step derivatives need an evaluate that accepts complex
        # arguments, the t distribution of scipy (TEV) does not.
        return _approx_fprime_scalar(t, self.evaluate, args=args, centered=True)

    def deriv2(self, t, *args):
        """Second derivative of the dependence function

        implemented through numerical differentiation
        """
        t = np.asarray(t)
        d2 = np.array([approx_hess([ti], self.evaluate, args=args)[0, 0]
                       for ti in t.ravel()]).reshape(t.shape)
        return d2[()]


class AsymLogistic(PickandDependence):
    """asymmetric logistic model of Tawn 1988

    special case: a1=a2=1 : Gumbel

    restrictions:
     - theta in (0,1]
     - a1, a2 in [0,1]

    Notes
    -----
    .. versionchanged:: 0.16.0

       An integer `theta` is converted to double in `deriv2`. With a uint8
       `theta` the result could be wrong.
    """
    k_args = 3

    def evaluate(self, t, a1, a2, theta):
        """Evaluate the asymmetric logistic Pickands dependence function.

        Parameters
        ----------
        t : array_like
            Value(s) in [0, 1] at which the dependence function is
            evaluated.
        a1 : float
            Asymmetry parameter, restricted to [0, 1].
        a2 : float
            Asymmetry parameter, restricted to [0, 1].
        theta : float
            Dependence parameter, restricted to (0, 1].

        Returns
        -------
        ndarray or float
            Value(s) of the Pickands dependence function at `t`.
        """
        t = array_like(t, "t", dtype=None, mindim=0)
        if t.dtype.kind in "iu":
            # the in place sums fail for integer t and integer a1, a2
            t = t.astype(float)

        transf = (1 - a2) * (1-t)
        transf += (1 - a1) * t
        transf += ((a1 * t)**(1./theta) + (a2 * (1-t))**(1./theta))**theta

        return transf

    def deriv(self, t, a1, a2, theta):
        t = array_like(t, "t", dtype=None, mindim=0)
        b = theta

        d1 = ((a1 * (a1 * t)**(1/b - 1) - a2 * (a2 * (1 - t))**(1/b - 1)) *
              ((a1 * t)**(1/b) + (a2 * (1 - t))**(1/b))**(b - 1) - a1 + a2)
        return d1

    def deriv2(self, t, a1, a2, theta):
        theta = _to_float(theta)
        t = array_like(t, "t", dtype=None, mindim=0)
        b = theta
        d2 = ((1 - b) * (a1 * t)**(1/b) * (a2 * (1 - t))**(1/b) *
              ((a1 * t)**(1/b) + (a2 * (1 - t))**(1/b))**(b - 2)
              )/(b * (1 - t)**2 * t**2)
        return d2


transform_tawn = AsymLogistic()


class AsymNegLogistic(PickandDependence):
    """asymmetric negative logistic model of Joe 1990

    special case:  a1=a2=1 : symmetric negative logistic of Galambos 1978

    restrictions:
     - theta in (0,inf)
     - a1, a2 in (0,1]

    Notes
    -----
    .. versionchanged:: 0.16.0

       An integer `theta` is converted to double. With a uint8 `theta` the
       results could be wrong.
    """
    k_args = 3

    def evaluate(self, t, a1, a2, theta):
        """Evaluate the asymmetric negative logistic dependence function.

        Parameters
        ----------
        t : array_like
            Value(s) in [0, 1] at which the dependence function is
            evaluated.
        a1 : float
            Asymmetry parameter, restricted to (0, 1].
        a2 : float
            Asymmetry parameter, restricted to (0, 1].
        theta : float
            Dependence parameter, restricted to (0, inf).

        Returns
        -------
        ndarray or float
            Value(s) of the Pickands dependence function at `t`.
        """
        theta = _to_float(theta)
        t = array_like(t, "t", dtype=None, mindim=0)

        a1, a2 = a2, a1
        transf = 1 - ((a1 * (1-t))**(-1./theta) +
                      (a2 * t)**(-1./theta))**(-theta)
        return transf

    def deriv(self, t, a1, a2, theta):
        theta = _to_float(theta)
        t = array_like(t, "t", dtype=None, mindim=0)
        a1, a2 = a2, a1
        m1 = -1 / theta
        m2 = m1 - 1

        # (a1^(-1/θ) (1 - t)^(-1/θ - 1) - a2^(-1/θ) t^(-1/θ - 1))*
        # (a1^(-1/θ) (1 - t)^(-1/θ) + (a2 t)^(-1/θ))^(-θ - 1)

        d1 = (a1**m1 * (1 - t)**m2 - a2**m1 * t**m2) * (
                (a1 * (1 - t))**m1 + (a2 * t)**m1)**(-theta - 1)
        return d1

    def deriv2(self, t, a1, a2, theta):
        theta = _to_float(theta)
        t = array_like(t, "t", dtype=None, mindim=0)
        b = theta
        a1, a2 = a2, a1
        a1tp = (a1 * (1 - t))**(1/b)
        a2tp = (a2 * t)**(1/b)
        a1tn = (a1 * (1 - t))**(-1/b)
        a2tn = (a2 * t)**(-1/b)

        t1 = (b + 1) * a2tp * a1tp * (a1tn + a2tn)**(-b)
        t2 = b * (1 - t)**2 * t**2 * (a1tp + a2tp)**2
        d2 = t1 / t2
        return d2


transform_joe = AsymNegLogistic()


class AsymMixed(PickandDependence):
    """asymmetric mixed model of Tawn 1988

    special case:  k=0, theta in [0,1] : symmetric mixed model of
        Tiago de Oliveira 1980

    restrictions:
     - theta > 0
     - theta + 3*k > 0
     - theta + k <= 1
     - theta + 2*k <= 1

    Notes
    -----
    .. versionchanged:: 0.16.0

       An integer `theta` is converted to double in `deriv`. With a uint8
       `theta` the result could be wrong.
    """
    k_args = 2

    def evaluate(self, t, theta, k):
        """Evaluate the asymmetric mixed Pickands dependence function.

        Parameters
        ----------
        t : array_like
            Value(s) in [0, 1] at which the dependence function is
            evaluated.
        theta : float
            Dependence parameter, restricted to theta > 0 (jointly with
            `k`, see class restrictions).
        k : float
            Shape parameter, restricted jointly with `theta`, see class
            restrictions.

        Returns
        -------
        ndarray or float
            Value(s) of the Pickands dependence function at `t`.
        """
        t = array_like(t, "t", dtype=None, mindim=0)
        transf = 1 - (theta + k) * t + theta * t*t + k * t**3
        return transf

    def deriv(self, t, theta, k):
        theta = _to_float(theta)
        t = array_like(t, "t", dtype=None, mindim=0)
        d_dt = - (theta + k) + 2 * theta * t + 3 * k * t**2
        return d_dt

    def deriv2(self, t, theta, k):
        t = array_like(t, "t", dtype=None, mindim=0)
        d2_dt2 = 2 * theta + 6 * k * t
        return d2_dt2


# backwards compatibility for now
transform_tawn2 = AsymMixed()


class AsymBiLogistic(PickandDependence):
    r"""bilogistic model of Coles and Tawn 1994, Joe, Smith and Weissman 1992

    restrictions:
     - (beta, delta) in (0,1)^2 or
     - (beta, delta) in (-inf,0)^2

    Notes
    -----
    The dependence function is

    .. math::

       A(t) = \int_0^1 \max\left((1 - \beta) w^{-\beta} (1 - t),
              (1 - \delta) (1 - w)^{-\delta} t\right) dw

    The two terms are monotonic in opposite directions and cross once, at
    :math:`w^*`. Each side of the crossing integrates in closed form. With

    .. math::

       B(t) = (1 - t) (w^*)^{1 - \beta} + t (1 - w^*)^{1 - \delta}

    :math:`A(t) = B(t)` for positive parameters and :math:`A(t) = 1 - B(t)`
    for negative parameters.

    The terms are equal at :math:`w^*`, so the derivative of `B` with respect
    to :math:`w^*` is zero and

    .. math::

       B'(t) = (1 - w^*)^{1 - \delta} - (w^*)^{1 - \beta}

    The second derivative follows from the implicit derivative of
    :math:`w^*`.
    """
    k_args = 2

    @staticmethod
    def _crossing(t, beta, delta):
        """Logs of w and 1 - w at the crossing of the two terms.

        The equation is solved by Newton's method for x = log(w / (1 - w)).
        The log-ratio of the two terms is monotonic and either convex or
        concave in x, so the iterations converge from any starting value.
        """
        x = np.zeros_like(t)
        # division by zero: log(0) if t is 0 or 1
        with np.errstate(divide="ignore"):
            const = np.log1p(-t) - np.log(t) + np.log((1 - beta) / (1 - delta))
            # the crossing is at 0 or 1 if t is 0 or 1
            bound = np.isinf(const)
            x_bound = const if beta + delta > 0 else -const
            const = np.where(bound, 0.0, const)
            for _ in range(100):
                w = special.expit(x)
                diff = (const - beta * special.log_expit(x) +
                        delta * special.log_expit(-x))
                step = diff / (beta * (1 - w) + delta * w)
                x = x + step
                if np.all(np.abs(step) <= 1e-14 * (1 + np.abs(x))):
                    break
        x = np.where(bound, x_bound, x)
        return special.log_expit(x), special.log_expit(-x)

    def evaluate(self, t, beta, delta):
        """Evaluate the bilogistic Pickands dependence function.

        Parameters
        ----------
        t : array_like
            Value(s) in [0, 1] at which the dependence function is
            evaluated.
        beta : float
            Shape parameter, jointly restricted with `delta` to either
            (0, 1) or (-inf, 0).
        delta : float
            Shape parameter, jointly restricted with `beta` to either
            (0, 1) or (-inf, 0).

        Returns
        -------
        ndarray or float
            Value(s) of the Pickands dependence function at `t`.
        """
        t = array_like(t, "t", dtype=float, mindim=0)
        log_w, log_1mw = self._crossing(t, beta, delta)
        transf = (1 - t) * np.exp((1 - beta) * log_w)
        transf += t * np.exp((1 - delta) * log_1mw)
        return transf if beta + delta > 0 else 1 - transf

    def deriv(self, t, beta, delta):
        t = array_like(t, "t", dtype=float, mindim=0)
        log_w, log_1mw = self._crossing(t, beta, delta)
        d1 = np.exp((1 - delta) * log_1mw) - np.exp((1 - beta) * log_w)
        return d1 if beta + delta > 0 else -d1

    def deriv2(self, t, beta, delta):
        t = array_like(t, "t", dtype=float, mindim=0)
        log_w, log_1mw = self._crossing(t, beta, delta)
        slope = beta * np.exp(log_1mw) + delta * np.exp(log_w)
        # (1 - beta) * w**(1 - beta) * (1 - w) / (t**2 * (1 - t)) divided by
        # the absolute value of the slope of the log-ratio of the two terms
        return ((1 - beta) * np.exp((1 - beta) * log_w + log_1mw) /
                (t**2 * (1 - t) * np.abs(slope)))


transform_bilogistic = AsymBiLogistic()


class HR(PickandDependence):
    """Model of Huesler Reiss 1989

    The dependence function is

    A(t) = (1 - t) Phi(lamda + log((1 - t) / t) / (2 lamda)) +
           t Phi(lamda - log((1 - t) / t) / (2 lamda))

    where Phi is the standard normal cdf. The limit lamda -> 0 is complete
    dependence and the limit lamda -> inf is independence.

    restrictions:
     - lamda in (0,inf)
    """
    k_args = 1

    def evaluate(self, t, lamda):
        """Evaluate the Huesler-Reiss Pickands dependence function.

        Parameters
        ----------
        t : array_like
            Value(s) in [0, 1] at which the dependence function is
            evaluated.
        lamda : float
            Dependence parameter, restricted to (0, inf).

        Returns
        -------
        ndarray or float
            Value(s) of the Pickands dependence function at `t`.
        """
        t = array_like(t, "t", dtype=None, mindim=0)

        term = np.log((1. - t) / t) * 0.5 / lamda

        from scipy.stats import norm

        # use special if I want to avoid stats import
        transf = ((1 - t) * norm._cdf(lamda + term) +
                  t * norm._cdf(lamda - term))
        return transf

    def _derivs(self, t, lamda, order):
        t = array_like(t, "t", dtype=None, mindim=0)
        dn = 1 / np.sqrt(2 * np.pi)
        a = lamda
        g = np.log((1. - t) / t) * 0.5 / a
        gd1 = 1 / (2 * a * (t - 1) * t)
        gd2 = (0.5 - t) / (a * ((1 - t) * t)**2)
        # f = stats.norm.cdf(t)
        # fd1 = np.exp(-t**2 / 2) / sqrt(2 * np.pi)  # stats.norm.pdf(t)
        # fd2 = fd1 * t
        tp = a + g
        fp = stats.norm.cdf(tp)
        fd1p = np.exp(-tp**2 / 2) * dn  # stats.norm.pdf(t)
        fd2p = -fd1p * tp
        tn = a - g
        fn = stats.norm.cdf(tn)
        fd1n = np.exp(-tn**2 / 2) * dn  # stats.norm.pdf(t)
        fd2n = -fd1n * tn

        if order == 1:
            # d1 = g'(t) (-t f'(a - g(t)) - (t - 1) f'(a + g(t))) + f(a - g(t))
            #      - f(a + g(t))
            return gd1 * (-t * fd1n - (t - 1) * fd1p) + fn - fp

        # d2 = g'(t)^2 (t f''(a - g(t)) - (t - 1) f''(a + g(t))) +
        #     (-(t - 1) g''(t) - 2 g'(t)) f'(a + g(t)) -
        #     (t g''(t) + 2 g'(t)) f'(a - g(t))
        return (gd1**2 * (t * fd2n - (t - 1) * fd2p) +
                (-(t - 1) * gd2 - 2 * gd1) * fd1p -
                (t * gd2 + 2 * gd1) * fd1n
                )

    def deriv(self, t, lamda):
        return self._derivs(t, lamda, 1)

    def deriv2(self, t, lamda):
        return self._derivs(t, lamda, 2)


transform_hr = HR()


# def transform_tev(t, rho, df):
class TEV(PickandDependence):
    """t-EV model of Demarta and McNeil 2005

    restrictions:
     - rho in (-1,1)
     - x > 0
    """
    k_args = 2

    def evaluate(self, t, rho, df):
        """Evaluate the t-EV Pickands dependence function.

        Parameters
        ----------
        t : array_like
            Value(s) in [0, 1] at which the dependence function is
            evaluated.
        rho : float
            Correlation parameter, restricted to (-1, 1).
        df : float
            Degrees of freedom parameter (denoted ``x`` or ``chi`` in
            some references), restricted to > 0.

        Returns
        -------
        ndarray or float
            Value(s) of the Pickands dependence function at `t`.
        """
        t = array_like(t, "t", dtype=None, mindim=0)
        x = df  # alias, Genest and Segers use chi, copual package uses df

        from scipy.stats import t as stats_t

        # use special if I want to avoid stats import

        term1 = (np.power(t/(1.-t), 1./x) - rho)  # for t
        term2 = (np.power((1.-t)/t, 1./x) - rho)  # for 1-t
        term0 = np.sqrt(1. + x) / np.sqrt(1 - rho*rho)
        z1 = term0 * term1
        z2 = term0 * term2
        transf = t * stats_t._cdf(z1, x+1) + (1 - t) * stats_t._cdf(z2, x+1)
        return transf


transform_tev = TEV()
