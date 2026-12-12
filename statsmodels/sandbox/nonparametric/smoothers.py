"""
This module contains scatterplot smoothers, that is classes
who generate a smooth fit of a set of (x,y) pairs.
"""

# pylint: disable-msg=C0103
# pylint: disable-msg=W0142
# pylint: disable-msg=E0611
# pylint: disable-msg=E1101

import warnings

import numpy as np

from statsmodels.nonparametric import _kde_kernels as kernels


def _deprecated(name, replacement):
    # stacklevel 3: the caller of the deprecated class
    warnings.warn(
        f"statsmodels.sandbox.nonparametric.smoothers.{name} is deprecated and "
        "will be removed after statsmodels 0.18 is released. Use "
        f"{replacement} instead.",
        FutureWarning,
        stacklevel=3,
    )


class KernelSmoother:
    """
    1D Kernel Density Regression/Kernel Smoother

    .. deprecated:: 0.16.0

       ``KernelSmoother`` is deprecated and will be removed after
       statsmodels 0.18 is released. Use
       :class:`statsmodels.nonparametric.kernel_regression.KernelReg` with
       ``reg_type="lc"`` instead. It is known to raise a TypeError with the
       Epanechnikov and Uniform kernels.

    Requires:
    x - array_like of x values
    y - array_like of y values
    Kernel - Kernel object, Default is Gaussian.
    """

    def __init__(self, x, y, Kernel=None):
        _deprecated(
            type(self).__name__,
            "statsmodels.nonparametric.kernel_regression.KernelReg with "
            'reg_type="lc"',
        )
        if Kernel is None:
            Kernel = kernels.Gaussian()
        self.Kernel = Kernel
        self.x = np.array(x)
        self.y = np.array(y)

    def fit(self):
        pass

    def __call__(self, x):
        return np.array([self.predict(xx) for xx in x])

    def predict(self, x):
        """
        Returns the kernel smoothed prediction at x

        If x is a real number then a single value is returned.

        Otherwise an attempt is made to cast x to numpy.ndarray and an array of
        corresponding y-points is returned.
        """
        if np.size(x) == 1:  # if isinstance(x, numbers.Real):
            return self.Kernel._smooth(self.x, self.y, x)
        else:
            return np.array(
                [self.Kernel._smooth(self.x, self.y, xx) for xx in np.array(x)]
            )

    def conf(self, x):
        """
        Returns the fitted curve and 1-sigma upper and lower point-wise
        confidence.
        These bounds are based on variance only, and do not include the bias.
        If the bandwidth is much larger than the curvature of the underlying
        function then the bias could be large.

        x is the points on which you want to evaluate the fit and the errors.

        Alternatively if x is specified as a positive integer, then the fit and
        confidence bands points will be returned after every
        xth sample point - so they are closer together where the data
        is denser.
        """
        if isinstance(x, int):
            sorted_x = np.sort(np.array(self.x))
            confx = sorted_x[::x]
            conffit = self.conf(confx)
            return (confx, conffit)
        else:
            return np.array([self.Kernel._smoothconf(self.x, self.y, xx) for xx in x])

    def var(self, x):
        return np.array([self.Kernel._smoothvar(self.x, self.y, xx) for xx in x])

    def std(self, x):
        return np.sqrt(self.var(x))


class PolySmoother:
    """
    Polynomial smoother up to a given order.
    Fit based on weighted least squares.

    The x values can be specified at instantiation or when called.

    This is a 3 liner with OLS or WLS, see test.
    It's here as a test smoother for GAM

    .. deprecated:: 0.16.0

       ``PolySmoother`` is deprecated and will be removed after statsmodels
       0.18 is released. Use :meth:`numpy.polynomial.Polynomial.fit`
       instead. Its ``predict`` method is known to return wrong values when
       it is given ``order + 1`` points.
    """

    # JP: heavily adjusted to work as plugin replacement for bspline
    #   smoother in gam.py  initialized by function default_smoother
    #   Only fixed exceptions, I did not check whether it is statistically
    #   correctand I think it is not, there are still be some dimension
    #   problems, and there were some dimension problems initially.
    # TODO: undo adjustments and fix dimensions correctly
    # comment: this is just like polyfit with initialization options
    #          and additional results (OLS on polynomial of x (x is 1d?))

    def __init__(self, order, x=None):
        _deprecated(type(self).__name__, "numpy.polynomial.Polynomial.fit")
        # order = 4 # set this because we get knots instead of order
        self.order = order

        # print order, x.shape
        self.coef = np.zeros((order + 1,), np.float64)
        if x is not None:
            if x.ndim > 1:
                print("Warning: 2d x detected in PolySmoother init, shape:", x.shape)
                x = x[0, :]  # check orientation
            self.X = np.array([x**i for i in range(order + 1)]).T

    def df_fit(self):
        """alias of df_model for backwards compatibility"""
        return self.df_model()

    def df_model(self):
        """
        Degrees of freedom used in the fit.
        """
        return self.order + 1

    def gram(self, d=None):
        # fake for spline imitation
        pass

    def smooth(self, *args, **kwds):
        """alias for fit,  for backwards compatibility,

        do we need it with different behavior than fit?

        """
        return self.fit(*args, **kwds)

    def df_resid(self):
        """
        Residual degrees of freedom from last fit.
        """
        return self.N - self.order - 1

    def __call__(self, x=None):
        return self.predict(x=x)

    def predict(self, x=None):

        if x is not None:
            # if x.ndim > 1: x=x[0,:]  # why this this should select column not row
            if x.ndim > 1:
                print("Warning: 2d x detected in PolySmoother predict, shape:", x.shape)
                x = x[:, 0]  # TODO: check and clean this up
            X = np.array([(x**i) for i in range(self.order + 1)])
        else:
            X = self.X
        # return np.squeeze(np.dot(X.T, self.coef))
        # need to check what dimension this is supposed to be
        if X.shape[1] == self.coef.shape[0]:
            return np.squeeze(np.dot(X, self.coef))  # [0]
        else:
            return np.squeeze(np.dot(X.T, self.coef))  # [0]

    def fit(self, y, x=None, weights=None):
        self.N = y.shape[0]
        if y.ndim == 1:
            y = y[:, None]
        if weights is None or np.isnan(weights).all():
            weights = 1
            _w = 1
        else:
            _w = np.sqrt(weights)[:, None]
        if x is None:
            if not hasattr(self, "X"):
                raise ValueError("x needed to fit PolySmoother")
        else:
            if x.ndim > 1:
                print("Warning: 2d x detected in PolySmoother predict, shape:", x.shape)
                # x=x[0,:] # TODO: check orientation, row or col
            self.X = np.array([(x**i) for i in range(self.order + 1)]).T
        # print _w.shape

        X = self.X * _w

        _y = y * _w  # [:,None]
        # self.coef = np.dot(L.pinv(X).T, _y[:,None])
        # self.coef = np.dot(L.pinv(X), _y)
        self.coef = np.linalg.lstsq(X, _y, rcond=-1)[0]
        self.params = np.squeeze(self.coef)
