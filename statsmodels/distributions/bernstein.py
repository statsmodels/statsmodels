"""
Created on Wed Feb 17 15:35:23 2021

Author: Josef Perktold
License: BSD-3

"""

from statsmodels.compat.pandas import deprecate_kwarg

import numpy as np
from scipy import stats

from statsmodels.distributions.tools import (
    _eval_bernstein_1d,
    _eval_bernstein_2d,
    _eval_bernstein_dd,
    _Grid,
    cdf2prob_grid,
    prob2cdf_grid,
)
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import array_like, int_like, is_int_like
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.rng_qrng import check_random_state


class BernsteinDistribution:
    """Distribution based on Bernstein Polynomials on unit hypercube.

    Parameters
    ----------
    cdf_grid : array_like
        cdf values on a equal spaced grid of the unit hypercube [0, 1]^d.
        The dimension of the arrays define how many random variables are
        included in the multivariate distribution.

    Attributes
    ----------
    cdf_grid : ndarray
        Grid of cdf values.
    prob_grid : ndarray
        Grid of cell or bin probabilities.
    k_dim : int
        Number of components, dimension of the random variable.
    k_grid : tuple of int
        Shape of `cdf_grid`.
    k_grid_product : int
        Total number of bins in the grid.
    _grid : _Grid
        Instance with grid helper methods and attributes.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``cdf_grid`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """

    def __init__(self, cdf_grid):
        self.cdf_grid = cdf_grid = array_like(
            cdf_grid, "cdf_grid", dtype=np.floating, allow_complex=False
        )
        self.k_dim = cdf_grid.ndim
        self.k_grid = cdf_grid.shape
        self.k_grid_product = np.prod([i - 1 for i in self.k_grid])
        self._grid = _Grid(self.k_grid)

    @classmethod
    def from_data(cls, data, k_bins):
        """Create distribution instance from data using histogram binning.

        Classmethod to construct a distribution instance.

        Parameters
        ----------
        data : array_like
            Data with observation in rows and random variables in columns.
            Data can be 1-dimensional in the univariate case.
        k_bins : int or sequence of int
            Number of bins to be used in numpy histogramdd for each
            component. If k_bins is a scalar int or a sequence with one
            element, then the number of bins of each component will be equal
            to it. Otherwise it needs one element for each component.

        Returns
        -------
        BernsteinDistribution
            Instance of a Bernstein distribution.

        Raises
        ------
        ValueError
            If any value of `data` is outside of the unit interval, or if
            `k_bins` is a sequence with a number of elements that is neither
            one nor the number of columns of `data`.

        Notes
        -----
        .. versionchanged:: 0.16.0

           ``from_data`` raised an ``AssertionError`` for many numbers of
           bins, for example ``k_bins=5`` or ``6``, because of rounding errors
           in the bin edges. A sequence of one element for `k_bins` raised a
           ``TypeError`` and is now used for all components. `data` and
           `k_bins` are validated, a float `k_bins` with an integer value
           such as 5.0 is accepted.

        .. deprecated:: 0.16.0

           ``k_bins=True`` gives a ``FutureWarning`` and is used as 1. It
           will raise a ``TypeError`` in statsmodels 0.18.

        The bins of each variable are the ``k_bins`` intervals of equal
        width of [0, 1], the last one is closed. The cdf grid has
        ``k_bins + 1`` points j / k_bins, j = 0, ..., k_bins. Its value is
        the fraction of observations that are strictly less than the grid
        point in every variable. The condition is dropped for a variable at
        its last grid point 1, where it holds for all observations, so
        that the cdf is one at the upper corner of the unit hypercube.
        """
        data = array_like(data, "data", mindim=2, maxdim=2)
        if np.any(data < 0) or np.any(data > 1):
            raise ValueError("data needs to be in [0, 1]")

        k_dim = data.shape[1]
        # int_like uses False as 0 bins, which gives no distribution
        bool_bins = np.asarray(k_bins)
        if bool_bins.dtype in (bool, object) and any(
            isinstance(ki, (bool, np.bool_)) and not ki for ki in bool_bins.flat
        ):
            raise TypeError("k_bins must be a positive integer, not False")
        if is_int_like(k_bins):
            k_bins = [int_like(k_bins, "k_bins", bool_deprecated=True)] * k_dim
        else:
            k_bins = array_like(k_bins, "k_bins", dtype=None, ndim=1)
            k_bins = [int_like(ki, "k_bins", bool_deprecated=True) for ki in k_bins]
            if len(k_bins) == 1:
                k_bins = k_bins * k_dim
            elif len(k_bins) != k_dim:
                raise ValueError(
                    f"k_bins needs to have 1 or {k_dim} elements, one for each "
                    f"column of data, but has {len(k_bins)}"
                )
        # The edges are -1 / ni, 0, 1 / ni, ..., 1. The first bin is empty
        # and the cdf is 0 at the first grid point. The edges are computed
        # as integer multiples of 1 / ni so that the second one is exactly 0.
        bins = [(np.arange(ni + 2) - 1) / ni for ni in k_bins]
        c, _ = np.histogramdd(data, bins=bins, density=False)
        c /= len(data)

        cdf_grid = prob2cdf_grid(c)
        return cls(cdf_grid)

    @cache_readonly
    def prob_grid(self):
        """Grid of cell probabilities, one less point than `cdf_grid`.

        The probability of each cell of the grid, the differences of
        `cdf_grid` over the cell in all dimensions.
        """
        return cdf2prob_grid(self.cdf_grid, prepend=None)

    def cdf(self, x):
        """cdf values evaluated at x.

        Parameters
        ----------
        x : array_like
            Points of multivariate random variable at which cdf is evaluated.
            This can be a single point with length equal to the dimension of
            the random variable, or two dimensional with points (observations)
            in rows and random variables in columns.
            In the univariate case, a 1-dimensional x will be interpreted as
            different points for evaluation.

        Returns
        -------
        ndarray
            Cdf values evaluated at `x`. A single point gives an array with
            one element.

            .. versionchanged:: 0.16.0

               A single point, a 1-dim `x` with one element for each
               random variable, returns an array with one element. It
               returned an array that repeated the value k_dim times.

        Notes
        -----
        Warning: 2-dim x with many points can be memory intensive because
        currently the bernstein polynomials will be evaluated in a fully
        vectorized computation.
        """
        x = array_like(x, "x", dtype=np.floating)
        if x.ndim == 1 and self.k_dim == 1:
            x = x[:, None]
        cdf_ = _eval_bernstein_dd(x, self.cdf_grid)
        return cdf_

    def pdf(self, x):
        """pdf values evaluated at x.

        Parameters
        ----------
        x : array_like
            Points of multivariate random variable at which pdf is evaluated.
            This can be a single point with length equal to the dimension of
            the random variable, or two dimensional with points (observations)
            in rows and random variables in columns.
            In the univariate case, a 1-dimensional x will be interpreted as
            different points for evaluation.

        Returns
        -------
        ndarray
            Pdf values evaluated at `x`. A single point gives an array with
            one element.

            .. versionchanged:: 0.16.0

               A single point, a 1-dim `x` with one element for each
               random variable, returns an array with one element. It
               returned an array that repeated the value k_dim times.

        Notes
        -----
        Warning: 2-dim x with many points can be memory intensive because
        currently the bernstein polynomials will be evaluated in a fully
        vectorized computation.
        """
        x = array_like(x, "x", dtype=np.floating)
        if x.ndim == 1 and self.k_dim == 1:
            x = x[:, None]
        # TODO: check usage of k_grid_product. Should this go into eval?
        pdf_ = self.k_grid_product * _eval_bernstein_dd(x, self.prob_grid)
        return pdf_

    def get_marginal(self, idx):
        """Get marginal BernsteinDistribution.

        Parameters
        ----------
        idx : int or sequence of int
            Index or indices of the component for which the marginal
            distribution is returned.

        Returns
        -------
        BernsteinDistribution
            Instance for the marginal distribution. If the distribution is
            univariate, then the instance itself is returned.

        Notes
        -----
        The components of the marginal distribution are in the order of the
        components of the distribution, not in the order of `idx`.
        """

        # univariate
        if self.k_dim == 1:
            return self

        sl = [-1] * self.k_dim
        if np.shape(idx) == ():
            idx = [idx]
        for ii in idx:
            sl[ii] = slice(None, None, None)
        cdf_m = self.cdf_grid[tuple(sl)]
        bpd_marginal = BernsteinDistribution(cdf_m)
        return bpd_marginal

    @deprecate_kwarg("random_state", "rng")
    def rvs(self, nobs, rng=None):
        """Generate random numbers from distribution.

        .. versionchanged:: 0.16.0

           The random numbers are draws from the distribution with the cdf
           and pdf of this class. Before, the shape parameters of the beta
           distributions that are mixed over the grid cells were off by
           one cell, so that the draws were slightly more concentrated
           towards 0 than the distribution.

        Parameters
        ----------
        nobs : int
            Number of random observations to generate.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used.
        random_state : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            .. deprecated:: 0.15

               random_state has been deprecated. In-line with SPEC-007, use
               rng for passing a random number generator or seed.

        Returns
        -------
        ndarray
            Random samples from the Bernstein polynomial distribution, with
            `nobs` rows and `k_dim` columns. The rows are in random order.

            .. versionchanged:: 0.16.0

               The rows were sorted by the grid cell that they were drawn
               from. They are now in random order, so that the first rows
               are a random sample of the distribution.
        """
        rng = check_random_state(rng)
        rvs_mnl = rng.multinomial(nobs, self.prob_grid.flatten())
        k_comp = self.k_dim
        rvs_m = []
        for i in range(len(rvs_mnl)):
            if rvs_mnl[i] != 0:
                idx = np.unravel_index(i, self.prob_grid.shape)
                rvsi = []
                for j in range(k_comp):
                    # The pdf is the mixture of the beta densities
                    # Beta(idx + 1, n - idx) over the n = k_grid - 1 cells
                    # of the variable, with the cell probabilities as weights
                    n = self.k_grid[j] - 1
                    rvsi.append(
                        stats.beta.rvs(
                            idx[j] + 1,
                            n - idx[j],
                            size=rvs_mnl[i],
                            random_state=rng,
                        )
                    )
                rvs_m.append(np.column_stack(rvsi))

        # The draws were generated cell by cell, put the observations in
        # random order. Rows are kept together.
        rvsm = rng.permutation(np.concatenate(rvs_m))
        return rvsm


class BernsteinDistributionBV(BernsteinDistribution):
    """Bivariate distribution based on Bernstein polynomials.

    Parameters
    ----------
    cdf_grid : array_like
        cdf values on a equal spaced grid of the unit square [0, 1]^2.
    """

    def cdf(self, x):
        """cdf values evaluated at x.

        Parameters
        ----------
        x : array_like
            Points at which the bivariate cdf is evaluated. Can be a
            single point with two coordinates, or two dimensional with
            points (observations) in rows and the two variables in
            columns.

        Returns
        -------
        ndarray
            Cdf values evaluated at `x`.
        """
        cdf_ = _eval_bernstein_2d(_to_float(x), self.cdf_grid)
        return cdf_

    def pdf(self, x):
        """pdf values evaluated at x.

        Parameters
        ----------
        x : array_like
            Points at which the bivariate pdf is evaluated. Can be a
            single point with two coordinates, or two dimensional with
            points (observations) in rows and the two variables in
            columns.

        Returns
        -------
        ndarray
            Pdf values evaluated at `x`.
        """
        # TODO: check usage of k_grid_product. Should this go into eval?
        pdf_ = self.k_grid_product * _eval_bernstein_2d(_to_float(x), self.prob_grid)
        return pdf_


class BernsteinDistributionUV(BernsteinDistribution):
    """Univariate distribution based on Bernstein polynomials.

    Parameters
    ----------
    cdf_grid : array_like
        cdf values on a equal spaced grid of the unit interval [0, 1].

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``cdf_grid`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """

    def cdf(self, x, method="binom"):
        """cdf values evaluated at x.

        Parameters
        ----------
        x : array_like
            Points at which the univariate cdf is evaluated.
        method : {"binom", "beta", "bpoly"}, optional
            Method used to construct the Bernstein polynomial basis.

        Returns
        -------
        ndarray
            Cdf values evaluated at `x`, with the same shape as `x`.
        """
        cdf_ = _eval_bernstein_1d(x, self.cdf_grid, method=method)
        return cdf_

    def pdf(self, x, method="binom"):
        """pdf values evaluated at x.

        Parameters
        ----------
        x : array_like
            Points at which the univariate pdf is evaluated.
        method : {"binom", "beta", "bpoly"}, optional
            Method used to construct the Bernstein polynomial basis.

        Returns
        -------
        ndarray
            Pdf values evaluated at `x`, with the same shape as `x`.
        """
        # TODO: check usage of k_grid_product. Should this go into eval?
        pdf_ = self.k_grid_product * _eval_bernstein_1d(
            x, self.prob_grid, method=method
        )
        return pdf_
