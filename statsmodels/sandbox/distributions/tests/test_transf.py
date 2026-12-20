"""


Created on Sun May 09 22:35:21 2010
Author: josef-pktd
License: BSD

todo:
change moment calculation, (currently uses default _ppf method - I think)
# >>> lognormalg.moment(4)
Warning: The algorithm does not converge.  Roundoff error is detected
  in the extrapolation table.  It is assumed that the requested tolerance
  cannot be achieved, and that the returned result (if full_output = 1) is
  the best which can be obtained.
array(2981.0032380193438)
"""

import warnings  # for silencing, see above...

from numpy.testing import assert_almost_equal
from scipy import stats

# The distribution instances are imported under their private names: the
# module serves the public names with a FutureWarning, which the tests of
# the deprecated names check
from statsmodels.sandbox.distributions.extras import (
    _absnormalg as absnormalg,
    _negsquarenormalg as negsquarenormalg,
    _squarenormalg as squarenormalg,
    _squaretg as squaretg,
)


def _name(dist):
    # frozen distributions have no name
    return dist.dist.name if hasattr(dist, "dist") else dist.name


# -----------------------------

DECIMAL = 5


class Test_Transf2:

    @classmethod
    def setup_class(cls):
        cls.dist_equivalents = [
            # transf, stats.lognorm(1))
            # The below fails on the SPARC box with scipy 10.1
            # (lognormalg, stats.lognorm(1)),
            # transf2
            (squarenormalg, stats.chi2(1)),
            (absnormalg, stats.halfnorm),
            (absnormalg, stats.foldnorm(1e-5)),  # try frozen
            # (negsquarenormalg, 1-stats.chi2),  # will not work as distribution
            (squaretg(10), stats.f(1, 10)),
        ]  # try both frozen

        cls.ppfq = [0.1, 0.5, 0.9]
        cls.xx = [0.95, 1.0, 1.1]
        cls.nxx = [-0.95, -1.0, -1.1]

    def test_equivalent(self):
        xx, ppfq = self.xx, self.ppfq
        for d1, d2 in self.dist_equivalents:
            name = _name(d1) + _name(d2)
            assert_almost_equal(d1.cdf(xx), d2.cdf(xx), err_msg="cdf" + name)
            assert_almost_equal(d1.pdf(xx), d2.pdf(xx), err_msg="pdf " + name)
            assert_almost_equal(d1.sf(xx), d2.sf(xx), err_msg="sf " + name)
            assert_almost_equal(d1.ppf(ppfq), d2.ppf(ppfq), err_msg="ppq " + name)
            assert_almost_equal(d1.isf(ppfq), d2.isf(ppfq), err_msg="isf " + name)
            self.d1 = d1
            self.d2 = d2
            # work around bug#1293
            if hasattr(d2, "dist"):
                d2mom = d2.dist.moment(3, *d2.args)
            else:
                d2mom = d2.moment(3)
            assert_almost_equal(
                d1.moment(3), d2mom, DECIMAL, err_msg="moment " + name
            )
            # silence warnings in scipy, works for versions
            # after print changed to warning in scipy
            orig_filter = warnings.filters[:]
            warnings.simplefilter("ignore")
            try:
                s1 = d1.stats(moments="mvsk")
                s2 = d2.stats(moments="mvsk")
            finally:
                warnings.filters = orig_filter
            # stats(moments='k') prints warning for lognormalg
            assert_almost_equal(s1[:2], s2[:2], err_msg="stats " + name)
            assert_almost_equal(
                s1[2:],
                s2[2:],
                decimal=2,  # lognorm for kurtosis
                err_msg="stats " + name,
            )

    def test_equivalent_negsq(self):
        # special case negsquarenormalg
        # negsquarenormalg.cdf(x) == stats.chi2(1).cdf(-x), for x<=0

        xx, nxx, ppfq = self.xx, self.nxx, self.ppfq
        d1, d2 = (negsquarenormalg, stats.chi2(1))
        assert_almost_equal(d1.cdf(nxx), 1 - d2.cdf(xx), err_msg="cdf" + _name(d1))
        assert_almost_equal(d1.pdf(nxx), d2.pdf(xx))
        assert_almost_equal(d1.sf(nxx), 1 - d2.sf(xx))
        assert_almost_equal(d1.ppf(ppfq), -d2.ppf(ppfq)[::-1])
        assert_almost_equal(d1.isf(ppfq), -d2.isf(ppfq)[::-1])
        assert_almost_equal(d1.moment(3), -d2.moment(3))
        ch2oddneg = [
            v * (-1) ** (i + 1) for i, v in enumerate(d2.stats(moments="mvsk"))
        ]
        assert_almost_equal(
            d1.stats(moments="mvsk"), ch2oddneg, err_msg="stats " + _name(d1) + _name(d2)
        )
