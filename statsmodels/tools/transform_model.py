"""
Created on Tue May 27 13:23:24 2014

Author: Josef Perktold
License: BSD-3

"""

import warnings

import numpy as np

from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


class StandardizeTransform:
    """
    Class to reparameterize a model for standardized exog

    .. deprecated:: 0.16.0

       ``StandardizeTransform`` is not used by statsmodels and will be
       removed after statsmodels 0.18 is released.

    Parameters
    ----------
    data : array_like
        data that is standardized along axis=0
    ddof : int, optional
        degrees of freedom for calculation of standard deviation.
        default is 1, in contrast to numpy.std
    const_idx : int, optional
        If None (default), then the presence of a constant is detected if
        the standard deviation of a column is **equal** to zero. A constant
        column is not transformed. If this is an integer, then the
        corresponding column will not be transformed.
    demean : bool, optional
        If demean is true, then the data will be demeaned, otherwise it will
        only be rescaled. Default is True.

    Notes
    -----
    Warning: Not all options are tested and it is written for one use case.
    API changes are expected.

    This can be used to transform only the design matrix, exog, in a model,
    which is required in some discrete models when the endog cannot be rescaled
    or demeaned.
    The transformation is full rank and does not drop the constant.

    """

    def __init__(self, data, ddof=1, const_idx=None, demean=True):
        warnings.warn(
            "StandardizeTransform is deprecated and will be removed after "
            "statsmodels 0.18 is released. It has no replacement.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        data = np.asarray(data)
        self.mean = data.mean(0)
        self.scale = data.std(0, ddof=ddof)
        self.ddof = ddof

        # do not transform a constant
        if const_idx is None:
            const_idx = np.nonzero(self.scale == 0)[0]
            if len(const_idx) == 0:
                const_idx = "n"
            else:
                const_idx = int(np.squeeze(const_idx))

        if const_idx != "n":
            self.mean[const_idx] = 0
            self.scale[const_idx] = 1

        if demean is False:
            self.mean = None

        self.const_idx = const_idx

    def transform(self, data):
        """Standardize the data using the stored transformation"""
        # could use scipy.stats.zscore instead
        if self.mean is None:
            return np.asarray(data) / self.scale
        else:
            return (np.asarray(data) - self.mean) / self.scale

    def transform_params(self, params):
        """
        Transform parameters of the standardized model to the original model

        Parameters
        ----------
        params : ndarray
            parameters estimated with the standardized model

        Returns
        -------
        params_new : ndarray
            parameters transformed to the parameterization of the original
            model

        Notes
        -----
        .. versionchanged:: 0.16.0

           With ``demean=False`` and a constant column, the parameters are
           only rescaled. This raised a TypeError.
        """
        params_new = params / self.scale
        # without demeaning, the parameter of the constant needs no correction
        if self.const_idx != "n" and self.mean is not None:
            params_new[self.const_idx] -= (params_new * self.mean).sum()

        return params_new

    __call__ = transform
