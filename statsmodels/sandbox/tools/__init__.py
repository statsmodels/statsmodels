"""Principal component analysis helpers in the sandbox

``pca`` and ``pcasvd`` from ``statsmodels.sandbox.tools.tools_pca`` are
re-exported here. They are deprecated and will be removed in
statsmodels 0.18.0. Use ``statsmodels.multivariate.pca.PCA``
instead.
"""

__all__ = ["pca", "pcasvd"]
from .tools_pca import pca, pcasvd
