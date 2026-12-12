"""Principal component analysis helpers in the sandbox

``pca`` and ``pcasvd`` from ``statsmodels.sandbox.tools.tools_pca`` are
re-exported here. They are deprecated and will be removed after
statsmodels 0.18 is released. Use ``statsmodels.multivariate.pca.PCA``
instead.
"""

__all__ = ["pca", "pcasvd"]
from .tools_pca import pca, pcasvd
