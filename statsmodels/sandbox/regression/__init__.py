from statsmodels._deprecated_names import deprecated_getattr

# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    submodules=("gmm", "predstd"),
)
