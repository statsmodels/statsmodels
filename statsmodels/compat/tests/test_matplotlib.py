def test_mpl_lt_310():
    from statsmodels.compat.matplotlib import MPL_LT_310

    try:
        import matplotlib as mpl
    except ImportError:
        # False without matplotlib
        assert MPL_LT_310 is False
        return
    major, minor = (int(part) for part in mpl.__version__.split(".")[:2])
    assert MPL_LT_310 is ((major, minor) < (3, 10))
