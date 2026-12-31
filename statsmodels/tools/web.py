"""Open the system browser to search or view online documentation"""
from urllib.parse import urlencode
import webbrowser

from statsmodels import __version__

BASE_URL = "https://www.statsmodels.org/"


def _generate_url(func, stable):
    """
    Return a documentation URL for func or raise ValueError

    Parameters
    ----------
    func : None, str, or callable
        Either None to get the base documentation URL, a string to search
        the documentation, or a statsmodels function to link to its
        generated API documentation.
    stable : bool
        Flag indicating whether to use the stable documentation (True) or
        the development documentation (False).

    Returns
    -------
    str
        The documentation URL.

    Raises
    ------
    ValueError
        If func is a callable that is not part of statsmodels, or if func
        is not a str, callable, or None.
    """
    url = BASE_URL
    if stable:
        url += "stable/"
    else:
        url += "devel/"

    if func is None:
        return url
    elif isinstance(func, str):
        url += "search.html?"
        url += urlencode({"q": func})
        url += "&check_keywords=yes&area=default"
    else:
        try:
            func_name = func.__name__
            func_module = func.__module__
            if not func_module.startswith("statsmodels."):
                raise ValueError("Function must be from statsmodels")
            url += "generated/"
            url += func_module + "." + func_name + ".html"
        except AttributeError as exc:
            raise ValueError("Input not understood") from exc
    return url


def webdoc(func=None, stable=None):
    """
    Open a browser and display online documentation

    Parameters
    ----------
    func : None, str, or callable, optional
        Either a string to search the documentation or a function
    stable : bool, optional
        Flag indicating whether to use the stable documentation (True) or
        the development documentation (False).  If not provided, opens
        the stable documentation if the current version of statsmodels is a
        release

    Examples
    --------
    >>> import statsmodels.api as sm

    Documentation site

    >>> sm.webdoc()  # doctest: +SKIP

    Search for glm in docs

    >>> sm.webdoc('glm')  # doctest: +SKIP

    Go to current generated help for OLS

    >>> sm.webdoc(sm.OLS, stable=False)  # doctest: +SKIP

    Notes
    -----
    By default, open stable documentation if the current version of
    statsmodels is a release.  Otherwise opens the development documentation.

    Uses the default system browser.

    .. versionchanged:: 0.16.0

       `stable` is used for a release too. A release always opened the
       stable documentation, even with ``stable=False``.
    """
    if stable is None:
        stable = "dev" not in __version__
    url_or_error = _generate_url(func, stable)
    webbrowser.open(url_or_error)
