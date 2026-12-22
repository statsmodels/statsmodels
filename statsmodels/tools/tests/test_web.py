from numpy import array
import pytest

from statsmodels.regression.linear_model import OLS
from statsmodels.tools import web
from statsmodels.tools.web import _generate_url, webdoc


class TestWeb:
    stable = "https://www.statsmodels.org/stable/"
    devel = "https://www.statsmodels.org/devel/"

    def test_string(self):
        url = _generate_url("arch", True)
        assert url == (
            self.stable + "search.html?q=arch&check_keywords=yes&area=default"
        )
        url = _generate_url("arch", False)
        assert url == (
            self.devel + "search.html?q=arch&check_keywords=yes&area=default"
        )
        url = _generate_url("dickey fuller", False)
        assert url == (
            self.devel + "search.html?q=dickey+fuller&check_keywords=yes&area=default"
        )

    def test_function(self):
        url = _generate_url(OLS, True)
        assert url == (
            self.stable + "generated/statsmodels.regression.linear_model.OLS.html"
        )
        url = _generate_url(OLS, False)
        assert url == (
            self.devel + "generated/statsmodels.regression.linear_model.OLS.html"
        )

    def test_nothing(self):
        url = _generate_url(None, True)
        assert url == "https://www.statsmodels.org/stable/"
        url = _generate_url(None, False)
        assert url == "https://www.statsmodels.org/devel/"

    @pytest.mark.thread_unsafe(reason="Monkeypatches webbrowser.open and __version__")
    @pytest.mark.parametrize(
        "version, func, stable, expected",
        [
            # a development version opens the docs that stable selects
            pytest.param("0.16.0.dev0", None, None, devel, id="dev-default"),
            pytest.param("0.16.0.dev0", None, True, stable, id="dev-stable"),
            pytest.param(
                "0.16.0.dev0",
                "glm",
                False,
                devel + "search.html?q=glm",
                id="dev-devel-search",
            ),
            pytest.param(
                "0.16.0.dev0",
                OLS,
                True,
                stable + "generated/statsmodels.regression.linear_model.OLS.html",
                id="dev-stable-function",
            ),
            # a release opens the stable docs by default
            pytest.param("0.15.0", None, None, stable, id="release-default"),
            pytest.param(
                "0.15.0",
                "glm",
                None,
                stable + "search.html?q=glm",
                id="release-default-search",
            ),
            # and the docs that stable selects if it is given
            pytest.param("0.15.0", None, False, devel, id="release-devel"),
            pytest.param(
                "0.15.0",
                OLS,
                False,
                devel + "generated/statsmodels.regression.linear_model.OLS.html",
                id="release-devel-function",
            ),
            pytest.param("0.15.0", None, True, stable, id="release-stable"),
        ],
    )
    def test_webdoc_opens_url(self, monkeypatch, version, func, stable, expected):
        opened = []
        monkeypatch.setattr(web.webbrowser, "open", opened.append)
        monkeypatch.setattr(web, "__version__", version)
        webdoc(func, stable=stable)
        if isinstance(func, str):
            expected += "&check_keywords=yes&area=default"
        assert opened == [expected]

    def test_errors(self):
        with pytest.raises(ValueError):
            webdoc(array, True)
        with pytest.raises(ValueError):
            webdoc(1, False)
