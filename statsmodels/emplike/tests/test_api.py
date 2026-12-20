from statsmodels.emplike.aft_el import emplikeAFT
import statsmodels.emplike.api as emplike_api
from statsmodels.emplike.descriptive import DescStat, DescStatMV, DescStatUV
from statsmodels.emplike.elanova import ANOVA
from statsmodels.emplike.originregress import ELOriginRegress


def test_api_exports():
    expected = {
        "ANOVA": ANOVA,
        "DescStat": DescStat,
        "DescStatMV": DescStatMV,
        "DescStatUV": DescStatUV,
        "ELOriginRegress": ELOriginRegress,
        "emplikeAFT": emplikeAFT,
    }
    assert sorted(emplike_api.__all__) == sorted(expected)
    for name, obj in expected.items():
        assert getattr(emplike_api, name) is obj
