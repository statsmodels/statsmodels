from statsmodels.datasets import china_smoking


def test_city_names():
    # Liu, Z. (1992). Smoking and lung cancer incidence in China. Int. J.
    # Epidemiol. 21, 197-201. The abstract lists the eight cities.
    cities = [
        "Beijing",
        "Shanghai",
        "Shenyang",
        "Nanjing",
        "Harbin",
        "Zhengzhou",
        "Taiyuan",
        "Nanchang",
    ]
    for ds in (china_smoking.load(), china_smoking.load_pandas()):
        assert list(ds.data.index) == cities
        assert list(ds.raw_data["Location"]) == cities
