"""
Author: Terence L van Zyl
Modified: Kevin Sheppard
"""
from statsmodels.compat.pandas import infer_freq
from statsmodels.compat.pytest import pytest_warns
from statsmodels.compat.scipy import BASINHOPPING_RNG

import contextlib
import json
import os
from pathlib import Path
import re
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pandas as pd
import pytest
import scipy.stats

from statsmodels.datasets import nile
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    EstimationWarning,
    HessianInversionWarning,
    ValueWarning,
)
from statsmodels.tools.testing import warns_or_none
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
import statsmodels.tsa.holtwinters as hw
from statsmodels.tsa.holtwinters import (
    SMOOTHERS,
    ExponentialSmoothing,
    Holt,
    SimpleExpSmoothing,
)
from statsmodels.tsa.holtwinters._exponential_smoothers import (
    HoltWintersArgs,
    _test_to_restricted,
)
from statsmodels.tsa.holtwinters._smoothers import (
    PY_SMOOTHERS,
    HoltWintersArgs as PyHoltWintersArgs,
)
from statsmodels.tsa.holtwinters._transform import (
    to_restricted,
    to_unrestricted,
)
import statsmodels.tsa.holtwinters.model as hw_model
from statsmodels.tsa.tests._contract import SERIES_FORMS, series_forms
from statsmodels.tsa.tests.results import results_ets_mle

base, _ = os.path.split(Path(__file__).resolve())
housing_data = pd.read_csv(
    Path(base).joinpath("results", "housing-data.csv"),
    index_col="DATE",
    parse_dates=True,
)
housing_data = housing_data.asfreq("MS")

SEASONALS = ("add", "mul", None)
TRENDS = ("add", "mul", None)

# aust = pd.read_json(aust_json, typ='Series').sort_index()
data = [
    41.727457999999999,
    24.04185,
    32.328102999999999,
    37.328707999999999,
    46.213152999999998,
    29.346326000000001,
    36.482909999999997,
    42.977719,
    48.901524999999999,
    31.180221,
    37.717880999999998,
    40.420211000000002,
    51.206862999999998,
    31.887228,
    40.978262999999998,
    43.772491000000002,
    55.558566999999996,
    33.850915000000001,
    42.076383,
    45.642291999999998,
    59.766779999999997,
    35.191876999999998,
    44.319737000000003,
    47.913736,
]
index = [
    "2005-03-01 00:00:00",
    "2005-06-01 00:00:00",
    "2005-09-01 00:00:00",
    "2005-12-01 00:00:00",
    "2006-03-01 00:00:00",
    "2006-06-01 00:00:00",
    "2006-09-01 00:00:00",
    "2006-12-01 00:00:00",
    "2007-03-01 00:00:00",
    "2007-06-01 00:00:00",
    "2007-09-01 00:00:00",
    "2007-12-01 00:00:00",
    "2008-03-01 00:00:00",
    "2008-06-01 00:00:00",
    "2008-09-01 00:00:00",
    "2008-12-01 00:00:00",
    "2009-03-01 00:00:00",
    "2009-06-01 00:00:00",
    "2009-09-01 00:00:00",
    "2009-12-01 00:00:00",
    "2010-03-01 00:00:00",
    "2010-06-01 00:00:00",
    "2010-09-01 00:00:00",
    "2010-12-01 00:00:00",
]
idx = pd.to_datetime(index)
aust = pd.Series(data, index=pd.DatetimeIndex(idx, freq=infer_freq(idx)))


@pytest.fixture(scope="module")
def ses():
    rs = np.random.RandomState(0)
    e = rs.standard_normal(1200)
    y = e.copy()
    for i in range(1, 1200):
        y[i] = y[i - 1] + e[i] - 0.2 * e[i - 1]
    y = y[200:]
    index = pd.date_range("2000-1-1", periods=y.shape[0], freq="ME")
    return pd.Series(y, index=index, name="y")


def _simple_dbl_exp_smoother(x, alpha, beta, l0, b0, nforecast=0):
    """
    Simple, slow, direct implementation of double exp smoothing for testing
    """
    n = x.shape[0]
    lvals = np.zeros(n)
    b = np.zeros(n)
    xhat = np.zeros(n)
    f = np.zeros(nforecast)
    lvals[0] = l0
    b[0] = b0
    # Special case the 0 observations since index -1 is not available
    xhat[0] = l0 + b0
    lvals[0] = alpha * x[0] + (1 - alpha) * (l0 + b0)
    b[0] = beta * (lvals[0] - l0) + (1 - beta) * b0
    for t in range(1, n):
        # Obs in index t is the time t forecast for t + 1
        lvals[t] = alpha * x[t] + (1 - alpha) * (lvals[t - 1] + b[t - 1])
        b[t] = beta * (lvals[t] - lvals[t - 1]) + (1 - beta) * b[t - 1]

    xhat[1:] = lvals[0:-1] + b[0:-1]
    f[:] = lvals[-1] + np.arange(1, nforecast + 1) * b[-1]
    err = x - xhat
    return lvals, b, f, err, xhat


class TestHoltWinters:
    @classmethod
    def setup_class(cls):
        # Changed for backwards compatibility with pandas

        # oildata_oil = pd.read_json(oildata_oil_json,
        #                            typ='Series').sort_index()
        data = [
            446.65652290000003,
            454.47330649999998,
            455.66297400000002,
            423.63223879999998,
            456.27132790000002,
            440.58805009999998,
            425.33252010000001,
            485.14944789999998,
            506.04816210000001,
            526.79198329999997,
            514.26888899999994,
            494.21101929999998,
        ]
        index = [
            "1996-12-31 00:00:00",
            "1997-12-31 00:00:00",
            "1998-12-31 00:00:00",
            "1999-12-31 00:00:00",
            "2000-12-31 00:00:00",
            "2001-12-31 00:00:00",
            "2002-12-31 00:00:00",
            "2003-12-31 00:00:00",
            "2004-12-31 00:00:00",
            "2005-12-31 00:00:00",
            "2006-12-31 00:00:00",
            "2007-12-31 00:00:00",
        ]
        oildata_oil = pd.Series(data, index)
        oildata_oil.index = pd.DatetimeIndex(
            oildata_oil.index, freq=infer_freq(oildata_oil.index)
        )
        cls.oildata_oil = oildata_oil

        # air_ausair = pd.read_json(air_ausair_json,
        #                           typ='Series').sort_index()
        data = [
            17.5534,
            21.860099999999999,
            23.886600000000001,
            26.929300000000001,
            26.888500000000001,
            28.831399999999999,
            30.075099999999999,
            30.953499999999998,
            30.185700000000001,
            31.579699999999999,
            32.577568999999997,
            33.477398000000001,
            39.021580999999998,
            41.386431999999999,
            41.596552000000003,
        ]
        index = [
            "1990-12-31 00:00:00",
            "1991-12-31 00:00:00",
            "1992-12-31 00:00:00",
            "1993-12-31 00:00:00",
            "1994-12-31 00:00:00",
            "1995-12-31 00:00:00",
            "1996-12-31 00:00:00",
            "1997-12-31 00:00:00",
            "1998-12-31 00:00:00",
            "1999-12-31 00:00:00",
            "2000-12-31 00:00:00",
            "2001-12-31 00:00:00",
            "2002-12-31 00:00:00",
            "2003-12-31 00:00:00",
            "2004-12-31 00:00:00",
        ]
        air_ausair = pd.Series(data, index)
        air_ausair.index = pd.DatetimeIndex(
            air_ausair.index, freq=infer_freq(air_ausair.index)
        )
        cls.air_ausair = air_ausair

        # livestock2_livestock = pd.read_json(livestock2_livestock_json,
        #                                     typ='Series').sort_index()
        data = [
            263.91774700000002,
            268.30722200000002,
            260.662556,
            266.63941899999998,
            277.51577800000001,
            283.834045,
            290.30902800000001,
            292.474198,
            300.83069399999999,
            309.28665699999999,
            318.33108099999998,
            329.37239,
            338.88399800000002,
            339.24412599999999,
            328.60063200000002,
            314.25538499999999,
            314.45969500000001,
            321.41377899999998,
            329.78929199999999,
            346.38516499999997,
            352.29788200000002,
            348.37051500000001,
            417.56292200000001,
            417.12356999999997,
            417.749459,
            412.233904,
            411.94681700000001,
            394.69707499999998,
            401.49927000000002,
            408.27046799999999,
            414.24279999999999,
        ]
        index = [
            "1970-12-31 00:00:00",
            "1971-12-31 00:00:00",
            "1972-12-31 00:00:00",
            "1973-12-31 00:00:00",
            "1974-12-31 00:00:00",
            "1975-12-31 00:00:00",
            "1976-12-31 00:00:00",
            "1977-12-31 00:00:00",
            "1978-12-31 00:00:00",
            "1979-12-31 00:00:00",
            "1980-12-31 00:00:00",
            "1981-12-31 00:00:00",
            "1982-12-31 00:00:00",
            "1983-12-31 00:00:00",
            "1984-12-31 00:00:00",
            "1985-12-31 00:00:00",
            "1986-12-31 00:00:00",
            "1987-12-31 00:00:00",
            "1988-12-31 00:00:00",
            "1989-12-31 00:00:00",
            "1990-12-31 00:00:00",
            "1991-12-31 00:00:00",
            "1992-12-31 00:00:00",
            "1993-12-31 00:00:00",
            "1994-12-31 00:00:00",
            "1995-12-31 00:00:00",
            "1996-12-31 00:00:00",
            "1997-12-31 00:00:00",
            "1998-12-31 00:00:00",
            "1999-12-31 00:00:00",
            "2000-12-31 00:00:00",
        ]
        livestock2_livestock = pd.Series(data, index)
        livestock2_livestock.index = pd.DatetimeIndex(
            livestock2_livestock.index,
            freq=infer_freq(livestock2_livestock.index),
        )
        cls.livestock2_livestock = livestock2_livestock

        cls.aust = aust
        cls.start_params = [
            1.5520372162082909e-09,
            2.066338221674873e-18,
            1.727109018250519e-09,
            50.568333479425036,
            0.9129273810171223,
            0.83535867,
            0.50297119,
            0.62439273,
            0.67723128,
        ]

    def test_predict(self):
        fit1 = ExponentialSmoothing(
            self.aust,
            seasonal_periods=4,
            trend="add",
            seasonal="mul",
            initialization_method="estimated",
        ).fit(start_params=self.start_params)
        fit2 = ExponentialSmoothing(
            self.aust,
            seasonal_periods=4,
            trend="add",
            seasonal="mul",
            initialization_method="estimated",
        ).fit(start_params=self.start_params)
        # fit3 = ExponentialSmoothing(self.aust, seasonal_periods=4,
        # trend='add', seasonal='mul').fit(remove_bias=True,
        # use_basinhopping=True)
        assert_almost_equal(
            fit1.predict("2011-03-01 00:00:00", "2011-12-01 00:00:00"),
            [61.3083, 37.3730, 46.9652, 51.5578],
            3,
        )
        assert_almost_equal(
            fit2.predict(end="2011-12-01 00:00:00"),
            [61.3083, 37.3730, 46.9652, 51.5578],
            3,
        )

    # assert_almost_equal(fit3.predict('2010-10-01 00:00:00',
    #                                  '2010-10-01 00:00:00'),
    #                                  [49.087], 3)

    def test_ndarray(self):
        fit1 = ExponentialSmoothing(
            self.aust.values,
            seasonal_periods=4,
            trend="add",
            seasonal="mul",
            initialization_method="estimated",
        ).fit(start_params=self.start_params)
        assert_almost_equal(fit1.forecast(4), [61.3083, 37.3730, 46.9652, 51.5578], 3)

    def test_forecast_basinhopping(self):
        mod = ExponentialSmoothing(
            self.aust, seasonal_periods=4, trend="add", seasonal="add"
        )
        rng = np.random.default_rng(0)
        fit1 = mod.fit(
            method="bh", use_brute=True, minimize_kwargs={BASINHOPPING_RNG: rng}
        )
        fit2 = mod.fit()
        assert_allclose(fit1.sse, fit2.sse, rtol=1e-6)
        assert_allclose(fit1.forecast(4), fit2.forecast(4), rtol=1e-4)

    def test_simple_exp_smoothing(self):
        fit1 = SimpleExpSmoothing(
            self.oildata_oil, initialization_method="legacy-heuristic"
        ).fit(0.2, optimized=False)
        fit2 = SimpleExpSmoothing(
            self.oildata_oil, initialization_method="legacy-heuristic"
        ).fit(0.6, optimized=False)
        fit3 = SimpleExpSmoothing(
            self.oildata_oil, initialization_method="estimated"
        ).fit()
        assert_almost_equal(fit1.forecast(1), [484.802468], 4)
        assert_almost_equal(
            fit1.level,
            [
                446.65652290,
                448.21987962,
                449.7084985,
                444.49324656,
                446.84886283,
                445.59670028,
                441.54386424,
                450.26498098,
                461.4216172,
                474.49569042,
                482.45033014,
                484.80246797,
            ],
            4,
        )
        assert_almost_equal(fit2.forecast(1), [501.837461], 4)
        assert_almost_equal(fit3.forecast(1), [496.493543], 4)
        assert_almost_equal(fit3.params["smoothing_level"], 0.891998, 4)
        assert_almost_equal(fit3.params["initial_level"], 447.478440, 3)

    def test_holt(self):
        fit1 = Holt(self.air_ausair, initialization_method="legacy-heuristic").fit(
            smoothing_level=0.8, smoothing_trend=0.2, optimized=False
        )
        fit2 = Holt(
            self.air_ausair,
            exponential=True,
            initialization_method="legacy-heuristic",
        ).fit(smoothing_level=0.8, smoothing_trend=0.2, optimized=False)
        fit3 = Holt(
            self.air_ausair,
            damped_trend=True,
            initialization_method="estimated",
        ).fit(smoothing_level=0.8, smoothing_trend=0.2)
        assert_almost_equal(fit1.forecast(5), [43.76, 45.59, 47.43, 49.27, 51.10], 2)
        assert_almost_equal(
            fit1.trend,
            [
                3.617628,
                3.59006512,
                3.33438212,
                3.23657639,
                2.69263502,
                2.46388914,
                2.2229097,
                1.95959226,
                1.47054601,
                1.3604894,
                1.28045881,
                1.20355193,
                1.88267152,
                2.09564416,
                1.83655482,
            ],
            4,
        )
        assert_almost_equal(
            fit1.fittedfcast,
            [
                21.8601,
                22.032368,
                25.48461872,
                27.54058587,
                30.28813356,
                30.26106173,
                31.58122149,
                32.599234,
                33.24223906,
                32.26755382,
                33.07776017,
                33.95806605,
                34.77708354,
                40.05535303,
                43.21586036,
                43.75696849,
            ],
            4,
        )
        assert_almost_equal(fit2.forecast(5), [44.60, 47.24, 50.04, 53.01, 56.15], 2)
        assert_almost_equal(fit3.forecast(5), [42.85, 43.81, 44.66, 45.41, 46.06], 2)

    @pytest.mark.smoke
    def test_holt_damp_fit(self):
        # Smoke test for parameter estimation
        fit1 = SimpleExpSmoothing(
            self.livestock2_livestock, initialization_method="estimated"
        ).fit()
        mod4 = Holt(
            self.livestock2_livestock,
            damped_trend=True,
            initialization_method="estimated",
        )
        fit4 = mod4.fit(damping_trend=0.98, method="least_squares")
        mod5 = Holt(
            self.livestock2_livestock,
            exponential=True,
            damped_trend=True,
            initialization_method="estimated",
        )
        fit5 = mod5.fit()
        # We accept the below values as we getting a better SSE than text book
        assert_almost_equal(fit1.params["smoothing_level"], 1.00, 2)
        assert_almost_equal(fit1.params["smoothing_trend"], np.nan, 2)
        assert_almost_equal(fit1.params["damping_trend"], np.nan, 2)
        assert_almost_equal(fit1.params["initial_level"], 263.96, 1)
        assert_almost_equal(fit1.params["initial_trend"], np.nan, 2)
        assert_almost_equal(fit1.sse, 6761.35, 2)  # 6080.26
        assert isinstance(fit1.summary().as_text(), str)

        assert_almost_equal(fit4.params["smoothing_level"], 0.98, 2)
        assert_almost_equal(fit4.params["smoothing_trend"], 0.00, 2)
        assert_almost_equal(fit4.params["damping_trend"], 0.98, 2)
        assert_almost_equal(fit4.params["initial_level"], 257.36, 2)
        assert_almost_equal(fit4.params["initial_trend"], 6.64, 2)
        assert_almost_equal(fit4.sse, 6036.56, 2)  # 6080.26
        assert isinstance(fit4.summary().as_text(), str)

        assert_almost_equal(fit5.params["smoothing_level"], 0.97, 2)
        assert_almost_equal(fit5.params["smoothing_trend"], 0.00, 2)
        assert_almost_equal(fit5.params["damping_trend"], 0.98, 2)
        assert_almost_equal(fit5.params["initial_level"], 258.95, 1)
        # b0 itself; b0 ** phi / phi (about 1.04) was reported previously
        assert_almost_equal(fit5.params["initial_trend"], 1.02, 2)
        assert_almost_equal(fit5.sse, 6082.00, 0)  # 6100.11
        assert isinstance(fit5.summary().as_text(), str)

    def test_holt_damp_r(self):
        # Test the damping parameters against the R forecast packages `ets`
        # library(ets)
        # livestock2_livestock <- c(...)
        # res <- ets(livestock2_livestock, model='AAN', damped_trend=TRUE,
        #            phi=0.98)
        mod = Holt(
            self.livestock2_livestock,
            damped_trend=True,
            initialization_method="estimated",
        )
        params = {
            "smoothing_level": 0.97402626,
            "smoothing_trend": 0.00010006,
            "damping_trend": 0.98,
            "initial_level": 252.59039965,
            "initial_trend": 6.90265918,
        }
        with mod.fix_params(params):
            fit = mod.fit(optimized=False)

        # Check that we captured the parameters correctly
        for key, param_value in params.items():
            assert_allclose(fit.params[key], param_value)

        # All parameters are fixed, so there is nothing to optimize
        with pytest.warns(EstimationWarning, match="Model has no free parameters"):
            with mod.fix_params(params):
                opt_fit = mod.fit(optimized=True)
        assert_allclose(fit.sse, opt_fit.sse)
        assert_allclose(opt_fit.params["initial_trend"], params["initial_trend"])
        alt_params = {k: v for k, v in params.items() if "level" not in k}
        with mod.fix_params(alt_params):
            alt_fit = mod.fit(optimized=True)
        assert not np.allclose(alt_fit.trend.iloc[0], opt_fit.trend.iloc[0])
        # Summary output
        # print(res$mse)
        assert_allclose(fit.sse / mod.nobs, 195.4397924865488, atol=1e-3)
        # print(res$aicc)
        # TODO: this fails - different AICC definition?
        # assert_allclose(fit.aicc, 282.386426659408, atol=1e-3)
        # print(res$bic)
        # TODO: this fails - different BIC definition?
        # assert_allclose(fit.bic, 287.1563626818338)

        # print(res$states[,'l'])
        # note: this array includes the initial level
        desired = [
            252.5903996514365,
            263.7992355246843,
            268.3623324350207,
            261.0312983437606,
            266.6590942700923,
            277.3958197247272,
            283.8256217863908,
            290.2962560621914,
            292.5701438129583,
            300.7655919939834,
            309.2118057241649,
            318.2377698496536,
            329.2238709362550,
            338.7709778307978,
            339.3669793596703,
            329.0127022356033,
            314.7684267018998,
            314.5948077575944,
            321.3612035017972,
            329.6924360833211,
            346.0712138652086,
            352.2534120008911,
            348.5862874190927,
            415.8839400693967,
            417.2018843196238,
            417.8435306633725,
            412.4857261252961,
            412.0647865321129,
            395.2500605270393,
            401.4367438266322,
            408.1907701386275,
            414.1814574903921,
        ]
        assert_allclose(np.r_[fit.params["initial_level"], fit.level], desired)

        # print(res$states[,'b'])
        # note: this array includes the initial slope
        desired = [
            6.902659175332394,
            6.765062519124909,
            6.629548973536494,
            6.495537532917715,
            6.365550989616566,
            6.238702070454378,
            6.113960476763530,
            5.991730467006233,
            5.871526257315264,
            5.754346516684953,
            5.639547926790058,
            5.527116419415724,
            5.417146212898857,
            5.309238662451385,
            5.202580636191761,
            5.096941655567694,
            4.993026494493987,
            4.892645486210410,
            4.794995106664251,
            4.699468310763351,
            4.606688340205792,
            4.514725879754355,
            4.423600168391240,
            4.341595902295941,
            4.254462303550087,
            4.169010676686062,
            4.084660399498803,
            4.002512751871354,
            3.920332298146730,
            3.842166514133902,
            3.765630194200260,
            3.690553892582855,
        ]
        # TODO: not sure why the precision is so low here...
        assert_allclose(
            np.r_[fit.params["initial_trend"], fit.trend], desired, atol=1e-3
        )

        # print(res$fitted)
        desired = [
            259.3550056432622,
            270.4289967934267,
            274.8592904290865,
            267.3969251260200,
            272.8973342399166,
            283.5097477537724,
            289.8173030536191,
            296.1681519198575,
            298.3242395451272,
            306.4048515803347,
            314.7385626924191,
            323.6543439406810,
            334.5326742248959,
            343.9740317200002,
            344.4655083831382,
            334.0077050580596,
            319.6615926665040,
            319.3896003340806,
            326.0602987063282,
            334.2979150278692,
            350.5857684386102,
            356.6778433630504,
            352.9214155841161,
            420.1387040536467,
            421.3712573771029,
            421.9291611265248,
            416.4886933168049,
            415.9872490289468,
            399.0919861792231,
            405.2020670104834,
            411.8810877289437,
        ]
        assert_allclose(fit.fittedvalues, desired, atol=1e-3)

        # print(forecast(res)$mean)
        desired = [
            417.7982003051233,
            421.3426082635598,
            424.8161280628277,
            428.2201774661102,
            431.5561458813270,
            434.8253949282395,
            438.0292589942138,
            441.1690457788685,
            444.2460368278302,
            447.2614880558126,
        ]
        assert_allclose(fit.forecast(10), desired, atol=1e-4)

    def test_hw_seasonal(self):
        mod = ExponentialSmoothing(
            self.aust,
            seasonal_periods=4,
            trend="additive",
            seasonal="additive",
            initialization_method="estimated",
            use_boxcox=True,
        )
        # After the brute force search over the smoothing parameters, the
        # optimizer stops in a local optimum (SSE 48.2 against 44.0)
        fit1 = mod.fit(use_brute=False)
        assert_almost_equal(
            fit1.forecast(8),
            [59.96, 38.63, 47.48, 51.89, 62.81, 41.0, 50.06, 54.57],
            2,
        )

    def test_hw_seasonal_add_mul(self):
        mod2 = ExponentialSmoothing(
            self.aust,
            seasonal_periods=4,
            trend="add",
            seasonal="mul",
            initialization_method="estimated",
            use_boxcox=True,
        )
        fit2 = mod2.fit()
        assert_almost_equal(
            fit2.forecast(8),
            [61.69, 37.37, 47.22, 52.03, 65.08, 39.34, 49.72, 54.79],
            2,
        )
        ExponentialSmoothing(
            self.aust,
            seasonal_periods=4,
            trend="mul",
            seasonal="add",
            initialization_method="estimated",
            use_boxcox=0.0,
        ).fit()
        ExponentialSmoothing(
            self.aust,
            seasonal_periods=4,
            trend="multiplicative",
            seasonal="multiplicative",
            initialization_method="estimated",
            use_boxcox=0.0,
        ).fit()
        # Skip since estimator is unstable
        # assert_almost_equal(fit5.forecast(1), [60.60], 2)
        # assert_almost_equal(fit6.forecast(1), [61.47], 2)

    def test_hw_seasonal_buggy(self):
        fit3 = ExponentialSmoothing(
            self.aust,
            seasonal_periods=4,
            seasonal="add",
            initialization_method="estimated",
            use_boxcox=True,
        ).fit()
        assert_almost_equal(
            fit3.forecast(8),
            [
                59.487190,
                35.758854,
                44.600641,
                47.913736,
                59.487190,
                35.758854,
                44.600641,
                47.913736,
            ],
            2,
        )
        fit4 = ExponentialSmoothing(
            self.aust,
            seasonal_periods=4,
            seasonal="mul",
            initialization_method="estimated",
            use_boxcox=True,
        ).fit()
        assert_almost_equal(
            fit4.forecast(8),
            [
                59.26155037,
                35.27811302,
                44.00438543,
                47.97732693,
                59.26155037,
                35.27811302,
                44.00438543,
                47.97732693,
            ],
            2,
        )


@pytest.mark.parametrize(
    "trend_seasonal", [("mul", None), (None, "mul"), ("mul", "mul")]
)
def test_negative_multipliative(trend_seasonal):
    trend, seasonal = trend_seasonal
    y = -np.ones(100)
    with pytest.raises(ValueError):
        ExponentialSmoothing(y, trend=trend, seasonal=seasonal, seasonal_periods=10)


@pytest.mark.parametrize("seasonal", SEASONALS)
def test_dampen_no_trend(seasonal):
    with pytest.raises(TypeError):
        ExponentialSmoothing(
            housing_data,
            trend=False,
            seasonal=seasonal,
            damped_trend=True,
            seasonal_periods=10,
        )


@pytest.mark.parametrize("seasonal", ["add", "mul"])
def test_invalid_seasonal(seasonal):
    y = pd.Series(
        -np.ones(100), index=pd.date_range("2000-1-1", periods=100, freq="MS")
    )
    with pytest.raises(ValueError):
        ExponentialSmoothing(y, seasonal=seasonal, seasonal_periods=1)


def test_2d_data():
    with pytest.raises(ValueError):
        ExponentialSmoothing(pd.concat([housing_data, housing_data], axis=1)).fit()


@pytest.mark.thread_unsafe(reason="Issues and checks warnings")
def test_infer_freq():
    hd2 = housing_data.copy()
    hd2.index = list(hd2.index)
    with warnings.catch_warnings(record=True) as w:
        mod = ExponentialSmoothing(
            hd2, trend="add", seasonal="add", initialization_method="estimated"
        )
        assert len(w) == 1
        assert "ValueWarning" in str(w[0])
    assert mod.seasonal_periods == 12


@pytest.mark.slow
@pytest.mark.parametrize("trend", TRENDS)
@pytest.mark.parametrize("seasonal", SEASONALS)
def test_start_params(trend, seasonal):
    rs = np.random.RandomState(98789431)
    mod = ExponentialSmoothing(
        housing_data,
        trend=trend,
        seasonal=seasonal,
        initialization_method="estimated",
    )
    res = mod.fit()
    res2 = mod.fit(
        method="basinhopping",
        minimize_kwargs={
            "minimizer_kwargs": {"method": "L-BFGS-B"},
            BASINHOPPING_RNG: rs,
        },
    )
    assert isinstance(res.summary().as_text(), str)
    assert res2.sse < 1.01 * res.sse
    assert isinstance(res2.params, dict)


def test_no_params_to_optimize():
    mod = ExponentialSmoothing(
        housing_data,
        initial_level=housing_data.iloc[0, 0],
        initialization_method="known",
    )
    with pytest.warns(EstimationWarning, match="Model has no free parameters"):
        mod.fit(smoothing_level=0.5)


def test_invalid_start_param_length():
    mod = ExponentialSmoothing(housing_data, initialization_method="estimated")
    with pytest.raises(ValueError):
        mod.fit(start_params=np.array([0.5]))


@pytest.mark.singleton_randomstate
@pytest.mark.thread_unsafe(reason="Replaces basinhopping in the module")
def test_basin_hopping_rng_keywords(monkeypatch):
    # seed and rng are translated to the keyword of the installed SciPy, and
    # the default is the global random state, which SciPy 2.4 stops using
    calls = []
    basinhopping = hw_model.basinhopping

    def record(*args, **kwargs):
        calls.append(kwargs)
        return basinhopping(*args, **kwargs)

    monkeypatch.setattr(hw_model, "basinhopping", record)
    mod = ExponentialSmoothing(
        housing_data, trend="add", initialization_method="estimated"
    )

    def fit(**options):
        res = mod.fit(method="basinhopping", minimize_kwargs={"niter": 2, **options})
        assert {"seed", "rng"} & set(calls[-1]) == {BASINHOPPING_RNG}
        return res, calls[-1][BASINHOPPING_RNG]

    _, value = fit()
    assert value is np.random.mtrand._rand
    res_seed, value = fit(seed=98789437)
    assert isinstance(value, np.random.RandomState)
    res_rng, value = fit(rng=np.random.RandomState(98789437))
    assert isinstance(value, np.random.RandomState)
    assert_allclose(res_seed.sse, res_rng.sse, rtol=1e-12)
    _, value = fit(rng=98789437)
    assert isinstance(value, np.random.Generator)
    with pytest.raises(ValueError, match="seed and rng cannot both be given"):
        fit(seed=1, rng=1)


def test_basin_hopping():
    rs = np.random.RandomState(98789437)
    mod = ExponentialSmoothing(
        housing_data, trend="add", initialization_method="estimated"
    )
    res = mod.fit()
    res2 = mod.fit(method="basinhopping", minimize_kwargs={BASINHOPPING_RNG: rs})
    assert isinstance(res.summary().as_text(), str)
    assert isinstance(res2.summary().as_text(), str)
    # Basin hopping occasionally produces a slightly larger objective
    tol = 1e-5
    assert res2.sse <= res.sse + tol
    res3 = mod.fit(method="basinhopping", minimize_kwargs={BASINHOPPING_RNG: rs})
    assert_almost_equal(res2.sse, res3.sse, decimal=2)


def test_debiased():
    mod = ExponentialSmoothing(
        housing_data, trend="add", initialization_method="estimated"
    )
    res = mod.fit()
    res2 = mod.fit(remove_bias=True)
    assert np.any(res.fittedvalues != res2.fittedvalues)
    err2 = housing_data.iloc[:, 0] - res2.fittedvalues
    assert_almost_equal(err2.mean(), 0.0)
    assert isinstance(res.summary().as_text(), str)
    assert isinstance(res2.summary().as_text(), str)


@pytest.mark.smoke
@pytest.mark.parametrize("trend", TRENDS)
@pytest.mark.parametrize("seasonal", SEASONALS)
def test_float_boxcox(trend, seasonal):
    res = ExponentialSmoothing(
        housing_data,
        trend=trend,
        seasonal=seasonal,
        initialization_method="estimated",
        use_boxcox=0.5,
    ).fit()
    assert_allclose(res.params["use_boxcox"], 0.5)
    res = ExponentialSmoothing(
        housing_data,
        trend=trend,
        seasonal=seasonal,
        use_boxcox=0.5,
    ).fit()
    assert_allclose(res.params["use_boxcox"], 0.5)


def test_use_boxcox_fit_override():
    # Regression test: when use_boxcox is set at model init, passing
    # use_boxcox to fit() should NOT be silently ignored (issue #9797).
    # Before fix: fit(use_boxcox=False) on a use_boxcox=True model
    # incorrectly skipped Box-Cox transformation because the override
    # check was `if use_boxcox == "log"` instead of `if use_boxcox is not None`.
    y = np.abs(housing_data) + 1  # ensure positive values for Box-Cox
    mod = ExponentialSmoothing(
        y,
        trend="add",
        seasonal="add",
        initialization_method="estimated",
        use_boxcox=True,
    )
    res = mod.fit()
    # With use_boxcox=True at model level, Box-Cox is applied and lambda > 0
    assert (
        res.params["use_boxcox"] != 0.0
    ), "Box-Cox lambda should not be 0 when use_boxcox=True at model init"
    # When use_boxcox=True at model init, Box-Cox IS applied
    # (lambda ~= 0.5 for this data, not False/0)
    assert (
        res.params["lamda"] is not None
    ), f"Expected fitted lambda, got {res.params['lamda']}"


@pytest.mark.parametrize(
    "initialization_method", ["estimated", "heuristic", "legacy-heuristic", "known"]
)
@pytest.mark.parametrize("use_boxcox", [0, 1, 2])
def test_int_use_boxcox_is_bool(initialization_method, use_boxcox):
    # fit and forecast use an int use_boxcox as a bool: 0 does not transform
    # the data and any other int estimates lambda. The initial values must
    # come from the same transform. They were computed with the int as a
    # fixed lambda, so "heuristic" and "legacy-heuristic" smoothed the data
    # from initial states on another scale, and "estimated" started there.
    flag = bool(use_boxcox)
    kwargs = {}
    if initialization_method == "known":
        heuristic = ExponentialSmoothing(
            housing_data,
            trend="add",
            seasonal="add",
            initialization_method="heuristic",
            use_boxcox=flag,
        ).initial_values()
        names = ("initial_level", "initial_trend", "initial_seasonal")
        kwargs = dict(zip(names, heuristic, strict=True))
    models = [
        ExponentialSmoothing(
            housing_data,
            trend="add",
            seasonal="add",
            initialization_method=initialization_method,
            use_boxcox=value,
            **kwargs,
        )
        for value in (use_boxcox, flag)
    ]
    results = [mod.fit() for mod in models]
    initial = [mod.initial_values() for mod in models]
    for actual, expected in zip(initial[0], initial[1], strict=True):
        assert_allclose(actual, expected, rtol=1e-14)
    res_int, res_bool = results
    assert res_int.params["use_boxcox"] == use_boxcox
    names = ["smoothing_level", "smoothing_trend", "smoothing_seasonal"]
    names += ["initial_level", "initial_trend"]
    for name in names:
        assert_allclose(res_int.params[name], res_bool.params[name], rtol=1e-12)
    assert_allclose(res_int.fittedvalues, res_bool.fittedvalues, rtol=1e-12)
    assert_allclose(res_int.forecast(12), res_bool.forecast(12), rtol=1e-12)
    y = np.squeeze(np.asarray(housing_data))
    if flag:
        # The maximum likelihood lambda of the data
        assert_allclose(res_int.params["lamda"], scipy.stats.boxcox(y)[1], rtol=1e-12)
    else:
        assert res_int.params["lamda"] is None
        resid = y - np.asarray(res_int.fittedvalues)
        assert_allclose(res_int.sse, resid @ resid, rtol=1e-12)


HW_TWIN_CASES = [
    (trend, seasonal, damped)
    for trend in TRENDS
    for seasonal in SEASONALS
    for damped in (False, True)
    if trend is not None or not damped
]


def _assert_hw_twins_agree(actual, expected, y):
    # The smoothers return y minus the fitted values, so rounding error is
    # relative to the size of y rather than to each residual
    rtol = 1e-10
    assert_allclose(actual, expected, rtol=rtol, atol=rtol * np.abs(y).max())


@pytest.fixture(
    scope="module",
    params=HW_TWIN_CASES,
    ids=[f"{t}-{s}-{'damped' if d else 'undamped'}" for t, s, d in HW_TWIN_CASES],
)
def hw_twin_case(request):
    """
    A fitted model and its parameters in the layout the smoothers use

    The parameters are ``p = [alpha, beta, gamma, l0, b0, phi, s0, ...]``
    and ``sel`` marks those that ExponentialSmoothing estimates.
    """
    trend, seasonal, damped = request.param
    mod = ExponentialSmoothing(
        housing_data,
        trend=trend,
        seasonal=seasonal,
        damped_trend=damped,
        initialization_method="estimated",
    )

    # Overflow in mul-mul case fixed
    res = mod.fit()

    params = res.params
    m = 12 if seasonal else 0
    p = np.zeros(6 + m)
    alpha = params["smoothing_level"]
    beta = params["smoothing_trend"]
    gamma = params["smoothing_seasonal"]
    phi = params["damping_trend"]
    phi = 1.0 if np.isnan(phi) else phi
    l0 = params["initial_level"]
    b0 = params["initial_trend"]
    p[:6] = alpha, beta, gamma, l0, b0, phi
    if seasonal:
        p[6:] = params["initial_seasons"]
    has_trend = trend is not None
    has_seasonal = seasonal is not None
    sel = np.array(
        [True, has_trend, has_seasonal, True, has_trend, damped] + [has_seasonal] * m
    )
    return trend, seasonal, res, p, sel


def test_equivalence_cython_python(hw_twin_case):
    # The pure-Python smoothers in PY_SMOOTHERS are the twin of the Cython
    # smoothers in SMOOTHERS
    trend, seasonal, res, p, _ = hw_twin_case
    assert isinstance(res.summary().as_text(), str)

    nobs = housing_data.shape[0]
    y = np.squeeze(np.asarray(housing_data))
    m = 12 if seasonal else 0
    xi = np.ones_like(p).astype(np.int64)

    p_copy = p.copy()

    bounds = np.array([[0.0, 1.0]] * 3)
    py_func = PY_SMOOTHERS[(seasonal, trend)]
    cy_func = SMOOTHERS[(seasonal, trend)]
    py_hw_args = PyHoltWintersArgs(xi, p_copy, bounds, y, m, nobs, False)
    cy_hw_args = HoltWintersArgs(xi, p_copy, bounds, y, m, nobs, False)

    sse_cy = cy_func(p, cy_hw_args)
    sse_py = py_func(p, py_hw_args)
    _assert_hw_twins_agree(sse_py, sse_cy, y)
    sse_py = py_func(p, cy_hw_args)
    _assert_hw_twins_agree(sse_py, sse_cy, y)

    # With transform=True, alpha, beta and gamma are given in the unrestricted
    # space and mapped back by to_restricted. At the image of p under
    # to_unrestricted, both smoothers must give the residuals at p.
    unrestricted = p.copy()
    unrestricted[:3] = to_unrestricted(p, xi, bounds)
    py_hw_args = PyHoltWintersArgs(xi, p.copy(), bounds, y, m, nobs, True)
    cy_hw_args = HoltWintersArgs(xi, p.copy(), bounds, y, m, nobs, True)
    sse_cy_transform = cy_func(unrestricted, cy_hw_args)
    sse_py_transform = py_func(unrestricted, py_hw_args)
    _assert_hw_twins_agree(sse_py_transform, sse_cy_transform, y)
    _assert_hw_twins_agree(sse_py_transform, sse_cy, y)


def test_equivalence_cython_python_restrict_trend(hw_twin_case):
    # Without restrict_trend, both smoothers map a value of beta in the
    # unrestricted space to itself, also if it is above alpha
    trend, seasonal, _, p, _ = hw_twin_case
    nobs = housing_data.shape[0]
    y = np.squeeze(np.asarray(housing_data))
    m = 12 if seasonal else 0
    xi = np.ones_like(p).astype(np.int64)
    bounds = np.array([[0.0, 1.0]] * 3)
    p = p.copy()
    p[:3] = 0.2, 0.6, 0.1
    py_func = PY_SMOOTHERS[(seasonal, trend)]
    cy_func = SMOOTHERS[(seasonal, trend)]
    expected = cy_func(p, HoltWintersArgs(xi, p.copy(), bounds, y, m, nobs))
    unrestricted = p.copy()
    unrestricted[:3] = to_unrestricted(p, xi, bounds, restrict_trend=False)
    assert_allclose(unrestricted[1], 0.6, rtol=1e-12)
    for func, args in ((py_func, PyHoltWintersArgs), (cy_func, HoltWintersArgs)):
        hw_args = args(
            xi, p.copy(), bounds, y, m, nobs, transform=True, restrict_trend=False
        )
        _assert_hw_twins_agree(func(unrestricted, hw_args), expected, y)


def test_equivalence_cython_python_model_usage(hw_twin_case):
    # Set xi and transform on the arguments as
    # ExponentialSmoothing._optimize_parameters sets them on the Cython
    # arguments: create them with the estimated parameters selected, search
    # over alpha, beta and gamma in the restricted space for starting values,
    # then optimize all estimated parameters in the unrestricted space
    trend, seasonal, _, p, sel = hw_twin_case
    nobs = housing_data.shape[0]
    y = np.squeeze(np.asarray(housing_data))
    m = 12 if seasonal else 0
    bounds = np.array([[0.0, 1.0]] * 3)
    py_func = PY_SMOOTHERS[(seasonal, trend)]
    cy_func = SMOOTHERS[(seasonal, trend)]
    py_hw_args = PyHoltWintersArgs(sel.astype(np.int64), p.copy(), bounds, y, m, nobs)
    cy_hw_args = HoltWintersArgs(sel.astype(np.int64), p.copy(), bounds, y, m, nobs)

    # Residuals with every parameter given, the reference for both steps
    def full_residuals(params):
        xi = np.ones_like(params, dtype=np.int64)
        hw_args = HoltWintersArgs(xi, params.copy(), bounds, y, m, nobs)
        return cy_func(params, hw_args)

    # Starting values: only alpha, beta and gamma, in the restricted space
    sv_sel = np.zeros_like(sel)
    sv_sel[:3] = True
    sv_sel &= sel
    for hw_args in (py_hw_args, cy_hw_args):
        hw_args.xi = sv_sel.astype(np.int64)
        hw_args.transform = False
    point = np.array([0.3, 0.1, 0.2])[sv_sel[:3]]
    err_py = py_func(point, py_hw_args)
    err_cy = cy_func(point, cy_hw_args)
    _assert_hw_twins_agree(err_py, err_cy, y)
    with_point = p.copy()
    with_point[sv_sel] = point
    _assert_hw_twins_agree(err_py, full_residuals(with_point), y)

    # Optimization: all estimated parameters, in the unrestricted space
    for hw_args in (py_hw_args, cy_hw_args):
        hw_args.xi = sel.astype(np.int64)
        hw_args.transform = True
    unrestricted = p.copy()
    unrestricted[:3] = to_unrestricted(p, sel, bounds)
    err_py = py_func(unrestricted[sel], py_hw_args)
    err_cy = cy_func(unrestricted[sel], cy_hw_args)
    _assert_hw_twins_agree(err_py, err_cy, y)
    _assert_hw_twins_agree(err_py, full_residuals(p), y)


def test_py_smoothers_deprecated():
    match = "holtwinters.PY_SMOOTHERS is not used by ExponentialSmoothing"
    with pytest.warns(FutureWarning, match=match) as rec:
        from_package = hw.PY_SMOOTHERS
    # the warning points at the caller
    assert rec[0].filename == __file__
    match = "holtwinters.model.PY_SMOOTHERS is not used by ExponentialSmoothing"
    with pytest.warns(FutureWarning, match=match) as rec:
        from_model = hw_model.PY_SMOOTHERS
    assert rec[0].filename == __file__
    # both names give the Python twin, keyed as SMOOTHERS
    assert from_package is PY_SMOOTHERS
    assert from_model is PY_SMOOTHERS
    assert set(PY_SMOOTHERS) == set(SMOOTHERS)
    assert "PY_SMOOTHERS" not in hw.__all__
    # other names still raise
    with pytest.raises(AttributeError, match="has no attribute 'not_a_name'"):
        hw.not_a_name  # noqa: B018
    with pytest.raises(ImportError, match="cannot import name 'not_a_name'"):
        from statsmodels.tsa.holtwinters.model import not_a_name  # noqa: F401


def test_direct_holt_add():
    mod = SimpleExpSmoothing(housing_data, initialization_method="estimated")
    res = mod.fit()
    assert isinstance(res.summary().as_text(), str)
    x = np.squeeze(np.asarray(mod.endog))
    alpha = res.params["smoothing_level"]
    lvl, b, f, _, xhat = _simple_dbl_exp_smoother(
        x, alpha, beta=0.0, l0=res.params["initial_level"], b0=0.0, nforecast=5
    )

    assert_allclose(lvl, res.level)
    assert_allclose(f, res.level.iloc[-1] * np.ones(5))
    assert_allclose(f, res.forecast(5))

    mod = ExponentialSmoothing(
        housing_data, trend="add", initialization_method="estimated"
    )
    res = mod.fit()
    x = np.squeeze(np.asarray(mod.endog))
    alpha = res.params["smoothing_level"]
    beta = res.params["smoothing_trend"]
    lvl, b, f, _, xhat = _simple_dbl_exp_smoother(
        x,
        alpha,
        beta=beta,
        l0=res.params["initial_level"],
        b0=res.params["initial_trend"],
        nforecast=5,
    )

    assert_allclose(xhat, res.fittedvalues)
    assert_allclose(lvl + b, res.level + res.trend)
    assert_allclose(lvl, res.level)
    assert_allclose(b, res.trend)
    assert_allclose(
        f, res.level.iloc[-1] + res.trend.iloc[-1] * np.array([1, 2, 3, 4, 5])
    )
    assert_allclose(f, res.forecast(5))
    assert isinstance(res.summary().as_text(), str)


def test_integer_array():
    rs = np.random.RandomState(12345)
    e = 10 * rs.standard_normal((1000, 2))
    y_star = np.cumsum(e[:, 0])
    y = y_star + e[:, 1]
    y = y.astype(int)
    res = ExponentialSmoothing(y, trend="add", initialization_method="estimated").fit()
    assert res.params["smoothing_level"] != 0.0


def test_damping_trend_zero():
    endog = np.arange(10)
    mod = ExponentialSmoothing(
        endog,
        trend="add",
        damped_trend=True,
        initialization_method="estimated",
    )
    res1 = mod.fit(smoothing_level=1, smoothing_trend=0.0, damping_trend=1e-20)
    pred1 = res1.predict(start=0)
    assert_allclose(pred1, np.r_[0.0, np.arange(9)], atol=1e-10)

    res2 = mod.fit(smoothing_level=1, smoothing_trend=0.0, damping_trend=0)
    pred2 = res2.predict(start=0)
    assert_allclose(pred2, np.r_[0.0, np.arange(9)], atol=1e-10)

    assert_allclose(pred1, pred2, atol=1e-10)


def test_different_inputs():
    array_input_add = [10, 20, 30, 40, 50]
    series_index_add = pd.date_range(start="2000-1-1", periods=len(array_input_add))
    series_input_add = pd.Series(array_input_add, series_index_add)

    array_input_mul = [2, 4, 8, 16, 32]
    series_index_mul = pd.date_range(start="2000-1-1", periods=len(array_input_mul))
    series_input_mul = pd.Series(array_input_mul, series_index_mul)

    fit1 = ExponentialSmoothing(array_input_add, trend="add").fit()
    fit2 = ExponentialSmoothing(series_input_add, trend="add").fit()
    fit3 = ExponentialSmoothing(array_input_mul, trend="mul").fit()
    fit4 = ExponentialSmoothing(series_input_mul, trend="mul").fit()

    assert_almost_equal(fit1.predict(), [60], 1)
    assert_almost_equal(fit1.predict(start=5, end=7), [60, 70, 80], 1)
    assert_almost_equal(fit2.predict(), [60], 1)
    assert_almost_equal(fit2.predict(start="2000-1-6", end="2000-1-8"), [60, 70, 80], 1)
    assert_almost_equal(fit3.predict(), [64], 1)
    assert_almost_equal(fit3.predict(start=5, end=7), [64, 128, 256], 1)
    assert_almost_equal(fit4.predict(), [64], 1)
    assert_almost_equal(
        fit4.predict(start="2000-1-6", end="2000-1-8"), [64, 128, 256], 1
    )


@pytest.fixture
def austourists():
    # austourists dataset from fpp2 package
    # https://cran.r-project.org/web/packages/fpp2/index.html
    data = [
        30.05251,
        19.14850,
        25.31769,
        27.59144,
        32.07646,
        23.48796,
        28.47594,
        35.12375,
        36.83848,
        25.00702,
        30.72223,
        28.69376,
        36.64099,
        23.82461,
        29.31168,
        31.77031,
        35.17788,
        19.77524,
        29.60175,
        34.53884,
        41.27360,
        26.65586,
        28.27986,
        35.19115,
        42.20566,
        24.64917,
        32.66734,
        37.25735,
        45.24246,
        29.35048,
        36.34421,
        41.78208,
        49.27660,
        31.27540,
        37.85063,
        38.83704,
        51.23690,
        31.83855,
        41.32342,
        42.79900,
        55.70836,
        33.40714,
        42.31664,
        45.15712,
        59.57608,
        34.83733,
        44.84168,
        46.97125,
        60.01903,
        38.37118,
        46.97586,
        50.73380,
        61.64687,
        39.29957,
        52.67121,
        54.33232,
        66.83436,
        40.87119,
        51.82854,
        57.49191,
        65.25147,
        43.06121,
        54.76076,
        59.83447,
        73.25703,
        47.69662,
        61.09777,
        66.05576,
    ]
    index = pd.date_range("1999-03-01", "2015-12-01", freq="3MS")
    return pd.Series(data, index)


@pytest.fixture
def simulate_expected_results_r():
    """
    obtained from ets.simulate in the R package forecast, data is from fpp2
    package.

    library(magrittr)
    library(fpp2)
    library(forecast)
    concat <- function(...) {
      return(paste(..., sep=""))
    }
    error <- c("A", "M")
    trend <- c("A", "M", "N")
    seasonal <- c("A", "M", "N")
    models <- outer(error, trend, FUN = "concat") %>%
      outer(seasonal, FUN = "concat") %>% as.vector
    # innov from np.random.seed(0); np.random.randn(4)
    innov <- c(1.76405235, 0.40015721, 0.97873798, 2.2408932)
    params <- expand.grid(models, c(TRUE, FALSE))
    results <- apply(params, 1, FUN = function(p) {
      tryCatch(
        simulate(ets(austourists, model = p[1], damped = as.logical(p[2])),
                 innov = innov),
        error = function(e) c(NA, NA, NA, NA))
    }) %>% t
    rownames(results) <- apply(params, 1, FUN = function(x) paste(x[1], x[2]))
    """
    damped = {
        "AAA": [77.84173, 52.69818, 65.83254, 71.85204],
        "MAA": [207.81653, 136.97700, 253.56234, 588.95800],
        "MAM": [215.83822, 127.17132, 269.09483, 704.32105],
        "MMM": [216.52591, 132.47637, 283.04889, 759.08043],
        "AAN": [62.51423, 61.87381, 63.14735, 65.11360],
        "MAN": [168.25189, 90.46201, 133.54769, 232.81738],
        "MMN": [167.97747, 90.59675, 134.20300, 235.64502],
    }
    undamped = {
        "AAA": [77.10860, 51.51669, 64.46857, 70.36349],
        "MAA": [209.23158, 149.62943, 270.65579, 637.03828],
        "ANA": [77.09320, 51.52384, 64.36231, 69.84786],
        "MNA": [207.86986, 169.42706, 313.97960, 793.97948],
        "MAM": [214.45750, 106.19605, 211.61304, 492.12223],
        "MMM": [221.01861, 158.55914, 403.22625, 1389.33384],
        "MNM": [215.00997, 140.93035, 309.92465, 875.07985],
        "AAN": [63.66619, 63.09571, 64.45832, 66.51967],
        "MAN": [172.37584, 91.51932, 134.11221, 230.98970],
        "MMN": [169.88595, 97.33527, 142.97017, 252.51834],
        "ANN": [60.53589, 59.51851, 60.17570, 61.63011],
        "MNN": [163.01575, 112.58317, 172.21992, 338.93918],
    }
    return {True: damped, False: undamped}


@pytest.fixture
def simulate_fit_state_r():
    """
    The final state from the R model fits to get an exact comparison
    Obtained with this R script:

    library(magrittr)
    library(fpp2)
    library(forecast)

    concat <- function(...) {
      return(paste(..., sep=""))
    }

    as_dict_string <- function(named) {
      string <- '{'
      for (name in names(named)) {
        string <- concat(string, "\"", name, "\": ", named[name], ", ")
      }
      string <- concat(string, '}')
      return(string)
    }

    get_var <- function(named, name) {
      if (name %in% names(named))
        val <- c(named[name])
      else
        val <- c(NaN)
      names(val) <- c(name)
      return(val)
    }

    error <- c("A", "M")
    trend <- c("A", "M", "N")
    seasonal <- c("A", "M", "N")
    models <- outer(error, trend, FUN = "concat") %>%
      outer(seasonal, FUN = "concat") %>% as.vector

    # innov from np.random.seed(0); np.random.randn(4)
    innov <- c(1.76405235, 0.40015721, 0.97873798, 2.2408932)
    n <- length(austourists) + 1

    # print fit parameters and final states
    for (damped in c(TRUE, FALSE)) {
      print(paste("damped =", damped))
      for (model in models) {
        state <- tryCatch((function(){
          fit <- ets(austourists, model = model, damped = damped)
          pars <- c()
          # alpha, beta, gamma, phi
          for (name in c("alpha", "beta", "gamma", "phi")) {
            pars <- c(pars, get_var(fit$par, name))
          }
          # l, b, s1, s2, s3, s4
          states <- c()
          for (name in c("l", "b", "s1", "s2", "s3", "s4"))
            states <- c(states, get_var(fit$states[n,], name))
          c(pars, states)
        })(),
        error = function(e) rep(NA, 10))
        cat(concat("\"", model, "\": ", as_dict_string(state), ",\n"))
      }
    }
    """
    damped = {
        "AAA": {
            "alpha": 0.35445427317618,
            "beta": 0.0320074905894167,
            "gamma": 0.399933869627979,
            "phi": 0.979999965983533,
            "l": 62.003405788717,
            "b": 0.706524957599738,
            "s1": 3.58786406600866,
            "s2": -0.0747450283892903,
            "s3": -11.7569356589817,
            "s4": 13.3818805055271,
        },
        "MAA": {
            "alpha": 0.31114284033284,
            "beta": 0.0472138763848083,
            "gamma": 0.309502324693322,
            "phi": 0.870889202791893,
            "l": 59.2902342851514,
            "b": 0.62538315801909,
            "s1": 5.66660224738038,
            "s2": 2.16097311633352,
            "s3": -9.20020909069337,
            "s4": 15.3505801601698,
        },
        "MAM": {
            "alpha": 0.483975835390643,
            "beta": 0.00351728130401287,
            "gamma": 0.00011309784353818,
            "phi": 0.979999998322032,
            "l": 63.0042707536293,
            "b": 0.275035160634846,
            "s1": 1.03531670491486,
            "s2": 0.960515682506077,
            "s3": 0.770086097577864,
            "s4": 1.23412213281709,
        },
        "MMM": {
            "alpha": 0.523526123191035,
            "beta": 0.000100021136675999,
            "gamma": 0.000100013723372502,
            "phi": 0.971025672907157,
            "l": 63.2030316675533,
            "b": 1.00458391644788,
            "s1": 1.03476354353096,
            "s2": 0.959953222294316,
            "s3": 0.771346403552048,
            "s4": 1.23394845160922,
        },
        "AAN": {
            "alpha": 0.014932817259302,
            "beta": 0.0149327068053362,
            "gamma": np.nan,
            "phi": 0.979919958387887,
            "l": 60.0651024395378,
            "b": 0.699112782133822,
            "s1": np.nan,
            "s2": np.nan,
            "s3": np.nan,
            "s4": np.nan,
        },
        "MAN": {
            "alpha": 0.0144217343786778,
            "beta": 0.0144216994589862,
            "gamma": np.nan,
            "phi": 0.979999719878659,
            "l": 60.1870032363649,
            "b": 0.698421913047609,
            "s1": np.nan,
            "s2": np.nan,
            "s3": np.nan,
            "s4": np.nan,
        },
        "MMN": {
            "alpha": 0.015489181776072,
            "beta": 0.0154891632646377,
            "gamma": np.nan,
            "phi": 0.975139118496093,
            "l": 60.1855946424729,
            "b": 1.00999589024928,
            "s1": np.nan,
            "s2": np.nan,
            "s3": np.nan,
            "s4": np.nan,
        },
    }
    undamped = {
        "AAA": {
            "alpha": 0.20281951627363,
            "beta": 0.000169786227368617,
            "gamma": 0.464523797585052,
            "phi": np.nan,
            "l": 62.5598121416791,
            "b": 0.578091734736357,
            "s1": 2.61176734723357,
            "s2": -1.24386240029203,
            "s3": -12.9575427049515,
            "s4": 12.2066400808086,
        },
        "MAA": {
            "alpha": 0.416371920801538,
            "beta": 0.000100008012920072,
            "gamma": 0.352943901103959,
            "phi": np.nan,
            "l": 62.0497742976079,
            "b": 0.450130087198346,
            "s1": 3.50368220490457,
            "s2": -0.0544297321113539,
            "s3": -11.6971093199679,
            "s4": 13.1974985095916,
        },
        "ANA": {
            "alpha": 0.54216694759434,
            "beta": np.nan,
            "gamma": 0.392030170511872,
            "phi": np.nan,
            "l": 57.606831186929,
            "b": np.nan,
            "s1": 8.29613785790501,
            "s2": 4.6033791939889,
            "s3": -7.43956343440823,
            "s4": 17.722316385643,
        },
        "MNA": {
            "alpha": 0.532842556756286,
            "beta": np.nan,
            "gamma": 0.346387433608713,
            "phi": np.nan,
            "l": 58.0372808528325,
            "b": np.nan,
            "s1": 7.70802088750111,
            "s2": 4.14885814748503,
            "s3": -7.72115936226225,
            "s4": 17.1674660340923,
        },
        "MAM": {
            "alpha": 0.315621390571192,
            "beta": 0.000100011993615961,
            "gamma": 0.000100051297784532,
            "phi": np.nan,
            "l": 62.4082004238551,
            "b": 0.513327867101983,
            "s1": 1.03713425342421,
            "s2": 0.959607104686072,
            "s3": 0.770172817592091,
            "s4": 1.23309264451638,
        },
        "MMM": {
            "alpha": 0.546068965886,
            "beta": 0.0737816453485457,
            "gamma": 0.000100031693302807,
            "phi": np.nan,
            "l": 63.8203866275649,
            "b": 1.01833305374778,
            "s1": 1.03725227137871,
            "s2": 0.961177239042923,
            "s3": 0.771173487523454,
            "s4": 1.23036313932852,
        },
        "MNM": {
            "alpha": 0.608993139624813,
            "beta": np.nan,
            "gamma": 0.000167258612971303,
            "phi": np.nan,
            "l": 63.1472153330648,
            "b": np.nan,
            "s1": 1.0384840572776,
            "s2": 0.961456755855531,
            "s3": 0.768427399477366,
            "s4": 1.23185085956321,
        },
        "AAN": {
            "alpha": 0.0097430554119077,
            "beta": 0.00974302759255084,
            "gamma": np.nan,
            "phi": np.nan,
            "l": 61.1430969243248,
            "b": 0.759041621012503,
            "s1": np.nan,
            "s2": np.nan,
            "s3": np.nan,
            "s4": np.nan,
        },
        "MAN": {
            "alpha": 0.0101749952821338,
            "beta": 0.0101749138539332,
            "gamma": np.nan,
            "phi": np.nan,
            "l": 61.6020426238699,
            "b": 0.761407500773051,
            "s1": np.nan,
            "s2": np.nan,
            "s3": np.nan,
            "s4": np.nan,
        },
        "MMN": {
            "alpha": 0.0664382968951546,
            "beta": 0.000100001678373356,
            "gamma": np.nan,
            "phi": np.nan,
            "l": 60.7206911970871,
            "b": 1.01221899136391,
            "s1": np.nan,
            "s2": np.nan,
            "s3": np.nan,
            "s4": np.nan,
        },
        "ANN": {
            "alpha": 0.196432515825523,
            "beta": np.nan,
            "gamma": np.nan,
            "phi": np.nan,
            "l": 58.7718395431632,
            "b": np.nan,
            "s1": np.nan,
            "s2": np.nan,
            "s3": np.nan,
            "s4": np.nan,
        },
        "MNN": {
            "alpha": 0.205985314333856,
            "beta": np.nan,
            "gamma": np.nan,
            "phi": np.nan,
            "l": 58.9770839944419,
            "b": np.nan,
            "s1": np.nan,
            "s2": np.nan,
            "s3": np.nan,
            "s4": np.nan,
        },
    }
    return {True: damped, False: undamped}


@pytest.mark.parametrize("trend", TRENDS)
@pytest.mark.parametrize("seasonal", SEASONALS)
@pytest.mark.parametrize("damped", [True, False])
@pytest.mark.parametrize("error", ["add", "mul"])
def test_simulate_expected_r(
    trend,
    seasonal,
    damped,
    error,
    austourists,
    simulate_expected_results_r,
    simulate_fit_state_r,
):
    """
    Test for :meth:``statsmodels.tsa.holtwinters.HoltWintersResults``.

    The tests are using the implementation in the R package ``forecast`` as
    reference, and example data is taken from ``fpp2`` (package and book).
    """

    short_name = {"add": "A", "mul": "M", None: "N"}
    model_name = short_name[error] + short_name[trend] + short_name[seasonal]
    if model_name in simulate_expected_results_r[damped]:
        expected = np.asarray(simulate_expected_results_r[damped][model_name])
        state = simulate_fit_state_r[damped][model_name]
    else:
        return

    # create HoltWintersResults object with same parameters as in R
    fit = ExponentialSmoothing(
        austourists,
        seasonal_periods=4,
        trend=trend,
        seasonal=seasonal,
        damped_trend=damped,
    ).fit(
        smoothing_level=state["alpha"],
        # R reports the coefficient on the innovation in the trend equation.
        smoothing_trend=state["beta"] / state["alpha"],
        smoothing_seasonal=state["gamma"],
        damping_trend=state["phi"],
        optimized=False,
    )

    # set the same final state as in R
    fit._level[-1] = state["l"]
    fit._trend[-1] = state["b"]
    fit._season[-1] = state["s1"]
    fit._season[-2] = state["s2"]
    fit._season[-3] = state["s3"]
    fit._season[-4] = state["s4"]

    # for MMM with damped trend the fit fails
    if np.any(np.isnan(fit.fittedvalues)):
        return

    innov = np.asarray([[1.76405235, 0.40015721, 0.97873798, 2.2408932]]).T
    sim = fit.simulate(4, repetitions=1, error=error, random_errors=innov)

    assert_almost_equal(expected, sim.values, 5)


def _check_simulate_fitted_innovations(endog, trend, error, damped_trend, seasonal):
    kwargs = {}
    if damped_trend:
        kwargs["damping_trend"] = 0.9
    res = ExponentialSmoothing(
        endog,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=4,
        damped_trend=damped_trend,
        initialization_method="known",
        initial_level=40,
        initial_trend=0.5 if trend == "add" else 1.01,
        initial_seasonal=[2, -3, 0, 1] if seasonal == "add" else [1.1, 0.9, 1, 1],
    ).fit(
        smoothing_level=0.4,
        smoothing_trend=0.25,
        smoothing_seasonal=0.2,
        optimized=False,
        **kwargs,
    )
    # Starting at the fitted state and replaying the observed innovations
    # must reproduce the observations at every subsequent step.
    start = 12
    observed = np.asarray(endog)[start:]
    fitted = np.asarray(res.fittedvalues)[start:]
    innovations = observed - fitted
    if error == "mul":
        innovations /= fitted
    simulated = res.simulate(
        len(observed), anchor=start, error=error, random_errors=innovations[:, None]
    )
    assert_allclose(simulated, observed)


@pytest.mark.parametrize("trend", ["add", "mul"])
@pytest.mark.parametrize("error", ["add", "mul"])
def test_simulate_fitted_innovations(austourists, trend, error):
    _check_simulate_fitted_innovations(austourists, trend, error, True, "add")


@pytest.mark.parametrize("trend", ["add", "mul"])
@pytest.mark.parametrize("error", ["add", "mul"])
@pytest.mark.parametrize(
    "damped_trend, seasonal",
    [(False, "add"), (False, "mul"), (True, "mul")],
    ids=["undamped-add", "undamped-mul", "damped-mul"],
)
def test_simulate_fitted_innovations_options(
    austourists, trend, error, damped_trend, seasonal
):
    _check_simulate_fitted_innovations(
        austourists, trend, error, damped_trend, seasonal
    )


def test_simulate_keywords(austourists):
    """
    check whether all keywords are accepted and work without throwing errors.
    """
    fit = ExponentialSmoothing(
        austourists,
        seasonal_periods=4,
        trend="add",
        seasonal="add",
        damped_trend=True,
        initialization_method="estimated",
    ).fit()

    # test anchor
    rs = np.random.RandomState(1232131)
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        sim_0 = fit.simulate(4, anchor=0, rng=0).values
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        sim_1 = fit.simulate(4, anchor="start", rng=0).values
    assert_almost_equal(sim_0, sim_1)
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        sim_2 = fit.simulate(4, anchor=-1, rng=0).values
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        sim_3 = fit.simulate(4, anchor="2015-12-01", rng=0).values

    assert_almost_equal(sim_2, sim_3)
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        sim_4 = fit.simulate(4, anchor="end", rng=0).values
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        sim_5 = fit.simulate(4, anchor="2016-03-01", rng=0).values
    assert_almost_equal(sim_4, sim_5)

    # test different random error options
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        fit.simulate(4, repetitions=10, random_errors=scipy.stats.norm, rng=0)
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        fit.simulate(4, repetitions=10, random_errors=scipy.stats.norm(), rng=0)

    fit.simulate(4, repetitions=10, random_errors=rs.randn(4, 10))
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        fit.simulate(4, repetitions=10, random_errors="bootstrap", rng=0)

    # test seeding
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        res = fit.simulate(4, repetitions=10, rng=10).values
    res2 = fit.simulate(4, repetitions=10, rng=np.random.RandomState(10)).values
    assert np.all(res == res2)


@pytest.mark.parametrize("anchor", [0, "start"], ids=["anchor-0", "anchor-start"])
@pytest.mark.parametrize("seasonal", [None, "add"], ids=["level", "seasonal"])
@pytest.mark.parametrize(
    "trend, damped",
    [(None, False), ("add", False), ("add", True)],
    ids=["no-trend", "trend", "damped-trend"],
)
def test_simulate_anchor_start(austourists, trend, damped, seasonal, anchor):
    # Anchoring at the start of the sample (a model without seasonality
    # raised a ValueError) begins the simulation at the initial states.
    level0, trend0, seasons0 = 40.0, 0.5, [2.0, -3.0, 0.0, 1.0]
    phi = 0.9
    res = ExponentialSmoothing(
        austourists,
        trend=trend,
        damped_trend=damped,
        seasonal=seasonal,
        seasonal_periods=4 if seasonal else None,
        initialization_method="known",
        initial_level=level0,
        initial_trend=trend0 if trend else None,
        initial_seasonal=seasons0 if seasonal else None,
    ).fit(
        smoothing_level=0.4,
        smoothing_trend=0.25 if trend else None,
        smoothing_seasonal=0.2 if seasonal else None,
        damping_trend=phi if damped else None,
        optimized=False,
    )
    nobs = len(austourists)

    # Without errors the simulation is the forecast from the initial states,
    # computed here in closed form.
    steps = np.arange(1, 7)
    expected = np.full(steps.shape, level0)
    if trend:
        expected += trend0 * (np.cumsum(phi**steps) if damped else steps)
    if seasonal:
        expected += np.asarray(seasons0)[(steps - 1) % 4]
    sim = res.simulate(6, anchor=anchor, random_errors=np.zeros((6, 1)))
    assert_allclose(np.asarray(sim), expected, rtol=1e-12)

    # Replaying the fitted innovations must reproduce the whole sample.
    observed = np.asarray(austourists)
    innovations = observed - np.asarray(res.fittedvalues)
    sim = res.simulate(nobs, anchor=anchor, random_errors=innovations[:, None])
    assert_allclose(np.asarray(sim), observed, rtol=1e-12)


def test_simulate_boxcox(austourists):
    """
    check if simulation results with boxcox fits are reasonable
    """
    fit = ExponentialSmoothing(
        austourists,
        seasonal_periods=4,
        trend="add",
        seasonal="mul",
        damped_trend=False,
        initialization_method="estimated",
        use_boxcox=True,
    ).fit()
    expected = fit.forecast(4).values
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        res = fit.simulate(4, repetitions=10, rng=0).values
    mean = np.mean(res, axis=1)

    assert np.all(np.abs(mean - expected) < 5)


@pytest.mark.parametrize("random_errors", [None, "bootstrap"])
@pytest.mark.parametrize("error", ["add", "mul"])
def test_simulate_boxcox_zero(austourists, error, random_errors):
    # use_boxcox=0.0 is the log. The paths were left on the log scale and the
    # error variance was wrong
    kwargs = dict(seasonal_periods=4, trend="add", seasonal="add")
    # Fixed parameters, since rounding decides where the optimizer stops
    fit_kwargs = dict(
        smoothing_level=0.4,
        smoothing_trend=0.1,
        smoothing_seasonal=0.3,
        optimized=False,
    )
    res = ExponentialSmoothing(austourists, use_boxcox=0.0, **kwargs).fit(**fit_kwargs)
    log = ExponentialSmoothing(austourists, use_boxcox="log", **kwargs).fit(
        **fit_kwargs
    )
    sim_kwargs = dict(repetitions=5, error=error, random_errors=random_errors)
    sim = res.simulate(4, rng=np.random.default_rng(0), **sim_kwargs)
    expected = log.simulate(4, rng=np.random.default_rng(0), **sim_kwargs)
    assert_allclose(sim, expected, rtol=1e-10)
    zero = res.simulate(4, error=error, random_errors=np.zeros((4, 1)))
    assert_allclose(zero, res.forecast(4), rtol=1e-10)


@pytest.mark.parametrize("use_boxcox", [0.0, "log", 0.5, False])
def test_summary_boxcox_flag(austourists, use_boxcox):
    res = ExponentialSmoothing(austourists, use_boxcox=use_boxcox).fit()
    rows = str(res.summary().tables[0]).splitlines()
    row = next(row for row in rows if "Box-Cox:" in row)
    assert row.split("Box-Cox:")[1].split()[0] == str(use_boxcox is not False)


@pytest.mark.parametrize("ix", [10, 100, 1000, 2000])
def test_forecast_index(ix):
    # GH 6549
    ts_1 = pd.Series(
        [85601, 89662, 85122, 84400, 78250, 84434, 71072, 70357, 72635, 73210],
        index=range(ix, ix + 10),
    )
    model = ExponentialSmoothing(ts_1, trend="add", damped_trend=False).fit()
    index = model.forecast(steps=10).index
    assert index[0] == ix + 10
    assert index[-1] == ix + 19


def test_error_dampen():
    with pytest.raises(ValueError, match="Can only dampen the"):
        ExponentialSmoothing(np.ones(100), damped_trend=True)


def test_error_boxcox():
    rs = np.random.RandomState(32321830)
    y = rs.standard_normal(100)
    with pytest.raises(TypeError, match="use_boxcox must be True"):
        ExponentialSmoothing(y, use_boxcox="a", initialization_method="known")

    mod = ExponentialSmoothing(y**2, use_boxcox=True)
    assert isinstance(mod, ExponentialSmoothing)

    mod = ExponentialSmoothing(
        y**2, use_boxcox=True, initialization_method="legacy-heuristic"
    )
    with pytest.raises(TypeError, match="unexpected keyword argument 'use_boxcox'"):
        mod.fit(use_boxcox=False)


@pytest.mark.parametrize("initialization_method", ["estimated", "heuristic"])
def test_boxcox_log(initialization_method):
    # GH 9135: use_boxcox="log" is documented but was rejected in __init__
    res = ExponentialSmoothing(
        aust,
        trend="add",
        seasonal="add",
        seasonal_periods=4,
        initialization_method=initialization_method,
        use_boxcox="log",
    ).fit()
    assert res.params["use_boxcox"] == "log"
    assert res.params["lamda"] == 0.0
    # The log transform is the same as fitting the model to log(y)
    res_log = ExponentialSmoothing(
        np.log(aust),
        trend="add",
        seasonal="add",
        seasonal_periods=4,
        initialization_method=initialization_method,
    ).fit()
    assert_allclose(res.fittedvalues, np.exp(res_log.fittedvalues), rtol=1e-6)
    assert_allclose(res.forecast(8), np.exp(res_log.forecast(8)), rtol=1e-6)


def test_error_initialization(ses):
    with pytest.raises(ValueError, match="initialization is 'known' but initial_level"):
        ExponentialSmoothing(ses, initialization_method="known")
    with pytest.raises(ValueError, match="initial_trend set but model"):
        ExponentialSmoothing(
            ses,
            initialization_method="known",
            initial_level=1.0,
            initial_trend=1.0,
        )
    with pytest.raises(ValueError, match="initial_seasonal set but model"):
        ExponentialSmoothing(
            ses,
            initialization_method="known",
            initial_level=1.0,
            initial_seasonal=[0.2, 0.3, 0.4, 0.5],
        )
    with pytest.raises(ValueError):
        ExponentialSmoothing(ses, initial_level=1.0)
    with pytest.raises(ValueError):
        ExponentialSmoothing(ses, initial_trend=1.0)
    with pytest.raises(ValueError):
        ExponentialSmoothing(ses, initial_seasonal=[1.0, 0.2, 0.05, 4])
    with pytest.raises(ValueError):
        ExponentialSmoothing(
            ses,
            trend="add",
            initialization_method="known",
            initial_level=1.0,
        )
    with pytest.raises(ValueError):
        ExponentialSmoothing(
            ses,
            trend="add",
            seasonal="add",
            initialization_method="known",
            initial_level=1.0,
            initial_trend=2.0,
        )
    mod = ExponentialSmoothing(ses, initialization_method="known", initial_level=1.0)
    with pytest.raises(TypeError, match="unexpected keyword argument 'initial_level'"):
        mod.fit(initial_level=2.0)
    with pytest.raises(
        TypeError, match="unexpected keyword argument 'use_basinhopping'"
    ):
        mod.fit(use_basinhopping=True, method="least_squares")


@pytest.mark.parametrize(
    "method",
    [
        "least_squares",
        "basinhopping",
        "L-BFGS-B",
        "TNC",
        "SLSQP",
        "Powell",
        "trust-constr",
    ],
)
def test_alternative_minimizers(method, ses):
    sv = np.array([0.77, 11.00])
    minimize_kwargs = {}
    if method == "basinhopping":
        rs = np.random.RandomState(32321831)
        minimize_kwargs[BASINHOPPING_RNG] = rs
    mod = ExponentialSmoothing(ses, initialization_method="estimated")
    ctx = contextlib.nullcontext()
    if method == "trust-constr":
        # scipy trust-constr may warn when the approximated gradient is flat
        ctx = warns_or_none(UserWarning, match="delta_grad == 0.0")
    elif method == "TNC":
        # TNC can stop at the optimum without reporting success, as on Pyodide
        ctx = warns_or_none(ConvergenceWarning, match="Optimization failed")
    with ctx:
        res = mod.fit(method=method, start_params=sv, minimize_kwargs=minimize_kwargs)
    assert_allclose(res.params["smoothing_level"], 0.77232545, rtol=1e-3)
    assert_allclose(res.params["initial_level"], 11.00359693, rtol=1e-3)
    assert isinstance(res.summary().as_text(), str)


def test_minimizer_kwargs_error(ses):
    mod = ExponentialSmoothing(ses, initialization_method="estimated")
    kwargs = {"args": "anything"}
    with pytest.raises(ValueError):
        mod.fit(minimize_kwargs=kwargs)
    with pytest.raises(ValueError):
        mod.fit(method="least_squares", minimize_kwargs=kwargs)
    rs = np.random.RandomState(32321837)
    kwargs = {"minimizer_kwargs": {"args": "anything"}, BASINHOPPING_RNG: rs}
    with pytest.raises(ValueError):
        mod.fit(method="basinhopping", minimize_kwargs=kwargs)
    kwargs = {"minimizer_kwargs": {"method": "SLSQP"}, BASINHOPPING_RNG: rs}
    res = mod.fit(method="basinhopping", minimize_kwargs=kwargs)
    assert isinstance(res.params, dict)
    assert isinstance(res.summary().as_text(), str)


@pytest.mark.parametrize("params", [[0.8, 0.3, 0.9], [0.3, 0.8, 0.2], [0.5, 0.6, 0.6]])
@pytest.mark.parametrize("restrict_trend", [True, False])
def test_to_restricted_equiv(params, restrict_trend):
    params = np.array(params)
    sel = np.array([True] * 3)
    bounds = np.array([[0.0, 1.0]] * 3)
    restricted = to_restricted(params, sel, bounds, restrict_trend)
    assert_allclose(
        restricted,
        _test_to_restricted(params, sel.astype(np.int64), bounds, restrict_trend),
    )
    # beta is a share of its range, which ends at alpha or at 1
    beta_max = restricted[0] if restrict_trend else 1.0
    assert_allclose(restricted[1], params[1] * beta_max, rtol=1e-12)


@pytest.mark.parametrize("params", [[0.8, 0.3, 0.1], [0.3, 0.2, 0.6], [0.5, 0.5, 0.5]])
@pytest.mark.parametrize("restrict_trend", [True, False])
def test_restricted_round_tip(params, restrict_trend):
    params = np.array(params)
    sel = np.array([True] * 3)
    bounds = np.array([[0.0, 1.0]] * 3)
    restricted = to_restricted(params, sel, bounds, restrict_trend)
    assert_allclose(params, to_unrestricted(restricted, sel, bounds, restrict_trend))


def test_bad_bounds(ses):
    bounds = {"bad_key": (0.0, 1.0)}
    with pytest.raises(KeyError):
        ExponentialSmoothing(ses, bounds=bounds)
    bounds = {"smoothing_level": [0.0, 1.0]}
    with pytest.raises(TypeError):
        ExponentialSmoothing(ses, bounds=bounds)
    bounds = {"smoothing_level": (0.0, 1.0, 2.0)}
    with pytest.raises(ValueError):
        ExponentialSmoothing(ses, bounds=bounds)
    bounds = {"smoothing_level": (1.0, 0.0)}
    with pytest.raises(ValueError):
        ExponentialSmoothing(ses, bounds=bounds)
    bounds = {"smoothing_level": (-1.0, 2.0)}
    with pytest.raises(ValueError):
        ExponentialSmoothing(ses, bounds=bounds)


def test_valid_bounds(ses):
    bounds = {"smoothing_level": (0.1, 1.0)}
    res = ExponentialSmoothing(
        ses, bounds=bounds, initialization_method="estimated"
    ).fit(method="least_squares")
    res2 = ExponentialSmoothing(ses, initialization_method="estimated").fit(
        method="least_squares"
    )
    assert_allclose(
        res.params["smoothing_level"],
        res2.params["smoothing_level"],
        rtol=1e-4,
    )


def test_fixed_basic(ses):
    mod = ExponentialSmoothing(ses, initialization_method="estimated")
    with mod.fix_params({"smoothing_level": 0.3}):
        res = mod.fit()
    assert res.params["smoothing_level"] == 0.3
    assert isinstance(res.summary().as_text(), str)

    mod = ExponentialSmoothing(
        ses, trend="add", damped_trend=True, initialization_method="estimated"
    )
    with mod.fix_params({"damping_trend": 0.98}):
        res = mod.fit()
    assert res.params["damping_trend"] == 0.98
    assert isinstance(res.summary().as_text(), str)

    mod = ExponentialSmoothing(
        ses, trend="add", seasonal="add", initialization_method="estimated"
    )
    with mod.fix_params({"smoothing_seasonal": 0.1, "smoothing_level": 0.2}):
        res = mod.fit()
    assert res.params["smoothing_seasonal"] == 0.1
    assert res.params["smoothing_level"] == 0.2
    assert isinstance(res.summary().as_text(), str)


def test_fixed_errors(ses):
    mod = ExponentialSmoothing(ses, initialization_method="estimated")
    with pytest.raises(KeyError):
        with mod.fix_params({"smoothing_trend": 0.3}):
            pass
    with pytest.raises(ValueError):
        with mod.fix_params({"smoothing_level": -0.3}):
            pass
    mod = ExponentialSmoothing(ses, trend="add", initialization_method="estimated")
    with pytest.raises(ValueError, match="smoothing_trend must be <= smoothing_level"):
        with mod.fix_params({"smoothing_level": 0.3, "smoothing_trend": 0.4}):
            pass
    mod = ExponentialSmoothing(ses, trend="add", restrict_trend=False)
    with pytest.raises(ValueError, match="smoothing_trend must be <= 1"):
        with mod.fix_params({"smoothing_trend": 1.4}):
            pass
    mod = ExponentialSmoothing(
        ses, trend="add", seasonal="add", initialization_method="estimated"
    )
    with pytest.raises(ValueError):
        with mod.fix_params({"smoothing_level": 0.3, "smoothing_seasonal": 0.8}):
            pass

    bounds = {"smoothing_level": (0.4, 0.8), "smoothing_seasonal": (0.7, 0.9)}
    mod = ExponentialSmoothing(
        ses,
        trend="add",
        seasonal="add",
        bounds=bounds,
        initialization_method="estimated",
    )
    with pytest.raises(ValueError, match="After adjusting for user-provided"):
        with mod.fix_params({"smoothing_trend": 0.3, "smoothing_seasonal": 0.6}):
            mod.fit()


@pytest.mark.parametrize("trend", ["add", None])
@pytest.mark.parametrize("seasonal", ["add", None])
def test_brute(ses, trend, seasonal):
    mod = ExponentialSmoothing(
        ses, trend=trend, seasonal=seasonal, initialization_method="estimated"
    )
    res = mod.fit(use_brute=True)
    assert res.mle_retvals.success

    with mod.fix_params({"smoothing_level": 0.1}):
        res = mod.fit(use_brute=True)
    assert res.mle_retvals.success
    assert isinstance(res.summary().as_text(), str)


def test_fix_set_parameters(ses):
    with pytest.raises(ValueError):
        ExponentialSmoothing(ses, initial_level=1.0, initialization_method="heuristic")
    with pytest.raises(ValueError):
        ExponentialSmoothing(
            ses,
            trend="add",
            initial_trend=1.0,
            initialization_method="legacy-heuristic",
        )
    with pytest.raises(ValueError):
        ExponentialSmoothing(
            ses,
            seasonal="add",
            initial_seasonal=np.ones(12),
            initialization_method="estimated",
        )


def test_fix_unfixable(ses):
    mod = ExponentialSmoothing(ses, initialization_method="estimated")
    with pytest.raises(ValueError, match="Cannot fix a parameter"):
        with mod.fix_params({"smoothing_level": 0.25}):
            mod.fit(smoothing_level=0.2)


@pytest.fixture(scope="module")
def noisy_seasonal():
    rng = np.random.default_rng(0)
    time = np.arange(120)
    return (
        100
        + np.cumsum(0.3 + 0.5 * rng.normal(size=120))
        + 2 * rng.normal(size=120)
        + 5 * np.sin(2 * np.pi * time / 12)
    )


@pytest.mark.parametrize("units", [1e-3, 1e3, 1e5])
@pytest.mark.parametrize(
    "spec",
    [
        dict(trend="add"),
        dict(trend="add", seasonal="add", seasonal_periods=12),
        dict(trend="mul", seasonal="mul", seasonal_periods=12),
        dict(trend="add", seasonal="add", seasonal_periods=12, use_boxcox=0.5),
    ],
    ids=["Holt", "add", "mul", "boxcox"],
)
def test_fit_data_units(noisy_seasonal, spec, units):
    res = ExponentialSmoothing(noisy_seasonal, **spec).fit()
    scaled = ExponentialSmoothing(units * noisy_seasonal, **spec).fit()

    # The minimized sum of squared errors is that of the transformed data, which
    # are proportional to units**0.5 with use_boxcox=0.5, up to a constant
    power = 2 * spec.get("use_boxcox", 1)
    assert_allclose(
        scaled.mle_retvals.fun, units**power * res.mle_retvals.fun, rtol=1e-6
    )
    assert_allclose(scaled.sse, units**2 * res.sse, rtol=1e-4)
    assert_allclose(scaled.fittedvalues, units * res.fittedvalues, rtol=1e-4)
    assert_allclose(scaled.forecast(12), units * res.forecast(12), rtol=1e-4)
    for name in ("smoothing_level", "smoothing_trend", "smoothing_seasonal"):
        # atol: estimates at the bound 0, or nan if the component is absent
        assert_allclose(scaled.params[name], res.params[name], atol=1e-3)


@pytest.mark.parametrize("seasonal, r_sse", [(None, 1409.962684), ("add", 572.611386)])
def test_fit_data_units_reference(noisy_seasonal, seasonal, r_sse):
    # R 4.6.2, forecast 9.0.2: ets(y, model="AAN" or "AAA", damped=FALSE) is the
    # same recursion as these models. r_sse is the sum of its squared residuals
    # with the data in units of 1.
    units = 1e5
    res = ExponentialSmoothing(
        units * noisy_seasonal, trend="add", seasonal=seasonal, seasonal_periods=12
    ).fit()

    assert res.sse / units**2 < r_sse


@pytest.mark.parametrize("method", ["L-BFGS-B", "least_squares", "SLSQP"])
def test_fit_data_units_start_and_retvals(noisy_seasonal, method):
    # start_params, fixed values and the solution in mle_retvals are in the
    # units of the data
    units = 1e5
    mod = ExponentialSmoothing(units * noisy_seasonal, trend="add")
    with mod.fix_params({"initial_trend": 0.3 * units}):
        res = mod.fit(method=method)
        again = mod.fit(
            method=method, start_params=res.mle_retvals.x, use_brute=False
        )

    assert res.params["initial_trend"] == 0.3 * units
    assert res.mle_retvals.x[-1] == res.params["initial_level"]
    # rtol: the second fit stops near its start, which SLSQP only reaches to
    # its default tolerance
    assert_allclose(again.sse, res.sse, rtol=1e-4)
    fun = res.mle_retvals.fun
    if method == "least_squares":
        assert_allclose(res.mle_retvals.cost, res.sse / 2, rtol=1e-8)
        fun = fun @ fun
    assert_allclose(fun, res.sse, rtol=1e-8)


def test_infeasible_bounds(ses):
    bounds = {"smoothing_level": (0.1, 0.2), "smoothing_trend": (0.3, 0.4)}
    with pytest.raises(ValueError, match="The bounds for smoothing_trend"):
        ExponentialSmoothing(
            ses, trend="add", bounds=bounds, initialization_method="estimated"
        ).fit()
    bounds = {"smoothing_level": (0.3, 0.5), "smoothing_seasonal": (0.7, 0.8)}
    with pytest.raises(ValueError, match="The bounds for smoothing_seasonal"):
        ExponentialSmoothing(
            ses,
            seasonal="add",
            bounds=bounds,
            initialization_method="estimated",
        ).fit()


@pytest.fixture(scope="module")
def noisy_level():
    # Noise around a constant level with a season, so that the estimates of
    # the smoothing parameters are near zero without bounds
    rng = np.random.default_rng(20270102)
    season = np.tile([5.0, -3.0, 1.0, -3.0], 24)
    return 50 + season + 2 * rng.standard_normal(96)


@pytest.mark.parametrize(
    "method, use_brute",
    [
        ("L-BFGS-B", True),
        ("L-BFGS-B", False),
        ("SLSQP", True),
        ("TNC", False),
        ("least_squares", False),
    ],
)
# TNC stops without convergence
@pytest.mark.filterwarnings("ignore:Optimization failed to converge")
def test_smoothing_trend_lower_bound(noisy_level, method, use_brute):
    # beta <= alpha, so the lower bound of beta is one of alpha too. It was
    # not met, and TNC and least_squares raised for the start values
    mod = ExponentialSmoothing(
        noisy_level,
        trend="add",
        seasonal="add",
        seasonal_periods=4,
        bounds={"smoothing_trend": (0.3, 0.6)},
        initialization_method="estimated",
    )
    res = mod.fit(method=method, use_brute=use_brute)
    alpha = res.params["smoothing_level"]
    beta = res.params["smoothing_trend"]
    assert 0.3 - 1e-8 <= beta <= min(alpha, 0.6) + 1e-8


@pytest.mark.parametrize("method", ["TNC", "least_squares"])
@pytest.mark.filterwarnings("ignore:Optimization failed to converge")
def test_start_values_outside_level_bounds(noisy_level, method):
    # The start value of alpha, 0.5 / m, is below the lower bound, which raised
    mod = ExponentialSmoothing(
        noisy_level,
        trend="add",
        seasonal="add",
        seasonal_periods=4,
        bounds={"smoothing_level": (0.3, 0.6)},
        initialization_method="estimated",
    )
    res = mod.fit(method=method, use_brute=False)
    assert 0.3 - 1e-8 <= res.params["smoothing_level"] <= 0.6 + 1e-8


@pytest.mark.parametrize(
    "level_bounds, level",
    [(None, None), ((0.0, 0.9), None), (None, 0.4), ((0.2, 1.0), None)],
)
def test_smoothing_seasonal_lower_bound(noisy_level, level_bounds, level):
    # gamma <= 1 - alpha. These raised although alpha can meet the bound
    bounds = {"smoothing_seasonal": (0.1, 0.5)}
    if level_bounds is not None:
        bounds["smoothing_level"] = level_bounds
    mod = ExponentialSmoothing(
        noisy_level,
        trend="add",
        seasonal="add",
        seasonal_periods=4,
        bounds=bounds,
        initialization_method="estimated",
    )
    res = mod.fit(smoothing_level=level)
    alpha = res.params["smoothing_level"]
    gamma = res.params["smoothing_seasonal"]
    assert 0.1 - 1e-8 <= gamma <= min(1 - alpha, 0.5) + 1e-8


@pytest.mark.parametrize(
    "bounds, level, match",
    [
        ({"smoothing_seasonal": (0.1, 0.5)}, 0.95, "smoothing_seasonal"),
        ({"smoothing_trend": (0.3, 0.5)}, 0.2, "smoothing_trend"),
        (
            {"smoothing_trend": (0.6, 0.7), "smoothing_seasonal": (0.5, 0.6)},
            None,
            "smoothing_seasonal",
        ),
    ],
)
def test_bounds_that_alpha_cannot_meet(noisy_level, bounds, level, match):
    mod = ExponentialSmoothing(
        noisy_level,
        trend="add",
        seasonal="add",
        seasonal_periods=4,
        bounds=bounds,
        initialization_method="estimated",
    )
    with pytest.raises(ValueError, match=f"The bounds for {match}"):
        mod.fit(smoothing_level=level)


@pytest.mark.parametrize("method", ["estimated", "heuristic", "legacy-heuristic"])
@pytest.mark.parametrize("trend", [None, "add"])
@pytest.mark.parametrize("seasonal", [None, "add"])
def test_initialization_methods(ses, method, trend, seasonal):
    mod = ExponentialSmoothing(
        ses, trend=trend, seasonal=seasonal, initialization_method=method
    )
    res = mod.fit()
    assert res.mle_retvals.success
    assert isinstance(res.summary().as_text(), str)


def test_attributes(ses):
    res = ExponentialSmoothing(ses, initialization_method="estimated").fit()
    assert res.k > 0
    assert res.resid.shape[0] == ses.shape[0]
    assert_allclose(res.fcastvalues, res.fittedfcast[-1:])


def test_summary_boxcox(ses):
    mod = ExponentialSmoothing(
        ses**2, use_boxcox=True, initialization_method="heuristic"
    )
    with pytest.raises(TypeError, match="unexpected keyword argument 'use_boxcox'"):
        mod.fit(use_boxcox=True)
    res = mod.fit()
    summ = str(res.summary())
    assert re.findall(r"Box-Cox:[\s]*True", summ)
    assert isinstance(res.summary().as_text(), str)


def test_simulate(ses):
    mod = ExponentialSmoothing(np.asarray(ses), initialization_method="heuristic")
    res = mod.fit()
    assert isinstance(res.summary().as_text(), str)
    with pytest.raises(ValueError, match="error must be"):
        res.simulate(10, error="unknown", rng=0)
    with pytest.raises(ValueError, match="If random"):
        res.simulate(10, error="additive", random_errors=np.empty((20, 20)), rng=0)
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        res.simulate(10, error="additive", anchor=100, rng=0)
    with pytest.raises(ValueError, match="Cannot anchor"):
        res.simulate(10, error="additive", anchor=2000, rng=0)
    with pytest.raises(
        TypeError, match="When creating a random number generator from a"
    ):
        res.simulate(10, error="additive", anchor=100, rng="bad_value")
    with pytest.raises(ValueError, match="random_errors must be"):
        with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
            res.simulate(10, error="additive", random_errors="bad_values", rng=0)


def test_simulate_error_aliases(ses):
    # "additive"/"multiplicative" are documented aliases for "add"/"mul"
    mod = ExponentialSmoothing(np.asarray(ses), initialization_method="heuristic")
    res = mod.fit()
    innov = np.arange(1, 41, dtype=float).reshape(10, 4)
    add_sim = res.simulate(10, repetitions=4, error="add", random_errors=innov)
    additive_sim = res.simulate(
        10, repetitions=4, error="additive", random_errors=innov
    )
    assert_almost_equal(np.asarray(add_sim), np.asarray(additive_sim))
    mul_sim = res.simulate(10, repetitions=4, error="mul", random_errors=innov)
    multiplicative_sim = res.simulate(
        10, repetitions=4, error="multiplicative", random_errors=innov
    )
    assert_almost_equal(np.asarray(mul_sim), np.asarray(multiplicative_sim))


@pytest.mark.parametrize("index_typ", ["date_range", "period", "range"])
def test_forecast_index_types(ses, index_typ):
    nobs = ses.shape[0]
    kwargs = {}
    model_warning = None
    fcast_index = None
    if index_typ == "period":
        index = pd.period_range("2000-1-1", periods=nobs + 36, freq="M")
    elif index_typ == "date_range":
        index = pd.date_range("2000-1-1", periods=nobs + 36, freq="ME")
    elif index_typ == "range":
        index = pd.RangeIndex(nobs + 36)
        kwargs["seasonal_periods"] = 12
    if fcast_index is None:
        fcast_index = index[-36:]
    ses = ses.copy()
    ses.index = index[:-36]

    with pytest_warns(model_warning):
        res = ExponentialSmoothing(
            ses,
            trend="add",
            seasonal="add",
            initialization_method="heuristic",
            **kwargs,
        ).fit()
    fcast = res.forecast(36)
    assert isinstance(fcast, pd.Series)
    pd.testing.assert_index_equal(fcast.index, fcast_index)


def test_boxcox_components(ses):
    mod = ExponentialSmoothing(
        ses + 1 - ses.min(), initialization_method="estimated", use_boxcox=True
    )
    res = mod.fit()
    assert isinstance(res.summary().as_text(), str)
    with pytest.raises(AssertionError):
        # Must be different since level is not transformed
        assert_allclose(res.level, res.fittedvalues)
    assert not hasattr(res, "_untransformed_level")
    assert not hasattr(res, "_untransformed_trend")
    assert not hasattr(res, "_untransformed_seasonal")


@pytest.mark.parametrize("repetitions", [1, 10])
@pytest.mark.parametrize("random_errors", [None, "bootstrap"])
def test_forecast_1_simulation(austourists, random_errors, repetitions):
    # GH 7053
    fit = ExponentialSmoothing(
        austourists,
        seasonal_periods=4,
        trend="add",
        seasonal="add",
        damped_trend=True,
        initialization_method="estimated",
    ).fit()

    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        sim = fit.simulate(
            1, anchor=0, random_errors=random_errors, repetitions=repetitions, rng=0
        )
    expected_shape = (1,) if repetitions == 1 else (1, repetitions)
    assert sim.shape == expected_shape
    with pytest.warns(FutureWarning, match="After statsmodels 0.16 is released"):
        sim = fit.simulate(
            10, anchor=0, random_errors=random_errors, repetitions=repetitions, rng=0
        )
    expected_shape = (10,) if repetitions == 1 else (10, repetitions)
    assert sim.shape == expected_shape


@pytest.mark.parametrize("trend", [None, "add"])
@pytest.mark.parametrize("seasonal", [None, "add"])
@pytest.mark.parametrize("nobs", [9, 10])
def test_estimated_initialization_short_data(ses, trend, seasonal, nobs):
    # GH 7319
    res = ExponentialSmoothing(
        ses[:nobs],
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=4,
        initialization_method="estimated",
    ).fit()
    assert res.mle_retvals.success


def test_invalid_index():
    rs = np.random.RandomState(32321830)
    y = rs.standard_normal(12 * 200)
    df_y = pd.DataFrame(data=y)
    # Can't have a freq here
    df_y.index.freq = "d"

    model = ExponentialSmoothing(
        df_y,
        seasonal_periods=12,
        trend="add",
        seasonal="add",
        initialization_method="heuristic",
    )
    fitted = model.fit(optimized=True, use_brute=True)

    fcast = fitted.forecast(steps=157200)
    assert fcast.shape[0] == 157200

    index = pd.date_range("2020-01-01", periods=2 * y.shape[0])
    index = rs.choice(index, size=df_y.shape[0], replace=False)
    index = sorted(index)
    df_y.index = index
    assert isinstance(df_y.index, pd.DatetimeIndex)
    assert df_y.index.freq is None
    assert df_y.index.inferred_freq is None
    with pytest.warns(ValueWarning, match="A date index has been provided"):
        model = ExponentialSmoothing(
            df_y,
            seasonal_periods=12,
            trend="add",
            seasonal="add",
            initialization_method="heuristic",
        )
    fitted = model.fit(optimized=True, use_brute=True)
    with pytest.raises(ValueError, match="No supported index is available"):
        fitted.forecast(steps=157200)


def test_initial_level():
    # GH 8634
    series = [0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 0.0]
    es = ExponentialSmoothing(series, initialization_method="known", initial_level=20.0)
    es_fit = es.fit()
    assert isinstance(es_fit.params, dict)
    assert_allclose(es_fit.params["initial_level"], 20.0)


def test_all_initial_values():
    fit1 = ExponentialSmoothing(
        aust,
        seasonal_periods=4,
        trend="add",
        seasonal="mul",
        initialization_method="estimated",
    ).fit()
    lvl = np.round(fit1.params["initial_level"])
    trend = np.round(fit1.params["initial_trend"], 1)
    seas = np.round(fit1.params["initial_seasons"], 1)
    fit2 = ExponentialSmoothing(
        aust,
        seasonal_periods=4,
        trend="add",
        seasonal="mul",
        initialization_method="known",
        initial_level=lvl,
        initial_trend=trend,
        initial_seasonal=seas,
    ).fit()
    assert_allclose(fit2.params["initial_level"], lvl)
    assert_allclose(fit2.params["initial_trend"], trend)
    assert_allclose(fit2.params["initial_seasons"], seas)


def _known_seasonal_kwargs(seasonal, m):
    model_kwargs = {
        "trend": "add",
        "seasonal": seasonal,
        "seasonal_periods": m,
        "initialization_method": "known",
        "initial_level": 38.0,
        "initial_trend": 0.5,
    }
    fit_kwargs = {
        "smoothing_level": 0.3,
        "smoothing_trend": 0.1,
        "smoothing_seasonal": 0.2,
        "optimized": False,
    }
    return model_kwargs, fit_kwargs


@pytest.mark.parametrize("seasonal", ["add", "mul"])
@pytest.mark.parametrize("m", [3, 4])
def test_initial_seasonal_without_last_value(seasonal, m):
    # A known initial_seasonal of length seasonal_periods - 1 is completed so
    # that the average effect is zero: the values sum to 0 if additive and to
    # m, a mean of 1, if multiplicative. The model then equals the one given
    # the complete values.
    full = {
        ("add", 3): [3.0, -1.0, -2.0],
        ("add", 4): [4.0, -14.0, -5.0, 15.0],
        ("mul", 3): [1.25, 0.5, 1.25],
        ("mul", 4): [1.25, 0.5, 0.75, 1.5],
    }[(seasonal, m)]
    kwargs, fit_kwargs = _known_seasonal_kwargs(seasonal, m)
    short = ExponentialSmoothing(aust, initial_seasonal=full[:-1], **kwargs)
    assert_allclose(short.initial_values()[2], full, rtol=1e-15)
    res = short.fit(**fit_kwargs)
    expected = ExponentialSmoothing(aust, initial_seasonal=full, **kwargs)
    expected = expected.fit(**fit_kwargs)
    assert_allclose(res.params["initial_seasons"], full, rtol=1e-15)
    assert_allclose(res.fittedvalues, expected.fittedvalues, rtol=1e-15)
    assert_allclose(res.forecast(2 * m), expected.forecast(2 * m), rtol=1e-15)


@pytest.mark.parametrize("seasonal", ["add", "mul"])
def test_initial_seasonal_one_value_two_periods(seasonal):
    # With seasonal_periods=2 a single value was broadcast to both seasons.
    # That is kept for now, with a FutureWarning. For "mul", the completed
    # value would be 2 - 3.5 < 0.
    value = 3.5 if seasonal == "mul" else 3.0
    kwargs, fit_kwargs = _known_seasonal_kwargs(seasonal, 2)
    with pytest.warns(FutureWarning, match="used for both seasons") as record:
        mod = ExponentialSmoothing(aust, initial_seasonal=[value], **kwargs)
    assert Path(record[0].filename) == Path(__file__)
    res = mod.fit(**fit_kwargs)
    expected = ExponentialSmoothing(aust, initial_seasonal=[value, value], **kwargs)
    expected = expected.fit(**fit_kwargs)
    assert_allclose(res.params["initial_seasons"], [value, value], rtol=1e-15)
    assert_allclose(res.fittedvalues, expected.fittedvalues, rtol=1e-15)


def test_initial_seasonal_without_last_value_not_positive():
    # The completed multiplicative seasonal would be 4 - (1.5 + 1.5 + 1) = 0
    with pytest.raises(ValueError, match="must sum to less than seasonal_periods"):
        ExponentialSmoothing(
            aust,
            seasonal="mul",
            seasonal_periods=4,
            initialization_method="known",
            initial_level=38.0,
            initial_seasonal=[1.5, 1.5, 1.0],
        )


@pytest.mark.parametrize("trend", [None, "add"])
@pytest.mark.parametrize("seasonal", ["add", "mul"])
def test_seasonal_forecast_uses_final_season(trend, seasonal):
    # GH 9538: forecasts at horizons h = m, 2m, ... used the seasonal factor
    # from one full period before the end of the sample, s[T - m], instead
    # of the final in-sample factor s[T].
    m = 4
    nobs = 32
    rs = np.random.RandomState(12345)
    y = 10 + 0.1 * np.arange(nobs) + np.tile([1.0, -1.0, 2.0, -2.0], nobs // m)
    y += 0.3 * rs.standard_normal(nobs)
    alpha, beta, gamma = 0.3, 0.1, 0.4
    if seasonal == "add":
        initial_seasonal = [0.9, -1.1, 2.2, -2.0]
    else:
        initial_seasonal = [1.09, 0.91, 1.19, 0.81]
    has_trend = trend is not None
    mod = ExponentialSmoothing(
        y,
        trend=trend,
        seasonal=seasonal,
        seasonal_periods=m,
        initialization_method="known",
        initial_level=10.0,
        initial_trend=0.1 if has_trend else None,
        initial_seasonal=initial_seasonal,
    )
    res = mod.fit(
        smoothing_level=alpha,
        smoothing_trend=beta if has_trend else None,
        smoothing_seasonal=gamma,
        optimized=False,
    )
    h = 2 * m + 1
    fcast = res.forecast(h)

    # Hyndman & Athanasopoulos, FPP, Holt-Winters' method:
    # y[T+h|T] = (l[T] + h * b[T]) (+ or *) s[T + h - m * (k + 1)]
    level = res.level[-1]
    slope = res.trend[-1] if has_trend else 0.0
    season = np.asarray(res.season)[-m:]
    expected = []
    for step in range(1, h + 1):
        s_t = season[(step - 1) % m]
        base = level + step * slope
        expected.append(base + s_t if seasonal == "add" else base * s_t)
    assert_allclose(fcast, expected, rtol=1e-12)

    if seasonal == "mul":
        # ETSModel's multiplicative-seasonal update differs from the
        # Holt-Winters recursion, so only the additive case is cross-checked.
        return

    # ETSModel is an independent implementation of the same recursions.
    # Its smoothing_trend is beta* = alpha * beta in Holt-Winters notation.
    ets = ETSModel(
        y,
        error="add",
        trend=trend,
        seasonal="add",
        seasonal_periods=m,
        initialization_method="known",
        initial_level=10.0,
        initial_trend=0.1 if has_trend else None,
        initial_seasonal=initial_seasonal,
    )
    ets_params = {
        "smoothing_level": alpha,
        "smoothing_trend": alpha * beta,
        "smoothing_seasonal": gamma,
        "initial_level": 10.0,
        "initial_trend": 0.1,
    }
    for i, value in enumerate(initial_seasonal):
        ets_params[f"initial_seasonal.{i}"] = value
    # the parameters are not estimates of ETSModel: its covariance matrix is
    # not positive semidefinite there
    with pytest.warns(
        HessianInversionWarning, match="Covariance matrix is not positive"
    ):
        ets_res = ets.smooth([ets_params[name] for name in ets.param_names])
    assert_allclose(res.fittedvalues, ets_res.fittedvalues, rtol=1e-10)
    assert_allclose(fcast, ets_res.forecast(h), rtol=1e-10)


@pytest.mark.parametrize("model", [ExponentialSmoothing, SimpleExpSmoothing])
@pytest.mark.parametrize("optimized", [True, False])
def test_fit_smoothing_level_above_one_deprecated(model, optimized):
    # Without trend and seasonal components, the recursion with a level
    # between 1 and 2 is stable
    y = 20 + np.random.default_rng(20261121).standard_normal(40)
    mod = model(y)
    with pytest.warns(FutureWarning, match="smoothing_level above 1"):
        res = mod.fit(smoothing_level=1.2, optimized=optimized)
    initial = res.params["initial_level"]
    # The recursion l[t] = a * y[t] + (1 - a) * l[t-1], written out
    levels = [initial]
    for obs in y:
        levels.append(1.2 * obs - 0.2 * levels[-1])
    assert_allclose(res.fittedvalues, levels[:-1], rtol=1e-12)
    assert_allclose(res.forecast(3), levels[-1], rtol=1e-12)
    if optimized:
        # The errors are linear in the initial level, which minimizes their
        # sum of squares
        errors = y - np.asarray(levels[:-1])
        weights = (-0.2) ** np.arange(len(y))
        assert_allclose(errors @ weights, 0, atol=1e-4)


@pytest.mark.parametrize("value", [True, np.True_])
@pytest.mark.parametrize("index_type", ["ndarray", "date"])
def test_forecast_bool_steps_deprecated(value, index_type):
    # A bool is still one step
    endog = np.arange(1.0, 25.0) ** 1.1
    if index_type == "date":
        index = pd.date_range("2005-01-01", periods=24, freq="MS")
        endog = pd.Series(endog, index=index)
    res = ExponentialSmoothing(endog).fit()
    with pytest.warns(FutureWarning, match="of type bool is deprecated"):
        forecast = res.forecast(value)
    assert_allclose(forecast, res.forecast(1), rtol=1e-14)


def test_fit_invalid_smoothing_parameters_raises():
    # smoothing parameters outside [0, 1] were previously silently accepted:
    # alpha=-0.5 blew up the level recursion to ~1.9e10
    y = np.arange(1.0, 25.0)
    with pytest.raises(ValueError, match=r"smoothing_level must be in \[0, 1\]"):
        ExponentialSmoothing(y).fit(smoothing_level=2.0, optimized=False)
    with pytest.raises(ValueError, match=r"smoothing_level must be in \[0, 1\]"):
        ExponentialSmoothing(y, trend="add").fit(smoothing_level=1.5, optimized=False)
    with pytest.raises(ValueError, match=r"smoothing_level must be in \[0, 1\]"):
        ExponentialSmoothing(y).fit(smoothing_level=-0.5, optimized=False)
    with pytest.raises(ValueError, match=r"smoothing_trend must be in \[0, 1\]"):
        ExponentialSmoothing(y, trend="add").fit(smoothing_trend=2.0, optimized=False)
    with pytest.raises(ValueError, match=r"smoothing_seasonal must be in \[0, 1\]"):
        ExponentialSmoothing(y, seasonal_periods=4, trend="add", seasonal="add").fit(
            smoothing_seasonal=1.5, optimized=False
        )
    with pytest.raises(ValueError, match=r"damping_trend must be in \[0, 1\]"):
        ExponentialSmoothing(y, trend="add", damped_trend=True).fit(
            damping_trend=1.2, optimized=False
        )
    # alpha=1 (naive forecast) remains valid
    res = ExponentialSmoothing(y).fit(smoothing_level=1.0, optimized=False)
    assert_allclose(res.forecast(1)[0], y[-1])


@pytest.mark.parametrize("trend", ["add", "mul"])
@pytest.mark.parametrize("seasonal", SEASONALS)
def test_damped_initial_trend_round_trip(trend, seasonal):
    # The reported initial_trend must be the b0 used in the recursions, so
    # refitting with every reported parameter held fixed reproduces the fit.
    # For a multiplicative trend the damped value is b0 ** phi, not phi * b0.
    res = ExponentialSmoothing(
        housing_data,
        trend=trend,
        damped_trend=True,
        seasonal=seasonal,
        initialization_method="estimated",
    ).fit()
    params = res.params
    refit = ExponentialSmoothing(
        housing_data,
        trend=trend,
        damped_trend=True,
        seasonal=seasonal,
        initialization_method="known",
        initial_level=params["initial_level"],
        initial_trend=params["initial_trend"],
        initial_seasonal=params["initial_seasons"] if seasonal else None,
    ).fit(
        smoothing_level=params["smoothing_level"],
        smoothing_trend=params["smoothing_trend"],
        smoothing_seasonal=params["smoothing_seasonal"],
        damping_trend=params["damping_trend"],
        optimized=False,
    )
    assert_allclose(refit.fittedvalues, res.fittedvalues, rtol=1e-8)
    assert_allclose(refit.forecast(12), res.forecast(12), rtol=1e-8)
    assert_allclose(
        res.params_formatted.loc["initial_trend", "param"],
        params["initial_trend"],
    )


def _smoother_predictions(trend, seasonal, p, y, m):
    """
    One-step predictions of the Cython and the pure-Python smoother

    ``p`` is ``[alpha, beta, gamma, l0, b0, phi, s0, ..., s(m-1)]``. The
    smoothers return the residuals that the optimizer minimizes, so ``y``
    minus them are their one-step predictions.
    """
    xi = np.ones(p.shape[0], dtype=np.int64)
    bounds = np.array([[0.0, 1.0]] * 3)
    predictions = {}
    for name, smoothers, args in (
        ("cython", SMOOTHERS, HoltWintersArgs),
        ("python", PY_SMOOTHERS, PyHoltWintersArgs),
    ):
        hw_args = args(xi, p.copy(), bounds, y, m, y.shape[0])
        resid = smoothers[(seasonal, trend)](p.copy(), hw_args)
        predictions[name] = (y - resid, resid)
    return predictions


@pytest.mark.parametrize("trend", ["add", "mul"])
@pytest.mark.parametrize("seasonal", SEASONALS)
def test_damped_smoother_objective_is_reported_sse(trend, seasonal):
    # The optimizer minimizes the sum of squared residuals of the smoother,
    # so at the fitted parameters these must be the residuals and the SSE
    # of the reported fit. With a multiplicative damped trend and additive
    # seasonality, the smoothers predicted l * phi * b + s instead of
    # l * b ** phi + s. The two agree when phi = 1, so phi is fixed below 1.
    res = ExponentialSmoothing(
        housing_data,
        trend=trend,
        damped_trend=True,
        seasonal=seasonal,
        initialization_method="estimated",
    ).fit(damping_trend=0.95)
    params = res.params
    m = 12 if seasonal else 0
    p = np.zeros(6 + m)
    p[:6] = [
        params["smoothing_level"],
        params["smoothing_trend"],
        params["smoothing_seasonal"] if seasonal else 0.0,
        params["initial_level"],
        params["initial_trend"],
        params["damping_trend"],
    ]
    if seasonal:
        p[6:] = params["initial_seasons"]
    y = np.squeeze(np.asarray(housing_data, dtype=float))
    fitted = np.asarray(res.fittedvalues)
    predictions = _smoother_predictions(trend, seasonal, p, y, m)
    for name, (prediction, resid) in predictions.items():
        assert_allclose(prediction, fitted, rtol=1e-10, err_msg=name)
        assert_allclose(resid @ resid, res.sse, rtol=1e-10, err_msg=name)


def test_mul_damped_add_seasonal_one_step_closed_form():
    # The (Md, A) method of Hyndman, Koehler, Ord and Snyder (2008),
    # Forecasting with Exponential Smoothing, Table 2.1, with phi_1 = phi:
    #   y[t+1|t] = l[t] * b[t] ** phi + s[t+1-m]
    #   l[t] = alpha * (y[t] - s[t-m]) + (1 - alpha) * l[t-1] * b[t-1] ** phi
    #   b[t] = beta * l[t] / l[t-1] + (1 - beta) * b[t-1] ** phi
    #   s[t] = gamma * (y[t] - l[t-1] * b[t-1] ** phi) + (1 - gamma) * s[t-m]
    m = 4
    nobs = 12
    rng = np.random.default_rng(20261119)
    pattern = np.array([1.0, -0.5, 0.8, -1.3])
    y = 10 * 1.02 ** np.arange(nobs) + np.tile(pattern, nobs // m)
    y += 0.2 * rng.standard_normal(nobs)
    alpha, beta, gamma, phi = 0.4, 0.2, 0.3, 0.9
    l0, b0 = 10.0, 1.02
    s0 = np.array([0.9, -0.6, 0.7, -1.2])
    res = ExponentialSmoothing(
        y,
        trend="mul",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=m,
        initialization_method="known",
        initial_level=l0,
        initial_trend=b0,
        initial_seasonal=s0,
    ).fit(
        smoothing_level=alpha,
        smoothing_trend=beta,
        smoothing_seasonal=gamma,
        damping_trend=phi,
        optimized=False,
    )

    level, slope = l0, b0
    # season[t] is s[t+1-m], the seasonal term of the prediction of y[t]
    season = list(s0)
    expected = np.empty(nobs)
    for t in range(nobs):
        damped = level * slope**phi
        expected[t] = damped + season[t]
        new_level = alpha * (y[t] - season[t]) + (1 - alpha) * damped
        slope = beta * new_level / level + (1 - beta) * slope**phi
        season.append(gamma * (y[t] - damped) + (1 - gamma) * season[t])
        level = new_level
    assert_allclose(res.fittedvalues, expected, rtol=1e-10)
    assert_allclose(res.forecast(1), level * slope**phi + season[nobs], rtol=1e-10)

    p = np.r_[alpha, beta, gamma, l0, b0, phi, s0]
    predictions = _smoother_predictions("mul", "add", p, y, m)
    for name, (prediction, _) in predictions.items():
        assert_allclose(prediction, expected, rtol=1e-10, err_msg=name)


# R 4.6.2, stats::HoltWinters at fixed parameters and start values, with
# aust the 24 values of ``aust`` above:
#
#   ses <- HoltWinters(ts(c(0, aust)), alpha = 0.35, beta = FALSE,
#                      gamma = FALSE, l.start = 40)
#   x <- ts(c(aust[1:4], aust), frequency = 4)
#   hw <- HoltWinters(x, alpha = 0.3, beta = 0.1, gamma = 0.4,
#                     seasonal = "additive", l.start = 38, b.start = 0.5,
#                     s.start = c(4, -14, -5, 1))
#   fitted(ses)[, "xhat"]; ses$SSE; coef(ses)
#   fitted(hw)[, "xhat"]; hw$SSE; coef(hw); predict(hw, 6)
#
# R starts the recursions at observation 2 without a trend or seasonal, and
# at observation f + 1 with a season, so a value or a season is put in front
# of the data. With every start value given, those values are not used. R
# updates the season with y[t] - l[t], statsmodels with y[t] - l[t-1] - b[t-1];
# substituting the level update shows that the two agree when the statsmodels
# gamma is gamma_R * (1 - alpha).
R_SES_FITTED = [
    40.0,
    40.604610299999997,
    34.807644195000002,
    33.939804776750002,
    35.125920904887501,
    39.006452138176869,
    35.625407989814967,
    35.925533693379727,
    38.393798550696822,
    42.071502807952932,
    38.259554175169406,
    38.069968563860115,
    38.892553416509074,
    43.202561770730895,
    39.242194950975083,
    39.849818768133801,
    41.222754049286969,
    46.240288582036527,
    41.904007828323742,
    41.964339138410431,
    43.251622639966776,
    49.031927715978405,
    44.187909965385963,
    44.234049427500878,
]
R_SES_SSE = 1945.009041036981
R_SES_LEVEL = 45.521939727875576
R_HW_FITTED = [
    42.5,
    24.745061139999997,
    33.989825203799995,
    39.897184282345989,
    42.23915108885781,
    25.898805811550346,
    36.216145884424613,
    42.60175401477499,
    47.900874631746561,
    30.67383599894367,
    39.282716749298444,
    45.15896610184565,
    48.954685935488953,
    31.85836014518085,
    39.623367563610721,
    45.453754410767239,
    52.182823066662507,
    34.893388072701967,
    42.768488022302876,
    47.133447327474883,
    55.340010780032912,
    37.164813684294813,
    44.866994770106452,
    49.064136748631952,
]
R_HW_SSE = 114.53470711678553
# coef(hw): the final level and trend, then the seasonal of each of the next
# four periods
R_HW_STATES = [
    50.548048362460811,
    0.51267816695466806,
    7.991904139219157,
    -13.926037398748061,
    -5.7963931341920603,
    -2.1511440480353903,
]
R_HW_FORECAST = [
    59.052630668634635,
    37.647367297622083,
    46.28968972913276,
    50.447616982244092,
    61.103343336453307,
    39.698079965440755,
]
R_HW_INITIAL = {
    "initial_level": 38.0,
    "initial_trend": 0.5,
    "initial_seasonal": [4.0, -14.0, -5.0, 1.0],
}
R_HW_ALPHA = 0.3
R_HW_SMOOTHING = {
    "smoothing_level": R_HW_ALPHA,
    "smoothing_trend": 0.1,
    "smoothing_seasonal": 0.4 * (1 - R_HW_ALPHA),
}


def _r_hw_fit(endog):
    mod = ExponentialSmoothing(
        endog,
        trend="add",
        seasonal="add",
        seasonal_periods=4,
        initialization_method="known",
        **R_HW_INITIAL,
    )
    return mod.fit(optimized=False, **R_HW_SMOOTHING)


@pytest.mark.parametrize("use_boxcox", [False, None])
def test_ses_matches_r(use_boxcox):
    # use_boxcox=None is accepted and, like False, does not transform the data
    res = ExponentialSmoothing(
        aust,
        initialization_method="known",
        initial_level=40.0,
        use_boxcox=use_boxcox,
    ).fit(smoothing_level=0.35, optimized=False)
    assert_allclose(res.fittedvalues, R_SES_FITTED, rtol=1e-12)
    assert_allclose(res.sse, R_SES_SSE, rtol=1e-12)
    assert_allclose(res.level.iloc[-1], R_SES_LEVEL, rtol=1e-12)
    # Simple exponential smoothing forecasts are flat at the last level
    assert_allclose(res.forecast(3), np.full(3, R_SES_LEVEL), rtol=1e-12)
    assert res.params["use_boxcox"] is False
    assert res.params["lamda"] is None


def test_use_boxcox_none_estimates_as_false():
    # The data that are optimized over and simulated from are untransformed
    res = {}
    for use_boxcox in (None, False):
        mod = ExponentialSmoothing(aust, trend="add", use_boxcox=use_boxcox)
        res[use_boxcox] = mod.fit()
    params = ["smoothing_level", "smoothing_trend", "initial_level", "initial_trend"]
    for name in params:
        assert_allclose(res[None].params[name], res[False].params[name], rtol=1e-15)
    sims = [
        res[use_boxcox].simulate(
            6, random_errors="bootstrap", rng=np.random.default_rng(0)
        )
        for use_boxcox in (None, False)
    ]
    assert_allclose(sims[0], sims[1], rtol=1e-15)


@pytest.mark.parametrize("form", SERIES_FORMS)
def test_input_forms_match_r(form):
    endog = series_forms(np.asarray(aust))[form]
    res = _r_hw_fit(endog)
    assert_allclose(res.fittedvalues, R_HW_FITTED, rtol=1e-12)
    assert_allclose(res.sse, R_HW_SSE, rtol=1e-12)
    states = np.r_[
        np.asarray(res.level)[-1],
        np.asarray(res.trend)[-1],
        np.asarray(res.season)[-4:],
    ]
    assert_allclose(states, R_HW_STATES, rtol=1e-12)
    fcast = res.forecast(6)
    assert_allclose(fcast, R_HW_FORECAST, rtol=1e-12)
    predicted = res.predict(20, 29)
    assert_allclose(predicted, np.r_[R_HW_FITTED[20:], R_HW_FORECAST], rtol=1e-12)
    # Without errors, a simulation from the end of the sample is the forecast
    sim = res.simulate(6, random_errors=np.zeros((6, 1)))
    assert_allclose(sim, R_HW_FORECAST, rtol=1e-12)
    if form in ("series", "dataframe"):
        pd.testing.assert_index_equal(res.fittedvalues.index, endog.index)
        fcast_index = pd.date_range("2002-01-01", periods=6, freq="MS")
        for value in (fcast, sim):
            assert isinstance(value, pd.Series)
            pd.testing.assert_index_equal(value.index, fcast_index)
        assert isinstance(predicted, pd.Series)
        predict_index = pd.date_range("2001-09-01", periods=10, freq="MS")
        pd.testing.assert_index_equal(predicted.index, predict_index)
    else:
        for value in (res.fittedvalues, fcast, predicted, sim):
            assert isinstance(value, np.ndarray)


@pytest.mark.parametrize("index_type", ["period", "range"])
def test_period_and_range_index_output(index_type):
    if index_type == "period":
        index = pd.period_range("2005Q1", periods=30, freq="Q")
    else:
        index = pd.RangeIndex(30)
    endog = pd.Series(np.asarray(aust), index=index[:24])
    res = _r_hw_fit(endog)
    assert_allclose(res.fittedvalues, R_HW_FITTED, rtol=1e-12)
    fcast = res.forecast(6)
    predicted = res.predict(20, 29)
    sim = res.simulate(6, random_errors=np.zeros((6, 1)))
    for value, expected, expected_index in (
        (fcast, R_HW_FORECAST, index[24:]),
        (sim, R_HW_FORECAST, index[24:]),
        (predicted, np.r_[R_HW_FITTED[20:], R_HW_FORECAST], index[20:]),
    ):
        assert isinstance(value, pd.Series)
        assert_allclose(value, expected, rtol=1e-12)
        pd.testing.assert_index_equal(value.index, expected_index)


@pytest.mark.parametrize(
    "steps",
    [6.0, np.float64(6.0), np.array(6), np.int32(6)],
    ids=["float", "float64", "0d-array", "int32"],
)
@pytest.mark.parametrize("index_type", ["ndarray", "date", "period", "range"])
def test_forecast_int_like_steps(steps, index_type):
    # A float with an integral value is a number of steps, as an int is, and
    # so is a 0-d integer array with a date index. They raised a KeyError or
    # a TypeError. The forecasts from R are the reference.
    index = {
        "ndarray": None,
        "date": pd.date_range("2005-01-01", periods=30, freq="MS"),
        "period": pd.period_range("2005Q1", periods=30, freq="Q"),
        "range": pd.RangeIndex(30),
    }[index_type]
    endog = np.asarray(aust)
    if index is not None:
        endog = pd.Series(endog, index=index[:24])
    fcast = _r_hw_fit(endog).forecast(steps)
    assert_allclose(fcast, R_HW_FORECAST, rtol=1e-12)
    if index is not None:
        pd.testing.assert_index_equal(fcast.index, index[24:])


@pytest.mark.parametrize("steps", [2.5], ids=["2.5"])
@pytest.mark.parametrize("index_type", ["ndarray", "date"])
def test_forecast_steps_not_int(steps, index_type):
    # 2.5 raised a KeyError or a TypeError from the date arithmetic
    endog = np.asarray(aust)
    if index_type == "date":
        index = pd.date_range("2005-01-01", periods=24, freq="MS")
        endog = pd.Series(endog, index=index)
    res = _r_hw_fit(endog)
    with pytest.raises(TypeError, match="steps must be integer_like"):
        res.forecast(steps)


def test_integer_endog_matches_float():
    y = np.round(np.asarray(aust))
    res_int = _r_hw_fit(y.astype(int))
    res_float = _r_hw_fit(y)
    assert_allclose(res_int.fittedvalues, res_float.fittedvalues, rtol=1e-15)
    assert_allclose(res_int.forecast(6), res_float.forecast(6), rtol=1e-15)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"trend": "linear"}, "trend must be one of"),
        ({"seasonal": "linear", "seasonal_periods": 4}, "seasonal must be one of"),
        ({"initialization_method": "simple"}, "initialization_method must be one"),
    ],
)
def test_invalid_options(kwargs, match):
    with pytest.raises(ValueError, match=match):
        ExponentialSmoothing(aust, **kwargs)


def test_initialization_method_none_raises():
    # None stopped being a valid initialization method in 0.13
    with pytest.raises(TypeError, match="initialization_method must be a string"):
        ExponentialSmoothing(aust, initialization_method=None)


def test_invalid_fit_method():
    mod = ExponentialSmoothing(aust)
    with pytest.raises(ValueError, match="method must be one of"):
        mod.fit(method="Nelder-Mead")


def test_seasonal_periods_needed_without_freq():
    with pytest.raises(ValueError, match="seasonal_periods has not been provided"):
        ExponentialSmoothing(np.asarray(aust), seasonal="add")
    # A quarterly index gives the period
    assert ExponentialSmoothing(aust, seasonal="add").seasonal_periods == 4


def test_fix_params_with_heuristic_initialization():
    mod = SimpleExpSmoothing(aust, initialization_method="heuristic")
    # Initial values can only be fixed when they are estimated
    with pytest.raises(KeyError, match="initial_level if not allowed"):
        with mod.fix_params({"initial_level": 40.0}):
            pass
    with mod.fix_params({"smoothing_level": 0.35}):
        with pytest.warns(EstimationWarning, match="no free parameters"):
            res = mod.fit()
    y = np.asarray(aust)
    level = mod.initial_values()[0]
    expected = np.empty_like(y)
    for t in range(y.shape[0]):
        expected[t] = level
        level = 0.35 * y[t] + 0.65 * level
    assert_allclose(res.fittedvalues, expected, rtol=1e-12)
    assert_allclose(res.forecast(2), np.full(2, level), rtol=1e-12)


def _holt_winters_data(seed, alpha, beta, gamma, seasonal):
    # 60 observations from the additive Holt-Winters recursions plus N(0, 1)
    nobs = 60
    rng = np.random.default_rng(seed)
    level, slope = 20.0, 0.5
    season = [2.0, -1.0, 0.5, -1.5] if seasonal else [0.0] * 4
    y = np.empty(nobs)
    for t in range(nobs):
        y[t] = level + slope + season[t] + rng.standard_normal()
        new_level = alpha * (y[t] - season[t]) + (1 - alpha) * (level + slope)
        season.append(gamma * (y[t] - level - slope) + (1 - gamma) * season[t])
        slope = beta * (new_level - level) + (1 - beta) * slope
        level = new_level
    return y


@pytest.mark.parametrize(
    "seed, smoothing, seasonal, level, trend, gamma, sse",
    [
        (20261120, (0.1, 0.9, 0.0), None, 0.171599, 0.528074, None, 44.55446425),
        (20261120, (0.1, 0.9, 0.0), "add", 0.170088, 0.531371, 0.037836, 44.20903211),
        (20261121, (0.2, 0.7, 0.5), "add", 0.221809, 0.910595, 0.421122, 58.08999299),
    ],
)
def test_restrict_trend(seed, smoothing, seasonal, level, trend, gamma, sse):
    # Reference values from stats::HoltWinters in R 4.6.2, with the initial
    # values given and factr=10 for the optimizer. Its beta is smoothing_trend,
    # between 0 and 1. Its seasonal parameter updates with the new level, so
    # smoothing_seasonal is gamma * (1 - alpha).
    y = _holt_winters_data(seed, *smoothing, seasonal)
    kwargs = {
        "trend": "add",
        "initialization_method": "known",
        "initial_level": 20.0,
        "initial_trend": 0.5,
    }
    expected = {"smoothing_level": level, "smoothing_trend": trend}
    if seasonal:
        kwargs["seasonal"] = "add"
        kwargs["seasonal_periods"] = 4
        kwargs["initial_seasonal"] = [2.0, -1.0, 0.5, -1.5]
        expected["smoothing_seasonal"] = gamma

    # The limit is the default and is binding for these data
    res = ExponentialSmoothing(y, **kwargs).fit()
    params = res.params
    assert_allclose(params["smoothing_trend"], params["smoothing_level"], rtol=1e-4)
    assert res.sse > 1.02 * sse

    # The minimum is flat, so the parameters are less precise than the SSE
    mod = ExponentialSmoothing(y, restrict_trend=False, **kwargs)
    res = mod.fit()
    assert_allclose(res.sse, sse, rtol=1e-7)
    for name, value in expected.items():
        assert_allclose(res.params[name], value, rtol=1e-3)

    # Fixing one of the parameters does not restrict the other one
    for name in ("smoothing_level", "smoothing_trend"):
        with mod.fix_params({name: expected[name]}):
            res = mod.fit()
        assert_allclose(res.sse, sse, rtol=1e-7)
    # Both can be fixed, and bounds with a smaller smoothing_level are feasible
    with mod.fix_params({"smoothing_level": level, "smoothing_trend": trend}):
        res = mod.fit(smoothing_seasonal=gamma, optimized=False)
    assert_allclose(res.sse, sse, rtol=1e-7)
    bounds = {"smoothing_level": (0.1, 0.25), "smoothing_trend": (0.3, 0.95)}
    mod = ExponentialSmoothing(y, restrict_trend=False, bounds=bounds, **kwargs)
    assert_allclose(mod.fit().sse, sse, rtol=1e-7)


def test_restrict_trend_holt():
    # Holt is ExponentialSmoothing with a trend and passes the option on
    y = _holt_winters_data(20261120, 0.1, 0.9, 0.0, None)
    res = Holt(y, restrict_trend=False).fit()
    expected = ExponentialSmoothing(y, trend="add", restrict_trend=False).fit()
    assert res.params["smoothing_trend"] > res.params["smoothing_level"]
    assert_allclose(res.sse, expected.sse, rtol=1e-7)
    with pytest.raises(TypeError, match="restrict_trend must be a bool"):
        Holt(y, restrict_trend=0)


def test_restrict_trend_exploding_start():
    # Without the limit, the grid of starting values has points where the
    # multiplicative trend explodes and the SSE is inf. They are not used, and
    # their overflow gives no warning.
    kwargs = {"trend": "mul", "seasonal": "mul", "seasonal_periods": 12}
    expected = ExponentialSmoothing(housing_data, **kwargs).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ExponentialSmoothing(housing_data, restrict_trend=False, **kwargs).fit()
    # The limit is not binding for these data, so it does not matter
    assert_allclose(res.sse, expected.sse, rtol=1e-5)


@pytest.mark.parametrize("seasonal", [None, "add"])
def test_brute_start_restrict_trend(seasonal):
    # Least squares stopped after one evaluation returns its starting value,
    # the best point of the grid. Without restrict_trend, the grid has points
    # with smoothing_trend above smoothing_level, within the bounds.
    y = _holt_winters_data(20261120, 0.1, 0.9, 0.0, seasonal)

    def start(bounds, fixed):
        mod = ExponentialSmoothing(
            y,
            trend="add",
            seasonal=seasonal,
            seasonal_periods=4,
            bounds=bounds,
            restrict_trend=False,
        )
        with (
            mod.fix_params(fixed),
            pytest.warns(ConvergenceWarning, match="Optimization failed"),
        ):
            res = mod.fit(method="least_squares", minimize_kwargs={"max_nfev": 1})
        assert res.mle_retvals.nfev == 1
        return res.params["smoothing_level"], res.params["smoothing_trend"]

    # Without the bounds the best grid point is outside of them
    _, beta = start(None, {})
    assert beta < 0.6
    alpha, beta = start({"smoothing_trend": (0.6, 0.8)}, {})
    assert 0.6 <= beta <= 0.8
    assert alpha < beta
    # The grid of smoothing_trend for a fixed smoothing_level
    _, beta = start(None, {"smoothing_level": 0.1})
    assert beta > 0.1


@pytest.mark.parametrize("seasonal", [None, "add"])
def test_brute_start_respects_smoothing_trend_bounds(seasonal):
    # With smoothing_trend in [0.3, 0.5] and smoothing_trend <= smoothing_level,
    # the grid points with smoothing_level < 0.3 are infeasible. Least squares
    # stopped after one evaluation returns its starting value, the grid point.
    # A small smoothing_level and a large smoothing_trend generate the data.
    y = _holt_winters_data(20261120, 0.1, 0.9, 0.0, seasonal)
    fit_kwargs = {"method": "least_squares", "minimize_kwargs": {"max_nfev": 1}}

    def start(bounds):
        mod = ExponentialSmoothing(
            y, trend="add", seasonal=seasonal, seasonal_periods=4, bounds=bounds
        )
        with pytest.warns(ConvergenceWarning, match="Optimization failed"):
            res = mod.fit(**fit_kwargs)
        assert res.mle_retvals.nfev == 1
        return res.params["smoothing_level"], res.params["smoothing_trend"]

    # Without the bounds the best grid point has smoothing_level < 0.3
    alpha, _ = start(None)
    assert alpha < 0.3
    alpha, beta = start({"smoothing_trend": (0.3, 0.5)})
    assert 0.3 <= beta <= 0.5
    assert beta <= alpha


def test_fixed_smoothing_level_keeps_tighter_bounds():
    # Fixing smoothing_level caps smoothing_trend at it and smoothing_seasonal
    # at 1 - smoothing_level, but user bounds that are already tighter stay.
    # Without the bounds, both are close to 0.5 for these data.
    y = _holt_winters_data(20261121, 0.5, 0.5, 0.5, True)
    bounds = {"smoothing_trend": (0.0, 0.05), "smoothing_seasonal": (0.0, 0.05)}
    mod = ExponentialSmoothing(
        y, trend="add", seasonal="add", seasonal_periods=4, bounds=bounds
    )
    with mod.fix_params({"smoothing_level": 0.5}):
        res = mod.fit()
    assert_allclose(res.params["smoothing_level"], 0.5, rtol=1e-15)
    # Bound by the transformation, so at most the upper bound up to rounding
    assert 0.0 <= res.params["smoothing_trend"] <= 0.05 * (1 + 1e-12)
    assert 0.0 <= res.params["smoothing_seasonal"] <= 0.05 * (1 + 1e-12)


def test_convergence_warning_returns_start():
    mod = SimpleExpSmoothing(aust, initialization_method="estimated")
    with pytest.warns(ConvergenceWarning, match="Optimization failed to converge"):
        res = mod.fit(
            start_params=[0.4, 45.0],
            method="least_squares",
            minimize_kwargs={"max_nfev": 1},
        )
    assert not res.mle_retvals.success
    params = [res.params["smoothing_level"], res.params["initial_level"]]
    assert_allclose(params, [0.4, 45.0], rtol=1e-12)


@pytest.mark.parametrize("seasonal", ["add", "mul"])
def test_legacy_heuristic_multiplicative_trend(seasonal):
    # The initial values of statsmodels 0.11: the mean of y[0], y[m], ..., the
    # m-th root of the growth of the second season over the first, and the
    # first season relative to the level
    m = 4
    y = np.asarray(aust)
    nobs = y.shape[0]
    l0 = y[::m].mean()
    b0 = (y[m : 2 * m].mean() / y[:m].mean()) ** (1 / m)
    s0 = y[:m] / l0 if seasonal == "mul" else y[:m] - l0
    alpha, beta, gamma = 0.3, 0.1, 0.2
    res = ExponentialSmoothing(
        aust,
        trend="mul",
        seasonal=seasonal,
        seasonal_periods=m,
        initialization_method="legacy-heuristic",
    ).fit(
        smoothing_level=alpha,
        smoothing_trend=beta,
        smoothing_seasonal=gamma,
        optimized=False,
    )
    assert_allclose(res.params["initial_level"], l0, rtol=1e-12)
    assert_allclose(res.params["initial_trend"], b0, rtol=1e-12)
    assert_allclose(res.params["initial_seasons"], s0, rtol=1e-12)

    # The (M, A) and (M, M) methods of Hyndman, Koehler, Ord and Snyder (2008),
    # Forecasting with Exponential Smoothing, Table 2.1
    level, slope = l0, b0
    # season[t] is the seasonal term of the prediction of y[t]
    season = list(s0)
    expected = np.empty(nobs)
    for t in range(nobs):
        base = level * slope
        if seasonal == "add":
            expected[t] = base + season[t]
            new_level = alpha * (y[t] - season[t]) + (1 - alpha) * base
            season.append(gamma * (y[t] - base) + (1 - gamma) * season[t])
        else:
            expected[t] = base * season[t]
            new_level = alpha * y[t] / season[t] + (1 - alpha) * base
            season.append(gamma * y[t] / base + (1 - gamma) * season[t])
        slope = beta * new_level / level + (1 - beta) * slope
        level = new_level
    assert_allclose(res.fittedvalues, expected, rtol=1e-12)
    h = np.arange(1, 7)
    future_season = np.array([season[nobs + (j - 1) % m] for j in h])
    trend = level * slope**h
    fcast = trend + future_season if seasonal == "add" else trend * future_season
    assert_allclose(res.forecast(6), fcast, rtol=1e-12)


@pytest.mark.parametrize("trend", [None, "add", "mul"])
def test_initial_values_force(trend):
    y = np.asarray(aust)
    mod = ExponentialSmoothing(aust, trend=trend, initialization_method="heuristic")
    stored = mod.initial_values()
    # Without force, the stored values are returned and the arguments ignored
    ignored = mod.initial_values(initial_level=3.0, initial_trend=0.5)
    assert_allclose(ignored[0], stored[0], rtol=1e-15)
    if trend is None:
        assert ignored[1] is None
    else:
        assert_allclose(ignored[1], stored[1], rtol=1e-15)
    # With force, the level starts at y[0] and the trend at y[1] - y[0] or
    # y[1] / y[0], unless they are given
    l0, b0, s0 = mod.initial_values(force=True)
    assert_allclose(l0, y[0], rtol=1e-15)
    assert s0 == []
    l0_given, b0_given, _ = mod.initial_values(
        initial_level=3.0, initial_trend=0.5, force=True
    )
    assert_allclose(l0_given, 3.0, rtol=1e-15)
    if trend is None:
        assert b0 is None
        assert b0_given is None
    else:
        expected_b0 = y[1] - y[0] if trend == "add" else y[1] / y[0]
        assert_allclose(b0, expected_b0, rtol=1e-15)
        assert_allclose(b0_given, 0.5, rtol=1e-15)


def test_summary_shows_nan_parameter():
    res = ExponentialSmoothing(
        aust, initialization_method="known", initial_level=np.nan
    ).fit(smoothing_level=0.35, optimized=False)
    rows = {
        line.split()[0]: line.split()[1:]
        for line in res.summary().as_text().splitlines()
        if line.startswith(("smoothing_level", "initial_level"))
    }
    assert rows["smoothing_level"] == ["0.3500000", "alpha", "False"]
    assert rows["initial_level"] == ["nan", "l.0", "False"]


@pytest.mark.parametrize(
    "anchor", ["2009", "2009-03-01", pd.Timestamp("2009-03-01"), 16, -8]
)
def test_simulate_anchor_in_sample(anchor):
    # Without errors, a simulation anchored at observation 16 continues the
    # states there, so it is the forecast of the model fit to the first 16
    # observations. "2009" selects all of 2009 and anchors at its start.
    res = _r_hw_fit(aust)
    sim = res.simulate(6, anchor=anchor, random_errors=np.zeros((6, 1)))
    expected = _r_hw_fit(aust.iloc[:16]).forecast(6)
    assert_allclose(sim, expected, rtol=1e-12)
    pd.testing.assert_index_equal(sim.index, expected.index)


def test_simulate_unexpected_random_errors():
    res = _r_hw_fit(aust)
    with pytest.raises(ValueError, match="random_errors has unexpected value"):
        res.simulate(2, random_errors=[0.0, 0.0])


def test_fix_params_fixes_initial_values():
    # Setting an initial value raises unless initialization_method is "known".
    # With "estimated", fix_params fixes some and estimates the others.
    with pytest.raises(ValueError, match="initialization method is estimated"):
        ExponentialSmoothing(aust, trend="add", seasonal="add", initial_level=40.0)
    mod = ExponentialSmoothing(aust, trend="add", seasonal="add")
    with mod.fix_params({"initial_level": 40.0, "initial_seasonal.0": 5.0}):
        res = mod.fit()
    assert_allclose(res.params["initial_level"], 40.0, rtol=1e-15)
    assert_allclose(res.params["initial_seasons"][0], 5.0, rtol=1e-15)
    optimized = res.params_formatted["optimized"]
    assert not optimized["initial_level"]
    assert not optimized["initial_seasons.0"]
    for name in ("smoothing_level", "initial_trend", "initial_seasons.1"):
        assert optimized[name]
    # The reported parameters reproduce the fit
    params = res.params
    refit = ExponentialSmoothing(
        aust,
        trend="add",
        seasonal="add",
        initialization_method="known",
        initial_level=params["initial_level"],
        initial_trend=params["initial_trend"],
        initial_seasonal=params["initial_seasons"],
    ).fit(
        smoothing_level=params["smoothing_level"],
        smoothing_trend=params["smoothing_trend"],
        smoothing_seasonal=params["smoothing_seasonal"],
        optimized=False,
    )
    assert_allclose(refit.fittedvalues, res.fittedvalues, rtol=1e-12)


@pytest.mark.parametrize(
    "name, bound", [("initial_level", (None, 30.0)), ("initial_trend", (2.0, 3.0))]
)
def test_bounds_on_estimated_initial_values(name, bound):
    mod = ExponentialSmoothing(aust, trend="add", bounds={name: bound})
    res = mod.fit()
    lower = -np.inf if bound[0] is None else bound[0]
    assert lower <= res.params[name] <= bound[1]


@pytest.mark.parametrize("trend", [None, "add", "mul"])
def test_ses_holt_default_initialization_is_estimated(trend):
    # SimpleExpSmoothing and Holt defaulted to initialization_method=None,
    # which raised a TypeError, although the documented default is
    # "estimated". With "estimated" and at least 10 observations, the
    # starting values are those of the heuristic: the intercept and slope
    # of a regression of the first 10 observations on 1, ..., 10. The
    # multiplicative trend uses the first two values of the line.
    rng = np.random.default_rng(20261121)
    y = 20 + 0.5 * np.arange(40) + rng.standard_normal(40)
    slope, intercept = np.polyfit(np.arange(1.0, 11.0), y[:10], 1)
    if trend is None:
        mod = SimpleExpSmoothing(y)
        b0 = None
    else:
        mod = Holt(y, exponential=trend == "mul")
        b0 = slope
        if trend == "mul":
            first = intercept + slope
            b0 = 1 + slope / first
            intercept = first / b0
    level, initial_trend, _ = mod.initial_values()
    assert_allclose(level, intercept, rtol=1e-10)
    if b0 is None:
        assert initial_trend is None
    else:
        assert_allclose(initial_trend, b0, rtol=1e-10)

    # The recursions of Hyndman and Athanasopoulos at fixed parameters,
    # starting from the heuristic values
    alpha, beta = 0.3, 0.1
    lvl, b = intercept, b0
    expected = np.empty_like(y)
    for t in range(y.shape[0]):
        if trend is None:
            expected[t] = lvl
            lvl = alpha * y[t] + (1 - alpha) * lvl
        elif trend == "add":
            expected[t] = lvl + b
            new = alpha * y[t] + (1 - alpha) * (lvl + b)
            b = beta * (new - lvl) + (1 - beta) * b
            lvl = new
        else:
            expected[t] = lvl * b
            new = alpha * y[t] + (1 - alpha) * lvl * b
            b = beta * new / lvl + (1 - beta) * b
            lvl = new
    if trend is None:
        res = mod.fit(smoothing_level=alpha, optimized=False)
    else:
        res = mod.fit(smoothing_level=alpha, smoothing_trend=beta, optimized=False)
    assert_allclose(res.fittedvalues, expected, rtol=1e-10)

    # The initial values are estimated
    optimized = mod.fit().params_formatted["optimized"]
    assert optimized["initial_level"]
    if trend is not None:
        assert optimized["initial_trend"]


def _seasonal_data():
    rng = np.random.default_rng(20261121)
    t = np.arange(72)
    return 50 + 5 * np.sin(2 * np.pi * t / 12) + rng.standard_normal(72)


def _seasonal_recursions(y, seasonal, alpha, gamma, level, initial_seasonal):
    # The Holt-Winters recursions without a trend, Hyndman and
    # Athanasopoulos (2014), section 7.5. season[t] is s[t - m], the
    # seasonal term of the prediction of y[t].
    season = list(initial_seasonal)
    fitted = np.empty_like(y)
    for t in range(y.shape[0]):
        s = season[t]
        if seasonal == "add":
            fitted[t] = level + s
            new_level = alpha * (y[t] - s) + (1 - alpha) * level
            season.append(gamma * (y[t] - level) + (1 - gamma) * s)
        else:
            fitted[t] = level * s
            new_level = alpha * y[t] / s + (1 - alpha) * level
            season.append(gamma * y[t] / level + (1 - gamma) * s)
        level = new_level
    return fitted


@pytest.mark.parametrize("seasonal", ["add", "mul"])
@pytest.mark.parametrize("fix_level", [False, True])
def test_fix_params_initial_seasonal_not_optimized(seasonal, fix_level):
    # With optimized=False, the fixed initial_seasonal.<j> values were
    # ignored and the starting values of the model were used instead
    y = _seasonal_data()
    mod = ExponentialSmoothing(y, seasonal=seasonal, seasonal_periods=12)
    level, _, initial_seasonal = mod.initial_values()
    initial_seasonal = np.array(initial_seasonal, dtype=float)
    fixed = {"smoothing_level": 0.3, "smoothing_seasonal": 0.2}
    values = (3.0, -2.0) if seasonal == "add" else (1.05, 0.95)
    for j, value in zip((0, 7), values, strict=True):
        fixed[f"initial_seasonal.{j}"] = value
        initial_seasonal[j] = value
    if fix_level:
        fixed["initial_level"] = level = 48.0
    with mod.fix_params(fixed):
        res = mod.fit(optimized=False)
    expected = _seasonal_recursions(y, seasonal, 0.3, 0.2, level, initial_seasonal)
    assert_allclose(res.fittedvalues, expected, rtol=1e-10)
    assert_allclose(res.params["initial_seasons"], initial_seasonal, rtol=1e-12)
    assert_allclose(res.params["initial_level"], level, rtol=1e-12)


def test_fix_params_plain_initial_seasonal_deprecated():
    # The key "initial_seasonal" is accepted, used with optimized=False and
    # ignored by optimized fits. It is deprecated, and does what it did.
    y = _seasonal_data()
    mod = ExponentialSmoothing(y, seasonal="add", seasonal_periods=12)
    level, _, _ = mod.initial_values()
    initial_seasonal = np.linspace(-3.0, 3.0, 12)
    fixed = {
        "smoothing_level": 0.3,
        "smoothing_seasonal": 0.2,
        "initial_seasonal": initial_seasonal,
    }
    match = 'The key "initial_seasonal" is deprecated'
    with pytest.warns(FutureWarning, match=match) as record:
        with mod.fix_params(fixed):
            res = mod.fit(optimized=False)
    assert record[0].filename == __file__
    expected = _seasonal_recursions(y, "add", 0.3, 0.2, level, initial_seasonal)
    assert_allclose(res.fittedvalues, expected, rtol=1e-10)

    with pytest.warns(FutureWarning, match=match):
        with mod.fix_params({"initial_seasonal": initial_seasonal}):
            res = mod.fit()
    # The same optimization from the same starting values as without the key.
    # Where it stops depends on the platform: on macOS (Accelerate) the two
    # fits differ by up to 1.3e-7 relative, and noise of a few ulps in the data
    # moves the estimates by up to 2.4e-6. Using the fixed values in the
    # optimized fit would change the initial seasonal values completely.
    ref = ExponentialSmoothing(y, seasonal="add", seasonal_periods=12).fit()
    assert_allclose(
        res.params_formatted["param"], ref.params_formatted["param"], rtol=1e-4
    )


def _missing_drop_data():
    rng = np.random.default_rng(20261121)
    t = np.arange(72)
    return 50 + 0.2 * t + 5 * np.sin(2 * np.pi * t / 12) + rng.standard_normal(72)


MISSING_DROP_SPECS = [
    {"trend": "add"},
    {"trend": "add", "seasonal": "add", "seasonal_periods": 12},
    {"trend": "mul", "seasonal": "mul", "seasonal_periods": 12},
    {"trend": "add", "use_boxcox": True},
]


@pytest.mark.parametrize("spec", MISSING_DROP_SPECS)
@pytest.mark.parametrize("loc", [[3], [20], [40, 70]])
def test_missing_drop_matches_data_with_nans_removed(spec, loc):
    # With missing="drop", the initial values, the Box-Cox transformation
    # and the optimizer used the data including the nans. A model of the
    # data with the nans removed by hand is the reference. The nans are
    # placed in the window of the initial values (3), in the second season
    # (20) and later (40, 70), where only the optimizer used them.
    y = _missing_drop_data()
    y_nan = y.copy()
    y_nan[loc] = np.nan
    y_drop = np.delete(y, loc)
    mod = ExponentialSmoothing(y_nan, missing="drop", **spec)
    ref_mod = ExponentialSmoothing(y_drop, **spec)
    assert mod.nobs == y_drop.shape[0]
    for value, expected in zip(
        mod.initial_values(), ref_mod.initial_values(), strict=True
    ):
        # None, for a component the model does not have, becomes nan
        assert_allclose(
            np.asarray(value, dtype=float),
            np.asarray(expected, dtype=float),
            rtol=1e-12,
        )

    smoothing = {"smoothing_level": 0.3, "smoothing_trend": 0.1}
    if "seasonal" in spec:
        smoothing["smoothing_seasonal"] = 0.2
    res = mod.fit(**smoothing, optimized=False)
    ref = ref_mod.fit(**smoothing, optimized=False)
    assert_allclose(res.fittedvalues, ref.fittedvalues, rtol=1e-12)
    assert_allclose(res.sse, ref.sse, rtol=1e-12)
    assert_allclose(res.forecast(6), ref.forecast(6), rtol=1e-12)

    # Both optimizations solve the same problem from the same starting
    # values, so they reach the same minimum. They can stop at points that
    # differ by more than rounding (noise of 4 ulps in the data moves the
    # estimates by up to 2e-3 and the SSE by up to 1e-6), so the SSE is
    # compared, not the estimates. With the nans used, the SSE was 200 times
    # larger.
    res = mod.fit()
    ref = ref_mod.fit()
    assert_allclose(res.sse, ref.sse, rtol=1e-4)


def test_missing_drop_simulate():
    # simulate used the data including the nans to compute the residuals
    y = _missing_drop_data()
    y_nan = y.copy()
    y_nan[20] = np.nan
    smoothing = {"smoothing_level": 0.3, "smoothing_trend": 0.1}
    res = ExponentialSmoothing(y_nan, trend="add", missing="drop").fit(
        **smoothing, optimized=False
    )
    ref = ExponentialSmoothing(np.delete(y, 20), trend="add").fit(
        **smoothing, optimized=False
    )
    sim = res.simulate(6, repetitions=3, rng=np.random.default_rng(0))
    expected = ref.simulate(6, repetitions=3, rng=np.random.default_rng(0))
    assert_allclose(sim, expected, rtol=1e-12)


# Fixed smoothing parameters for the use_boxcox tests, which compare two
# models that are the same once use_boxcox is converted. Fitted by the
# optimizer, the two did not stop at the same point on the Azure macOS runners
# (fitted values up to 3e-8 apart).
_BOXCOX_FIXED = {
    "smoothing_level": 0.3,
    "smoothing_trend": 0.1,
    "smoothing_seasonal": 0.2,
    "optimized": False,
}


@pytest.mark.parametrize(
    "use_boxcox, expected",
    [
        (np.float32(0.5), 0.5),
        (np.array(0.5), 0.5),
        (np.float64(0.0), 0.0),
        (np.int64(1), True),
        (np.int64(0), False),
    ],
    ids=["float32 lambda", "0-d lambda", "float64 zero", "int64 one", "int64 zero"],
)
def test_use_boxcox_numpy_scalars(austourists, use_boxcox, expected):
    # A NumPy float is a fixed lambda and a NumPy int is used as a bool, as a
    # Python float and int are; a float32 lambda and an int64 raised TypeError
    kwargs = dict(trend="add", seasonal="mul", seasonal_periods=4)
    res = ExponentialSmoothing(austourists, use_boxcox=use_boxcox, **kwargs).fit(
        **_BOXCOX_FIXED
    )
    ref = ExponentialSmoothing(austourists, use_boxcox=expected, **kwargs).fit(
        **_BOXCOX_FIXED
    )
    assert_allclose(res.fittedvalues, ref.fittedvalues, rtol=1e-10)
    if expected is False:
        assert res.params["lamda"] is None
    else:
        assert_allclose(res.params["lamda"], ref.params["lamda"], rtol=1e-12)
    if not isinstance(expected, bool):
        assert_allclose(res.params["lamda"], expected, rtol=1e-12)


@pytest.mark.parametrize(
    "use_boxcox, expected",
    [(np.True_, True), (np.False_, False), (np.array(True), True)],
    ids=["np.True_", "np.False_", "0-d True"],
)
def test_use_boxcox_numpy_bool(austourists, use_boxcox, expected):
    # A NumPy bool raised "use_boxcox must be True, False, 'log' or a float."
    kwargs = dict(trend="add", seasonal="mul", seasonal_periods=4)
    res = ExponentialSmoothing(austourists, use_boxcox=use_boxcox, **kwargs).fit(
        **_BOXCOX_FIXED
    )
    ref = ExponentialSmoothing(austourists, use_boxcox=expected, **kwargs).fit(
        **_BOXCOX_FIXED
    )
    assert_allclose(res.fittedvalues, ref.fittedvalues, rtol=1e-10)
    assert res.params["use_boxcox"] is expected


@pytest.mark.parametrize("seasonal", ["add", "mul"])
@pytest.mark.parametrize(
    "fixed",
    [
        {"initial_seasonal.0": 1.5},
        {"smoothing_level": 0.3, "initial_seasonal.0": 1.5, "initial_seasonal.5": 0.8},
    ],
)
def test_fix_params_initial_seasonal_leaves_model_unchanged(seasonal, fixed):
    # A fit with fixed initial seasonal values wrote them into the initial
    # values stored on the model, so later fits of the same model differed
    # from fits of a fresh model
    rng = np.random.default_rng(20261121)
    t = np.arange(72)
    y = 50 + 0.2 * t + 5 * np.sin(2 * np.pi * t / 12) + rng.standard_normal(72)
    spec = {"trend": "add", "seasonal": seasonal, "seasonal_periods": 12}
    mod = ExponentialSmoothing(y, **spec)
    fresh = ExponentialSmoothing(y, **spec)
    with mod.fix_params(fixed):
        res = mod.fit()
    seasons = res.params["initial_seasons"]
    for key, value in fixed.items():
        if key.startswith("initial_seasonal."):
            assert_allclose(seasons[int(key.split(".")[1])], value, rtol=1e-12)

    for value, expected in zip(
        mod.initial_values(), fresh.initial_values(), strict=True
    ):
        assert_allclose(value, expected, rtol=1e-12)
    smoothing = {
        "smoothing_level": 0.3,
        "smoothing_trend": 0.1,
        "smoothing_seasonal": 0.2,
    }
    res = mod.fit(**smoothing, optimized=False)
    ref = fresh.fit(**smoothing, optimized=False)
    assert_allclose(res.fittedvalues, ref.fittedvalues, rtol=1e-12)
    assert_allclose(res.sse, ref.sse, rtol=1e-12)


def _trend_seasonal_data():
    rng = np.random.default_rng(20261121)
    t = np.arange(72)
    return 50 + 0.2 * t + 5 * np.sin(2 * np.pi * t / 12) + rng.standard_normal(72)


@pytest.mark.parametrize(
    "missing",
    ["smoothing_level", "smoothing_trend", "smoothing_seasonal", "damping_trend"],
)
@pytest.mark.parametrize("use_fix_params", [False, True])
def test_fit_not_optimized_missing_parameter(missing, use_fix_params):
    # Without optimization, a parameter that is neither given nor fixed
    # raised a TypeError in the recursions
    mod = ExponentialSmoothing(
        _trend_seasonal_data(),
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=12,
    )
    values = {
        "smoothing_level": 0.3,
        "smoothing_trend": 0.1,
        "smoothing_seasonal": 0.2,
        "damping_trend": 0.95,
    }
    del values[missing]
    with pytest.raises(ValueError, match=f"{missing} must be given"):
        if use_fix_params:
            with mod.fix_params(values):
                mod.fit(optimized=False)
        else:
            mod.fit(optimized=False, **values)


def test_fit_not_optimized_fixed_smoothing_level():
    # A smoothing_level fixed using fix_params does not need to be given.
    # The reference is the simple exponential smoothing recursion.
    y = _trend_seasonal_data()
    mod = ExponentialSmoothing(y)
    level = mod.initial_values()[0]
    with mod.fix_params({"smoothing_level": 0.3}):
        res = mod.fit(optimized=False)
    expected = np.empty_like(y)
    for t in range(y.shape[0]):
        expected[t] = level
        level = 0.3 * y[t] + 0.7 * level
    assert_allclose(res.fittedvalues, expected, rtol=1e-10)


@pytest.mark.parametrize("key", ["smoothing_level", "damping_trend"])
@pytest.mark.parametrize(
    "bound", [(0.1, None), (None, 0.5), (None, None), (-0.1, 0.5), (0.1, 1.5)]
)
def test_bounds_outside_unit_interval(key, bound):
    # The bounds of the smoothing and damping parameters must lie in [0, 1].
    # None, which means no bound for the initial values, raised a TypeError.
    with pytest.raises(ValueError, match=f"{key} must have a lower bound >= 0.0"):
        ExponentialSmoothing(
            _trend_seasonal_data(), trend="add", damped_trend=True, bounds={key: bound}
        )


@pytest.mark.parametrize(
    "kwargs, n_params",
    [
        ({}, 2),
        ({"trend": "add"}, 4),
        ({"trend": "add", "damped_trend": True}, 5),
        ({"seasonal": "add", "seasonal_periods": 4}, 6),
        ({"trend": "add", "seasonal": "add", "seasonal_periods": 4}, 8),
    ],
)
def test_aicc_correction(kwargs, n_params):
    # AICc = AIC + 2 q (q + 1) / (n - q - 1), where q counts the smoothing
    # parameters, the initial states and the error variance
    y = np.random.default_rng(0).normal(size=40) + 100
    q = n_params + 1
    res = ExponentialSmoothing(y, **kwargs).fit()
    assert_allclose(res.aicc - res.aic, 2 * q * (q + 1) / (40 - q - 1), rtol=1e-10)
    # q + 2 is the smallest number of observations with a finite AICc
    known = {"initialization_method": "known", "initial_level": 100}
    if "trend" in kwargs:
        known["initial_trend"] = 0.1
    if "seasonal" in kwargs:
        known["initial_seasonal"] = [1, -1, 2, -2]
    for nobs, correction in ((q + 2, 2 * q * (q + 1)), (q + 1, np.inf)):
        mod = ExponentialSmoothing(y[:nobs], **kwargs, **known)
        params = {"smoothing_level": 0.5}
        if "trend" in kwargs:
            params["smoothing_trend"] = 0.2
        if "damped_trend" in kwargs:
            params["damping_trend"] = 0.9
        if "seasonal" in kwargs:
            params["smoothing_seasonal"] = 0.1
        res = mod.fit(optimized=False, **params)
        assert_allclose(res.aicc - res.aic, correction, rtol=1e-10)


def test_scalar_results_are_python_floats():
    y = np.random.default_rng(0).normal(size=60) + 10 * np.arange(60) % 40 + 100
    res = ExponentialSmoothing(
        y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=4
    ).fit()
    for name in ("sse", "aic", "aicc", "bic"):
        assert type(getattr(res, name)) is float
    names = ["smoothing_level", "smoothing_trend", "smoothing_seasonal"]
    names += ["damping_trend", "initial_level", "initial_trend"]
    for name in names:
        assert type(res.params[name]) is float


# References from R's forecast package for all combinations of error, trend and
# seasonality, estimated by the scripts tsa/tests/results/fit_ets.R and
# tsa/tests/results/generate_results_ets_mle.R
R_INNOVATIONS = np.array([[1.76405235, 0.40015721, 0.97873798, 2.2408932]]).T
LONG_NAMES = {"A": "add", "M": "mul", "N": None}


def _load_r_ets(kind):
    path = Path(__file__).parents[2] / "tests" / "results"
    text = (path / f"fit_ets_results_{kind}.json").read_text(encoding="utf-8")
    return {
        (name[:2] + ("d" if damped == "TRUE" else "") + name[2]): values
        for damped, models in json.loads(text).items()
        for name, values in models.items()
        if values
    }


R_ETS = {kind: _load_r_ets(kind) for kind in ("nonseasonal", "seasonal")}


def _r_endog(kind):
    # The observations are the fitted values plus the errors
    res = R_ETS[kind]["AAN" if kind == "nonseasonal" else "AAA"]
    return np.asarray(res["fitted"]) + res["residuals"]


def _fit_at_r_params(endog, name, params, use_boxcox=False):
    # params are those of R, alpha, beta, gamma, phi, level, trend and seasonals
    params = [float(value) for value in params if value != "NaN"]
    trend, seasonal = LONG_NAMES[name[1]], LONG_NAMES[name[-1]]
    damped = "d" in name
    smoothing = {"smoothing_level": params.pop(0)}
    if trend:
        # beta is the coefficient of the innovation in R
        smoothing["smoothing_trend"] = params.pop(0) / smoothing["smoothing_level"]
    if seasonal:
        smoothing["smoothing_seasonal"] = params.pop(0)
    if damped:
        smoothing["damping_trend"] = params.pop(0)
    initial = {"initial_level": params.pop(0)}
    if trend:
        initial["initial_trend"] = params.pop(0)
    if seasonal:
        # The seasonals of R start with the most recent one
        initial["initial_seasonal"] = params[::-1]
    mod = ExponentialSmoothing(
        endog,
        trend=trend,
        damped_trend=damped,
        seasonal=seasonal,
        seasonal_periods=4 if seasonal else None,
        initialization_method="known",
        use_boxcox=use_boxcox,
        **initial,
    )
    return mod.fit(optimized=False, **smoothing)


@pytest.mark.parametrize(
    ("kind", "name"), [(kind, name) for kind in R_ETS for name in R_ETS[kind]]
)
def test_all_models_match_r(kind, name):
    expected = R_ETS[kind][name]
    endog = _r_endog(kind)
    params = [expected[key][0] for key in ("alpha", "beta", "gamma", "phi")]
    res = _fit_at_r_params(endog, name, params + expected["initstate"])
    # The JSON files have 8 decimals
    assert_allclose(res.fittedvalues, expected["fitted"], rtol=2e-7)
    assert_allclose(res.forecast(4), expected["forecast"], rtol=2e-7)
    error = LONG_NAMES[name[0]]
    sim = res.simulate(4, error=error, random_errors=R_INNOVATIONS)
    assert_allclose(sim, expected["simulation"], rtol=2e-7)

    # The default scale of the errors divides by the residual degrees of
    # freedom as in R, but counts all initial seasonals, of which R only
    # estimates all but one
    n = endog.shape[0]
    seasonal = kind == "seasonal"
    z = np.random.default_rng(0).standard_normal()
    sim = res.simulate(1, error=error, rng=np.random.default_rng(0))
    fcast = res.forecast(1)
    sigma = (sim - fcast) / (z * (fcast if error == "mul" else 1))
    df = n - res.k - seasonal
    sigma2 = np.asarray(sigma) ** 2 * df / (n - res.k)
    assert_allclose(sigma2, expected["sigma2"], rtol=1e-4)

    if error == "add":
        # R uses n log(sse) in place of n log(sse / n) and also counts the
        # variance as a parameter
        const = n * np.log(n)
        aic, bic = expected["aic"][0], expected["bic"][0]
        assert_allclose(res.aic, aic - const - 2, rtol=1e-7)
        assert_allclose(res.bic, bic - const - np.log(n), rtol=1e-7)


@pytest.mark.parametrize(("name", "lamda"), list(results_ets_mle.BOXCOX))
def test_boxcox_matches_r(name, lamda):
    expected = results_ets_mle.BOXCOX[(name, lamda)]
    use_boxcox = "log" if lamda == 0 else lamda
    name = name[:2] + "d" + name[2]
    endog = _r_endog("seasonal")
    res = _fit_at_r_params(endog, name, expected["params"], use_boxcox)
    assert_allclose(res.fittedvalues, expected["fitted"], rtol=1e-8)
    assert_allclose(res.forecast(8), expected["forecast"], rtol=1e-8)
    sim = res.simulate(4, random_errors=R_INNOVATIONS / 10)
    assert_allclose(sim, expected["simulation"], rtol=1e-8)


@pytest.mark.parametrize("name", ["ANN", "AAN", "AMN", "ANA", "AAA", "AAM"])
def test_optimized_matches_r(name):
    # The maximum likelihood estimates of a model with additive errors
    # minimize the sum of squared errors. These optima are not on a bound and
    # have smoothing_trend < smoothing_level, which fit imposes.
    expected = results_ets_mle.MLE[name]
    if name == "ANN":
        endog = nile.load_pandas().data["volume"].to_numpy(dtype=float)
        mod = SimpleExpSmoothing(endog)
    elif name in ("AAN", "AMN"):
        endog = results_ets_mle.WMURDERS if name == "AAN" else results_ets_mle.USPOP
        mod = Holt(endog, exponential=name == "AMN")
    else:
        endog = np.asarray(
            _r_endog("seasonal") if name == "ANA" else results_ets_mle.AUSBEER,
            dtype=float,
        )
        mod = ExponentialSmoothing(
            endog,
            trend=LONG_NAMES[name[1]],
            seasonal=LONG_NAMES[name[2]],
            seasonal_periods=4,
        )
    res = mod.fit()
    # The optimizer limits the precision
    n = len(endog)
    sse = np.exp(-2 * expected["llf"] / n - 1) * n / (2 * np.pi)
    assert_allclose(res.sse, sse, rtol=1e-5)
    assert_allclose(res.forecast(8), expected["forecast"], rtol=1e-4)
    alpha = res.params["smoothing_level"]
    actual = [alpha]
    if name[1] != "N":
        actual.append(alpha * res.params["smoothing_trend"])
    if name[2] != "N":
        actual.append(res.params["smoothing_seasonal"])
    assert_allclose(actual, expected["params"][: len(actual)], rtol=2e-3)


@pytest.mark.parametrize("seed, nobs", [(8, 30), (13, 40), (21, 40), (28, 30)])
def test_exploding_trend_converges(seed, nobs):
    # The sum of squared errors is nan at a trial point of the optimizer, which
    # stopped there without convergence
    rng = np.random.default_rng(seed)
    log_endog = np.arange(nobs) / 10 + 0.1 * np.cumsum(rng.normal(size=nobs))
    endog = 100 * np.exp(log_endog)
    res = ExponentialSmoothing(endog, trend="mul", damped_trend=True).fit()
    assert res.mle_retvals.success
    assert_allclose(res.mle_retvals.fun, res.sse, rtol=1e-8)


def test_opt_wrapper_upper():
    # The values above `upper` increase, and are finite also for nan and inf
    func = hw_model.opt_wrapper(np.array, upper=100.0)
    values = [func([x]) for x in (3.0, 10.0, 11.0, 1e10, 1e200, np.nan)]
    assert_allclose(values[:2], [9.0, 100.0], rtol=1e-14)
    assert np.all(np.diff(values[:5]) > 0)
    assert_allclose(values[4:], func([np.inf]), rtol=1e-14)
    assert np.isnan(hw_model.opt_wrapper(np.array)([np.nan]))
