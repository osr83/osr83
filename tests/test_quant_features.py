"""اختبارات مكتبة السمات السببية: كل سمة لا تتغير حين يُحذف المستقبل، والتوقيت الصيفي صحيح.

Tests for btcpro.quant.features. Synthetic bars only (no market data file is read).

The central test is truncation invariance: for EVERY feature, the value on bar t computed from
the bars up to some later cut equals the value computed from the full history. A feature that
reads a later bar fails it.
"""
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from btcpro.quant import features as F
from btcpro.quant import ta


# --------------------------------------------------------------------------- synthetic bars

def bars(start="2021-03-08", days=12, freq="5min", seed=3, price=50_000.0, holes=()):
    """Random-walk bars with the columns of data.load_klines. ``holes`` = positions to drop."""
    idx = pd.date_range(start, periods=int(days * 1440 / pd.Timedelta(freq).total_seconds() * 60), freq=freq, tz="UTC")
    n = len(idx)
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    open_ = np.concatenate(([price], close[:-1]))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0005, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0005, n)))
    volume = rng.uniform(5, 50, n) * (1 + 0.5 * np.sin(np.arange(n) * 2 * np.pi / 288))
    buy = volume * rng.uniform(0.3, 0.7, n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume,
                       "quote_volume": volume * close, "trades": rng.integers(10, 500, n).astype(float),
                       "taker_buy_base": buy, "taker_buy_quote": buy * close}, index=idx.rename("open_time"))
    if len(holes):
        df = df.drop(df.index[list(holes)])
    return df


def funding_frame(start="2021-03-07", periods=45, seed=5):
    idx = pd.date_range(start, periods=periods, freq="8h", tz="UTC").rename("funding_time")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"funding_rate": rng.normal(1e-4, 5e-5, periods), "interval_hours": 8.0}, index=idx)


def metrics_frame(index, seed=9, holes=()):
    """Futures metrics aligned to the 5m bar open (what load_metrics(align_to_bar_open=True) gives)."""
    rng = np.random.default_rng(seed)
    n = len(index)
    oi = 80_000 * np.exp(np.cumsum(rng.normal(0, 0.0008, n)))
    m = pd.DataFrame({"oi": oi, "oi_value": oi * 50_000, "top_ls_accounts": rng.uniform(0.8, 1.6, n),
                      "top_ls_positions": rng.uniform(0.8, 1.6, n), "global_ls_accounts": rng.uniform(0.8, 1.6, n),
                      "taker_ls_vol": rng.uniform(0.6, 1.5, n)}, index=pd.DatetimeIndex(index).rename("open_time"))
    if len(holes):
        m = m.drop(m.index[list(holes)])
    return m


DF = bars(holes=list(range(700, 712)) + [1500])           # a one-hour hole and a single missing bar
FUND = funding_frame()
METRICS = metrics_frame(bars().index, holes=list(range(900, 930)))
VOL_BOUNDS = (0.0008, 0.0012)


def macro_frame(start="2021-03-05", periods=14, seed=6):
    """A daily series as data.load_macro gives it: index = the day, ``available_at`` = 21:00 UTC
    of that day (the close is not known before). Weekends are missing, as in the real files."""
    days = pd.bdate_range(start, periods=periods, tz="UTC").rename("date")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"close": 100.0 + np.cumsum(rng.normal(0, 0.5, periods)),
                         "available_at": days + pd.Timedelta(hours=21)}, index=days)


MACRO = macro_frame()


def same(a, b):
    """NaN-aware equality of two Series / DataFrames (values and index)."""
    if isinstance(a, pd.Series):
        a, b = a.to_frame("x"), b.to_frame("x")
    assert list(a.columns) == list(b.columns)
    assert a.index.equals(b.index)
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind in "fc" or y.dtype.kind in "fc":
            np.testing.assert_allclose(x.astype("float64"), y.astype("float64"), rtol=1e-10, atol=1e-12, equal_nan=True,
                                       err_msg=f"column {c}")
        else:
            ok = (x == y) | (pd.isna(x) & pd.isna(y))
            assert ok.all(), f"column {c}: {int((~ok).sum())} rows differ"


# every feature that is a function of the bars alone
BAR_FEATURES = {
    "taker_delta": F.taker_delta,
    "taker_buy_share": F.taker_buy_share,
    "cvd_day": lambda d: F.cvd(d, "day"),
    "cvd_rolling": lambda d: F.cvd(d, "rolling", 12),
    "relative_volume": lambda d: F.relative_volume(d, 20),
    "relative_volume_tod": lambda d: F.relative_volume_tod(d, n_days=5, min_days=3),
    "session_flags": F.session_flags,
    "opening_range_us_60": lambda d: F.opening_range(d, "us_cash", 60, bar_minutes=5),
    "opening_range_london_30": lambda d: F.opening_range(d, "london", 30, bar_minutes=5),
    "opening_range_asia_15": lambda d: F.opening_range(d, "asia", 15, bar_minutes=5),
    "daily_vwap": F.daily_vwap,
    "prior_day_levels": F.prior_day_levels,
    "prior_day_volume_profile": F.prior_day_volume_profile,
    "realised_vol": lambda d: F.realised_vol(d, 24, bar_minutes=5),
    "realised_vol_annualised": lambda d: F.realised_vol(d, 24, bar_minutes=5, annualise=True),
    "atr_pct": lambda d: F.atr_pct(d, 14),
    "htf_feature_1h_ema": lambda d: F.htf_feature(d, "1h", lambda h: ta.ema(h["close"], 10), bar_minutes=5),
    "htf_feature_4h_frame": lambda d: F.htf_feature(d, "4h", lambda h: h[["high", "low"]], bar_minutes=5),
    "regime_inputs": F.regime_inputs,
    "basic_regime": lambda d: F.basic_regime(d, vol_bounds=VOL_BOUNDS),
    "funding_asof": lambda d: F.funding_asof(FUND, d.index, 5),
    "macro_asof": lambda d: F.macro_asof(MACRO, d.index, 5),
    "metrics_asof_raw": lambda d: F.metrics_asof(METRICS, d.index, 5),
    "metrics_asof_oi_features": lambda d: F.metrics_asof(F.oi_features(METRICS, z_window_days=2), d.index, 5),
    "asof_join_htf": lambda d: F.asof_join(_hourly_close(), 60, d.index, 5),
}

CUTS = [290, 577, 864 + 7, 1153, 1999, 2600, 3100]          # just after midnights, inside sessions, mid-day


def _hourly_close():
    return bars(freq="1h", seed=4)["close"].rename("h_close")


def test_every_public_feature_is_in_the_truncation_test():
    """A feature added to the module without a truncation test must fail here."""
    covered_elsewhere = {
        "bar_minutes_of", "SESSIONS", "nyse_holidays", "session_table",     # calendar facts, no bars
        "volume_profile",                 # one period -> three numbers (used by prior_day_volume_profile)
        "cvd", "relative_volume", "relative_volume_tod", "opening_range", "realised_vol",
        "htf_feature", "metrics_asof", "asof_join",                          # parametrised entries above
        "oi_features", "asof_positions", "htf_asof", "fit_vol_bounds",       # own tests below
    }
    names = {k for k in BAR_FEATURES} | covered_elsewhere
    missing = [n for n in F.__all__ if n not in names and not any(k.startswith(n) for k in BAR_FEATURES)]
    assert missing == []


@pytest.mark.parametrize("name", sorted(BAR_FEATURES))
def test_truncation_invariance(name):
    """The value on bar t is the same whether or not the bars after the cut exist."""
    fn = BAR_FEATURES[name]
    full = fn(DF)
    assert len(full) == len(DF)
    for k in CUTS:
        part = fn(DF.iloc[:k])
        same(part, full.iloc[:k])


def test_truncation_test_detects_a_leak():
    """Sanity of the test itself: a feature that peeks one bar ahead is caught."""
    leak = lambda d: d["close"].shift(-1)                       # noqa: E731
    full = leak(DF)
    with pytest.raises(AssertionError):
        same(leak(DF.iloc[:1000]), full.iloc[:1000])


def test_oi_features_truncation_and_time_lookup():
    feats = F.oi_features(METRICS, z_window_days=2)
    for k in (300, 905, 1400, 3000):
        same(F.oi_features(METRICS.iloc[:k], z_window_days=2), feats.iloc[:k])
    # change over 1h is looked up by TIME: 12 five-minute rows back, NaN when that row is missing
    oi = METRICS["oi"]
    t = METRICS.index[500]
    assert feats.at[t, "oi_chg_1h"] == pytest.approx(oi[t] / oi[t - pd.Timedelta(hours=1)] - 1)
    after_hole = bars().index[935]                 # rows 900..929 were dropped: the row one hour earlier is missing
    assert after_hole in METRICS.index and after_hole - pd.Timedelta(hours=1) not in METRICS.index
    assert np.isnan(feats.at[after_hole, "oi_chg_1h"])
    assert np.isfinite(feats.at[bars().index[942], "oi_chg_1h"])           # 06:30 against 05:30: both exist
    with pytest.raises(ValueError, match="align_to_bar_open"):
        F.oi_features(METRICS.rename_axis("time"))


def test_derivative_joins_with_truncated_sources():
    """Cutting the SOURCE at the bar close (what a live system has) changes nothing either."""
    full_f = F.funding_asof(FUND, DF.index, 5)
    full_m = F.metrics_asof(METRICS, DF.index, 5)
    full_d = F.macro_asof(MACRO, DF.index, 5)
    for k in (577, 1153, 2600):
        part = DF.iloc[:k]
        close = part.index[-1] + pd.Timedelta(minutes=5)
        same(F.funding_asof(FUND[FUND.index + pd.Timedelta(minutes=1) <= close], part.index, 5), full_f.iloc[:k])
        same(F.metrics_asof(METRICS[METRICS.index + pd.Timedelta(minutes=5) <= close], part.index, 5), full_m.iloc[:k])
        same(F.macro_asof(MACRO[MACRO["available_at"] <= close], part.index, 5), full_d.iloc[:k])
    # a daily close is visible from the bar that CLOSES at its available_at, not one bar earlier
    day = MACRO.index[3]
    seen = full_d.index[full_d["date"] == day]
    assert seen[0] + pd.Timedelta(minutes=5) == MACRO.at[day, "available_at"]
    assert full_d.at[seen[0], "close"] == MACRO.at[day, "close"]


# --------------------------------------------------------------------------- sessions and DST

def _first_in(flags, column, day):
    f = flags[flags[column]]
    f = f[f.index.normalize() == pd.Timestamp(day, tz="UTC")]
    return f.index[0], f.index[-1]


def test_us_session_follows_new_york_daylight_saving():
    """09:30 New York = 14:30 UTC in winter (EST) and 13:30 UTC in summer (EDT). The US clocks
    changed on 2021-03-14 and 2021-11-07."""
    idx = pd.date_range("2021-03-08", "2021-03-20", freq="5min", tz="UTC", inclusive="left")
    fl = F.session_flags(idx)
    assert _first_in(fl, "in_us_cash", "2021-03-12") == (pd.Timestamp("2021-03-12 14:30", tz="UTC"),
                                                         pd.Timestamp("2021-03-12 20:55", tz="UTC"))
    assert _first_in(fl, "in_us_cash", "2021-03-15") == (pd.Timestamp("2021-03-15 13:30", tz="UTC"),
                                                         pd.Timestamp("2021-03-15 19:55", tz="UTC"))
    idx = pd.date_range("2021-11-01", "2021-11-13", freq="5min", tz="UTC", inclusive="left")
    fl = F.session_flags(idx)
    assert _first_in(fl, "in_us_cash", "2021-11-05")[0] == pd.Timestamp("2021-11-05 13:30", tz="UTC")
    assert _first_in(fl, "in_us_cash", "2021-11-08")[0] == pd.Timestamp("2021-11-08 14:30", tz="UTC")
    # minutes since the open and the first-bar flag
    t = pd.Timestamp("2021-11-08 14:30", tz="UTC")
    assert fl.at[t, "us_cash_minutes"] == 0 and fl.at[t, "us_cash_first_bar"]
    assert fl.at[t + pd.Timedelta(minutes=45), "us_cash_minutes"] == 45
    assert not fl.at[t + pd.Timedelta(minutes=45), "us_cash_first_bar"]
    assert np.isnan(fl.at[t - pd.Timedelta(minutes=5), "us_cash_minutes"]) and not fl.at[t - pd.Timedelta(minutes=5), "in_us_cash"]
    assert int(fl["us_cash_first_bar"].sum()) == 10                       # ten trading days in the range
    assert not fl.loc["2021-11-06":"2021-11-07", "in_us_cash"].any()      # weekend


def test_london_and_asia_sessions():
    """London changed to summer time on 2021-03-28 (US had changed two weeks earlier); Tokyo has
    no daylight saving time."""
    idx = pd.date_range("2021-03-22", "2021-04-03", freq="5min", tz="UTC", inclusive="left")
    fl = F.session_flags(idx)
    assert _first_in(fl, "in_london", "2021-03-26") == (pd.Timestamp("2021-03-26 08:00", tz="UTC"),
                                                        pd.Timestamp("2021-03-26 16:25", tz="UTC"))
    assert _first_in(fl, "in_london", "2021-03-29") == (pd.Timestamp("2021-03-29 07:00", tz="UTC"),
                                                        pd.Timestamp("2021-03-29 15:25", tz="UTC"))
    for day in ("2021-03-26", "2021-03-29"):
        assert _first_in(fl, "in_asia", day) == (pd.Timestamp(f"{day} 00:00", tz="UTC"), pd.Timestamp(f"{day} 05:55", tz="UTC"))
    # 2021-04-02 was Good Friday: no US cash session, London is still flagged (no UK holiday list)
    assert not fl.loc["2021-04-02", "in_us_cash"].any()
    assert fl.loc["2021-04-02", "in_london"].any()
    assert F.session_flags(idx, skip_us_holidays=False).loc["2021-04-02", "in_us_cash"].any()


def test_hourly_bars_straddling_the_open_are_not_flagged():
    idx = pd.date_range("2021-03-15", "2021-03-16", freq="1h", tz="UTC", inclusive="left")
    fl = F.session_flags(idx)
    assert not fl.at[pd.Timestamp("2021-03-15 13:00", tz="UTC"), "in_us_cash"]        # the open is 13:30
    assert fl.at[pd.Timestamp("2021-03-15 14:00", tz="UTC"), "in_us_cash"]
    assert fl.at[pd.Timestamp("2021-03-15 14:00", tz="UTC"), "us_cash_minutes"] == 30


def test_nyse_holidays_by_rule():
    h = F.nyse_holidays(2021, 2023)
    for d in (date(2021, 1, 1), date(2021, 1, 18), date(2021, 2, 15), date(2021, 4, 2), date(2021, 5, 31),
              date(2021, 7, 5), date(2021, 9, 6), date(2021, 11, 25), date(2021, 12, 24),
              date(2022, 6, 20), date(2022, 12, 26), date(2023, 1, 2), date(2023, 6, 19), date(2023, 4, 7)):
        assert d in h, d
    assert date(2021, 12, 31) not in h          # New Year's Day 2022 fell on a Saturday: not observed
    assert date(2022, 1, 1) not in h
    assert date(2021, 6, 18) not in h           # Juneteenth became an exchange holiday in 2022
    assert date(2025, 1, 9) in F.nyse_holidays(2025, 2025) and date(2018, 12, 5) in F.nyse_holidays(2018, 2018)
    tab = F.session_table("us_cash", "2021-11-22", "2021-11-26")
    assert pd.Timestamp("2021-11-25") not in tab.index and pd.Timestamp("2021-11-26") in tab.index
    assert tab.at[pd.Timestamp("2021-11-26"), "open_utc"] == pd.Timestamp("2021-11-26 14:30", tz="UTC")
    with pytest.raises(ValueError):
        F.session_table("moon", "2021-01-01", "2021-01-02")


def test_opening_range_is_visible_only_after_it_closes():
    df = bars("2021-03-15", days=2, seed=8)
    orr = F.opening_range(df, "us_cash", 60)
    open_t = pd.Timestamp("2021-03-15 13:30", tz="UTC")
    rng = df.loc[open_t: open_t + pd.Timedelta(minutes=55)]
    assert len(rng) == 12
    assert orr.loc[open_t: open_t + pd.Timedelta(minutes=50)].isna().all().all()      # the range is still forming
    last = open_t + pd.Timedelta(minutes=55)                                           # closes at 14:30 = range end
    assert orr.at[last, "or_high"] == rng["high"].max() and orr.at[last, "or_low"] == rng["low"].min()
    assert orr.at[last, "or_open"] == rng["open"].iloc[0] and orr.at[last, "or_close"] == rng["close"].iloc[-1]
    assert orr.at[last, "or_ret"] == pytest.approx(rng["close"].iloc[-1] / rng["open"].iloc[0] - 1)
    # the values stay until the session close (16:00 New York = 20:00 UTC) and vanish after it
    assert orr.at[pd.Timestamp("2021-03-15 19:55", tz="UTC"), "or_high"] == rng["high"].max()
    assert orr.loc[pd.Timestamp("2021-03-15 20:00", tz="UTC"): pd.Timestamp("2021-03-16 13:25", tz="UTC")].isna().all().all()
    assert orr.loc[: open_t - pd.Timedelta(minutes=5)].isna().all().all()


def test_opening_range_strictness():
    df = bars("2021-03-15", days=2, seed=8)
    with pytest.raises(ValueError, match="cannot be built"):
        F.opening_range(df, "us_cash", 7)
    hourly = bars("2021-03-15", days=2, freq="1h")
    with pytest.raises(ValueError, match="bar boundary"):
        F.opening_range(hourly, "us_cash", 60)                    # 13:30 is not on the hourly grid
    assert F.opening_range(hourly, "london", 60).notna().any().any()
    # a range with a missing bar is not reported at all for that day
    holed = df.drop(pd.Timestamp("2021-03-15 13:45", tz="UTC"))
    out = F.opening_range(holed, "us_cash", 60)
    assert out.loc["2021-03-15"].isna().all().all()
    assert out.loc["2021-03-16"].notna().any().any()


# --------------------------------------------------------------------------- hand examples

def hand_bars(rows, start="2021-06-01", freq="1h"):
    """rows = (open, high, low, close, volume[, taker_buy_base])."""
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC").rename("open_time")
    a = np.array([r[:5] for r in rows], dtype="float64")
    df = pd.DataFrame(a, index=idx, columns=["open", "high", "low", "close", "volume"])
    df["taker_buy_base"] = [r[5] if len(r) > 5 else r[4] / 2 for r in rows]
    return df


def test_bar_minutes_of():
    assert F.bar_minutes_of(DF) == 5
    assert F.bar_minutes_of(bars(freq="1h", days=2)) == 60
    with pytest.raises(ValueError):
        F.bar_minutes_of(DF.iloc[:1])
    with pytest.raises(ValueError):
        F.bar_minutes_of(pd.DatetimeIndex(["2021-01-01 00:00", "2021-01-01 00:05", "2021-01-01 00:12"], tz="UTC"))
    with pytest.raises(ValueError):
        F.bar_minutes_of(pd.date_range("2021-01-01", periods=5, freq="5min"))          # no timezone


def test_order_flow_hand_example():
    df = hand_bars([(1, 1, 1, 1, 10, 7), (1, 1, 1, 1, 10, 2), (1, 1, 1, 1, 0, 0), (1, 1, 1, 1, 4, 4)])
    assert F.taker_delta(df).tolist() == [4, -6, 0, 4]
    share = F.taker_buy_share(df)
    assert share.iloc[0] == 0.7 and share.iloc[1] == 0.2 and np.isnan(share.iloc[2]) and share.iloc[3] == 1.0
    assert F.cvd(df, "day").tolist() == [4, -2, -2, 2]
    r = F.cvd(df, "rolling", 2)
    assert np.isnan(r.iloc[0]) and r.tolist()[1:] == [-2, -6, 4]
    with pytest.raises(ValueError):
        F.cvd(df, "rolling")
    with pytest.raises(ValueError):
        F.cvd(df, "week")
    # the daily anchor resets at 00:00 UTC
    two_days = hand_bars([(1, 1, 1, 1, 10, 7)] * 30)
    assert F.cvd(two_days, "day").iloc[23] == pytest.approx(4 * 24) and F.cvd(two_days, "day").iloc[24] == pytest.approx(4)


def test_relative_volume_hand_example():
    rows = [(1, 1, 1, 1, 10)] * 6 + [(1, 1, 1, 1, 50)] + [(1, 1, 1, 1, 10)]
    rv = F.relative_volume(hand_bars(rows), 5)
    assert rv.iloc[:5].isna().all()
    assert rv.iloc[5] == 1.0 and rv.iloc[6] == 5.0                # the spike is not in its own average
    assert rv.iloc[7] == pytest.approx(10 / 18)
    # same time of day: three earlier days of the same hour are needed
    df = bars("2021-06-01", days=6, freq="1h", seed=2)
    tod = F.relative_volume_tod(df, n_days=4, min_days=3)
    assert tod.iloc[:72].isna().all() and tod.iloc[72:].notna().all()
    t = df.index[100]
    prev = [df["volume"][t - pd.Timedelta(days=k)] for k in (1, 2, 3, 4)]
    assert tod[t] == pytest.approx(df["volume"][t] / np.mean(prev))


def test_daily_vwap_hand_example():
    df = hand_bars([(10, 12, 9, 12, 1), (12, 15, 12, 15, 3), (15, 15, 9, 9, 2)])
    v = F.daily_vwap(df, band_mults=(1.0,))
    hlc3 = [11.0, 14.0, 11.0]
    w = [1.0, 3.0, 2.0]
    for i in range(3):
        m = np.average(hlc3[:i + 1], weights=w[:i + 1])
        sd = math.sqrt(np.average((np.array(hlc3[:i + 1]) - m) ** 2, weights=w[:i + 1]))
        assert v["vwap"].iloc[i] == pytest.approx(m)
        assert v["vwap_std"].iloc[i] == pytest.approx(sd, abs=1e-9)
        assert v["vwap_dev"].iloc[i] == pytest.approx(df["close"].iloc[i] - m)
        assert v["vwap_up_1"].iloc[i] == pytest.approx(m + sd, abs=1e-9) and v["vwap_dn_1"].iloc[i] == pytest.approx(m - sd, abs=1e-9)
    assert np.isnan(v["vwap_z"].iloc[0])                             # no dispersion yet
    assert v["vwap_z"].iloc[1] == pytest.approx((15 - 13.25) / v["vwap_std"].iloc[1])
    np.testing.assert_allclose(v["vwap"].to_numpy(), ta.vwap(df).to_numpy())
    # a new UTC day starts a new VWAP
    two = hand_bars([(10, 12, 9, 12, 1)] * 24 + [(20, 22, 19, 22, 1)])
    assert F.daily_vwap(two)["vwap"].iloc[-1] == pytest.approx(21.0)


def test_prior_day_levels_hand_example():
    rows = [(100 + i, 105 + i, 95 + i, 101 + i, 1) for i in range(24)]           # day 1
    rows += [(200, 210, 190, 205, 1)] * 24                                          # day 2
    rows += [(300, 310, 290, 305, 1)] * 3                                           # day 3 (partial)
    df = hand_bars(rows)
    p = F.prior_day_levels(df)
    assert p.iloc[:24].isna().all().all()                                           # no previous day
    d2 = p.iloc[24:48]
    assert (d2["pd_open"] == 100).all() and (d2["pd_high"] == 128).all() and (d2["pd_low"] == 95).all()
    assert (d2["pd_close"] == 124).all() and (d2["pd_range"] == 33).all()
    d3 = p.iloc[48:]
    assert (d3["pd_high"] == 210).all() and (d3["pd_low"] == 190).all() and (d3["pd_close"] == 205).all()
    # a frame that starts in the middle of a day: that first day is never a "previous day"
    late = F.prior_day_levels(df.iloc[5:])
    assert late.iloc[:19 + 24].isna().all().all() and (late.iloc[19 + 24:]["pd_high"] == 210).all()
    # a missing calendar day gives NaN, it is not replaced by the day before it
    gap = pd.concat([df.iloc[:24], df.iloc[48:]])
    assert F.prior_day_levels(gap).iloc[24:].isna().all().all()


def test_volume_profile_hand_example():
    # bars 1 and 2 cover 100..110 (bins 100-110 and 110-120 get 5 each per bar), bar 3 covers 110..120
    poc, vah, val = F.volume_profile([100, 100, 110], [110, 110, 120], [10, 10, 10], bin_size=10)
    assert (poc, vah, val) == (115.0, 120.0, 100.0)             # bins: 100->10, 110->15, 120->5; 70% = 21
    # a single price: POC is the centre of its bin and the value area is that bin
    assert F.volume_profile([105], [105], [3], bin_size=10) == (105.0, 110.0, 100.0)
    assert all(math.isnan(x) for x in F.volume_profile([1], [2], [0], bin_size=1))
    with pytest.raises(ValueError):
        F.volume_profile([1], [2], [1], bin_size=0)
    # the whole volume is inside the value area when value_area = 1
    poc, vah, val = F.volume_profile([100, 100, 110], [110, 110, 120], [10, 10, 10], bin_size=10, value_area=1.0)
    assert (vah, val) == (130.0, 100.0)


def test_prior_day_volume_profile_matches_the_one_period_function():
    df = bars("2021-06-01", days=3, seed=6)
    p = F.prior_day_volume_profile(df, bin_bps=5.0)
    assert p.iloc[:288].isna().all().all()
    day1 = df.iloc[:288]
    bin_size = round(float(day1["open"].iloc[0]) * 5e-4, 2)
    poc, vah, val = F.volume_profile(day1["low"], day1["high"], day1["volume"], bin_size)
    row = p.iloc[288]
    assert (row["pd_poc"], row["pd_vah"], row["pd_val"]) == (poc, vah, val)
    assert (p.iloc[288:576] == row).all().all()                                    # constant through the day
    assert val <= poc <= vah and day1["low"].min() - bin_size <= val and vah <= day1["high"].max() + bin_size


def test_realised_vol_drops_returns_across_holes():
    df = bars("2021-06-01", days=1, freq="1h", seed=1)
    rv = F.realised_vol(df, 5)
    r = np.log(df["close"]).diff()
    assert rv.iloc[5] == pytest.approx(r.iloc[1:6].std(ddof=1))
    assert rv.iloc[:4].isna().all()                                 # 80 % of 5 returns = 4 are needed
    holed = df.drop(df.index[10])
    rvh = F.realised_vol(holed, 5, bar_minutes=60)
    # at the bar after the hole the return spans two hours: it is dropped, not used
    i = 10                                                          # position of the old bar 11
    expect = pd.Series([r.iloc[k] for k in (7, 8, 9)] + [np.log(holed["close"].iloc[11] / holed["close"].iloc[10])]).std(ddof=1)
    assert rvh.iloc[i + 1] == pytest.approx(expect)
    assert F.realised_vol(df, 5, annualise=True).iloc[8] == pytest.approx(rv.iloc[8] * math.sqrt(365 * 24))
    assert F.atr_pct(df, 14).iloc[-1] == pytest.approx(ta.atr(df, 14).iloc[-1] / df["close"].iloc[-1])


# --------------------------------------------------------------------------- as-of joins

def test_funding_is_not_visible_on_the_bar_that_closes_at_the_settlement():
    f = pd.DataFrame({"funding_rate": [0.0001, 0.0003, -0.0002]},
                     index=pd.DatetimeIndex(["2021-06-01 00:00", "2021-06-01 08:00", "2021-06-01 16:00"], tz="UTC"))
    idx = pd.date_range("2021-06-01 00:00", "2021-06-01 20:00", freq="5min", tz="UTC")
    out = F.funding_asof(f, idx, 5, windows=(2,))
    t = pd.Timestamp("2021-06-01 08:00", tz="UTC")
    assert out.at[t - pd.Timedelta(minutes=5), "funding_rate"] == 0.0001      # closes exactly at 08:00
    assert out.at[t, "funding_rate"] == 0.0003                                # closes at 08:05
    assert out.at[t, "funding_time"] == t and out.at[t, "funding_age_hours"] == pytest.approx(5 / 60)
    assert np.isnan(out.at[t - pd.Timedelta(minutes=5), "funding_mean_2"])
    assert out.at[t, "funding_mean_2"] == pytest.approx(0.0002)
    assert out.at[idx[-1], "funding_mean_2"] == pytest.approx(0.00005)
    # hourly bars: the 07:00 bar closes at 08:00 and must not see the 08:00 settlement
    h = F.funding_asof(f, pd.date_range("2021-06-01", periods=12, freq="1h", tz="UTC"), 60, windows=())
    assert h["funding_rate"].iloc[7] == 0.0001 and h["funding_rate"].iloc[8] == 0.0003
    # nothing known before the first settlement + lag
    early = F.funding_asof(f.iloc[1:], idx, 5, windows=())
    assert early["funding_rate"].iloc[:96].isna().all() and pd.isna(early["funding_time"].iloc[0])


def test_metrics_asof_lag_and_staleness():
    idx5 = pd.date_range("2021-06-01", periods=48, freq="5min", tz="UTC").rename("open_time")
    m = pd.DataFrame({"oi": np.arange(48, dtype="float64")}, index=idx5)
    hourly = pd.date_range("2021-06-01", periods=4, freq="1h", tz="UTC")
    out = F.metrics_asof(m, hourly, 60)
    # the 1h bar opened 00:00 is decided at 01:00: the latest closed 5m row opened at 00:55
    assert out["oi"].tolist() == [11.0, 23.0, 35.0, 47.0]
    # same bar length: the row of the bar itself
    assert F.metrics_asof(m, idx5, 5)["oi"].tolist() == m["oi"].tolist()
    # a hole in the source: the value is carried for at most max_age_minutes
    holed = m.drop(idx5[12:36])                                   # 01:00 .. 02:55 missing
    out = F.metrics_asof(holed, idx5, 5, max_age_minutes=30)
    assert out["oi"].iloc[11] == 11 and out["oi"].iloc[17] == 11 and np.isnan(out["oi"].iloc[18])
    assert np.isnan(out["oi"].iloc[35]) and out["oi"].iloc[36] == 36
    with pytest.raises(ValueError, match="align_to_bar_open"):
        F.metrics_asof(m.rename_axis("time"), hourly, 60)


def test_asof_join_both_directions_and_positions():
    idx5 = pd.date_range("2021-06-01", periods=36, freq="5min", tz="UTC")
    fine = pd.Series(np.arange(36, dtype="float64"), index=idx5, name="x")
    hourly = pd.date_range("2021-06-01", periods=3, freq="1h", tz="UTC")
    # finer source: last value known at the hourly close
    assert F.asof_join(fine, 5, hourly, 60).tolist() == [11.0, 23.0, 35.0]
    # coarser source: the hourly value appears on the 5m bar that closes with the hour
    coarse = pd.Series([1.0, 2.0, 3.0], index=hourly, name="h")
    j = F.asof_join(coarse, 60, idx5, 5)
    assert j.iloc[:11].isna().all() and j.iloc[11] == 1.0 and j.iloc[22] == 1.0 and j.iloc[23] == 2.0 and j.iloc[35] == 3.0
    np.testing.assert_array_equal(j.to_numpy(), F.htf_asof(coarse, idx5, 60, 5).to_numpy())
    np.testing.assert_array_equal(j.to_numpy(), ta.htf_asof(coarse, idx5, 60, 5).to_numpy())
    # a frame keeps its columns
    both = F.asof_join(pd.DataFrame({"a": coarse, "b": coarse * 10}), 60, idx5, 5)
    assert list(both.columns) == ["a", "b"] and both["b"].iloc[23] == 20.0
    # positions for label joins: -1 before anything is known
    pos = F.asof_positions(hourly, 60, idx5, 5)
    assert pos[:11].tolist() == [-1] * 11 and pos[11] == 0 and pos[23] == 1 and pos[35] == 2
    # a wrong declared bar length is refused (it would publish values early)
    with pytest.raises(ValueError):
        F.asof_join(coarse, 30, idx5, 5)
    with pytest.raises(ValueError):
        F.asof_join(fine, 5, hourly, 30)


def test_htf_feature_never_shows_an_unfinished_higher_bar():
    df = bars("2021-06-01", days=1, seed=12)
    out = F.htf_feature(df, "1h", lambda h: h["close"])
    assert out.iloc[:11].isna().all()
    assert out.iloc[11] == df["close"].iloc[11]                       # the 00:00 hour closes with the 00:55 bar
    assert out.iloc[12] == df["close"].iloc[11] and out.iloc[22] == df["close"].iloc[11]
    assert out.iloc[23] == df["close"].iloc[23]
    part = F.htf_feature(df.iloc[:30], "1h", lambda h: h["close"])    # the 02:00 hour is unfinished
    assert part.iloc[29] == df["close"].iloc[23]


# --------------------------------------------------------------------------- regime

def test_basic_regime_labels():
    n = 400
    idx = pd.date_range("2021-01-01", periods=n, freq="1D", tz="UTC")
    up = 100 * np.exp(np.arange(n) * 0.01)
    df = pd.DataFrame({"open": up, "high": up * 1.01, "low": up * 0.99, "close": up, "volume": 1.0}, index=idx)
    reg = F.basic_regime(df, vol_bounds=(0.01, 0.05))
    assert set(reg["trend"].iloc[:14]) == {"na"}
    assert (reg["trend"].iloc[100:] == "up").all()
    assert (reg["vol"].iloc[100:] == "mid").all() and (reg["regime"].iloc[100:] == "up|mid").all()
    down = df.iloc[::-1].set_axis(idx)
    assert (F.basic_regime(down, vol_bounds=(0.01, 0.05))["trend"].iloc[100:] == "down").all()
    assert (F.basic_regime(df, vol_bounds=(0.03, 0.05))["vol"].iloc[100:] == "low").all()
    assert (F.basic_regime(df, vol_bounds=(0.001, 0.01))["vol"].iloc[100:] == "high").all()
    flat = df.assign(open=100.0, high=100.5, low=99.5, close=100.0)
    flat.iloc[::2, flat.columns.get_loc("close")] = 100.1                   # no direction
    assert (F.basic_regime(flat, vol_bounds=(0.001, 0.05))["trend"].iloc[100:] == "range").all()
    with pytest.raises(ValueError):
        F.basic_regime(df, vol_bounds=(0.05, 0.01))
    inputs = F.regime_inputs(df)
    assert list(inputs.columns) == ["ema_slope", "adx", "atr_pct"]
    np.testing.assert_allclose(reg["atr_pct"].to_numpy(), inputs["atr_pct"].to_numpy(), equal_nan=True)


def test_vol_bounds_are_fitted_on_the_given_bars_only():
    df = bars("2021-06-01", days=60, freq="1D", seed=2)
    lo, hi = F.fit_vol_bounds(df)
    v = F.atr_pct(df, 14).dropna()
    assert lo == pytest.approx(np.quantile(v, 1 / 3)) and hi == pytest.approx(np.quantile(v, 2 / 3)) and lo < hi
    labels = F.basic_regime(df, vol_bounds=(lo, hi))["vol"]
    counts = labels[labels != "na"].value_counts()
    assert abs(counts["low"] - counts["high"]) <= 2                # terciles of the same sample
    with pytest.raises(ValueError):
        F.fit_vol_bounds(df.iloc[:20])
    # the label of old bars does not move when bounds are passed in and later bars are added
    same(F.basic_regime(df.iloc[:40], vol_bounds=(lo, hi)), F.basic_regime(df, vol_bounds=(lo, hi)).iloc[:40])


# --------------------------------------------------------------------------- empty sources
# (independent review, 2026-12: the look-ahead gate cuts histories to a few bars, where no
# higher-timeframe bar has closed and no settlement / metrics row / daily close exists yet;
# the joins raised IndexError there and a causal rule could not be evaluated)

def _no_rows(tz="UTC", name=None):
    return pd.Series([], dtype="float64", index=pd.DatetimeIndex([], tz=tz), name=name)


def test_joins_give_nan_rows_with_their_normal_columns_while_the_source_is_empty():
    df = bars(days=2)
    first = df.iloc[:5]                                     # 25 minutes of 5m bars: no 1h bar has closed
    one = F.htf_feature(first, "1h", lambda h: h["close"])
    assert isinstance(one, pd.Series) and one.index.equals(first.index) and one.isna().all()
    two = F.htf_feature(first, "1h", lambda h: pd.DataFrame({"c": h["close"], "r": h["high"] - h["low"]}))
    assert list(two.columns) == ["c", "r"] and two.index.equals(first.index) and two.isna().all().all()
    assert F.htf_asof(_no_rows(), first.index, 60, 5).isna().all()
    joined = F.asof_join(_no_rows(name="x"), 1, first, 5)
    assert joined.name == "x" and joined.index.equals(first.index) and joined.isna().all()

    full = F.funding_asof(FUND, df.index, 5)
    none = F.funding_asof(FUND.iloc[:0], df.index, 5)
    assert list(none.columns) == list(full.columns) and none.index.equals(df.index)
    assert none.isna().all().all() and none.dtypes.to_dict() == full.dtypes.to_dict()

    feats, no_feats = F.oi_features(METRICS), F.oi_features(METRICS.iloc[:0])
    assert list(no_feats.columns) == list(feats.columns) and len(no_feats) == 0
    on_bars, on_bars_none = F.metrics_asof(feats, df.index, 5), F.metrics_asof(no_feats, df.index, 5)
    assert list(on_bars_none.columns) == list(on_bars.columns) and on_bars_none.isna().all().all()

    macro = pd.DataFrame({"close": [100.0, 101.0],
                          "available_at": pd.to_datetime(["2021-03-08 21:00", "2021-03-09 21:00"], utc=True)},
                         index=pd.DatetimeIndex(["2021-03-08", "2021-03-09"], tz="UTC", name="date"))
    known, unknown = F.macro_asof(macro, df.index, 5), F.macro_asof(macro.iloc[:0], df.index, 5)
    assert list(unknown.columns) == list(known.columns) == ["close", "date", "available_at"]
    assert unknown.isna().all().all() and unknown.dtypes.to_dict() == known.dtypes.to_dict()
    assert list(F.macro_asof(macro.iloc[:0], df.index, 5, columns=["close"]).columns) == ["close", "date", "available_at"]
    with pytest.raises(ValueError, match="available_at"):
        F.macro_asof(macro.iloc[:0].drop(columns=["available_at"]), df.index, 5)
    with pytest.raises(ValueError, match="timezone-aware"):
        F.macro_asof(macro.iloc[:0], df.index.tz_localize(None), 5)


def test_a_value_appears_when_its_source_row_becomes_known_and_earlier_rows_stay_nan():
    """Growing the source one row at a time: the bars before the first known row are NaN in
    every version (the empty-source answer is the prefix of the later answers)."""
    df = bars(days=2)                                       # 2021-03-08 00:00 .. 2021-03-09 23:55
    fund = funding_frame(start="2021-03-08 08:00", periods=4)
    with_rows = F.funding_asof(fund, df.index, 5, windows=(3,))
    without = F.funding_asof(fund.iloc[:0], df.index, 5, windows=(3,))
    first_seen = with_rows["funding_rate"].first_valid_index()
    assert first_seen == pd.Timestamp("2021-03-08 08:00", tz="UTC")       # the bar that CLOSES at 08:05, lag 1 minute
    before = df.index < first_seen
    same(with_rows[before], without[before])
    one_row = F.funding_asof(fund.iloc[:1], df.index, 5, windows=(3,))
    upto = df.index < pd.Timestamp("2021-03-08 16:00", tz="UTC")          # until the second settlement is known
    same(one_row[upto], with_rows[upto])
