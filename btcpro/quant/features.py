"""مكتبة السمات السببية لجولات البحث (تحليل فقط، لا تنفيذ أوامر).

Causal feature library for the research rounds. Every function follows ONE timing contract:

    The row of the bar that OPENS at t holds what is known when that bar CLOSES
    (t + bar length). A rule that reads row t may act at the open of the next bar, never
    earlier. No function reads a bar later than t.

The "available" line of each docstring states the availability time of that feature. Each one
is covered by a truncation-invariance test (tests/test_quant_features.py): the value at bar t
is identical when every later bar is removed from the input.

What is here
------------
order flow       taker_delta, taker_buy_share, cvd (daily-UTC anchor or rolling window)
volume           relative_volume (vs the previous n bars), relative_volume_tod (vs the same
                 time of day on previous days)
sessions         session_table, session_flags (US cash 09:30-16:00 America/New_York, London
                 08:00-16:30 Europe/London, Asia 09:00-15:00 Asia/Tokyo; DST through zoneinfo),
                 nyse_holidays, opening_range (first N minutes, visible only once complete)
daily anchors    daily_vwap (+ deviation bands), prior_day_levels, prior_day_volume_profile
volatility       realised_vol, atr_pct
derivatives      funding_asof, oi_features, metrics_asof (availability lags of
                 docs/DATA_QUALITY.md, joined with data.macro_asof / an as-of search, never an
                 index join)
timeframes       asof_join (any bar length onto any other), htf_asof (= ta.htf_asof),
                 htf_feature (build the higher timeframe from the strategy's own bars)
regime           regime_inputs, fit_vol_bounds (DEV only), basic_regime (protocol gate 5)

Things a user of this module must know (stated, not hidden)
-----------------------------------------------------------
* Bars come from ``btcpro.quant.data`` loaders: closed bars, UTC, indexed by OPEN time, holes
  are absent rows (never filled). Row-based windows (``rolling(n)``, ``shift``) therefore cross
  a hole silently; functions that would be wrong across a hole say what they do about it.
* The US holiday list is rule-based (``nyse_holidays``), not an official exchange calendar,
  and early closes (13:00 New York) are not modelled.
* The volume profile is an APPROXIMATION from bars: each bar's volume is spread uniformly over
  its low..high range (see ``volume_profile``). It is not a tick profile.
* Funding and futures metrics only exist from 2020-01 and 2020-09 (protocol amendment 1,
  item 7); the long/short ratio columns are mostly empty in 2022 (docs/DATA_QUALITY.md).
* An EMPTY source is not an error: a history cut before the first funding settlement, before
  the first futures-metrics row, before the first closed higher-timeframe bar or before the
  first available daily close gives all-NaN rows with the normal columns (``funding_asof``,
  ``oi_features``, ``metrics_asof``, ``asof_join``, ``htf_asof``, ``htf_feature``,
  ``macro_asof``). The look-ahead gate cuts histories that early, so a rule must treat NaN as
  "not known yet" (never as a signal).
* A feature is a measurement. None of this is evidence that a rule built on it makes money.
"""
from __future__ import annotations

import math
from datetime import date, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import data as _data
from . import ta

__all__ = [
    "bar_minutes_of", "taker_delta", "taker_buy_share", "cvd",
    "relative_volume", "relative_volume_tod",
    "SESSIONS", "nyse_holidays", "session_table", "session_flags", "opening_range",
    "daily_vwap", "prior_day_levels", "volume_profile", "prior_day_volume_profile",
    "realised_vol", "atr_pct",
    "funding_asof", "oi_features", "metrics_asof", "macro_asof",
    "asof_positions", "asof_join", "htf_asof", "htf_feature",
    "regime_inputs", "fit_vol_bounds", "basic_regime",
]

_NS_MIN = 60 * 10**9
_DAY = pd.Timedelta(days=1)


# --------------------------------------------------------------------------- helpers

def _index(obj) -> pd.DatetimeIndex:
    idx = obj.index if isinstance(obj, (pd.DataFrame, pd.Series)) else obj
    if not isinstance(idx, pd.DatetimeIndex):
        raise TypeError("a DatetimeIndex of UTC bar-open times is required")
    if idx.tz is None:
        raise ValueError("the index must be timezone-aware (UTC bar-open times)")
    return idx.tz_convert("UTC").as_unit("ns")


def bar_minutes_of(obj) -> int:
    """Bar length in minutes read from an index of bar-open times: the smallest step, and every
    step must be a multiple of it (holes are fine). ValueError when it cannot be told."""
    t = _index(obj).asi8
    d = np.diff(t)
    if d.size == 0:
        raise ValueError("cannot infer the bar length from fewer than two bars")
    if (d <= 0).any():
        raise ValueError("bar index must be strictly increasing")
    step = int(d.min())
    if step % _NS_MIN or np.any(d % step != 0):
        raise ValueError("bar spacing is irregular: pass bar_minutes explicitly")
    return step // _NS_MIN


def _bar_minutes(obj, bar_minutes: int | None) -> int:
    return bar_minutes_of(obj) if bar_minutes is None else int(bar_minutes)


def _day_key(idx: pd.DatetimeIndex) -> np.ndarray:
    return idx.floor("D").asi8


# --------------------------------------------------------------------------- order flow

def taker_delta(df: pd.DataFrame) -> pd.Series:
    """Aggressive buy volume minus aggressive sell volume of each bar, in BTC:
    ``2 * taker_buy_base - volume``.

    available: at the close of the bar (it is a kline column like volume).
    Needs the ``taker_buy_base`` and ``volume`` columns of ``data.load_klines``.
    """
    return (2.0 * df["taker_buy_base"] - df["volume"]).rename("taker_delta")


def taker_buy_share(df: pd.DataFrame) -> pd.Series:
    """Share of the bar's volume bought by takers: ``taker_buy_base / volume`` in [0, 1].
    NaN for a bar without volume (Binance filler bars during a trading halt).

    available: at the close of the bar.
    """
    vol = df["volume"].to_numpy(dtype="float64")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(vol > 0, df["taker_buy_base"].to_numpy(dtype="float64") / vol, np.nan)
    return pd.Series(out, index=df.index, name="taker_buy_share")


def cvd(df: pd.DataFrame, anchor: str = "day", window: int | None = None) -> pd.Series:
    """Cumulative volume delta PROXY from klines (the sum of ``taker_delta``).

    anchor="day"      resets at 00:00 UTC: sum of the deltas of this UTC day up to and including
                      the bar.
    anchor="rolling"  sum over the last ``window`` bars (NaN until ``window`` bars exist). Row
                      based: across a data hole the window spans more clock time.
    available: at the close of the bar.
    It is a proxy: a true CVD needs the trade tape; inside a bar the order of buys and sells is
    unknown.
    """
    delta = taker_delta(df)
    if anchor == "day":
        out = delta.groupby(_day_key(_index(df))).cumsum()
    elif anchor == "rolling":
        if window is None or int(window) < 1:
            raise ValueError("anchor='rolling' needs window >= 1")
        out = delta.rolling(int(window), min_periods=int(window)).sum()
    else:
        raise ValueError("anchor must be 'day' or 'rolling'")
    return out.rename(f"cvd_{anchor}" if anchor == "day" else f"cvd_{int(window)}")


# --------------------------------------------------------------------------- relative volume

def relative_volume(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Volume of the bar divided by the mean volume of the ``n`` bars BEFORE it (the bar itself
    is not in its own average). NaN until n earlier bars exist or when that mean is 0.

    available: at the close of the bar. Row based (see the module notes on holes).
    """
    vol = df["volume"]
    base = vol.shift(1).rolling(int(n), min_periods=int(n)).mean()
    return (vol / base.where(base > 0)).rename(f"rvol_{int(n)}")


def relative_volume_tod(df: pd.DataFrame, n_days: int = 20, min_days: int | None = None) -> pd.Series:
    """Volume of the bar divided by the mean volume of the same time-of-day slot (UTC) on the
    previous ``n_days`` days that have that slot. Removes the intraday volume seasonality.

    NaN until ``min_days`` (default: half of n_days, at least 3) earlier occurrences exist.
    "Previous days" are the previous occurrences of the slot: a day lost to an outage is skipped.
    available: at the close of the bar.
    """
    idx = _index(df)
    slot = (idx.asi8 - _day_key(idx)) // _NS_MIN
    need = max(3, int(n_days) // 2) if min_days is None else int(min_days)
    vol = df["volume"]
    base = vol.groupby(slot).transform(lambda s: s.shift(1).rolling(int(n_days), min_periods=need).mean())
    return (vol / base.where(base > 0)).rename(f"rvol_tod_{int(n_days)}")


# --------------------------------------------------------------------------- sessions

# name: (IANA zone, local open, local close, True = skip the rule-based NYSE holidays)
SESSIONS = {
    "us_cash": ("America/New_York", (9, 30), (16, 0), True),
    "london": ("Europe/London", (8, 0), (16, 30), False),
    "asia": ("Asia/Tokyo", (9, 0), (15, 0), False),
}


def _easter(year: int) -> date:
    """Gregorian Easter Sunday (anonymous algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = (h + l - 7 * m + 114) % 31 + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """n-th (1-based) given weekday of a month; n = -1 is the last one."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def nyse_holidays(first_year: int, last_year: int) -> set:
    """Full-day NYSE closures by RULE (not an official calendar): New Year's Day, Martin Luther
    King Jr. Day, Presidents' Day, Good Friday, Memorial Day, Juneteenth (from 2022),
    Independence Day, Labor Day, Thanksgiving, Christmas, with the exchange's weekend rule
    (Saturday -> the Friday before, Sunday -> the Monday after; a Saturday New Year's Day is not
    observed), plus the one-off closures of 2018-12-05 and 2025-01-09. Early closes are not
    modelled. Returns a set of ``datetime.date``.
    """
    out: set = set()

    def observed(d: date, saturday_to_friday: bool = True) -> None:
        if d.weekday() == 5:
            if saturday_to_friday:
                out.add(d - timedelta(days=1))
        elif d.weekday() == 6:
            out.add(d + timedelta(days=1))
        else:
            out.add(d)

    for y in range(int(first_year), int(last_year) + 1):
        observed(date(y, 1, 1), saturday_to_friday=False)
        out.add(_nth_weekday(y, 1, 0, 3))
        out.add(_nth_weekday(y, 2, 0, 3))
        out.add(_easter(y) - timedelta(days=2))
        out.add(_nth_weekday(y, 5, 0, -1))
        if y >= 2022:
            observed(date(y, 6, 19))
        observed(date(y, 7, 4))
        out.add(_nth_weekday(y, 9, 0, 1))
        out.add(_nth_weekday(y, 11, 3, 4))
        observed(date(y, 12, 25))
    for special in (date(2018, 12, 5), date(2025, 1, 9)):
        if first_year <= special.year <= last_year:
            out.add(special)
    return out


def session_table(session: str, start, end, *, skip_us_holidays: bool = True) -> pd.DataFrame:
    """Open and close instants (UTC) of every session day between two dates.

    Index = local session date; columns ``open_utc``, ``close_utc``. Weekends are skipped for
    all sessions; for "us_cash" the rule-based NYSE holidays are skipped too unless
    ``skip_us_holidays=False``. Local wall-clock times are converted with zoneinfo, so the UTC
    open moves by an hour with daylight saving time (New York 09:30 = 14:30 UTC in winter and
    13:30 UTC in summer).
    """
    if session not in SESSIONS:
        raise ValueError(f"unknown session {session!r}; valid: {', '.join(SESSIONS)}")
    zone, (oh, om), (ch, cm), has_holidays = SESSIONS[session]
    days = pd.date_range(pd.Timestamp(start).tz_localize(None).normalize() - _DAY,
                         pd.Timestamp(end).tz_localize(None).normalize() + _DAY, freq="D")
    days = days[days.dayofweek < 5]
    if has_holidays and skip_us_holidays and len(days):
        hol = nyse_holidays(days[0].year, days[-1].year)
        days = days[[d.date() not in hol for d in days]]
    tz = ZoneInfo(zone)
    open_utc = (days + pd.Timedelta(hours=oh, minutes=om)).tz_localize(tz).tz_convert("UTC").as_unit("ns")
    close_utc = (days + pd.Timedelta(hours=ch, minutes=cm)).tz_localize(tz).tz_convert("UTC").as_unit("ns")
    return pd.DataFrame({"open_utc": open_utc, "close_utc": close_utc}, index=days.rename("session_date"))


def _locate_sessions(idx: pd.DatetimeIndex, session: str, skip_us_holidays: bool):
    """For each bar: position of the latest session whose open is <= the bar open (-1 if none),
    the bar's offset from that open in ns, and whether the bar opens before that session's close."""
    if len(idx) == 0:
        table = session_table(session, "2000-01-03", "2000-01-03", skip_us_holidays=skip_us_holidays).iloc[:0]
        return table, np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=bool)
    table = session_table(session, idx[0], idx[-1], skip_us_holidays=skip_us_holidays)
    opens = pd.DatetimeIndex(table["open_utc"]).asi8
    closes = pd.DatetimeIndex(table["close_utc"]).asi8
    t = idx.asi8
    pos = np.searchsorted(opens, t, side="right") - 1
    take = np.clip(pos, 0, None)
    offset = t - opens[take]
    inside = (pos >= 0) & (t < closes[take])
    return table, pos, offset, inside


def session_flags(index, *, skip_us_holidays: bool = True) -> pd.DataFrame:
    """Session membership of each bar, from the calendar alone.

    Columns, for each session s in ("us_cash", "london", "asia"):
      ``in_<s>``         the bar OPENS inside the session: open <= bar open < close.
      ``<s>_minutes``    minutes from the session open to the bar open while inside, else NaN.
      ``<s>_first_bar``  the bar is the first one of that session day present in the index.
    A bar that straddles the open (the 13:00 UTC hourly bar on a 13:30 UTC open) is NOT flagged:
    use 5m / 15m / 30m bars for rules anchored to 09:30 New York.
    available: at the bar's OPEN (a calendar fact; it uses no price).
    """
    idx = _index(index)
    out = pd.DataFrame(index=index.index if isinstance(index, (pd.DataFrame, pd.Series)) else index)
    for name in SESSIONS:
        _, pos, offset, inside = _locate_sessions(idx, name, skip_us_holidays)
        out[f"in_{name}"] = inside
        out[f"{name}_minutes"] = np.where(inside, offset / _NS_MIN, np.nan)
        first = np.zeros(len(idx), dtype=bool)
        if len(idx):
            first = inside & np.concatenate(([True], (pos[1:] != pos[:-1]) | ~inside[:-1]))
        out[f"{name}_first_bar"] = first
    return out


def opening_range(df: pd.DataFrame, session: str = "us_cash", minutes: int = 60, *,
                  bar_minutes: int | None = None, skip_us_holidays: bool = True) -> pd.DataFrame:
    """High / low / open / close of the first ``minutes`` of each session day.

    Columns: ``or_high``, ``or_low``, ``or_open``, ``or_close``, ``or_ret`` (= close / open - 1).
    available: the row of the LAST bar of the range (the one that closes exactly when the range
    ends) is the first row that carries the values; every row before it is NaN, including the
    earlier bars of the range itself. The values then stay on the rows of that session until
    its close and are NaN outside the session.
    Strict by design:
      * the bars must fall on the session open and the range end (a 60-minute range from 09:30
        New York cannot be built from 1h bars: ValueError);
      * a range with a missing bar (data hole) gives NaN for that whole session day.
    """
    idx = _index(df)
    bm = _bar_minutes(df, bar_minutes)
    minutes = int(minutes)
    if minutes < bm or minutes % bm:
        raise ValueError(f"a {minutes}-minute range cannot be built from {bm}-minute bars")
    table, pos, offset, inside = _locate_sessions(idx, session, skip_us_holidays)
    opens = pd.DatetimeIndex(table["open_utc"]).asi8
    if len(opens) and np.any(opens % (bm * _NS_MIN) != 0):
        raise ValueError(f"the {session} open does not fall on a {bm}-minute bar boundary: use finer bars")
    in_range = inside & (offset < minutes * _NS_MIN)
    cols = ["or_high", "or_low", "or_open", "or_close", "or_ret"]
    out = pd.DataFrame(np.nan, index=df.index, columns=cols)
    if not in_range.any():
        return out
    part = pd.DataFrame({"sess": pos[in_range], "high": df["high"].to_numpy()[in_range],
                         "low": df["low"].to_numpy()[in_range], "open": df["open"].to_numpy()[in_range],
                         "close": df["close"].to_numpy()[in_range]})
    g = part.groupby("sess").agg(high=("high", "max"), low=("low", "min"), open=("open", "first"),
                                 close=("close", "last"), n=("high", "size"))
    g = g[g["n"] == minutes // bm]                      # complete ranges only
    ready = inside & (offset >= (minutes - bm) * _NS_MIN)
    rows = np.flatnonzero(ready)
    hit = g.reindex(pos[rows])
    out.iloc[rows, 0] = hit["high"].to_numpy()
    out.iloc[rows, 1] = hit["low"].to_numpy()
    out.iloc[rows, 2] = hit["open"].to_numpy()
    out.iloc[rows, 3] = hit["close"].to_numpy()
    out["or_ret"] = out["or_close"] / out["or_open"] - 1.0
    return out


# --------------------------------------------------------------------------- daily anchors

def daily_vwap(df: pd.DataFrame, band_mults=(1.0, 2.0)) -> pd.DataFrame:
    """VWAP anchored at 00:00 UTC with volume-weighted deviation bands.

    Columns: ``vwap`` (= ta.vwap: cumulative hlc3*volume / cumulative volume of the UTC day),
    ``vwap_std`` (volume-weighted standard deviation of hlc3 around the VWAP so far today),
    ``vwap_dev`` (close - vwap), ``vwap_z`` (vwap_dev / vwap_std; NaN while the std is 0) and
    ``vwap_up_<k>`` / ``vwap_dn_<k>`` for every multiplier k in ``band_mults``.
    available: at the close of the bar (it includes the bar's own price and volume).
    NaN while the day's cumulative volume is 0.
    """
    idx = _index(df)
    day = _day_key(idx)
    h, l, c = (df[k].to_numpy(dtype="float64") for k in ("high", "low", "close"))
    price = (h + l + c) / 3.0
    vol = df["volume"].to_numpy(dtype="float64")
    cv = pd.Series(vol).groupby(day).cumsum().to_numpy()
    pv = pd.Series(price * vol).groupby(day).cumsum().to_numpy()
    ppv = pd.Series(price * price * vol).groupby(day).cumsum().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap = np.where(cv > 0, pv / cv, np.nan)
        var = np.where(cv > 0, ppv / cv - vwap * vwap, np.nan)
    std = np.sqrt(np.clip(var, 0.0, None))
    out = pd.DataFrame({"vwap": vwap, "vwap_std": std, "vwap_dev": c - vwap}, index=df.index)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["vwap_z"] = np.where(std > 0, (c - vwap) / std, np.nan)
    for k in band_mults:
        out[f"vwap_up_{k:g}"] = vwap + k * std
        out[f"vwap_dn_{k:g}"] = vwap - k * std
    return out


def _daily_frame(df: pd.DataFrame) -> pd.DataFrame:
    """One row per UTC day present in df: open/high/low/close, first bar open time, bar count."""
    idx = _index(df)
    day = pd.DatetimeIndex(idx.floor("D"))
    g = pd.DataFrame({"day": day, "t": idx, "open": df["open"].to_numpy(), "high": df["high"].to_numpy(),
                      "low": df["low"].to_numpy(), "close": df["close"].to_numpy()}).groupby("day", sort=True)
    return g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                 first_bar=("t", "first"), n=("t", "size"))


def prior_day_levels(df: pd.DataFrame) -> pd.DataFrame:
    """Open / high / low / close of the PREVIOUS UTC calendar day, on every bar of the day.

    Columns: ``pd_open``, ``pd_high``, ``pd_low``, ``pd_close``, ``pd_range``.
    available: from the first bar of the day (the previous day closed at 00:00 UTC), constant
    through the day.
    NaN when the previous calendar day has no bars at all, or does not start at 00:00 UTC in
    this frame (the first, partial day of a frame is never used as a "previous day"). A previous
    day that lost bars to an outage is built from the bars that exist.
    """
    idx = _index(df)
    daily = _daily_frame(df)
    complete = daily["first_bar"] == daily.index            # the day starts at its own midnight
    daily = daily[complete.to_numpy()]
    prev = pd.DatetimeIndex(idx.floor("D")) - _DAY
    hit = daily.reindex(prev)
    out = pd.DataFrame({"pd_open": hit["open"].to_numpy(), "pd_high": hit["high"].to_numpy(),
                        "pd_low": hit["low"].to_numpy(), "pd_close": hit["close"].to_numpy()}, index=df.index)
    out["pd_range"] = out["pd_high"] - out["pd_low"]
    return out


def volume_profile(low, high, volume, bin_size: float, value_area: float = 0.70) -> tuple[float, float, float]:
    """(POC, value-area high, value-area low) of one period, approximated from bars.

    The approximation: prices are cut into bins of ``bin_size`` USD on the absolute grid
    (bin i = [i*bin_size, (i+1)*bin_size)); each bar's volume is spread UNIFORMLY over the bins
    its low..high range touches (the true distribution inside a bar is unknown). POC = centre of
    the bin with the most volume (the lowest such bin on a tie). The value area starts at the POC
    bin and repeatedly adds the neighbouring bin (above or below) with the larger volume (the
    upper one on a tie) until it holds at least ``value_area`` of the volume; VAH / VAL are the
    upper / lower edges of the bins included. (NaN, NaN, NaN) without volume.
    """
    low = np.asarray(low, dtype="float64")
    high = np.asarray(high, dtype="float64")
    volume = np.asarray(volume, dtype="float64")
    ok = np.isfinite(low) & np.isfinite(high) & np.isfinite(volume) & (volume > 0)
    if bin_size <= 0:
        raise ValueError("bin_size must be > 0")
    if not ok.any():
        return math.nan, math.nan, math.nan
    lo_bin = np.floor(low[ok] / bin_size).astype(np.int64)
    hi_bin = np.maximum(np.floor(high[ok] / bin_size).astype(np.int64), lo_bin)
    base = int(lo_bin.min())
    nb = int(hi_bin.max()) - base + 1
    diff = np.zeros(nb + 1)
    w = volume[ok] / (hi_bin - lo_bin + 1)
    np.add.at(diff, lo_bin - base, w)
    np.add.at(diff, hi_bin - base + 1, -w)
    prof = np.cumsum(diff)[:nb]
    total = float(prof.sum())
    poc = int(np.argmax(prof))
    a = b = poc
    acc = float(prof[poc])
    target = value_area * total
    while acc < target - 1e-12 * total and (a > 0 or b < nb - 1):
        up = prof[b + 1] if b < nb - 1 else -1.0
        dn = prof[a - 1] if a > 0 else -1.0
        if up >= dn:
            b += 1
            acc += float(up)
        else:
            a -= 1
            acc += float(dn)
    return (base + poc + 0.5) * bin_size, (base + b + 1) * bin_size, (base + a) * bin_size


def prior_day_volume_profile(df: pd.DataFrame, *, bin_bps: float = 5.0, value_area: float = 0.70) -> pd.DataFrame:
    """POC / value-area high / value-area low of the PREVIOUS UTC day, approximated from bars.

    Columns: ``pd_poc``, ``pd_vah``, ``pd_val``. The profile of a day is ``volume_profile`` of
    that day's bars with a bin of ``bin_bps`` basis points of the day's first open (rounded to
    the cent). Feed it 5m bars: the coarser the bars, the cruder the uniform-spread
    approximation (a 1h bar smears its volume over the whole hourly range).
    available: from the first bar of the day, constant through the day (same rule and the same
    NaN cases as ``prior_day_levels``).
    """
    idx = _index(df)
    day_ns = _day_key(idx)
    daily = _daily_frame(df)
    low, high, vol = (df[k].to_numpy(dtype="float64") for k in ("low", "high", "volume"))
    starts = np.flatnonzero(np.concatenate(([True], day_ns[1:] != day_ns[:-1]))) if len(idx) else np.array([], dtype=int)
    ends = np.concatenate((starts[1:], [len(idx)])) if len(idx) else starts
    rows = []
    for a, b, day in zip(starts, ends, daily.index):
        if daily.at[day, "first_bar"] != day:            # partial first day: never a "previous day"
            rows.append((math.nan, math.nan, math.nan))
            continue
        bin_size = max(round(float(daily.at[day, "open"]) * bin_bps * 1e-4, 2), 0.01)
        rows.append(volume_profile(low[a:b], high[a:b], vol[a:b], bin_size, value_area))
    prof = pd.DataFrame(rows, index=daily.index, columns=["pd_poc", "pd_vah", "pd_val"])
    hit = prof.reindex(pd.DatetimeIndex(idx.floor("D")) - _DAY)
    return pd.DataFrame(hit.to_numpy(), index=df.index, columns=["pd_poc", "pd_vah", "pd_val"])


# --------------------------------------------------------------------------- volatility

def realised_vol(df: pd.DataFrame, n: int, *, bar_minutes: int | None = None, annualise: bool = False) -> pd.Series:
    """Standard deviation (ddof=1) of the last ``n`` close-to-close log returns.

    A return that spans a data hole (the previous row is not the previous bar) is dropped, not
    used as a one-bar return; the value is NaN until at least 80 % of the n returns exist.
    annualise=True multiplies by sqrt(bars per 365 days).
    available: at the close of the bar.
    """
    idx = _index(df)
    bm = _bar_minutes(df, bar_minutes)
    c = df["close"].to_numpy(dtype="float64")
    r = np.full(len(c), np.nan)
    if len(c) > 1:
        step = np.diff(idx.asi8)
        r[1:] = np.where(step == bm * _NS_MIN, np.log(c[1:] / c[:-1]), np.nan)
    n = int(n)
    out = pd.Series(r, index=df.index).rolling(n, min_periods=max(2, math.ceil(0.8 * n))).std(ddof=1)
    if annualise:
        out = out * math.sqrt(365.0 * 1440.0 / bm)
    return out.rename(f"rv_{n}")


def atr_pct(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """ATR(n) (Wilder, ``ta.atr``) as a fraction of the close. available: at the close of the bar."""
    return (ta.atr(df, int(n)) / df["close"]).rename(f"atr_pct_{int(n)}")


# --------------------------------------------------------------------------- as-of joins

def asof_positions(src_index, src_minutes: int, bar_index, bar_minutes: int) -> np.ndarray:
    """For each target bar: position in ``src_index`` of the latest source row that is KNOWN when
    the target bar closes (source open + src_minutes <= bar open + bar_minutes), or -1 if none.
    The building block of ``asof_join``; use it directly to join non-numeric labels
    (``labels.to_numpy()[pos]`` where ``pos >= 0``). No spacing check: the caller vouches for
    the two bar lengths."""
    known_at = _index(src_index).asi8 + int(src_minutes) * _NS_MIN
    if np.any(np.diff(known_at) <= 0):
        raise ValueError("source index must be strictly increasing")
    decide_at = _index(bar_index).asi8 + int(bar_minutes) * _NS_MIN
    return np.searchsorted(known_at, decide_at, side="right") - 1


def asof_join(values, src_minutes: int, bar_index, bar_minutes: int, *,
              max_age_minutes: float | None = None, check_spacing: bool = True):
    """Bring a series (or frame) computed on bars of ``src_minutes`` onto bars of ``bar_minutes``
    WITHOUT lookahead, whichever of the two is the finer one.

    ``values`` is indexed by the OPEN time of its own closed bars: the row opened at T is known
    at T + src_minutes. The target bar opened at t is decided at t + bar_minutes and receives
    the latest row known by then (known time <= decision time); NaN before the first one.
    ``max_age_minutes``: also NaN when that latest row became known more than this many minutes
    before the decision time (a stale value carried across a hole in the source).
    For a coarser source (src_minutes a multiple of bar_minutes) this is exactly
    ``ta.htf_asof``, which is what is called. The declared bar lengths are checked against both
    indexes (``check_spacing=False`` only for an index that is sparse on purpose).
    An EMPTY source (no row exists yet, e.g. a history cut before the data starts) gives NaN on
    every target bar.
    """
    tgt = _index(bar_index)
    if isinstance(values, pd.DataFrame):
        cols = {c: asof_join(values[c], src_minutes, bar_index, bar_minutes, max_age_minutes=max_age_minutes,
                             check_spacing=check_spacing) for c in values.columns}
        return pd.DataFrame(cols, index=bar_index.index if isinstance(bar_index, (pd.DataFrame, pd.Series)) else bar_index)
    index = bar_index.index if isinstance(bar_index, (pd.DataFrame, pd.Series)) else bar_index
    if len(values) == 0:                                 # nothing is known yet: NaN rows, not an IndexError
        return pd.Series(np.full(len(tgt), np.nan), index=index, name=values.name)
    src = _index(values)
    src_minutes, bar_minutes = int(src_minutes), int(bar_minutes)
    known_at = src.asi8 + src_minutes * _NS_MIN
    decide_at = tgt.asi8 + bar_minutes * _NS_MIN
    if np.any(np.diff(known_at) <= 0):
        raise ValueError("source index must be strictly increasing")
    if src_minutes >= bar_minutes and src_minutes % bar_minutes == 0:
        out = ta.htf_asof(pd.Series(values.to_numpy(dtype="float64", na_value=np.nan), index=src, name=values.name),
                          tgt, src_minutes, bar_minutes, check_spacing=check_spacing).to_numpy()
        pos = np.searchsorted(known_at, decide_at, side="right") - 1
    else:
        if check_spacing:
            ta._check_bar_spacing(known_at, src_minutes, "source")
            ta._check_bar_spacing(decide_at, bar_minutes, "bar_index")
        pos = np.searchsorted(known_at, decide_at, side="right") - 1
        vals = values.to_numpy(dtype="float64", na_value=np.nan)
        out = np.where(pos >= 0, vals[np.clip(pos, 0, None)], np.nan)
    if max_age_minutes is not None and len(known_at):
        age = decide_at - known_at[np.clip(pos, 0, None)]
        out = np.where((pos >= 0) & (age <= max_age_minutes * _NS_MIN), out, np.nan)
    return pd.Series(out, index=index, name=values.name)


def htf_asof(htf: pd.Series, ltf_index, htf_minutes: int, ltf_minutes: int, *, check_spacing: bool = True) -> pd.Series:
    """``ta.htf_asof``: a higher-timeframe series onto lower-timeframe bars without lookahead
    (the value of the HTF bar opened at T is visible from the LTF bar that closes at or after
    T + htf_minutes). Re-exported here so that features have one import. Unlike the function of
    ``ta`` it accepts an EMPTY higher-timeframe series (no bar of it has closed yet) and returns
    NaN on every bar."""
    if len(htf) == 0:
        return pd.Series(np.full(len(ltf_index), np.nan), index=ltf_index, name=getattr(htf, "name", None))
    return ta.htf_asof(htf, ltf_index, htf_minutes, ltf_minutes, check_spacing=check_spacing)


def htf_feature(df: pd.DataFrame, tf: str, func, *, bar_minutes: int | None = None):
    """Compute ``func`` on a higher timeframe BUILT FROM ``df`` and bring it back onto df's bars.

    ``df`` are the strategy's own closed bars; they are resampled to ``tf`` with
    ``data.resample_ohlcv`` (an incomplete last higher-timeframe bar is never emitted),
    ``func(htf_bars)`` must return a Series or DataFrame on the higher-timeframe index, and the
    result is joined with ``ta.htf_asof``. Because the higher timeframe is derived from ``df``
    itself, ``engine.verify_no_lookahead`` (which truncates ``df``) also truncates it.
    available: the value of a higher-timeframe bar appears on the df bar that closes when it
    closes. While no higher-timeframe bar has closed yet (a very short history), ``func``
    receives an EMPTY frame with the bar columns and the result is NaN on every bar.
    """
    bm = _bar_minutes(df, bar_minutes)
    tf = _data.canon_tf(tf)
    hm = _data.TF_MINUTES[tf]
    htf = _data.resample_ohlcv(df, tf, src_minutes=bm)
    val = func(htf)
    if isinstance(val, pd.DataFrame):
        return pd.DataFrame({c: htf_asof(val[c], df.index, hm, bm) for c in val.columns}, index=df.index)
    return htf_asof(val, df.index, hm, bm)


# --------------------------------------------------------------------------- derivatives

def macro_asof(macro: pd.DataFrame, bar_index, bar_minutes: int, columns=None) -> pd.DataFrame:
    """``data.macro_asof`` that also accepts an EMPTY source.

    The join is the one of ``data.macro_asof`` (latest row whose ``available_at`` is <= the
    bar's close; ``date`` and ``available_at`` are returned for checking). When ``macro`` has no
    row (a history cut before the first available one) the result has the same columns and NaN /
    NaT on every bar, instead of the IndexError of the data-layer function.
    available: at the close of the bar.
    """
    idx = pd.DatetimeIndex(bar_index.index if isinstance(bar_index, (pd.DataFrame, pd.Series)) else bar_index)
    if len(macro):
        return _data.macro_asof(macro, idx, int(bar_minutes), columns=columns)
    if "available_at" not in macro.columns:
        raise ValueError("macro frame needs an 'available_at' column (use load_macro)")
    if idx.tz is None:
        raise ValueError("bar_index must be timezone-aware (UTC bar-open times)")
    cols = [c for c in macro.columns if c != "available_at"] if columns is None else list(columns)
    out = pd.DataFrame({c: np.full(len(idx), np.nan) for c in cols}, index=idx)
    nat = pd.DatetimeIndex(np.full(len(idx), "NaT", dtype="datetime64[ns]"), tz="UTC")
    out["date"] = nat
    out["available_at"] = nat
    return out


def funding_asof(funding: pd.DataFrame, bar_index, bar_minutes: int, *, windows=(3, 9, 21),
                 publish_lag_minutes: int = 1) -> pd.DataFrame:
    """Funding-rate features of USD-M BTCUSDT perpetuals joined to bars without lookahead.

    ``funding`` is the frame of ``data.load_funding`` (index = settlement time T, column
    ``funding_rate`` per 8h). The settlement of T is treated as known at
    T + ``publish_lag_minutes`` (default 1 minute: Binance stamps the calculation up to 47 ms
    AFTER the hour, docs/DATA_QUALITY.md section 7, so a bar that closes exactly at T must not
    see it). The join itself is ``data.macro_asof`` (latest row known at or before the bar's
    close), never an index join.

    Columns: ``funding_rate`` (last settled rate), ``funding_mean_<k>`` for each k in
    ``windows`` (mean of the last k settlements; 3 = one day, 9 = three days, 21 = a week; NaN
    until k settlements exist), ``funding_time`` (the settlement used), ``funding_age_hours``
    (bar close minus that settlement).
    available: at the close of the bar. NaN before the first known settlement; funding only
    exists from 2020-01-01. An empty ``funding`` frame gives all-NaN rows with the same columns.
    """
    f = funding.sort_index()
    frame = pd.DataFrame({"funding_rate": f["funding_rate"].to_numpy(dtype="float64")}, index=f.index)
    for k in windows:
        frame[f"funding_mean_{int(k)}"] = frame["funding_rate"].rolling(int(k), min_periods=int(k)).mean()
    frame["available_at"] = _index(f) + pd.Timedelta(minutes=int(publish_lag_minutes))
    out = macro_asof(frame, bar_index if isinstance(bar_index, pd.DatetimeIndex) else bar_index.index,
                     int(bar_minutes))
    close = _index(out) + pd.Timedelta(minutes=int(bar_minutes))
    out = out.rename(columns={"date": "funding_time"}).drop(columns=["available_at"])
    age = (close - pd.DatetimeIndex(out["funding_time"])) / pd.Timedelta(hours=1)
    out["funding_age_hours"] = np.asarray(age, dtype="float64")
    return out


def _require_aligned_metrics(metrics: pd.DataFrame) -> None:
    if metrics.index.name != "open_time":
        raise ValueError("metrics must be loaded with data.load_metrics(..., align_to_bar_open=True): the row "
                         "stamped T summarises [T-5m, T) and only that alignment makes it a closed 5m bar")


def oi_features(metrics: pd.DataFrame, *, change_hours=(1, 4, 24), z_window_days: int = 30) -> pd.DataFrame:
    """Open-interest and long/short features on the 5-minute grid of the metrics themselves.

    ``metrics`` = ``data.load_metrics(split, align_to_bar_open=True)`` (rows are closed 5m bars).
    Columns: ``oi``, ``oi_value``; ``oi_chg_<h>h`` = oi / oi(h hours earlier) - 1, looked up by
    TIME (a missing row h hours back gives NaN; it is not replaced by a neighbour);
    ``oi_chg_<H>h_z`` for the longest horizon H = z-score of that change against its own
    previous ``z_window_days`` days (time window, at least half of it present, the current value
    excluded); and the ratio columns ``top_ls_accounts``, ``top_ls_positions``,
    ``global_ls_accounts``, ``taker_ls_vol`` passed through unchanged (mostly NaN in 2022).
    available: each row at the close of its own 5m bar (open_time + 5 minutes). Bring it onto
    other bars ONLY with ``metrics_asof``. Futures metrics exist from 2020-09-01; an empty frame
    gives the same columns with zero rows.
    """
    _require_aligned_metrics(metrics)
    idx = _index(metrics)
    out = pd.DataFrame(index=metrics.index)
    if len(idx) == 0:
        # no row yet (a history cut before 2020-09): the normal columns with zero rows, so that
        # metrics_asof gives NaN rows instead of a frame without columns
        names = ["oi"] + (["oi_value"] if "oi_value" in metrics.columns else [])
        names += [f"oi_chg_{h:g}h" for h in change_hours]
        names += [f"oi_chg_{h:g}h_z" for h in list(change_hours)[-1:]]
        names += [c for c in ("top_ls_accounts", "top_ls_positions", "global_ls_accounts", "taker_ls_vol")
                  if c in metrics.columns]
        for c in names:
            out[c] = np.empty(0, dtype="float64")
        return out
    grid = pd.date_range(idx[0], idx[-1], freq="5min")
    oi = pd.Series(metrics["oi"].to_numpy(dtype="float64"), index=idx).reindex(grid)
    out["oi"] = metrics["oi"].to_numpy(dtype="float64")
    if "oi_value" in metrics.columns:
        out["oi_value"] = metrics["oi_value"].to_numpy(dtype="float64")
    last = None
    for h in change_hours:
        chg = oi / oi.shift(int(round(h * 12))) - 1.0
        out[f"oi_chg_{h:g}h"] = chg.reindex(idx).to_numpy()
        last = (h, chg)
    if last is not None:
        h, chg = last
        w = int(z_window_days) * 288
        prev = chg.shift(1)
        mean = prev.rolling(w, min_periods=w // 2).mean()
        std = prev.rolling(w, min_periods=w // 2).std(ddof=1)
        out[f"oi_chg_{h:g}h_z"] = ((chg - mean) / std.where(std > 0)).reindex(idx).to_numpy()
    for c in ("top_ls_accounts", "top_ls_positions", "global_ls_accounts", "taker_ls_vol"):
        if c in metrics.columns:
            out[c] = metrics[c].to_numpy(dtype="float64")
    return out


def metrics_asof(metrics: pd.DataFrame, bar_index, bar_minutes: int, *, columns=None,
                 max_age_minutes: float = 30.0) -> pd.DataFrame:
    """Futures metrics (or ``oi_features`` of them) joined to bars with the availability lag of
    docs/DATA_QUALITY.md section 8.

    ``metrics`` must be indexed like 5m bars (``load_metrics(..., align_to_bar_open=True)``): the
    row with open_time T' is known at T' + 5 minutes. The bar opened at t (decided at
    t + bar_minutes) receives the latest row with T' + 5m <= t + bar_minutes; when that row is
    older than ``max_age_minutes`` at the decision time the result is NaN (the source has holes:
    631 rows are missing in DEV+VAL, the longest run is 125). Implemented with ``asof_join``.
    available: at the close of the bar. Bars before the first row (and every bar when
    ``metrics`` is empty) get NaN.
    """
    _require_aligned_metrics(metrics)
    cols = [c for c in metrics.columns] if columns is None else list(columns)
    return asof_join(metrics[cols], 5, bar_index, int(bar_minutes), max_age_minutes=max_age_minutes,
                     check_spacing=False if len(metrics) < 2 else True)


# --------------------------------------------------------------------------- regime (gate 5)

def regime_inputs(df: pd.DataFrame, *, ema_len: int = 50, slope_len: int = 5, adx_len: int = 14,
                  atr_len: int = 14) -> pd.DataFrame:
    """The three numbers ``basic_regime`` labels from: ``ema_slope`` (EMA(ema_len) now divided by
    its value ``slope_len`` bars ago, minus 1), ``adx`` (ta.adx with both lengths = adx_len) and
    ``atr_pct`` (ATR(atr_len) / close). available: at the close of the bar."""
    e = ta.ema(df["close"], int(ema_len))
    out = pd.DataFrame(index=df.index)
    out["ema_slope"] = e / e.shift(int(slope_len)) - 1.0
    out["adx"] = ta.adx(df, int(adx_len), int(adx_len))
    out["atr_pct"] = atr_pct(df, int(atr_len)).to_numpy()
    return out


def fit_vol_bounds(df_dev: pd.DataFrame, *, atr_len: int = 14, quantiles=(1.0 / 3.0, 2.0 / 3.0)) -> tuple[float, float]:
    """Tercile bounds of ATR(atr_len)/close. Call it on DEV bars ONLY and pass the result to
    ``basic_regime`` for every split: bounds fitted on the evaluated data would let the regime
    label look at the future of that data (docs/FORENSICS.md, note 19)."""
    v = atr_pct(df_dev, int(atr_len)).dropna()
    if len(v) < 30:
        raise ValueError("too few bars to fit volatility bounds")
    lo, hi = np.quantile(v.to_numpy(), list(quantiles))
    return float(lo), float(hi)


def basic_regime(df: pd.DataFrame, *, vol_bounds: tuple[float, float], ema_len: int = 50, slope_len: int = 5,
                 adx_len: int = 14, adx_min: float = 20.0, atr_len: int = 14) -> pd.DataFrame:
    """A deliberately simple, pre-specified market-regime label for protocol gate 5.

    trend   "up"    EMA(ema_len) is rising (ema_slope > 0) and ADX(adx_len) >= adx_min
            "down"  it is falling and ADX >= adx_min
            "range" otherwise;  "na" while an input is still warming up
    vol     "low" / "mid" / "high": ATR(atr_len)/close against ``vol_bounds`` = (lower, upper)
            tercile bounds FITTED ON DEV ONLY (``fit_vol_bounds``) and passed in explicitly
            (low: <= lower, high: > upper); "na" while warming up
    regime  "<trend>|<vol>"
    plus the inputs (``ema_slope``, ``adx``, ``atr_pct``).
    available: at the close of the bar. The harness labels on DAILY bars and brings the label
    of the last closed day onto a trade's signal bar. The thresholds are not tuned: changing
    them after seeing a result is a new trial.
    """
    lo, hi = (float(v) for v in vol_bounds)
    if not (lo <= hi):
        raise ValueError("vol_bounds must be (lower, upper) with lower <= upper")
    x = regime_inputs(df, ema_len=ema_len, slope_len=slope_len, adx_len=adx_len, atr_len=atr_len)
    slope, adx_v, vol = (x[k].to_numpy(dtype="float64") for k in ("ema_slope", "adx", "atr_pct"))
    known = np.isfinite(slope) & np.isfinite(adx_v)
    trend = np.full(len(df), "range", dtype=object)
    trend[known & (slope > 0) & (adx_v >= adx_min)] = "up"
    trend[known & (slope < 0) & (adx_v >= adx_min)] = "down"
    trend[~known] = "na"
    volr = np.full(len(df), "mid", dtype=object)
    volr[vol <= lo] = "low"
    volr[vol > hi] = "high"
    volr[~np.isfinite(vol)] = "na"
    out = pd.DataFrame({"trend": trend, "vol": volr}, index=df.index)
    out["regime"] = out["trend"].astype(str) + "|" + out["vol"].astype(str)
    out["ema_slope"], out["adx"], out["atr_pct"] = slope, adx_v, vol
    return out
