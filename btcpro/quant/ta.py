"""مؤشرات فنية بدلالات TradingView Pine v6 (تحليل فقط، لا تنفيذ أوامر).

Technical indicators that reproduce the *built-in* Pine v6 `ta.*` functions so that a
Python backtest can be reconciled bar by bar with a TradingView strategy.

Conventions
-----------
* Input: ``pd.Series`` (any index) or array-like. Output has the same type/index as the input
  (functions that take a frame return Series on ``df.index``).
* Bars are CLOSED bars indexed by open time. Value ``[i]`` uses bars ``<= i`` only (causal).
* Warm-up is ``NaN`` (Pine ``na``), exactly where Pine returns ``na``:

  ==================  =====================================================
  function            first non-NaN index (0-based, input without NaN)
  ==================  =====================================================
  sma/ema/rma/stdev   n-1
  highest/lowest      n-1
  atr(n)              n-1   (TR of bar 0 = high-low, i.e. ``ta.tr(true)``)
  rsi(n)              n     (change is na on bar 0)
  dmi: +DI/-DI        di_len (``ta.tr`` is na on bar 0)
  dmi: ADX            di_len + adx_len - 1
  bb(n)               n-1
  ==================  =====================================================

* Leading NaNs in a source (e.g. chaining ``rma(dx)``) shift the warm-up: the calculation
  starts at the first non-NaN value, as in Pine.

Where exact Pine parity is NOT certain (documented honestly)
------------------------------------------------------------
1. **Verification status.** These functions follow the reference pseudo-code published in the
   Pine v6 manual and the observed warm-up behaviour of the built-ins. They were checked
   against independent straightforward implementations (tests/test_quant_ta.py). They were NOT
   compared value by value with live TradingView output. Indirect evidence only: with these
   indicators (ema, rsi, atr, dmi/adx, sma, bb, highest/lowest, crossover) the engine
   reproduces the five Phase-2 TradingView backtests in aggregate (net profit within 0.1
   percentage point, see ``BTConfig.tv_phase2``). vwap and wma have no such evidence; htf_asof
   was checked against a brute-force definition built from raw 5m bars (56,879 rows, max
   difference 0.0: research/review/lookahead/04_data_layer.py), not against TradingView.
2. **ta.ema seed.** The manual's pseudo-code seeds with the first source value, but the
   built-in returns ``na`` for the first n-1 bars and starts from the SMA of the first n values.
   We implement the built-in (``seed="sma"``); ``seed="first"`` gives the pseudo-code variant.
   The two differ by a factor (1-alpha)^k after k bars: irrelevant after a few hundred bars,
   visible at the very start of a chart. TradingView computes from the first bar of the
   *loaded* history, so a Python run that starts at a different bar differs by the same decay.
3. **NaN inside a series (not at the start).** Pine says "na values are ignored" without a
   precise definition. Here: sma/stdev/highest/lowest return NaN while the window contains a
   NaN; ema/rma skip the NaN bar (output NaN there, state carried) and their SMA seed is taken
   over the first n non-NaN values. Whether the built-in returns that or na in this case was
   NOT checked on TradingView. Binance klines contain no interior NaN (a missing bar is an
   absent row), so this never triggers on the price data; the futures metrics do contain
   tens of thousands of NaN cells (docs/DATA_QUALITY.md), so it matters for features on them.
4. **highest/lowest warm-up.** We return NaN until n bars exist. If Pine returns a partial-window
   value there, only the first n-1 bars of the loaded history differ.
5. **ta.stdev** uses the population formula (divide by n) around the SMA, like Pine's default
   ``biased=true``. Pine additionally snaps sums smaller than 1e-10 to zero; not reproduced
   (effect below 1e-10).
6. **ta.rsi edge cases** follow the built-in: avg loss == 0 -> 100, else avg gain == 0 -> 0.
7. **ta.dmi** divides by the smoothed true range; a zero denominator yields NaN/inf which
   ``fixnan`` (applied as in Pine) only repairs for NaN.
8. **ta.vwap** is anchored to the UTC day (session of BINANCE:BTCUSDT) with source hlc3.
   Bars with zero cumulative volume give NaN.
9. **Bar set.** Parity also needs the same bars: TradingView and Binance archives can differ on
   a few bars (see docs/DATA_QUALITY.md). That is a data question, not an indicator question.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "sma", "ema", "rma", "wma", "stdev", "change", "tr", "atr", "rsi", "dmi", "adx", "bb",
    "highest", "lowest", "crossover", "crossunder", "cross", "vwap", "fixnan", "nz", "shift",
    "htf_asof",
]


# --------------------------------------------------------------------------- helpers

def _arr(x) -> np.ndarray:
    """float64 copy-free view where possible."""
    if isinstance(x, (pd.Series, pd.Index)):
        return x.to_numpy(dtype="float64", na_value=np.nan)
    return np.asarray(x, dtype="float64")


def _wrap(values: np.ndarray, like, name: str | None = None):
    """Give the result the container type of the input."""
    if isinstance(like, pd.Series):
        return pd.Series(values, index=like.index, name=name)
    if isinstance(like, pd.DataFrame):
        return pd.Series(values, index=like.index, name=name)
    return values


def _check_len(n: int) -> int:
    if int(n) != n or n < 1:
        raise ValueError(f"length must be a positive integer, got {n!r}")
    return int(n)


def _first_valid(a: np.ndarray) -> int:
    """Index of the first non-NaN value, or len(a) if there is none."""
    ok = np.flatnonzero(~np.isnan(a))
    return int(ok[0]) if ok.size else a.size


def _hlc(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return _arr(df["high"]), _arr(df["low"]), _arr(df["close"])


def shift(src, k: int = 1):
    """Pine history operator ``src[k]``: the value k bars ago (NaN for the first k bars)."""
    a = _arr(src)
    out = np.full(a.shape, np.nan)
    if k < 0:
        raise ValueError("negative shift would read the future")
    if k == 0:
        out[:] = a
    elif k < a.size:
        out[k:] = a[:-k]
    return _wrap(out, src)


def nz(src, replacement: float = 0.0):
    """Pine ``nz``: replace NaN by ``replacement``."""
    a = _arr(src)
    return _wrap(np.where(np.isnan(a), replacement, a), src)


def fixnan(src):
    """Pine ``fixnan``: replace NaN by the previous non-NaN value (leading NaNs stay)."""
    a = _arr(src)
    idx = np.where(~np.isnan(a), np.arange(a.size), -1)
    np.maximum.accumulate(idx, out=idx)
    out = np.where(idx >= 0, a[np.clip(idx, 0, None)], np.nan)
    return _wrap(out, src)


def change(src, n: int = 1):
    """Pine ``ta.change``: ``src - src[n]``."""
    a = _arr(src)
    return _wrap(a - _arr(shift(a, _check_len(n))), src)


# --------------------------------------------------------------------------- moving averages

def sma(src, n: int):
    """Pine ``ta.sma``: arithmetic mean of the last n values; NaN until n values exist."""
    n = _check_len(n)
    a = _arr(src)
    out = pd.Series(a).rolling(n, min_periods=n).mean().to_numpy()
    return _wrap(out, src)


def _recursive(a: np.ndarray, n: int, alpha: float, seed: str) -> np.ndarray:
    """y[t] = alpha*x[t] + (1-alpha)*y[t-1], started at the first non-NaN value.

    seed="sma": y is NaN until n non-NaN values exist, then y = their SMA (Pine built-ins).
        Without a NaN inside the first window this is "NaN for n-1 bars, then the SMA of the
        first n values". With one (x = [10, 11, na, 13, ...], n = 3) the seed is the SMA of the
        first n NON-NaN values and appears on the bar that brings the n-th of them (11.33 on
        bar 3). Before the 2026-12 review the code silently fell back to a first-value seed
        there (13.0), the convention TradingView's own totals reject.
    seed="first": y starts at the first value (Pine manual pseudo-code for ema).
    """
    out = np.full(a.shape, np.nan)
    if seed == "first":
        f = _first_valid(a)
        start, first_value = f, (a[f] if f < a.size else np.nan)
    elif seed == "sma":
        valid = np.flatnonzero(~np.isnan(a))
        if valid.size < n:
            return out
        start = int(valid[n - 1])                      # the bar that brings the n-th non-NaN value
        first_value = a[valid[:n]].mean()
    else:
        raise ValueError("seed must be 'sma' or 'first'")
    if start >= a.size:
        return out
    z = a[start:].copy()
    z[0] = first_value
    # ignore_na=True: an interior NaN does not change the weights (state is carried);
    # the output on that bar is set back to NaN below.
    y = pd.Series(z).ewm(alpha=alpha, adjust=False, ignore_na=True).mean().to_numpy()
    out[start:] = np.where(np.isnan(z), np.nan, y)
    return out


def ema(src, n: int, seed: str = "sma"):
    """Pine ``ta.ema``: alpha = 2/(n+1), seeded with the SMA of the first n values."""
    n = _check_len(n)
    return _wrap(_recursive(_arr(src), n, 2.0 / (n + 1.0), seed), src)


def rma(src, n: int, seed: str = "sma"):
    """Pine ``ta.rma`` (Wilder): alpha = 1/n, seeded with the SMA of the first n values."""
    n = _check_len(n)
    return _wrap(_recursive(_arr(src), n, 1.0 / n, seed), src)


def wma(src, n: int):
    """Pine ``ta.wma``: linearly weighted mean, weight n for the newest bar down to 1."""
    n = _check_len(n)
    a = _arr(src)
    out = np.full(a.shape, np.nan)
    if a.size >= n:
        w = np.arange(1, n + 1, dtype="float64")
        win = np.lib.stride_tricks.sliding_window_view(a, n)
        out[n - 1:] = win @ w / w.sum()
    return _wrap(out, src)


def stdev(src, n: int, biased: bool = True):
    """Pine ``ta.stdev``: standard deviation of the last n values around their SMA.

    biased=True (Pine default) divides by n (population); False divides by n-1.
    Computed from the deviations directly (as Pine does), not from E[x^2]-E[x]^2.
    """
    n = _check_len(n)
    a = _arr(src)
    out = np.full(a.shape, np.nan)
    if a.size < n:
        return _wrap(out, src)
    if not biased and n < 2:
        return _wrap(out, src)
    win = np.lib.stride_tricks.sliding_window_view(a, n)
    rows = max(1, 2_000_000 // n)                      # bound the temporary to ~16 MB
    denom = n if biased else n - 1
    for lo in range(0, win.shape[0], rows):
        w = win[lo:lo + rows]
        dev = w - w.mean(axis=1, keepdims=True)
        out[n - 1 + lo:n - 1 + lo + w.shape[0]] = np.sqrt((dev * dev).sum(axis=1) / denom)
    return _wrap(out, src)


def highest(src, n: int):
    """Pine ``ta.highest``: maximum of the last n values (current bar included)."""
    n = _check_len(n)
    out = pd.Series(_arr(src)).rolling(n, min_periods=n).max().to_numpy()
    return _wrap(out, src)


def lowest(src, n: int):
    """Pine ``ta.lowest``: minimum of the last n values (current bar included)."""
    n = _check_len(n)
    out = pd.Series(_arr(src)).rolling(n, min_periods=n).min().to_numpy()
    return _wrap(out, src)


# --------------------------------------------------------------------------- volatility / momentum

def tr(df: pd.DataFrame, handle_na: bool = False):
    """Pine ``ta.tr(handle_na)``: max(high-low, |high-close[1]|, |low-close[1]|).

    On the first bar close[1] is na: the result is NaN (``ta.tr``, used by ta.dmi) or
    high-low when handle_na=True (``ta.tr(true)``, used by ta.atr).
    """
    h, l, c = _hlc(df)
    pc = _arr(shift(c, 1))
    out = np.maximum(np.maximum(h - l, np.abs(h - pc)), np.abs(l - pc))   # NaN where pc is NaN
    if handle_na:
        out = np.where(np.isnan(pc), h - l, out)
    return _wrap(out, df, "tr")


def atr(df: pd.DataFrame, n: int = 14):
    """Pine ``ta.atr``: ``ta.rma(ta.tr(true), n)``."""
    return _wrap(_arr(rma(_arr(tr(df, handle_na=True)), n)), df, f"atr{n}")


def rsi(src, n: int = 14):
    """Pine ``ta.rsi``: 100 - 100/(1 + rma(gain)/rma(loss)); first value at index n."""
    n = _check_len(n)
    a = _arr(src)
    d = a - _arr(shift(a, 1))                          # NaN on the first bar, as in Pine
    up = _recursive(np.where(np.isnan(d), np.nan, np.maximum(d, 0.0)), n, 1.0 / n, "sma")
    dn = _recursive(np.where(np.isnan(d), np.nan, np.maximum(-d, 0.0)), n, 1.0 / n, "sma")
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100.0 - 100.0 / (1.0 + up / dn)
    out = np.where(dn == 0.0, 100.0, np.where(up == 0.0, 0.0, out))
    out = np.where(np.isnan(up) | np.isnan(dn), np.nan, out)
    return _wrap(out, src)


def dmi(df: pd.DataFrame, di_len: int = 14, adx_len: int = 14):
    """Pine ``ta.dmi(diLength, adxSmoothing)`` -> (plus_di, minus_di, adx).

    up = change(high); down = -change(low)
    +DM = up if (up > down and up > 0) else 0;  -DM = down if (down > up and down > 0) else 0
    +DI = fixnan(100 * rma(+DM) / rma(tr));     -DI likewise
    ADX = 100 * rma(|+DI - -DI| / (sum == 0 ? 1 : sum), adx_len)
    """
    di_len, adx_len = _check_len(di_len), _check_len(adx_len)
    h, l, _ = _hlc(df)
    up = h - _arr(shift(h, 1))
    down = -(l - _arr(shift(l, 1)))
    plus_dm = np.where(np.isnan(up), np.nan, np.where((up > down) & (up > 0), up, 0.0))
    minus_dm = np.where(np.isnan(down), np.nan, np.where((down > up) & (down > 0), down, 0.0))
    trur = _recursive(_arr(tr(df, handle_na=False)), di_len, 1.0 / di_len, "sma")
    with np.errstate(divide="ignore", invalid="ignore"):
        plus = _arr(fixnan(100.0 * _recursive(plus_dm, di_len, 1.0 / di_len, "sma") / trur))
        minus = _arr(fixnan(100.0 * _recursive(minus_dm, di_len, 1.0 / di_len, "sma") / trur))
        total = plus + minus
        dx = np.abs(plus - minus) / np.where(total == 0.0, 1.0, total)
    adx_v = 100.0 * _recursive(dx, adx_len, 1.0 / adx_len, "sma")
    return (_wrap(plus, df, "plus_di"), _wrap(minus, df, "minus_di"), _wrap(adx_v, df, "adx"))


def adx(df: pd.DataFrame, di_len: int = 14, adx_len: int = 14):
    """ADX line of ``dmi`` (Pine ``[_, _, adx] = ta.dmi(di_len, adx_len)``)."""
    return dmi(df, di_len, adx_len)[2]


def bb(src, n: int = 20, mult: float = 2.0):
    """Pine ``ta.bb`` -> (basis, upper, lower) with basis = sma and population stdev."""
    basis = _arr(sma(src, n))
    dev = mult * _arr(stdev(src, n, biased=True))
    return _wrap(basis, src), _wrap(basis + dev, src), _wrap(basis - dev, src)


# --------------------------------------------------------------------------- crosses

def _pair(a, b) -> tuple[np.ndarray, np.ndarray, object]:
    like = a if isinstance(a, pd.Series) else (b if isinstance(b, pd.Series) else a)
    x, y = _arr(a), _arr(b)
    if x.ndim == 0:
        x = np.full(y.shape, float(x))
    if y.ndim == 0:
        y = np.full(x.shape, float(y))
    if x.shape != y.shape:
        raise ValueError("series must have the same length")
    return x, y, like


def _bool_wrap(values: np.ndarray, like):
    return pd.Series(values, index=like.index) if isinstance(like, pd.Series) else values


def crossover(a, b):
    """Pine ``ta.crossover``: a > b now and a[1] <= b[1]. NaN on either side -> False."""
    x, y, like = _pair(a, b)
    px, py = _arr(shift(x, 1)), _arr(shift(y, 1))
    with np.errstate(invalid="ignore"):
        return _bool_wrap((x > y) & (px <= py), like)


def crossunder(a, b):
    """Pine ``ta.crossunder``: a < b now and a[1] >= b[1]. NaN on either side -> False."""
    x, y, like = _pair(a, b)
    px, py = _arr(shift(x, 1)), _arr(shift(y, 1))
    with np.errstate(invalid="ignore"):
        return _bool_wrap((x < y) & (px >= py), like)


def cross(a, b):
    """Pine ``ta.cross``: crossover or crossunder."""
    x, y, like = _pair(a, b)
    return _bool_wrap(np.asarray(crossover(x, y)) | np.asarray(crossunder(x, y)), like)


# --------------------------------------------------------------------------- vwap / multi-timeframe

def vwap(df: pd.DataFrame, src=None):
    """Pine ``ta.vwap``: session VWAP anchored at 00:00 UTC, source hlc3 by default.

    cumulative(src*volume) / cumulative(volume) inside each UTC day. Needs a DatetimeIndex.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("vwap needs a DatetimeIndex (UTC bar-open times)")
    idx = df.index if df.index.tz is None else df.index.tz_convert("UTC")
    h, l, c = _hlc(df)
    price = (h + l + c) / 3.0 if src is None else _arr(src)
    vol = _arr(df["volume"])
    day = idx.floor("D").asi8
    pv = pd.Series(price * vol).groupby(day).cumsum().to_numpy()
    cv = pd.Series(vol).groupby(day).cumsum().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(cv > 0, pv / cv, np.nan)
    return _wrap(out, df, "vwap")


def _check_bar_spacing(times_ns: np.ndarray, minutes: int, what: str) -> None:
    """Raise ValueError when the spacing of an index of bar-open times contradicts the declared
    bar length: the smallest step must equal ``minutes`` and every step must be a multiple of it
    (holes are fine). An index with fewer than two bars cannot be checked."""
    d = np.diff(np.unique(times_ns))
    if d.size == 0:
        return
    step = int(minutes) * 60 * 10**9
    smallest = int(d.min())
    if smallest != step or np.any(d % step != 0):
        raise ValueError(
            f"{what}: the bars are {smallest / 6e10:g} minutes apart (smallest step) but {minutes} minutes "
            "were declared. The bar length decides WHEN a value becomes known: a wrong one shows "
            "values early (lookahead) or late. Pass the true bar length; for a series that is "
            "sparse on purpose use check_spacing=False.")


def htf_asof(htf: pd.Series, ltf_index: pd.DatetimeIndex, htf_minutes: int, ltf_minutes: int, *,
             check_spacing: bool = True) -> pd.Series:
    """Bring a higher-timeframe series onto lower-timeframe bars WITHOUT lookahead.

    ``htf`` is indexed by HTF bar-OPEN time and holds values computed on CLOSED HTF bars.
    The value of the HTF bar opened at T becomes known at T + htf_minutes. The LTF bar opened
    at t is decided at its close t + ltf_minutes, so it receives the latest HTF value whose
    close time is <= t + ltf_minutes (same as Pine ``request.security`` with
    ``lookahead_off`` on historical bars). LTF bars before the first closed HTF bar get NaN.

    ``htf_minutes`` and ``ltf_minutes`` alone decide when a value becomes visible, so they are
    checked against the two indexes (smallest step == declared minutes, every step a multiple):
    a 4h series declared as 60 minutes would otherwise publish every 4h close three hours early
    without any error (measured on VAL 1h bars in the 2026-12 review: 75 % of the rows, a
    strategy on it showed PF 6.7). ValueError on a mismatch; ``check_spacing=False`` skips the
    check for a series that is sparse on purpose (then the caller vouches for the bar lengths).
    ``htf`` must be built from the same bars the strategy receives (or from closed bars only):
    a higher-timeframe frame captured from outside is not truncated by
    ``engine.verify_no_lookahead``.
    """
    if htf_minutes < ltf_minutes or htf_minutes % ltf_minutes:
        raise ValueError("htf_minutes must be a multiple of ltf_minutes")
    known_at = (pd.DatetimeIndex(htf.index).as_unit("ns") + pd.Timedelta(minutes=htf_minutes)).asi8
    if np.any(np.diff(known_at) <= 0):
        raise ValueError("htf index must be strictly increasing")
    decide_at = (pd.DatetimeIndex(ltf_index).as_unit("ns") + pd.Timedelta(minutes=ltf_minutes)).asi8
    if check_spacing:
        _check_bar_spacing(known_at, htf_minutes, "htf")
        _check_bar_spacing(decide_at, ltf_minutes, "ltf_index")
    pos = np.searchsorted(known_at, decide_at, side="right") - 1
    vals = htf.to_numpy(dtype="float64", na_value=np.nan)
    out = np.where(pos >= 0, vals[np.clip(pos, 0, None)], np.nan)
    return pd.Series(out, index=ltf_index, name=htf.name)
