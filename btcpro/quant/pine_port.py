"""منفذ بايثون أمين لسكربت pine/btcpro_strategy_lab.pine (تحليل فقط، لا تنفيذ أوامر).

A faithful Python port of the five Phase-2 strategies (modes 1..5 of
``pine/btcpro_strategy_lab.pine``), parameterised like the Pine inputs, plus an independent
emulator of what TradingView's broker emulator did with that script. Nothing here places an
order anywhere: it replays historical bars.

Two ways to run a mode
----------------------
1. ``strategy(mode)`` gives a callable for ``btcpro.quant.engine.run_backtest`` (signals and
   per-bar stop/target distances exactly as the script computes them). Use it with
   ``engine_config("tv_as_run" | "tv_intended" | "research")``.
2. ``emulate_tv(df, params)`` is a second, independent bar-by-bar implementation that follows the
   Pine execution model literally (script runs on the bar close, market orders fill on the next
   open, ``strategy.exit`` exists only after ``position_size != 0``) and adds the three broker
   details the generic engine does not model: quantity truncated to the symbol's step
   (0.00001 BTC), the 100 % default margin check on the fill, and margin-call partial
   liquidations. It is what reconciles trade by trade with TradingView
   (research/forensics/, docs/FORENSICS.md).

Line-by-line map of the Pine script (line numbers of the .pine file)
--------------------------------------------------------------------
10-23  indicators            -> ``indicators``            (ta.* from btcpro.quant.ta)
17-18  ta.highest(high,20)[1] = highest of the 20 bars BEFORE the current one (no lookahead)
27-30  default distances     stop = stopAtr*ATR14, target = rr*stop
32-52  the five entry rules  -> ``signal_frame``
41-42  mode 3 target         max(|bbMid - close|, 0.5*ATR)   (rr is ignored in mode 3)
46-49  mode 4 stop           max(close - low, 0.5*ATR) + 0.3*ATR  (stopAtr is ignored in mode 4)
60-61  qtyFor                equity*risk%/dist capped at 5*equity/close  -> engine sizing "risk"
63-73  entry only when flat; long has priority; levels anchored to the SIGNAL close
75-78  strategy.exit only once position_size != 0 -> the entry bar is unprotected
79-80  time stop: bar_index - entryBar >= maxBars, entryBar = SIGNAL bar -> the market exit
       fills ``maxBars`` bars after the entry fill (48 bars later by default)

What was verified against TradingView and what was not: docs/FORENSICS.md, sections 4 (item 3)
and 12; the pinned numbers live in tests/test_pine_parity.py.

Two script versions
-------------------
The map above describes script v1 (the Phase-2 file, 83 lines, kept in git history) and
``emulate_tv`` emulates THAT version. The file in pine/ is now v2.0, which repairs the four
defects found by the forensics (margin, unprotected entry bar, no warm-up, unlabelled dead
inputs). ``emulate_tv_v2`` / ``signals_v2`` / ``engine_config("tv_v2")`` / ``PINE_V2`` describe
v2; the entry rules, indicators and distances (``signal_frame``) are the same in both versions.
See docs/PINE_NOTES_AR.md.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import ta
from .engine import BTConfig, CostModel, Signals, make_signals

__all__ = [
    "MODE_NAMES", "PineParams", "indicators", "signal_frame", "signals", "strategy",
    "engine_config", "TV_PHASE2", "tv_phase2_bars", "emulate_tv", "TVResult", "tv_summary",
    "load_tv_trades", "reconcile",
    "PINE_V2", "signals_v2", "emulate_tv_v2",
]

MODE_NAMES = {1: "pullback", 2: "breakout", 3: "meanrev", 4: "sweep", 5: "momentum"}

# The Phase-2 TradingView test (docs/STRATEGY_LAB.md). TradingView treated date_to=2025-06-30 as
# the instant 2025-06-30T00:00Z: the last bar it processed is the one that OPENS at that instant
# (its buy & hold figure ends at that bar's close). Indicators started at the first bar of the
# range: Deep Backtesting had no earlier history to warm up on.
TV_PHASE2 = {
    "symbol": "BINANCE:BTCUSDT", "timeframe": "1h",
    "first_bar": "2024-01-01 00:00", "last_bar": "2025-06-30 00:00",
    "initial_capital": 10_000.0, "commission_pct": 0.03, "margin_long": 100.0, "margin_short": 100.0,
    "qty_step": 1e-5,
    # headline numbers TradingView reported (docs/STRATEGY_LAB.md + the two raw responses)
    "reported": {
        1: {"trades": 203, "win_rate": 35.0, "pf": 0.915, "net": -1038.33},
        2: {"trades": 225, "win_rate": 31.6, "pf": 0.813, "net": -2671.32},
        3: {"trades": 27, "win_rate": 25.9, "pf": 0.595, "net": -834.08},
        4: {"trades": 245, "win_rate": 34.3, "pf": 0.898, "net": -1502.36},
        5: {"trades": 211, "win_rate": 33.6, "pf": 0.850, "net": -2007.24},
    },
}


# =========================================================================== parameters

@dataclass(frozen=True)
class PineParams:
    """Inputs of the Pine script (first five fields) and its hard-coded constants.

    mode       in_0  1=Pullback 2=Breakout 3=MeanRev 4=Sweep 5=Momentum
    risk_pct   in_1  percent of equity risked per trade
    stop_atr   in_2  stop distance in ATR(14)  (NOT used by mode 4, which builds its own stop)
    rr         in_3  target = rr * stop        (NOT used by mode 3, which targets the BB mid)
    max_bars   in_4  time stop in bars
    The remaining fields are literals in the script, exposed so a diagnosis can vary them.
    """
    mode: int = 1
    risk_pct: float = 1.0
    stop_atr: float = 1.5
    rr: float = 2.0
    max_bars: int = 48
    # ---- constants of the script
    atr_len: int = 14
    ema_fast: int = 20
    ema_mid: int = 50
    ema_slow: int = 200
    rsi_len: int = 14
    di_len: int = 14
    adx_len: int = 14
    vol_len: int = 20
    vol_mult: float = 1.2
    range_len: int = 20            # hh20 / ll20
    bb_len: int = 20
    bb_mult: float = 2.0
    mom_len: int = 10              # hi10 / lo10
    adx_breakout: float = 20.0     # mode 2: adx > 20
    adx_range: float = 20.0        # mode 3: adx < 20
    adx_momentum: float = 25.0     # mode 5: adx > 25
    rsi_mid: float = 50.0          # mode 1
    rsi_low: float = 30.0          # mode 3
    rsi_high: float = 70.0         # mode 3
    mr_tp_floor_atr: float = 0.5   # mode 3: target >= 0.5 ATR
    sweep_floor_atr: float = 0.5   # mode 4: wick part of the stop >= 0.5 ATR
    sweep_buffer_atr: float = 0.3  # mode 4: buffer beyond the wick
    leverage_cap: float = 5.0      # qtyFor: notional <= 5 * equity

    def __post_init__(self):
        if self.mode not in MODE_NAMES:
            raise ValueError(f"mode must be one of {sorted(MODE_NAMES)}, got {self.mode!r}")
        if self.risk_pct <= 0 or self.stop_atr <= 0 or self.rr <= 0 or self.max_bars < 1:
            raise ValueError("risk_pct, stop_atr, rr must be > 0 and max_bars >= 1")

    @property
    def name(self) -> str:
        return f"phase2_mode{self.mode}_{MODE_NAMES[self.mode]}"

    def inputs(self) -> dict:
        """The five Pine inputs (what defines a variant in the trial registry)."""
        return {"mode": self.mode, "risk_pct": self.risk_pct, "stop_atr": self.stop_atr,
                "rr": self.rr, "max_bars": self.max_bars}

    def to_dict(self) -> dict:
        return asdict(self)


def _params(mode_or_params, overrides: dict) -> PineParams:
    p = mode_or_params if isinstance(mode_or_params, PineParams) else PineParams(mode=int(mode_or_params))
    return replace(p, **overrides) if overrides else p


# =========================================================================== indicators / signals

def indicators(df: pd.DataFrame, p: PineParams | None = None) -> pd.DataFrame:
    """Lines 10-23 of the script. All values use closed bars <= i only."""
    p = p or PineParams()
    close, high, low = df["close"], df["high"], df["low"]
    out = pd.DataFrame(index=df.index)
    out["atr"] = ta.atr(df, p.atr_len)
    out["e_fast"] = ta.ema(close, p.ema_fast)
    out["e_mid"] = ta.ema(close, p.ema_mid)
    out["e_slow"] = ta.ema(close, p.ema_slow)
    out["rsi"] = ta.rsi(close, p.rsi_len)
    out["adx"] = ta.dmi(df, p.di_len, p.adx_len)[2]
    out["vol_avg"] = ta.sma(df["volume"], p.vol_len)
    out["hh"] = ta.shift(ta.highest(high, p.range_len), 1)       # ta.highest(high, 20)[1]
    out["ll"] = ta.shift(ta.lowest(low, p.range_len), 1)         # ta.lowest(low, 20)[1]
    mid, up, lo = ta.bb(close, p.bb_len, p.bb_mult)
    out["bb_mid"], out["bb_up"], out["bb_lo"] = mid, up, lo
    out["x_up"] = ta.crossover(close, out["e_fast"])
    out["x_dn"] = ta.crossunder(close, out["e_fast"])
    out["hi_n"] = ta.shift(ta.highest(close, p.mom_len), 1)      # ta.highest(close, 10)[1]
    out["lo_n"] = ta.shift(ta.lowest(close, p.mom_len), 1)
    return out


def signal_frame(df: pd.DataFrame, p: PineParams | int | None = None, **overrides) -> pd.DataFrame:
    """Lines 25-52: entry booleans and stop/target DISTANCES for every bar.

    Columns: long, short (bool), stop_dist_long, stop_dist_short, tp_dist_long, tp_dist_short
    (USD from the signal close; NaN while an indicator is warming up). A comparison with NaN is
    False, as in Pine. Distances exist on every bar, not only on signal bars (the random-entry
    benchmark needs that).
    """
    p = _params(p if p is not None else PineParams(), overrides)
    ind = indicators(df, p)
    o, h, l, c = (df[k].to_numpy(dtype="float64") for k in ("open", "high", "low", "close"))
    v = df["volume"].to_numpy(dtype="float64")
    g = {k: ind[k].to_numpy() for k in ind.columns}
    atr = g["atr"]
    sdl = sds = p.stop_atr * atr
    tdl = tds = p.rr * sdl
    with np.errstate(invalid="ignore"):
        if p.mode == 1:
            long = (g["e_mid"] > g["e_slow"]) & g["x_up"] & (g["rsi"] > p.rsi_mid)
            short = (g["e_mid"] < g["e_slow"]) & g["x_dn"] & (g["rsi"] < p.rsi_mid)
        elif p.mode == 2:
            vol_ok = v > p.vol_mult * g["vol_avg"]
            long = (c > g["hh"]) & vol_ok & (g["adx"] > p.adx_breakout) & (c > g["e_slow"])
            short = (c < g["ll"]) & vol_ok & (g["adx"] > p.adx_breakout) & (c < g["e_slow"])
        elif p.mode == 3:
            long = (g["adx"] < p.adx_range) & (c < g["bb_lo"]) & (g["rsi"] < p.rsi_low)
            short = (g["adx"] < p.adx_range) & (c > g["bb_up"]) & (g["rsi"] > p.rsi_high)
            floor = p.mr_tp_floor_atr * atr
            tdl = _pine_max(g["bb_mid"] - c, floor)
            tds = _pine_max(c - g["bb_mid"], floor)
        elif p.mode == 4:
            long = (l < g["ll"]) & (c > g["ll"]) & (c > o)
            short = (h > g["hh"]) & (c < g["hh"]) & (c < o)
            floor = p.sweep_floor_atr * atr
            sdl = _pine_max(c - l, floor) + p.sweep_buffer_atr * atr
            sds = _pine_max(h - c, floor) + p.sweep_buffer_atr * atr
            tdl, tds = p.rr * sdl, p.rr * sds
        else:
            long = (g["e_fast"] > g["e_mid"]) & (g["e_mid"] > g["e_slow"]) & (g["adx"] > p.adx_momentum) & (c > g["hi_n"])
            short = (g["e_fast"] < g["e_mid"]) & (g["e_mid"] < g["e_slow"]) & (g["adx"] > p.adx_momentum) & (c < g["lo_n"])
    return pd.DataFrame({
        "long": np.asarray(long, dtype=bool), "short": np.asarray(short, dtype=bool),
        "stop_dist_long": sdl, "stop_dist_short": sds, "tp_dist_long": tdl, "tp_dist_short": tds,
    }, index=df.index)


def _pine_max(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pine math.max: na if either argument is na (np.maximum already propagates NaN)."""
    return np.maximum(a, b)


def signals(df: pd.DataFrame, p: PineParams | int | None = None, **overrides) -> Signals:
    """``signal_frame`` as an engine ``Signals`` object."""
    f = signal_frame(df, p, **overrides)
    return make_signals(df, long=f["long"], short=f["short"],
                        stop_dist_long=f["stop_dist_long"], stop_dist_short=f["stop_dist_short"],
                        tp_dist_long=f["tp_dist_long"], tp_dist_short=f["tp_dist_short"])


def strategy(p: PineParams | int = 1, **overrides):
    """Callable ``f(df) -> Signals`` for run_backtest / verify_no_lookahead / random_entry_benchmark."""
    params = _params(p, overrides)

    def run(df: pd.DataFrame) -> Signals:
        return signals(df, params)
    run.__qualname__ = run.__name__ = params.name
    run.params = params
    return run


def engine_config(variant: str = "tv_as_run", p: PineParams | None = None,
                  costs: str | CostModel | None = None, **overrides) -> BTConfig:
    """Engine settings for a Pine mode.

    "tv_as_run"    what TradingView executed in Phase 2 (BTConfig.tv_phase2(as_run=True)): entry
                   at the next open, levels from the signal close, entry bar unprotected,
                   TradingView intrabar path, orders above 1x equity refused.
    "tv_intended"  the same script as its author meant it: risk sizing capped at 5x equity.
    "research"     protocol rules (docs/RESEARCH_PROTOCOL.md section 2): bracket active from the
                   fill, distances measured from the fill price, worst-case intrabar order,
                   5x cap, open trade closed at the end of the data.
    "tv_v2"        the FIXED script (pine v2.0): bracket issued with the entry (active on the
                   entry bar), distances measured from the fill, 5x cap applied by the script,
                   TradingView intrabar path. The warm-up guard is not an engine setting: use
                   ``signals_v2`` for the signals. Not modelled by the engine: quantity step,
                   tick rounding (``emulate_tv_v2`` has both).
    ``costs`` defaults to tv_phase2 for the TradingView variants and exness_base for research.
    """
    p = p or PineParams()
    common = dict(risk_pct=p.risk_pct, time_stop_bars=p.max_bars)
    if variant == "tv_v2":
        cfg = BTConfig.tv_phase2(as_run=False, anchor="fill", exit_active_from="entry_bar",
                                 max_leverage=p.leverage_cap, **common)
        if costs is not None:
            cfg = cfg.with_costs(costs)
    elif variant in ("tv_as_run", "tv_intended"):
        cfg = BTConfig.tv_phase2(as_run=variant == "tv_as_run", **common)
        if variant == "tv_intended":
            cfg = replace(cfg, max_leverage=p.leverage_cap)
        if costs is not None:
            cfg = cfg.with_costs(costs)
    elif variant == "research":
        cfg = BTConfig.research(costs if costs is not None else "exness_base", sizing="risk",
                                anchor="fill", max_leverage=p.leverage_cap, on_leverage_cap="cap",
                                time_stop_fill="next_open", close_at_end=True, **common)
    else:
        raise ValueError("variant must be 'tv_as_run', 'tv_intended', 'tv_v2' or 'research'")
    return replace(cfg, **overrides) if overrides else cfg


def tv_phase2_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Cut a 1h frame to exactly the bars TradingView processed in Phase 2."""
    lo = pd.Timestamp(TV_PHASE2["first_bar"], tz="UTC")
    hi = pd.Timestamp(TV_PHASE2["last_bar"], tz="UTC")
    return df[(df.index >= lo) & (df.index <= hi)]


# =========================================================================== TradingView emulator

TV_TRADE_COLUMNS = [
    "side", "signal_time", "entry_time", "exit_time", "signal_idx", "entry_idx", "exit_idx",
    "entry_price", "exit_price", "qty", "comment", "commission", "profit", "stop", "limit",
    "stop_dist", "risk_usd", "r_multiple", "equity_before", "gap",
]
TV_REJECT_COLUMNS = ["signal_time", "signal_idx", "side", "qty", "fill_price", "notional",
                     "equity", "notional_over_equity", "stop_dist_pct"]


@dataclass
class TVResult:
    """Output of ``emulate_tv``.

    trades    closed trades in TradingView's layout (one row per closed lot: a margin call adds a
              row). ``profit`` is net of both commissions; times are bar-open times of the fills.
    rejected  entry orders the 100 % margin rule refused (they never appear in TradingView's list).
    summary   TradingView-style totals (``tv_summary``) + counts of signals / rejections.
    open_trade  the position still open on the last bar (TradingView lists it as open), or None.
    """
    trades: pd.DataFrame
    rejected: pd.DataFrame
    summary: dict
    open_trade: dict | None = None


def _trunc(x: float, step: float) -> float:
    if step <= 0:
        return x
    return math.floor(x / step + 1e-9) * step


# TradingView treats a level that is within a hair of a tick as that tick. Observed bounds on the
# tolerance (254 fills of modes 1 and 4): larger than 3.5e-5 tick, smaller than 1e-3 tick.
_TICK_EPS = 1e-4


def _tick_down(x: float, tick: float) -> float:
    return x if tick <= 0 else round(math.floor(x / tick + _TICK_EPS) * tick, 10)


def _tick_up(x: float, tick: float) -> float:
    return x if tick <= 0 else round(math.ceil(x / tick - _TICK_EPS) * tick, 10)


def emulate_tv(df: pd.DataFrame, p: PineParams | int = 1, *, initial_capital: float = 10_000.0,
               commission_pct: float = 0.03, margin_long: float = 100.0, margin_short: float = 100.0,
               qty_step: float = 1e-5, tick: float = 0.01, margin_calls: bool = True,
               **overrides) -> TVResult:
    """Replay the Pine script the way TradingView's broker emulator does (historical bars,
    no bar magnifier, orders processed on the next tick).

    Per bar i:
      1. open: a pending ``close_all`` fills at open[i]; a pending entry fills at open[i] unless
         qty*open*margin% exceeds the equity (then TradingView drops the order);
      2. inside the bar the price walks open -> high -> low -> close when the open is nearer to
         the high, else open -> low -> high -> close. The stop/limit pair of ``strategy.exit``
         exists only if it was issued on an EARLIER close; a level already passed at the open
         fills at the open. The margin is checked on each of the four ticks the position is
         still open at (open, the two extremes in path order, close): when equity - margin% *
         market value is negative, 4 * TRUNC(shortfall / margin% / price) is closed at that price
         ("Margin call", a separate row in the trade list). Equity here already carries the
         entry commission;
      3. close: the script runs (entry when flat and a signal fires, strategy.exit while in a
         position, close_all when bar_index - entryBar >= maxBars).
    Quantities are truncated to ``qty_step``. Commission is ``commission_pct`` % of every fill.
    Stop and limit prices are rounded to ``tick`` AWAY from the market, as observed in
    TradingView's fills: a long's stop down and its limit up, a short's stop up and its limit down.

    margin_long/short = 0 disables the margin rule (the "as intended" reading of the script is
    margin 20 = the 5x cap of qtyFor). Checked against 284 TradingView rows (modes 1 and 4 as run,
    mode 5 with margin 20) and the totals of all five modes. The margin-call rule was inferred from
    3 visible "Margin call" rows and TradingView's marginCalls counters, not from documentation.
    Not modelled: bar magnifier, slippage.
    """
    p = _params(p, overrides)
    sf = signal_frame(df, p)
    o, h, l, c = (df[k].to_numpy(dtype="float64").tolist() for k in ("open", "high", "low", "close"))
    long_sig, short_sig = sf["long"].to_numpy().tolist(), sf["short"].to_numpy().tolist()
    sdl, sds = sf["stop_dist_long"].to_numpy().tolist(), sf["stop_dist_short"].to_numpy().tolist()
    tdl, tds = sf["tp_dist_long"].to_numpy().tolist(), sf["tp_dist_short"].to_numpy().tolist()
    index = df.index
    n = len(df)
    cr = commission_pct / 100.0
    net = 0.0                      # realised net profit of closed lots
    pos = 0.0                      # signed BTC
    entry_px = 0.0
    entry_i = sig_i = -1
    entry_comm = 0.0               # entry commission of the lots still open
    eq_before = initial_capital
    stop = limit = sd_cur = math.nan
    exit_active = False
    pending_entry: tuple | None = None
    pending_close = False
    entry_bar_var = -10**9
    rows: list[tuple] = []
    rejects: list[tuple] = []
    n_signals = 0

    def close_lot(i: int, price: float, size: float, comment: str, gap: bool = False) -> None:
        nonlocal net, pos, entry_comm
        d = 1.0 if pos > 0 else -1.0
        comm_in = size * entry_px * cr
        comm = comm_in + size * price * cr
        profit = d * (price - entry_px) * size - comm
        risk = size * sd_cur
        rows.append(("long" if d > 0 else "short", index[sig_i], index[entry_i], index[i], sig_i, entry_i, i,
                     entry_px, price, size, comment, comm, profit, stop, limit, sd_cur, risk,
                     profit / risk if risk > 0 else math.nan, eq_before, gap))
        net += profit
        entry_comm -= comm_in
        pos -= d * size
        if abs(pos) < 1e-12:
            pos = 0.0
            entry_comm = 0.0

    def margin_check(i: int, price: float) -> None:
        mp = (margin_long if pos > 0 else margin_short) / 100.0
        if mp <= 0 or not margin_calls:
            return
        size = abs(pos)
        equity = initial_capital + net - entry_comm + (price - entry_px) * pos
        available = equity - size * price * mp
        if available < 0:
            cover = _trunc(-available / mp / price, qty_step)
            lot = min(4.0 * cover, size)
            if lot > 0:
                close_lot(i, price, lot, "Margin call")

    for i in range(n):
        oi, hi, li = o[i], h[i], l[i]
        # ---- 1. market orders at the open
        if pending_close:
            pending_close = False
            if pos != 0.0:
                close_lot(i, oi, abs(pos), "time-stop")
                exit_active = False
        if pending_entry is not None:
            d, qty, s = pending_entry
            pending_entry = None
            equity = initial_capital + net
            mp = (margin_long if d > 0 else margin_short) / 100.0
            notional = qty * oi
            if qty <= 0 or (mp > 0 and notional * mp > equity):
                sd = (sdl if d > 0 else sds)[s]
                rejects.append((index[s], s, "long" if d > 0 else "short", qty, oi, notional, equity,
                                notional / equity if equity > 0 else math.nan, sd / c[s] * 100.0))
            else:
                pos, entry_px, entry_i, sig_i = d * qty, oi, i, s
                entry_comm = notional * cr
                eq_before = equity
                exit_active = False
        # ---- 2. inside the bar
        if pos != 0.0:
            d = 1 if pos > 0 else -1
            if exit_active:
                if (oi <= stop) if d > 0 else (oi >= stop):
                    close_lot(i, oi, abs(pos), "xL" if d > 0 else "xS", gap=True)
                elif (oi >= limit) if d > 0 else (oi <= limit):
                    close_lot(i, oi, abs(pos), "xL" if d > 0 else "xS", gap=True)
            if pos != 0.0:
                margin_check(i, oi)                     # tick 1: the open (right after a fill too)
            if pos != 0.0:
                high_first = (hi - oi) < (oi - li)
                for up in ((True, False) if high_first else (False, True)):
                    if exit_active:
                        if up:
                            level = limit if d > 0 else stop
                            if hi >= level:
                                close_lot(i, level, abs(pos), "xL" if d > 0 else "xS")
                        else:
                            level = stop if d > 0 else limit
                            if li <= level:
                                close_lot(i, level, abs(pos), "xL" if d > 0 else "xS")
                    if pos == 0.0:
                        break
                    margin_check(i, hi if up else li)   # ticks 2 and 3: the extremes, in path order
                    if pos == 0.0:
                        break
            if pos != 0.0:
                margin_check(i, c[i])                   # tick 4: the close
            if pos == 0.0:
                exit_active = False
        # ---- 3. the script, on the close of bar i
        if pos == 0.0:
            d = 1 if long_sig[i] else (-1 if short_sig[i] else 0)
            if d:
                n_signals += 1
                sd = (sdl if d > 0 else sds)[i]
                td = (tdl if d > 0 else tds)[i]
                equity = initial_capital + net
                qty = max(min(equity * p.risk_pct / 100.0 / sd, equity * p.leverage_cap / c[i]), 0.0)
                qty = _trunc(qty, qty_step)
                stop, limit, sd_cur = c[i] - d * sd, c[i] + d * td, sd
                if d > 0:
                    stop, limit = _tick_down(stop, tick), _tick_up(limit, tick)
                else:
                    stop, limit = _tick_up(stop, tick), _tick_down(limit, tick)
                pending_entry = (d, qty, i)
                entry_bar_var = i
        if pos != 0.0:
            exit_active = True
            if i - entry_bar_var >= p.max_bars:
                pending_close = True

    trades = pd.DataFrame(rows, columns=TV_TRADE_COLUMNS)
    rejected = pd.DataFrame(rejects, columns=TV_REJECT_COLUMNS)
    open_trade = None
    if pos != 0.0:
        open_trade = {"side": "long" if pos > 0 else "short", "entry_time": index[entry_i],
                      "entry_price": entry_px, "qty": abs(pos)}
    summary = tv_summary(trades, initial_capital)
    summary.update({"n_entry_orders": n_signals, "n_rejected_margin": len(rejected),
                    "open_trades": int(open_trade is not None), "mode": p.mode})
    return TVResult(trades=trades, rejected=rejected, summary=summary, open_trade=open_trade)


def tv_summary(trades: pd.DataFrame, initial_capital: float = 10_000.0) -> dict:
    """Totals the way TradingView's Strategy Tester reports them (every closed lot is a trade)."""
    n = len(trades)
    profit = trades["profit"].to_numpy(dtype="float64") if n else np.array([])
    wins, losses = profit[profit > 0], profit[profit <= 0]
    gp, gl = float(wins.sum()), float(-losses.sum())
    comment = trades["comment"] if n else pd.Series(dtype=object)
    out = {
        "trades": n,
        "wins": int(wins.size), "losses": int(losses.size),
        "win_rate": float(wins.size / n * 100.0) if n else math.nan,
        "gross_profit": gp, "gross_loss": gl,
        "pf": gp / gl if gl > 0 else math.nan,
        "net": float(profit.sum()),
        "net_pct": float(profit.sum() / initial_capital * 100.0),
        "commission_paid": float(trades["commission"].sum()) if n else 0.0,
        "gross_before_commission": float(profit.sum() + trades["commission"].sum()) if n else 0.0,
        "margin_calls": int((comment == "Margin call").sum()),
        "time_stops": int((comment == "time-stop").sum()),
        "bracket_exits": int(comment.isin(["xL", "xS"]).sum()),
        "long_trades": int((trades["side"] == "long").sum()) if n else 0,
        "short_trades": int((trades["side"] == "short").sum()) if n else 0,
    }
    if n and "gap" in trades.columns:
        out["gap_exits"] = int(trades["gap"].sum())
    return out


# =========================================================================== reconciliation

def load_tv_trades(path: str | Path) -> tuple[pd.DataFrame, dict]:
    """Read a saved ``mcp-tv-run-pine-backtest`` response -> (trades frame, performance dict).

    Trades keep TradingView's own numbers; times become UTC bar-open timestamps.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rep = raw["report"]
    rows = []
    for t in rep.get("trades", []):
        rows.append({
            "side": "long" if t["entry"]["type"] == "le" else "short",
            "entry_time": pd.Timestamp(t["entry"]["t"], unit="s", tz="UTC"),
            "exit_time": pd.Timestamp(t["exit"]["t"], unit="s", tz="UTC"),
            "entry_price": float(t["entry"]["price"]), "exit_price": float(t["exit"]["price"]),
            "qty": float(t["qty"]), "comment": t["exit"]["comment"],
            "commission": float(t["commission"]), "profit": float(t["profit"]),
            "cum_profit": float(t["cum_profit"]),
        })
    perf = dict(rep["performance"]["all"])
    perf["trades_returned"] = rep.get("trades_returned")
    perf["trades_total"] = rep.get("trades_total")
    perf["margin_calls"] = raw.get("raw_performance", {}).get("all", {}).get("marginCalls")
    perf["range"] = rep.get("range")
    return pd.DataFrame(rows), perf


def reconcile(local: pd.DataFrame, tv: pd.DataFrame, *, price_tol: float = 0.0051,
              qty_tol: float = 1.01e-5, profit_tol: float = 0.01) -> tuple[pd.DataFrame, dict]:
    """Match local trades (``emulate_tv``) with TradingView's list, trade by trade.

    Only the window covered by TradingView's list is compared (it returns the latest trades
    only). The key is (entry_time, exit_time, comment). Tolerances: half a cent on prices
    (TradingView rounds to the tick), one quantity step, one cent on profit.
    Returns (merged frame with *_tv / *_py columns and a ``status`` column, summary dict).
    """
    if len(tv) == 0:
        raise ValueError("TradingView trade list is empty")
    start = tv["entry_time"].min()
    loc = local[local["entry_time"] >= start]
    key = ["entry_time", "exit_time", "comment"]
    cols = ["side", "entry_price", "exit_price", "qty", "profit", "commission"]
    m = tv[key + cols].merge(loc[key + cols], on=key, how="outer", suffixes=("_tv", "_py"), indicator=True)
    m = m.sort_values(["entry_time", "exit_time"]).reset_index(drop=True)
    both = m["_merge"] == "both"
    d_entry = (m["entry_price_tv"] - m["entry_price_py"]).abs()
    d_exit = (m["exit_price_tv"] - m["exit_price_py"]).abs()
    d_qty = (m["qty_tv"] - m["qty_py"]).abs()
    d_profit = (m["profit_tv"] - m["profit_py"]).abs()
    ok = both & (m["side_tv"] == m["side_py"]) & (d_entry <= price_tol) & (d_exit <= price_tol) \
        & (d_qty <= qty_tol) & (d_profit <= profit_tol + 1e-4 * m["profit_tv"].abs())
    m["status"] = np.where(ok, "match", np.where(both, "differs", np.where(m["_merge"] == "left_only", "tv_only", "py_only")))
    m["d_entry"], m["d_exit"], m["d_qty"], m["d_profit"] = d_entry, d_exit, d_qty, d_profit
    summary = {
        "window_start": start, "tv_trades": int(len(tv)), "py_trades_in_window": int(len(loc)),
        "matched": int(ok.sum()), "differs": int((both & ~ok).sum()),
        "tv_only": int((m["_merge"] == "left_only").sum()), "py_only": int((m["_merge"] == "right_only").sum()),
        "max_abs_entry_diff": float(d_entry[both].max()) if both.any() else math.nan,
        "max_abs_exit_diff": float(d_exit[both].max()) if both.any() else math.nan,
        "max_abs_qty_diff": float(d_qty[both].max()) if both.any() else math.nan,
        "max_abs_profit_diff": float(d_profit[both].max()) if both.any() else math.nan,
        "sum_profit_tv": float(tv["profit"].sum()), "sum_profit_py": float(loc["profit"].sum()),
    }
    return m.drop(columns="_merge"), summary


# =========================================================================== script v2.0 (fixed)

# What pine/btcpro_strategy_lab.pine v2.0 declares or hard-codes on top of the five inputs.
PINE_V2 = {
    "version": "2.0",
    "initial_capital": 10_000.0,
    "commission_pct": 0.03,          # unchanged from v1: 0.03 % of every fill
    "leverage_cap": 5.0,             # qtyFor: notional <= 5 * equity at the signal close
    # margin_long / margin_short of strategy(). 10 % (not 20 %) on purpose: the script's own 5x
    # cap must be the ONLY thing that limits size. With exactly 20 % an order sitting on the cap
    # is refused whenever the next open is one tick above the signal close and is margin-called
    # on the first adverse tick (seen in v1 with margin 20: mode 4, signal 2025-03-23 09:00).
    # At 10 % a 5x position is margin-called only after an adverse move of about 11 % with no
    # stop fill, so the broker emulator's rule never binds and no order is dropped.
    "margin_long": 10.0,
    "margin_short": 10.0,
    "warmup_bars": 1000,             # in_5: no entry order while bar_index < 1000
    "warmup_bars_min": 200,          # minval of that input (the slowest indicator, EMA200)
    "risk_pct_max": 1.0,             # maxval of in_1 (project rule: at most 1 % per trade)
    "anchor": "fill",                # strategy.exit(loss=, profit=) in ticks from the fill price
    "bracket_from": "entry_bar",     # strategy.exit issued in the same execution as strategy.entry
}


def signals_v2(df: pd.DataFrame, p: PineParams | int | None = None, *,
               warmup_bars: int = PINE_V2["warmup_bars"], **overrides) -> Signals:
    """Signals of script v2.0 for the generic engine: ``signals`` with no entry on the first
    ``warmup_bars`` bars of ``df`` (the script's ``bar_index >= warmBars`` guard). Use with
    ``engine_config("tv_v2")``."""
    if warmup_bars < 0:
        raise ValueError("warmup_bars must be >= 0")
    f = signal_frame(df, p, **overrides)
    warm = np.arange(len(df)) >= int(warmup_bars)
    return make_signals(df, long=f["long"].to_numpy() & warm, short=f["short"].to_numpy() & warm,
                        stop_dist_long=f["stop_dist_long"], stop_dist_short=f["stop_dist_short"],
                        tp_dist_long=f["tp_dist_long"], tp_dist_short=f["tp_dist_short"])


def _ticks(dist: float, tick: float) -> float:
    """Pine ``math.max(math.round(dist / syminfo.mintick), 1)``: whole ticks, ties up, at least 1."""
    return max(math.floor(dist / tick + 0.5), 1.0)


def emulate_tv_v2(df: pd.DataFrame, p: PineParams | int = 1, *, initial_capital: float = 10_000.0,
                  commission_pct: float = 0.03, margin_long: float = PINE_V2["margin_long"],
                  margin_short: float = PINE_V2["margin_short"], qty_step: float = 1e-5,
                  tick: float = 0.01, margin_calls: bool = True,
                  warmup_bars: int = PINE_V2["warmup_bars"], **overrides) -> TVResult:
    """Replay script v2.0 (the FIXED pine/btcpro_strategy_lab.pine) the way TradingView's broker
    emulator does. Same bar model, intrabar path, quantity truncation, commission and
    margin-call rule as ``emulate_tv``; what differs is what the script itself changed:

      * warm-up: the script issues no entry order while ``bar_index < warmup_bars``;
      * bracket with the entry: ``strategy.exit(loss=, profit=)`` is issued in the same
        execution as ``strategy.entry``. TradingView places it when the entry fills, so it is
        active for the rest of the ENTRY bar (a trade can open and close inside one bar);
      * distances from the fill: ``loss`` / ``profit`` are whole ticks,
        ``max(round(dist / tick), 1)`` with ``dist`` the signal bar's distance, and the levels
        are fill -/+ ticks * tick. They sit on the tick grid, so nothing is rounded afterwards
        and the entry bar can never open beyond its own bracket;
      * margin: the script declares 10 % (``PINE_V2``), so the 5x cap of qtyFor is the limit
        that acts. The margin rule is still emulated: ``rejected`` and ``margin_calls`` must
        come out empty / zero, and a test asserts it;
      * an order is issued only when its quantity is positive and the distance is a number.
    Unchanged: entry at the next open, long before short, one position at a time, quantity
    sized on the signal bar (equity * risk% / dist, capped at 5 * equity / close), time stop
    filling ``max_bars`` bars after the entry fill.

    Per bar i: (1) at the open a pending ``close_all`` fills, then a pending entry fills and its
    bracket becomes active at once; (2) inside the bar the price walks open -> high -> low ->
    close when the open is nearer to the high, otherwise open -> low -> high -> close; on a
    LATER bar a level already passed at the open fills at the open; (3) at the close the script
    runs. ``tick <= 0`` keeps the distances unrounded (no tick grid).

    Verification status (docs/PINE_NOTES_AR.md): ONE TradingView run of the saved v2.0 script,
    mode 5, BINANCE:BTCUSDT 1h, 2024-01-01..2025-06-30, after the prediction was written to
    research/forensics/results/prediction_fixed_v2.json. TradingView returned the predicted
    291 trades, net +284.9488, profit factor 1.0147 and commission 1,633.64 (differences below
    0.0000001 USD), and its 124 listed trades match one by one (prices equal, profit within
    0.00002 USD), 8 of them opened and closed inside one bar. That run exercised the three
    rules that are new here: bracket live on the entry bar, tick distances from the fill,
    warm-up counted from the first bar of the range. NOT checked against TradingView: modes
    1 to 4 under v2, margin calls and refused orders under v2 (none occurs), other symbols,
    timeframes or tick sizes, a bar that gaps through a v2 bracket (none in that run).
    """
    p = _params(p, overrides)
    if warmup_bars < 0:
        raise ValueError("warmup_bars must be >= 0")
    sf = signal_frame(df, p)
    o, h, l, c = (df[k].to_numpy(dtype="float64").tolist() for k in ("open", "high", "low", "close"))
    long_sig, short_sig = sf["long"].to_numpy().tolist(), sf["short"].to_numpy().tolist()
    sdl, sds = sf["stop_dist_long"].to_numpy().tolist(), sf["stop_dist_short"].to_numpy().tolist()
    tdl, tds = sf["tp_dist_long"].to_numpy().tolist(), sf["tp_dist_short"].to_numpy().tolist()
    index = df.index
    n = len(df)
    cr = commission_pct / 100.0
    net = 0.0                      # realised net profit of closed lots
    pos = 0.0                      # signed BTC
    entry_px = 0.0
    entry_i = sig_i = -1
    entry_comm = 0.0               # entry commission of the lots still open
    eq_before = initial_capital
    stop = limit = sd_cur = math.nan
    exit_active = False
    pending_entry: tuple | None = None
    pending_close = False
    entry_bar_var = -10**9
    rows: list[tuple] = []
    rejects: list[tuple] = []
    n_orders = n_skipped = 0

    def close_lot(i: int, price: float, size: float, comment: str, gap: bool = False) -> None:
        nonlocal net, pos, entry_comm
        d = 1.0 if pos > 0 else -1.0
        comm_in = size * entry_px * cr
        comm = comm_in + size * price * cr
        profit = d * (price - entry_px) * size - comm
        risk = size * sd_cur
        rows.append(("long" if d > 0 else "short", index[sig_i], index[entry_i], index[i], sig_i, entry_i, i,
                     entry_px, price, size, comment, comm, profit, stop, limit, sd_cur, risk,
                     profit / risk if risk > 0 else math.nan, eq_before, gap))
        net += profit
        entry_comm -= comm_in
        pos -= d * size
        if abs(pos) < 1e-12:
            pos = 0.0
            entry_comm = 0.0

    def margin_check(i: int, price: float) -> None:
        mp = (margin_long if pos > 0 else margin_short) / 100.0
        if mp <= 0 or not margin_calls:
            return
        size = abs(pos)
        equity = initial_capital + net - entry_comm + (price - entry_px) * pos
        available = equity - size * price * mp
        if available < 0:
            cover = _trunc(-available / mp / price, qty_step)
            lot = min(4.0 * cover, size)
            if lot > 0:
                close_lot(i, price, lot, "Margin call")

    for i in range(n):
        oi, hi, li = o[i], h[i], l[i]
        entered_now = False
        # ---- 1. market orders at the open
        if pending_close:
            pending_close = False
            if pos != 0.0:
                close_lot(i, oi, abs(pos), "time-stop")
                exit_active = False
        if pending_entry is not None:
            d, qty, s, loss_d, profit_d = pending_entry
            pending_entry = None
            equity = initial_capital + net
            mp = (margin_long if d > 0 else margin_short) / 100.0
            notional = qty * oi
            if qty <= 0 or (mp > 0 and notional * mp > equity):
                rejects.append((index[s], s, "long" if d > 0 else "short", qty, oi, notional, equity,
                                notional / equity if equity > 0 else math.nan, loss_d / c[s] * 100.0))
            else:
                pos, entry_px, entry_i, sig_i = d * qty, oi, i, s
                entry_comm = notional * cr
                eq_before = equity
                # the bracket is placed with the fill: levels measured from the fill price
                stop, limit, sd_cur = oi - d * loss_d, oi + d * profit_d, loss_d
                if tick > 0:
                    stop, limit = round(stop, 10), round(limit, 10)
                exit_active = entered_now = True
        # ---- 2. inside the bar
        if pos != 0.0:
            d = 1 if pos > 0 else -1
            if exit_active and not entered_now:          # a gap is only possible on a later bar
                if (oi <= stop) if d > 0 else (oi >= stop):
                    close_lot(i, oi, abs(pos), "xL" if d > 0 else "xS", gap=True)
                elif (oi >= limit) if d > 0 else (oi <= limit):
                    close_lot(i, oi, abs(pos), "xL" if d > 0 else "xS", gap=True)
            if pos != 0.0:
                margin_check(i, oi)                     # tick 1: the open (right after a fill too)
            if pos != 0.0:
                high_first = (hi - oi) < (oi - li)
                for up in ((True, False) if high_first else (False, True)):
                    if exit_active:
                        if up:
                            level = limit if d > 0 else stop
                            if hi >= level:
                                close_lot(i, level, abs(pos), "xL" if d > 0 else "xS")
                        else:
                            level = stop if d > 0 else limit
                            if li <= level:
                                close_lot(i, level, abs(pos), "xL" if d > 0 else "xS")
                    if pos == 0.0:
                        break
                    margin_check(i, hi if up else li)   # ticks 2 and 3: the extremes, in path order
                    if pos == 0.0:
                        break
            if pos != 0.0:
                margin_check(i, c[i])                   # tick 4: the close
            if pos == 0.0:
                exit_active = False
        # ---- 3. the script, on the close of bar i
        if pos == 0.0 and i >= warmup_bars:
            d = 1 if long_sig[i] else (-1 if short_sig[i] else 0)
            if d:
                sd = (sdl if d > 0 else sds)[i]
                td = (tdl if d > 0 else tds)[i]
                equity = initial_capital + net
                ok = sd == sd and td == td and sd > 0 and td > 0
                raw = max(min(equity * p.risk_pct / 100.0 / sd, equity * p.leverage_cap / c[i]), 0.0) if ok else 0.0
                if raw > 0:                             # Pine: ``if q > 0`` (na > 0 is false)
                    n_orders += 1
                    loss_d = _ticks(sd, tick) * tick if tick > 0 else sd
                    profit_d = _ticks(td, tick) * tick if tick > 0 else td
                    pending_entry = (d, _trunc(raw, qty_step), i, loss_d, profit_d)
                    entry_bar_var = i
                else:
                    n_skipped += 1
        if pos != 0.0 and i - entry_bar_var >= p.max_bars:
            pending_close = True

    trades = pd.DataFrame(rows, columns=TV_TRADE_COLUMNS)
    rejected = pd.DataFrame(rejects, columns=TV_REJECT_COLUMNS)
    open_trade = None
    if pos != 0.0:
        open_trade = {"side": "long" if pos > 0 else "short", "entry_time": index[entry_i],
                      "entry_price": entry_px, "qty": abs(pos)}
    summary = tv_summary(trades, initial_capital)
    notional = trades["qty"] * trades["entry_price"] if len(trades) else pd.Series(dtype="float64")
    summary.update({
        "n_entry_orders": n_orders, "n_rejected_margin": len(rejected), "n_skipped_no_qty": n_skipped,
        "open_trades": int(open_trade is not None), "pending_entry_at_end": int(pending_entry is not None),
        "mode": p.mode, "script": "v" + PINE_V2["version"], "warmup_bars": int(warmup_bars),
        "same_bar_exits": int((trades["exit_idx"] == trades["entry_idx"]).sum()) if len(trades) else 0,
        "max_leverage_at_fill": float((notional / trades["equity_before"]).max()) if len(trades) else math.nan,
    })
    return TVResult(trades=trades, rejected=rejected, summary=summary, open_trade=open_trade)
