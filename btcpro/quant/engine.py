"""محرك اختبار خلفي شمعةً بشمعة (تحليل فقط: لا يوجد هنا أي مسار لتنفيذ أوامر حقيقية).

A small bar-by-bar backtester in pure pandas/numpy with explicit, configurable fill rules so
results can be reconciled with TradingView and stressed with Exness-like costs.
It only SIMULATES trades on historical bars. It never talks to a broker.

Quick start
-----------
    from btcpro.quant import ta
    from btcpro.quant.engine import run_backtest, BTConfig, CostModel, make_signals

    def strategy(df):                       # receives CLOSED bars indexed by open time (UTC)
        atr = ta.atr(df, 14)
        e20 = ta.ema(df["close"], 20)
        return make_signals(df,
                            long=ta.crossover(df["close"], e20),
                            short=ta.crossunder(df["close"], e20),
                            stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    res = run_backtest(df, strategy, BTConfig(time_stop_bars=48, costs=CostModel.preset("exness_base")))
    res.trades, res.equity, res.metrics, res.rejected

Timeline of one bar (the contract every other module codes against)
-------------------------------------------------------------------
Signals are evaluated on the CLOSE of bar t (bar t is closed, nothing later is visible).

1. Open of bar j
   a. swap/funding is charged to a position that was already open before this open;
   b. a market exit decided at the close of j-1 (time stop, exit signal, opposite signal)
      fills at open[j];
   c. a market entry decided at the close of j-1 fills at open[j] (fill="next_open").
2. Inside bar j (only if the bracket is active, see ``exit_active_from``)
   * open beyond the stop  -> stop fills at the OPEN (gap, worse than the stop);
   * open beyond the target -> target fills at the OPEN (gap, better than the target);
   * otherwise low/high against stop/target; if both are touched in the same bar the order is
     unknown and ``intrabar`` decides: "worst" = stop first, "best" = target first,
     "tv" = TradingView's assumption (open nearer to high: open->high->low->close, otherwise
     open->low->high->close; a tie uses open->low->high->close, see "Uncertain").
     With a lower-timeframe frame (``ltf=``, the "magnifier") the order is read from it and the
     policy is only the fallback. The fill price stays the stop/target level.
3. Close of bar j
   * bars_held += 1, MAE/MFE updated with the bar's high/low;
   * breakeven / trailing / ``position_hook`` may move the stop (effective from bar j+1);
   * exit signal, then time stop (bars_held >= time_stop_bars) are decided: they fill at
     close[j] ("close") or at open[j+1] ("next_open");
   * if flat at this close, an entry signal on bar j is accepted.

A signal on bar t is acted on only if the account is flat at the close of t (TradingView
``if strategy.position_size == 0``). One position at a time, no pyramiding. If long and short
fire on the same bar, long wins (as in the Pine script's if/else).

``exit_active_from``
    "entry_bar": the bracket protects the position from the moment it is filled (Pine: the
        strategy.exit call is issued together with strategy.entry).
    "next_bar": the bracket is placed one script execution after the fill (Pine:
        ``if strategy.position_size != 0: strategy.exit(...)``). With fill="next_open" the entry
        bar itself is unprotected; with fill="close" the bar after the fill is unprotected.

``anchor``
    "signal_close": stop = close[t] -/+ stop_dist, target likewise (what the Pine lab script
        does, and what a published recommendation with absolute levels does).
    "fill": the same distances measured from the actual entry price.

Sizing (qty is in BTC)
    "risk":     qty = equity * risk_pct/100 / stop_dist   (stop_dist of the signal bar)
    "fraction": qty = equity * fraction / close[t]
    "fixed":    qty = fixed_qty
    then capped at max_leverage * equity / close[t] (or rejected, ``on_leverage_cap``; with
    ``leverage_price="fill"`` the limit is checked against the fill price instead), floored
    to ``lot_step`` and REFUSED when below ``min_lot`` (never rounded up). Refusals are returned
    in ``BacktestResult.rejected``. Equity is the realised balance at the signal close.
    ``compounding=False`` sizes the RISK from the initial capital; the leverage limit is still
    measured against the current equity (a margin rule does not know the starting balance).

Costs (``CostModel``), all linear in qty
    * spread: round-trip spread per BTC = combine(spread_usd, price * spread_bps/1e4) with
      combine = max (default) or sum. ``spread_split="half_half"`` pays half on entry and half
      on exit (bars treated as mid prices); "entry" pays all on entry.
    * slippage_bps: adverse, per side, on market fills and stop fills (not on target/limit
      fills unless ``slippage_on_limit``).
    * commission_pct: percent of filled notional per side.
    * carry_long_bps_8h / carry_short_bps_8h: charged on open[j]*qty at every 00:00/08:00/16:00
      UTC boundary crossed while the position is open (positive = cost, negative = credit).
      A real funding-rate series can be passed as ``funding=`` (long pays, short receives).
    Triggers always use the raw bars; costs only move fill prices. (A real CFD short is stopped
    on the ASK, i.e. slightly earlier: not modelled, see "Uncertain".)

Uncertain / not modelled (stated, not hidden)
---------------------------------------------
* TradingView tie rule when the open is exactly midway between high and low is not documented.
* TradingView's default margin (100%) does not fill entries whose notional exceeds equity and
  can margin-call open positions. The refusal is modelled (``max_leverage=1``,
  ``on_leverage_cap="reject"``, ``leverage_price="fill"``: see ``BTConfig.tv_phase2``); margin
  calls, the 0.00001 quantity step and tick rounding are not (pine_port.emulate_tv has them).
* Exness spread is not confirmed from the account, swap is unknown (docs/RESEARCH_PROTOCOL.md).
* Missing bars (exchange outages) are not filled: "next open" is the next existing bar, so an
  entry can fill hours after its signal, and ``time_stop_bars`` counts EXISTING bars, so a
  48-bar time stop lasts longer than 48 hours across a hole (up to 58 h in DEV 1h). Such trades
  are not removed; they are flagged: ``trades["missing_bars"]`` is the number of absent bar
  slots between the signal bar and the exit bar (0 = none) and ``meta["n_trades_across_gaps"]``
  counts them. Bars that exist but are incomplete (``n_live`` of data.load_klines) are not
  visible to the engine.
* Max drawdown is measured on bar closes (TradingView uses intrabar extremes: its figure is
  a little larger).
"""
from __future__ import annotations

import math
import time as _time
from bisect import bisect_left
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from . import metrics as _metrics

__all__ = [
    "CostModel", "COST_PRESETS", "BTConfig", "Signals", "make_signals", "as_signals",
    "BacktestResult", "run_backtest", "verify_no_lookahead", "PositionView",
    "Prepared", "TradePath", "prepare", "simulate_trade", "unit_economics",
    "TRADE_COLUMNS", "REJECT_COLUMNS",
]

_INF = float("inf")
_EIGHT_HOURS_NS = 8 * 3600 * 10**9

# exit reasons (ints inside the loop, strings in the trade list)
R_STOP, R_TARGET, R_TIME, R_SIGNAL, R_OPPOSITE, R_END = 1, 2, 3, 4, 5, 6
_REASON = {R_TARGET: "target", R_TIME: "time", R_SIGNAL: "signal", R_OPPOSITE: "opposite", R_END: "end"}
_STOP_KIND = {0: "stop", 1: "breakeven", 2: "trail"}          # reason text of a stop fill

TRADE_COLUMNS = [
    "side", "signal_time", "entry_time", "exit_time", "signal_idx", "entry_idx", "exit_idx",
    "entry_price", "entry_fill", "exit_price", "exit_fill", "qty", "notional",
    "stop_init", "target_init", "stop_dist", "risk_usd", "risk_pct",
    "pnl_gross", "cost_spread", "cost_slippage", "commission", "funding", "pnl",
    "r_multiple", "r_gross", "mae_r", "mfe_r", "bars_held", "exit_reason", "gap", "ambiguous",
    "resolved_by", "equity_before", "equity_after", "missing_bars",
]
REJECT_COLUMNS = [
    "signal_time", "signal_idx", "side", "reason", "equity", "price", "stop_dist",
    "qty_wanted", "lots_wanted", "min_lot", "risk_at_min_lot_usd", "risk_at_min_lot_pct",
]


# =========================================================================== costs

@dataclass(frozen=True)
class CostModel:
    """Trading costs. All fields are per 1 BTC or relative, so costs scale linearly with qty.

    commission_pct      percent of filled notional per side (0.03 means 0.03%).
    spread_usd          round-trip quoted spread in USD per BTC (absolute part).
    spread_bps          round-trip spread in basis points of the fill price (relative part).
    spread_combine      "max" -> max(spread_usd, price*spread_bps/1e4); "sum" -> their sum.
    spread_split        "half_half" (half on entry, half on exit) or "entry" (all on entry).
    slippage_bps        adverse slippage per side on market and stop fills.
    slippage_on_limit   also apply slippage to target (limit) fills. Default False.
    carry_long_bps_8h   swap/funding charged to longs per 8h boundary, bps of notional
    carry_short_bps_8h  (positive = cost, negative = credit). Unknown for Exness: default 0.
    """
    name: str = "custom"
    commission_pct: float = 0.0
    spread_usd: float = 0.0
    spread_bps: float = 0.0
    spread_combine: str = "max"
    spread_split: str = "half_half"
    slippage_bps: float = 0.0
    slippage_on_limit: bool = False
    carry_long_bps_8h: float = 0.0
    carry_short_bps_8h: float = 0.0

    def __post_init__(self):
        if self.spread_combine not in ("max", "sum"):
            raise ValueError("spread_combine must be 'max' or 'sum'")
        if self.spread_split not in ("half_half", "entry"):
            raise ValueError("spread_split must be 'half_half' or 'entry'")
        for f in ("commission_pct", "spread_usd", "spread_bps", "slippage_bps"):
            if getattr(self, f) < 0:
                raise ValueError(f"{f} must be >= 0")

    def spread_at(self, price: float) -> float:
        """Round-trip spread in USD per BTC at this price."""
        rel = price * self.spread_bps * 1e-4
        return max(self.spread_usd, rel) if self.spread_combine == "max" else self.spread_usd + rel

    def scaled(self, k: float, name: str | None = None) -> "CostModel":
        """Every cost magnitude multiplied by k (stress scenarios)."""
        def m(v: float) -> float:                        # 6.4 * 3 -> 19.2, not 19.200000000000003
            return round(v * k, 12)
        return replace(self, name=name or f"{self.name}x{k:g}",
                       commission_pct=m(self.commission_pct), spread_usd=m(self.spread_usd),
                       spread_bps=m(self.spread_bps), slippage_bps=m(self.slippage_bps),
                       carry_long_bps_8h=m(self.carry_long_bps_8h),
                       carry_short_bps_8h=m(self.carry_short_bps_8h))

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def preset(name: str) -> "CostModel":
        """Named scenarios of docs/RESEARCH_PROTOCOL.md section 3 (plus "zero" and the
        sensitivity-only "bps_only" of amendment 1, item 8)."""
        try:
            return COST_PRESETS[name]
        except KeyError:
            raise ValueError(f"unknown cost preset {name!r}; valid: {', '.join(COST_PRESETS)}") from None


def _build_presets() -> dict[str, CostModel]:
    # exness_base: spread = max(6.4 USD, 1.5 bps of price) for the whole round trip (half per
    # side) + 1 bp slippage per side. No separate commission; swap unknown (0).
    base = CostModel(name="exness_base", spread_usd=6.4, spread_bps=1.5, spread_combine="max",
                     spread_split="half_half", slippage_bps=1.0)
    return {
        "zero": CostModel(name="zero"),
        "tv_phase2": CostModel(name="tv_phase2", commission_pct=0.03),   # 0.03% per side, nothing else
        "exness_base": base,
        "stress2x": base.scaled(2.0, "stress2x"),
        "stress3x": base.scaled(3.0, "stress3x"),
        # bps_only (protocol amendment 1, item 8): the relative part of exness_base alone, i.e.
        # WITHOUT the 6.4 USD floor (a single 2024 reading that is ~9 bps at 2019-2020 prices):
        # 1.5 bps round-trip spread + 1 bp slippage per side. SENSITIVITY ONLY: no adoption
        # decision may rest on it until the real Exness spread has been measured.
        "bps_only": CostModel(name="bps_only", spread_usd=0.0, spread_bps=1.5, spread_combine="max",
                              spread_split="half_half", slippage_bps=1.0),
    }


COST_PRESETS: dict[str, CostModel] = _build_presets()


# =========================================================================== config

@dataclass(frozen=True)
class BTConfig:
    """Backtest configuration. See the module docstring for the exact semantics.

    Entries
        fill              "next_open" (TradingView default) | "close" (fill at the signal close).
        allow_long/short  drop signals of one side.
        on_opposite       what an opposite ENTRY signal does to an open position:
                          "ignore" | "close" (market exit) | "reverse" (exit and enter the other side).
    Sizing
        sizing            "risk" | "fraction" | "fixed".
        risk_pct          percent of equity risked between entry anchor and stop (sizing="risk").
        fraction          notional as a fraction of equity (sizing="fraction").
        fixed_qty         BTC per trade (sizing="fixed").
        compounding       size from current equity (True) or always from initial_capital (False).
        max_leverage      cap on notional / CURRENT equity (also when compounding is off); None = no cap.
        on_leverage_cap   "cap" (shrink to the cap) | "reject" (refuse the trade).
        leverage_price    price that measures the notional for max_leverage:
                          "signal_close" (default: what the trader knows when sizing) | "fill"
                          (broker-side check at the actual fill price, as TradingView's margin
                          emulation does; with fill="next_open" this is the next open).
        contract_size     BTC per lot (Exness BTCUSD: 1).
        min_lot, lot_step in lots; 0 disables. Floor to lot_step, refuse below min_lot.
        max_lot           optional upper bound in lots.
    Exits
        anchor            "signal_close" | "fill": reference price of stop_dist / tp_dist.
        intrabar          "worst" | "tv" | "best": order of stop/target touched in one bar.
        exit_active_from  "entry_bar" | "next_bar": when the bracket starts to protect.
        time_stop_bars    exit after this many bar closes in the position; None = off.
        time_stop_fill    "next_open" | "close"; None = same as ``fill``.
        breakeven_at_r    move the stop to entry (+ breakeven_offset_r * R) once the favourable
                          excursion reached this many R. R = initial stop distance.
        trail_r           trailing distance in R (a per-bar ``trail_dist`` in the signals overrides it).
        trail_ref         "extreme" (highest high / lowest low since entry) | "close".
        trail_activate_r  start trailing only after this favourable excursion in R.
        position_hook     callable(PositionView) run at every bar close while in a position; it may
                          set view.stop, view.target or view.exit_now. Changes act from the next bar.
        close_at_end      close a still-open position at the last close (reason "end"). False
                          leaves it out of the trade list (TradingView lists only closed trades).
    """
    initial_capital: float = 10_000.0
    costs: CostModel = COST_PRESETS["exness_base"]
    # entries
    fill: str = "next_open"
    allow_long: bool = True
    allow_short: bool = True
    on_opposite: str = "ignore"
    # sizing
    sizing: str = "risk"
    risk_pct: float = 1.0
    fraction: float = 1.0
    fixed_qty: float = 0.01
    compounding: bool = True
    max_leverage: float | None = 5.0
    on_leverage_cap: str = "cap"
    leverage_price: str = "signal_close"
    contract_size: float = 1.0
    min_lot: float = 0.0
    lot_step: float = 0.0
    max_lot: float | None = None
    # exits
    anchor: str = "signal_close"
    intrabar: str = "worst"
    exit_active_from: str = "entry_bar"
    time_stop_bars: int | None = None
    time_stop_fill: str | None = None
    breakeven_at_r: float | None = None
    breakeven_offset_r: float = 0.0
    trail_r: float | None = None
    trail_ref: str = "extreme"
    trail_activate_r: float | None = None
    position_hook: Callable[["PositionView"], None] | None = None
    close_at_end: bool = True

    def __post_init__(self):
        if isinstance(self.costs, str):
            object.__setattr__(self, "costs", CostModel.preset(self.costs))
        _choice("fill", self.fill, ("next_open", "close"))
        _choice("on_opposite", self.on_opposite, ("ignore", "close", "reverse"))
        _choice("sizing", self.sizing, ("risk", "fraction", "fixed"))
        _choice("on_leverage_cap", self.on_leverage_cap, ("cap", "reject"))
        _choice("leverage_price", self.leverage_price, ("signal_close", "fill"))
        _choice("anchor", self.anchor, ("signal_close", "fill"))
        _choice("intrabar", self.intrabar, ("worst", "tv", "best"))
        _choice("exit_active_from", self.exit_active_from, ("entry_bar", "next_bar"))
        _choice("trail_ref", self.trail_ref, ("extreme", "close"))
        if self.time_stop_fill is not None:
            _choice("time_stop_fill", self.time_stop_fill, ("next_open", "close"))
        if self.initial_capital <= 0:
            raise ValueError("initial_capital must be > 0")
        if self.time_stop_bars is not None and self.time_stop_bars < 1:
            raise ValueError("time_stop_bars must be >= 1 or None")
        if self.max_leverage is not None and self.max_leverage <= 0:
            raise ValueError("max_leverage must be > 0 or None")
        for f in ("risk_pct", "fraction", "fixed_qty", "contract_size"):
            if getattr(self, f) <= 0:
                raise ValueError(f"{f} must be > 0")
        if self.min_lot < 0 or self.lot_step < 0:
            raise ValueError("min_lot and lot_step must be >= 0")

    # ---- presets -----------------------------------------------------------
    @classmethod
    def tv_phase2(cls, *, as_run: bool = True, **overrides) -> "BTConfig":
        """Mirror of pine/btcpro_strategy_lab.pine (Phase 2), for reconciliation with TradingView.

        Common part: entry at the next open, stop/target anchored to the signal close, bracket
        placed only once position_size != 0 (the entry bar is unprotected), TradingView intrabar
        path, 48-bar time stop at the next open, risk 1%, commission 0.03% per side, the trade
        still open at the end is not listed.

        as_run=True (default): what TradingView actually executed. The script declares no margin,
            so Pine v6 uses 100%: an order whose notional exceeds equity is NOT filled. The
            script's "5x" cap therefore never acted; every signal with a stop tighter than 1% of
            price was silently dropped. Modelled as max_leverage=1 with on_leverage_cap="reject",
            checked at the fill price. On BINANCE:BTCUSDT 1h 2024-01-01..2025-06-30 this setting
            reproduces the five Phase-2 results of docs/STRATEGY_LAB.md: net profit within 0.1
            percentage point, profit factor within 0.01, and the same number of winning trades
            (inferred from TradingView's rounded win rate). TradingView lists 1-4 more
            non-winning trades per mode which this engine does not create: they are margin-call
            partial closes (verified: pine_port.emulate_tv models them and reproduces
            TradingView's 203/225/27/245/211 trades and net profit to the cent, while this
            engine gives 201/221/26/241/208, net within 8 USD; docs/FORENSICS.md section 4).
            With the entry bar protected the results do NOT match.
        as_run=False: what the script was meant to do (risk 1% capped at 5x leverage).
        """
        base = dict(initial_capital=10_000.0, costs=COST_PRESETS["tv_phase2"], fill="next_open",
                    sizing="risk", risk_pct=1.0, anchor="signal_close",
                    intrabar="tv", exit_active_from="next_bar", time_stop_bars=48,
                    time_stop_fill="next_open", close_at_end=False)
        if as_run:
            base.update(max_leverage=1.0, on_leverage_cap="reject", leverage_price="fill")
        else:
            base.update(max_leverage=5.0, on_leverage_cap="cap", leverage_price="signal_close")
        base.update(overrides)
        return cls(**base)

    @classmethod
    def research(cls, costs: str | CostModel = "exness_base", **overrides) -> "BTConfig":
        """Protocol defaults: next-open entry, worst-case intrabar order, protocol cost preset."""
        base = dict(costs=CostModel.preset(costs) if isinstance(costs, str) else costs,
                    fill="next_open", intrabar="worst", exit_active_from="entry_bar")
        base.update(overrides)
        return cls(**base)

    def with_costs(self, costs: str | CostModel) -> "BTConfig":
        return replace(self, costs=CostModel.preset(costs) if isinstance(costs, str) else costs)

    def to_dict(self) -> dict:
        """JSON-friendly description (for research/trials.jsonl)."""
        out: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "costs":
                v = v.to_dict()
            elif f.name == "position_hook":
                v = None if v is None else getattr(v, "__qualname__", repr(v))
            out[f.name] = v
        return out


def _choice(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


# =========================================================================== signals

@dataclass
class Signals:
    """Per-bar decisions, aligned with the bars (same length as df).

    long / short            bool: entry signal evaluated on the close of that bar.
    stop_dist_long/short    float USD distance from the anchor to the stop (> 0); NaN = no stop.
    tp_dist_long/short      float USD distance from the anchor to the target (> 0); NaN = no target.
    exit_long / exit_short  optional bool: market exit of an open long/short, decided at the close.
    trail_dist              optional float USD trailing distance per bar (e.g. 3*ATR).

    Distances must be defined on every bar where a signal can fire. For the random-entry
    benchmark (btcpro.quant.stats) they should be defined on EVERY bar (e.g. ATR based).
    """
    long: np.ndarray
    short: np.ndarray
    stop_dist_long: np.ndarray
    stop_dist_short: np.ndarray
    tp_dist_long: np.ndarray
    tp_dist_short: np.ndarray
    exit_long: np.ndarray | None = None
    exit_short: np.ndarray | None = None
    trail_dist: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.long)


_SIGNAL_KEYS = ("long", "short", "stop_dist", "tp_dist", "stop_dist_long", "stop_dist_short",
                "tp_dist_long", "tp_dist_short", "stop_long", "stop_short", "tp_long", "tp_short",
                "exit_long", "exit_short", "trail_dist")


def _col(value, df: pd.DataFrame, kind: str) -> np.ndarray:
    """Align one signal column with df and convert it to a bool or float array."""
    n = len(df)
    if isinstance(value, pd.Series):
        if len(value) != n or not value.index.equals(df.index):
            raise ValueError("signal Series must have exactly the index of the bars")
        value = value.to_numpy()
    arr = np.asarray(value)
    if arr.ndim == 0:
        arr = np.full(n, arr.item())
    if arr.shape != (n,):
        raise ValueError(f"signal column has shape {arr.shape}, expected ({n},)")
    if kind == "bool":
        if arr.dtype == bool:
            return arr.copy()
        a = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        return np.nan_to_num(a, nan=0.0) != 0.0
    return pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype="float64", na_value=np.nan).copy()


def make_signals(df: pd.DataFrame, *, long=None, short=None, stop_dist=None, tp_dist=None,
                 stop_dist_long=None, stop_dist_short=None, tp_dist_long=None, tp_dist_short=None,
                 stop_long=None, stop_short=None, tp_long=None, tp_short=None,
                 exit_long=None, exit_short=None, trail_dist=None) -> Signals:
    """Build ``Signals`` from Series / arrays / scalars aligned with ``df``.

    ``stop_dist`` / ``tp_dist`` apply to both sides unless the side-specific argument is given.
    Absolute levels (``stop_long`` = price of the long stop on the signal bar, etc.) are
    converted to distances from that bar's close; a level on the wrong side becomes NaN.
    """
    n = len(df)
    close = df["close"].to_numpy(dtype="float64")
    nan = np.full(n, np.nan)

    def pick(side_value, both_value, level, sign):
        if side_value is not None:
            return _col(side_value, df, "float")
        if level is not None:
            dist = sign * (close - _col(level, df, "float"))
            return np.where(dist > 0, dist, np.nan)
        if both_value is not None:
            return _col(both_value, df, "float")
        return nan.copy()

    return Signals(
        long=_col(long, df, "bool") if long is not None else np.zeros(n, dtype=bool),
        short=_col(short, df, "bool") if short is not None else np.zeros(n, dtype=bool),
        stop_dist_long=pick(stop_dist_long, stop_dist, stop_long, +1.0),
        stop_dist_short=pick(stop_dist_short, stop_dist, stop_short, -1.0),
        tp_dist_long=pick(tp_dist_long, tp_dist, tp_long, -1.0),
        tp_dist_short=pick(tp_dist_short, tp_dist, tp_short, +1.0),
        exit_long=_col(exit_long, df, "bool") if exit_long is not None else None,
        exit_short=_col(exit_short, df, "bool") if exit_short is not None else None,
        trail_dist=_col(trail_dist, df, "float") if trail_dist is not None else None,
    )


def as_signals(obj, df: pd.DataFrame) -> Signals:
    """Normalise a strategy output: Signals | DataFrame | mapping | callable(df) | object with
    ``generate_signals(df)``. DataFrame/mapping keys are the keyword names of ``make_signals``."""
    if isinstance(obj, Signals):
        if len(obj) != len(df):
            raise ValueError("Signals length differs from the number of bars")
        return obj
    if hasattr(obj, "generate_signals"):
        return as_signals(obj.generate_signals(df), df)
    if callable(obj) and not isinstance(obj, (pd.DataFrame, Mapping)):
        return as_signals(obj(df), df)
    if isinstance(obj, pd.DataFrame):
        if len(obj) != len(df) or not obj.index.equals(df.index):
            raise ValueError("signal frame must have exactly the index of the bars")
        cols = {c: obj[c] for c in obj.columns}
    elif isinstance(obj, Mapping):
        cols = dict(obj)
    else:
        raise TypeError(f"cannot interpret {type(obj).__name__} as signals")
    unknown = sorted(set(cols) - set(_SIGNAL_KEYS))
    if unknown:
        raise ValueError(f"unknown signal columns {unknown}; valid: {', '.join(_SIGNAL_KEYS)}")
    return make_signals(df, **cols)


# =========================================================================== prepared arrays

class PositionView:
    """What ``position_hook`` sees at a bar close (only closed-bar information).

    Read: i (bar position), time, side, entry_idx, entry_price, stop_dist (initial, NaN if none),
    bars_held, high_since / low_since (extremes since entry), close.
    Write: ``stop`` and ``target`` (price or None; effective from the next bar; a stop changed by
    the hook is reported with exit reason "trail"), ``exit_now = True`` (market exit like an exit
    signal, reason "signal").
    """
    __slots__ = ("i", "time", "side", "entry_idx", "entry_price", "stop", "target", "stop_dist",
                 "bars_held", "high_since", "low_since", "close", "exit_now")

    def __repr__(self) -> str:
        return "PositionView(" + ", ".join(f"{k}={getattr(self, k, None)!r}" for k in self.__slots__) + ")"


class Prepared:
    """Arrays and flags computed once per (bars, signals, config).

    Advanced API used by ``run_backtest`` and by btcpro.quant.stats (random-entry benchmark):
    ``prepare`` -> ``simulate_trade`` -> ``unit_economics``.
    """
    __slots__ = (
        "cfg", "n", "index", "t_ns", "bar_ns", "o", "h", "l", "c", "o_np", "c_np",
        "long", "short", "sdl", "sds", "tdl", "tds", "ex_long", "ex_short", "trail",
        "cum_long", "cum_short", "ltf_t", "ltf_o", "ltf_h", "ltf_l",
        "next_open", "exit_entry_bar", "anchor_signal", "policy", "tsb", "time_at_close",
        "be_at", "be_off", "trail_r", "trail_extreme", "trail_act", "hook", "manage",
        "c_comm", "spread_usd", "spread_rel", "spread_max", "sp_entry", "sp_exit", "slip",
        "slip_limit",
    )


def _validate_bars(df: pd.DataFrame) -> None:
    missing = [c for c in ("open", "high", "low", "close") if c not in df.columns]
    if missing:
        raise ValueError(f"bars are missing columns {missing}")
    if len(df) == 0:
        raise ValueError("no bars")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("bar index must be strictly increasing (open times, UTC)")
    ohlc = df[["open", "high", "low", "close"]].to_numpy(dtype="float64")
    if not np.isfinite(ohlc).all():
        raise ValueError("bars contain NaN/inf prices; a missing bar must be an absent row")
    if (ohlc <= 0).any():
        raise ValueError("bars contain non-positive prices")
    if (ohlc[:, 1] < ohlc[:, [0, 3]].max(axis=1)).any() or (ohlc[:, 2] > ohlc[:, [0, 3]].min(axis=1)).any():
        raise ValueError("bars violate high >= max(open, close) or low <= min(open, close)")


def _times_ns(index: pd.Index) -> np.ndarray | None:
    if not isinstance(index, pd.DatetimeIndex):
        return None
    idx = index.tz_localize("UTC") if index.tz is None else index.tz_convert("UTC")
    return idx.as_unit("ns").asi8


def prepare(df: pd.DataFrame, strategy_or_signals, cfg: BTConfig | None = None, *,
            ltf: pd.DataFrame | None = None, funding: pd.Series | None = None) -> Prepared:
    """Validate the inputs and precompute everything the per-trade loop needs."""
    cfg = cfg or BTConfig()
    _validate_bars(df)
    sig = as_signals(strategy_or_signals, df)
    P = Prepared()
    P.cfg, P.n, P.index = cfg, len(df), df.index
    P.t_ns = _times_ns(df.index)
    P.bar_ns = int(np.median(np.diff(P.t_ns))) if P.t_ns is not None and P.n > 1 else 0
    P.o_np = df["open"].to_numpy(dtype="float64")
    P.c_np = df["close"].to_numpy(dtype="float64")
    P.o, P.c = P.o_np.tolist(), P.c_np.tolist()
    P.h, P.l = df["high"].to_numpy(dtype="float64").tolist(), df["low"].to_numpy(dtype="float64").tolist()

    P.long = sig.long & cfg.allow_long
    P.short = sig.short & cfg.allow_short
    P.sdl, P.sds = sig.stop_dist_long.tolist(), sig.stop_dist_short.tolist()
    P.tdl, P.tds = sig.tp_dist_long.tolist(), sig.tp_dist_short.tolist()
    P.trail = None if sig.trail_dist is None else sig.trail_dist.tolist()

    # exit codes per side: 0 none, R_SIGNAL custom exit, R_OPPOSITE opposite entry signal
    def exits(custom, opposite):
        code = np.zeros(P.n, dtype=np.int8)
        if cfg.on_opposite != "ignore":
            code[opposite] = R_OPPOSITE
        if custom is not None:
            code[custom] = R_SIGNAL                    # a custom exit outranks the opposite signal
        return code.tolist() if code.any() else None
    P.ex_long = exits(sig.exit_long, P.short & ~P.long)
    P.ex_short = exits(sig.exit_short, P.long)         # long wins a tie, so a long signal is "opposite" for a short

    # carry / funding: fraction of notional charged at the open of bar i to a position already open
    cm = cfg.costs
    P.cum_long = P.cum_short = None
    if cm.carry_long_bps_8h or cm.carry_short_bps_8h or funding is not None:
        if P.t_ns is None:
            raise ValueError("carry/funding needs a DatetimeIndex")
        k = P.t_ns // _EIGHT_HOURS_NS
        crossed = np.diff(k, prepend=k[0]).astype("float64")      # 8h boundaries in (t[i-1], t[i]]
        fl = crossed * cm.carry_long_bps_8h * 1e-4
        fs = crossed * cm.carry_short_bps_8h * 1e-4
        if funding is not None:
            ft = _times_ns(pd.DatetimeIndex(funding.index))
            rate = funding.to_numpy(dtype="float64")
            pos = np.searchsorted(P.t_ns, ft, side="left")        # first bar opening at/after settlement
            ok = (pos > 0) & (pos < P.n) & np.isfinite(rate)
            np.add.at(fl, pos[ok], rate[ok])                      # positive rate: long pays
            np.add.at(fs, pos[ok], -rate[ok])                     # ... and short receives
        P.cum_long = np.cumsum(fl * P.o_np)
        P.cum_short = np.cumsum(fs * P.o_np)

    # magnifier
    P.ltf_t = P.ltf_o = P.ltf_h = P.ltf_l = None
    if ltf is not None:
        if P.t_ns is None:
            raise ValueError("the magnifier needs a DatetimeIndex on the bars")
        lt = _times_ns(ltf.index)
        if lt is None or np.any(np.diff(lt) <= 0):
            raise ValueError("ltf must have a strictly increasing DatetimeIndex")
        P.ltf_t = lt.tolist()
        P.ltf_o = ltf["open"].to_numpy(dtype="float64").tolist()
        P.ltf_h = ltf["high"].to_numpy(dtype="float64").tolist()
        P.ltf_l = ltf["low"].to_numpy(dtype="float64").tolist()

    P.next_open = cfg.fill == "next_open"
    P.exit_entry_bar = cfg.exit_active_from == "entry_bar"
    P.anchor_signal = cfg.anchor == "signal_close"
    P.policy = cfg.intrabar
    P.tsb = cfg.time_stop_bars or 0
    P.time_at_close = (cfg.time_stop_fill or cfg.fill) == "close"
    P.be_at, P.be_off = cfg.breakeven_at_r, cfg.breakeven_offset_r
    P.trail_r, P.trail_extreme, P.trail_act = cfg.trail_r, cfg.trail_ref == "extreme", cfg.trail_activate_r
    P.hook = cfg.position_hook
    P.manage = (P.be_at is not None or P.trail_r is not None or P.trail is not None or P.hook is not None)
    P.c_comm = cm.commission_pct / 100.0
    P.spread_usd, P.spread_rel, P.spread_max = cm.spread_usd, cm.spread_bps * 1e-4, cm.spread_combine == "max"
    P.sp_entry, P.sp_exit = (0.5, 0.5) if cm.spread_split == "half_half" else (1.0, 0.0)
    P.slip, P.slip_limit = cm.slippage_bps * 1e-4, cm.slippage_on_limit
    return P


# =========================================================================== one trade

@dataclass(slots=True)
class TradePath:
    """Price path of one simulated trade, before sizing and costs (prices are raw bar prices)."""
    signal_idx: int
    entry_idx: int
    exit_idx: int
    direction: int            # +1 long, -1 short
    entry_price: float
    exit_price: float
    reason: int               # R_* code
    stop_kind: int            # 0 initial stop, 1 breakeven, 2 trailing (meaningful when reason == R_STOP)
    gap: bool                 # exit filled at an open beyond the level
    ambiguous: bool           # stop and target touched in the same bar
    resolved_by: str          # "" | "policy" | "magnifier"
    bars_held: int            # bar closes passed while in the position
    high_since: float
    low_since: float
    stop_init: float          # NaN if none
    target_init: float        # NaN if none
    stop_dist: float          # NaN if none
    free_idx: int             # first bar whose close can accept a new entry signal
    decision_idx: int         # bar whose close decided a market exit (-1 for bracket/end exits)

    @property
    def reason_text(self) -> str:
        return _STOP_KIND[self.stop_kind] if self.reason == R_STOP else _REASON[self.reason]


def _bracket(o: float, h: float, l: float, stop: float, target: float, d: int, policy: str):
    """Resolve a bar that touches the stop and/or the target.

    Returns (fill_price, is_stop, gap, ambiguous). Caller guarantees at least one level is touched.
    """
    if d > 0:
        if o <= stop:
            return o, True, True, False
        if o >= target:
            return o, False, True, False
        hit_stop, hit_target = l <= stop, h >= target
    else:
        if o >= stop:
            return o, True, True, False
        if o <= target:
            return o, False, True, False
        hit_stop, hit_target = h >= stop, l <= target
    if hit_stop and hit_target:
        return (stop, True, False, True) if _stop_first(o, h, l, d, policy) else (target, False, False, True)
    if hit_stop:
        return stop, True, False, False
    return target, False, False, False


def _stop_first(o: float, h: float, l: float, d: int, policy: str) -> bool:
    if policy == "worst":
        return True
    if policy == "best":
        return False
    high_first = (h - o) < (o - l)          # TradingView: open nearer to high -> open, high, low, close
    return (not high_first) if d > 0 else high_first


def _magnify(P: Prepared, j: int, d: int, stop: float, target: float):
    """Order of stop/target inside bar j from the lower timeframe: True = stop first,
    False = target first, None = cannot tell (no sub-bars, or neither level seen there)."""
    t0 = P.t_ns[j]
    t1 = t0 + P.bar_ns
    if j + 1 < P.n and P.t_ns[j + 1] < t1:
        t1 = P.t_ns[j + 1]
    lt = P.ltf_t
    for k in range(bisect_left(lt, t0), bisect_left(lt, t1)):
        h, l = P.ltf_h[k], P.ltf_l[k]
        if d > 0:
            hit_stop, hit_target = l <= stop, h >= target
        else:
            hit_stop, hit_target = h >= stop, l <= target
        if hit_stop and hit_target:
            return _stop_first(P.ltf_o[k], h, l, d, P.policy)     # still one bar: policy on the sub-bar
        if hit_stop:
            return True
        if hit_target:
            return False
    return None


def simulate_trade(P: Prepared, s: int, d: int) -> TradePath | None:
    """Follow one trade from the entry signal on bar ``s`` (direction d = +1/-1) to its exit.

    Independent of account size. Returns None when there is no bar left after the signal bar
    (the entry cannot fill, or it would have no life at all).
    """
    n, O, H, L, C = P.n, P.o, P.h, P.l, P.c
    if P.next_open:
        e = s + 1
        if e >= n:
            return None
        p_entry = O[e]
        j = e
        first_exit = e if P.exit_entry_bar else e + 1
    else:
        if s >= n - 1:
            return None
        e = s
        p_entry = C[s]
        j = s + 1
        first_exit = s + 1 if P.exit_entry_bar else s + 2

    sd = (P.sdl if d > 0 else P.sds)[s]
    td = (P.tdl if d > 0 else P.tds)[s]
    has_sd = sd == sd and 0.0 < sd < _INF
    has_td = td == td and 0.0 < td < _INF
    anchor = C[s] if P.anchor_signal else p_entry
    stop = anchor - d * sd if has_sd else -d * _INF
    target = anchor + d * td if has_td else d * _INF
    stop_init = stop if has_sd else math.nan
    target_init = target if has_td else math.nan
    if not has_sd:
        sd = math.nan

    ex = P.ex_long if d > 0 else P.ex_short
    tsb, policy, manage = P.tsb, P.policy, P.manage
    hi = lo = p_entry
    bars = 0
    pending = 0
    stop_kind = 0
    decision = -1
    view = None
    reason = R_END
    gap = amb = False
    resolved = ""
    x = n - 1
    p_exit = C[n - 1]
    free = n

    while j < n:
        o = O[j]
        if pending:                                     # market exit decided at the previous close
            p_exit, reason, x, free = o, pending, j, j
            if o > hi:
                hi = o
            if o < lo:
                lo = o
            break
        h = H[j]
        l = L[j]
        if j >= first_exit and ((l <= stop or h >= target) if d > 0 else (h >= stop or l <= target)):
            p_exit, is_stop, gap, amb = _bracket(o, h, l, stop, target, d, policy)
            if amb:
                resolved = "policy"
                if P.ltf_t is not None:
                    first = _magnify(P, j, d, stop, target)
                    if first is not None:
                        is_stop, resolved = first, "magnifier"
                        p_exit = stop if is_stop else target
            reason, x, free = (R_STOP if is_stop else R_TARGET), j, j
            hi = max(hi, o, p_exit)                     # only the open and the fill are certain on the exit bar
            lo = min(lo, o, p_exit)
            break

        # ---- close of bar j: still in the position
        bars += 1
        if h > hi:
            hi = h
        if l < lo:
            lo = l
        exit_now = False
        if manage:
            fav = (hi - p_entry) if d > 0 else (p_entry - lo)
            if P.be_at is not None and has_sd and fav >= P.be_at * sd:
                new = p_entry + d * P.be_off * sd
                if d * (new - stop) > 0:
                    stop, stop_kind = new, 1
            dist = P.trail[j] if P.trail is not None else (P.trail_r * sd if P.trail_r is not None and has_sd else math.nan)
            if dist == dist and dist > 0 and (P.trail_act is None or (has_sd and fav >= P.trail_act * sd)):
                ref = (hi if d > 0 else lo) if P.trail_extreme else C[j]
                new = ref - d * dist
                if d * (new - stop) > 0:
                    stop, stop_kind = new, 2
            if P.hook is not None:
                if view is None:
                    view = PositionView()
                    view.side = "long" if d > 0 else "short"
                    view.entry_idx, view.entry_price, view.stop_dist = e, p_entry, sd
                view.i, view.time, view.bars_held, view.close = j, P.index[j], bars, C[j]
                view.high_since, view.low_since, view.exit_now = hi, lo, False
                view.stop = None if abs(stop) == _INF else stop
                view.target = None if abs(target) == _INF else target
                P.hook(view)
                new_stop = -d * _INF if view.stop is None else float(view.stop)
                if new_stop != stop:
                    stop, stop_kind = new_stop, 2
                target = d * _INF if view.target is None else float(view.target)
                exit_now = bool(view.exit_now)

        code = R_SIGNAL if exit_now else (ex[j] if ex is not None else 0)
        if code:
            decision = j
            if P.next_open:
                pending = code
            else:
                p_exit, reason, x, free = C[j], code, j, j + 1
                break
        elif tsb and bars >= tsb:
            decision = j
            if P.time_at_close:
                p_exit, reason, x, free = C[j], R_TIME, j, j + 1
                break
            pending = R_TIME
        j += 1

    return TradePath(s, e, x, d, p_entry, p_exit, reason, stop_kind, gap, amb, resolved, bars,
                     hi, lo, stop_init, target_init, sd, free, decision)


def unit_economics(P: Prepared, tp: TradePath) -> tuple[float, float, float, float, float, float, float, float]:
    """Costs and P&L of a trade path for qty = 1 BTC.

    Returns (entry_fill, exit_fill, spread, slippage, commission_entry, commission_exit,
    funding, pnl_net). Multiply the last six by qty for the trade's dollars.
    """
    d = tp.direction
    pe, px = tp.entry_price, tp.exit_price
    rel_e, rel_x = pe * P.spread_rel, px * P.spread_rel
    sp_e = (max(P.spread_usd, rel_e) if P.spread_max else P.spread_usd + rel_e) * P.sp_entry
    sp_x = (max(P.spread_usd, rel_x) if P.spread_max else P.spread_usd + rel_x) * P.sp_exit
    sl_e = pe * P.slip
    sl_x = px * P.slip if (tp.reason != R_TARGET or P.slip_limit) else 0.0
    entry_fill = pe + d * (sp_e + sl_e)
    exit_fill = px - d * (sp_x + sl_x)
    comm_e = P.c_comm * entry_fill
    comm_x = P.c_comm * exit_fill
    fund = 0.0
    if P.cum_long is not None:
        cum = P.cum_long if d > 0 else P.cum_short
        fund = float(cum[tp.exit_idx] - cum[tp.entry_idx])
    pnl = d * (exit_fill - entry_fill) - comm_e - comm_x - fund
    return entry_fill, exit_fill, sp_e + sp_x, sl_e + sl_x, comm_e, comm_x, fund, pnl


# =========================================================================== sizing

def _floor_lots(lots: float, step: float) -> float:
    if step <= 0:
        return lots
    return round(math.floor(lots / step + 1e-9) * step, 12)


def _size(cfg: BTConfig, equity: float, price: float, sd: float, lev_price: float | None = None,
          cap_equity: float | None = None):
    """-> (qty_btc, reject_reason | None, details). Never rounds up.

    equity is the sizing base (current equity, or the initial capital when compounding is off);
    price is the signal close (used by "fraction"); lev_price measures the notional for the
    leverage limit (defaults to price); cap_equity is the equity the leverage limit is measured
    against (defaults to equity). A margin rule works on the REAL equity: run_backtest always
    passes the current one, so with compounding off a shrunken account cannot exceed max_leverage."""
    info = {"qty_wanted": math.nan, "lots_wanted": math.nan, "risk_min_usd": math.nan}
    if not (equity > 0):
        return 0.0, "no_equity", info
    if cfg.sizing == "risk":
        if not (sd == sd and sd > 0):
            return 0.0, "no_stop", info
        qty = equity * cfg.risk_pct / 100.0 / sd
    elif cfg.sizing == "fraction":
        qty = equity * cfg.fraction / price
    else:
        qty = cfg.fixed_qty
    info["qty_wanted"] = qty
    info["lots_wanted"] = qty / cfg.contract_size
    if cfg.min_lot > 0 and sd == sd:
        info["risk_min_usd"] = cfg.min_lot * cfg.contract_size * sd
    if cfg.max_leverage is not None:
        cap = cfg.max_leverage * (equity if cap_equity is None else cap_equity) / (price if lev_price is None else lev_price)
        if qty > cap:
            if cfg.on_leverage_cap == "reject":
                return 0.0, "leverage_cap", info
            qty = cap
    lots = qty / cfg.contract_size
    if cfg.max_lot is not None and lots > cfg.max_lot:
        lots = cfg.max_lot
    lots = _floor_lots(lots, cfg.lot_step)
    if cfg.min_lot > 0 and lots < cfg.min_lot - 1e-12:
        return 0.0, "below_min_lot", info
    if lots <= 0:
        return 0.0, "zero_qty", info
    return lots * cfg.contract_size, None, info


# =========================================================================== result

@dataclass
class BacktestResult:
    """Output of ``run_backtest``.

    trades    one row per closed trade (columns: ``TRADE_COLUMNS``). Times are bar-OPEN times of
              the bar in which the fill happened; ``*_price`` are raw bar prices, ``*_fill``
              include spread and slippage; pnl = pnl_gross - cost_spread - cost_slippage -
              commission - funding; r_multiple = pnl / (qty * stop_dist). ``missing_bars`` =
              absent bar slots (data holes) between the signal bar and the exit bar.
    equity    mark-to-market equity at each bar CLOSE (index = bar open time).
    metrics   see btcpro.quant.metrics.compute_metrics.
    rejected  signals refused by sizing (columns: ``REJECT_COLUMNS``).
    cfg       the configuration used.
    meta      bar count, period, signal counts, ambiguity counts, trades that lived through a
              data hole, buy & hold, runtime.
    """
    trades: pd.DataFrame
    equity: pd.Series
    metrics: dict
    rejected: pd.DataFrame
    cfg: BTConfig
    meta: dict = field(default_factory=dict)

    def summary(self) -> str:
        return _metrics.format_summary(self.metrics)


def run_backtest(df: pd.DataFrame, strategy_or_signals, cfg: BTConfig | None = None, *,
                 ltf: pd.DataFrame | None = None, funding: pd.Series | None = None) -> BacktestResult:
    """Simulate a strategy on closed bars.

    df                    bars indexed by UTC open time with open, high, low, close (volume optional).
    strategy_or_signals   ``Signals``, a DataFrame/dict with ``make_signals`` keys, a callable
                          ``f(df) -> signals`` or an object with ``generate_signals(df)``.
    cfg                   ``BTConfig`` (default: protocol defaults with the exness_base costs).
    ltf                   optional lower-timeframe bars (e.g. 1m) covering the same period: used
                          only to order a stop and a target touched in the same bar.
    funding               optional Series of funding rates (fraction per settlement, index =
                          settlement time UTC): long pays a positive rate, short receives it.

    The strategy sees the whole frame at once: the engine cannot stop it from peeking ahead.
    Run ``verify_no_lookahead`` on every new strategy (and read what a pass does not cover).
    """
    t_start = _time.perf_counter()
    cfg = cfg or BTConfig()
    P = prepare(df, strategy_or_signals, cfg, ltf=ltf, funding=funding)
    n = P.n
    C = P.c
    index = P.index
    reverse = cfg.on_opposite == "reverse"
    lev_at_fill = cfg.leverage_price == "fill"
    t_ns, bar_ns = P.t_ns, (P.bar_ns if P.t_ns is not None else 0)   # for the data-hole flag

    candidates = np.flatnonzero(P.long | P.short)
    long_sig = P.long
    eq = np.full(n, np.nan)
    balance = float(cfg.initial_capital)
    rows: list[tuple] = []
    rejects: list[tuple] = []
    free_from = 0
    forced: tuple[int, int] | None = None
    n_processed = 0
    open_trade = False

    while True:
        if forced is not None:
            # reversal: the new side is decided on the same close that closed the old one, so the
            # equity known at that moment is the mark-to-market value of the old position
            s, d = forced
            forced = None
            known_equity = float(eq[s])
        else:
            k = int(np.searchsorted(candidates, free_from, side="left"))
            if k >= candidates.size:
                break
            s = int(candidates[k])
            d = 1 if long_sig[s] else -1
            known_equity = balance
        free_from = s + 1
        if s >= n - 1:                                  # signal on the last bar: nothing can fill
            continue
        n_processed += 1
        equity_now = balance                            # realised balance: the accounting base
        sd = (P.sdl if d > 0 else P.sds)[s]
        size_equity = known_equity if (cfg.compounding or known_equity <= 0) else float(cfg.initial_capital)
        lev_price = P.o[s + 1] if (lev_at_fill and P.next_open) else C[s]
        qty, why, info = _size(cfg, size_equity, C[s], sd, lev_price, known_equity)
        if why is not None:
            risk_min = info["risk_min_usd"]
            rejects.append((index[s], s, "long" if d > 0 else "short", why, known_equity, C[s], sd,
                            info["qty_wanted"], info["lots_wanted"], cfg.min_lot, risk_min,
                            risk_min / known_equity * 100.0 if known_equity > 0 else math.nan))
            continue
        tp = simulate_trade(P, s, d)
        entry_fill, exit_fill, sp, sl, comm_e, comm_x, fund, pnl_u = unit_economics(P, tp)
        e, x = tp.entry_idx, tp.exit_idx
        a = e                                           # first bar whose close sees the position
        still_open = tp.reason == R_END and not cfg.close_at_end
        seg_end = n if still_open else x
        if seg_end > a:
            mtm = d * (P.c_np[a:seg_end] - entry_fill) - comm_e
            if P.cum_long is not None:
                cum = P.cum_long if d > 0 else P.cum_short
                mtm = mtm - (cum[a:seg_end] - cum[a])
            eq[a:seg_end] = equity_now + qty * mtm
        if still_open:
            open_trade = True
            break
        pnl = qty * pnl_u
        after = equity_now + pnl
        eq[x] = after
        sd_ok = tp.stop_dist == tp.stop_dist
        risk_usd = qty * tp.stop_dist if sd_ok else math.nan
        gross = qty * d * (tp.exit_price - tp.entry_price)
        if d > 0:
            mfe, mae = tp.high_since - tp.entry_price, tp.entry_price - tp.low_since
        else:
            mfe, mae = tp.entry_price - tp.low_since, tp.high_since - tp.entry_price
        rows.append((
            "long" if d > 0 else "short", index[s], index[e], index[x], s, e, x,
            tp.entry_price, entry_fill, tp.exit_price, exit_fill, qty, qty * entry_fill,
            tp.stop_init, tp.target_init, tp.stop_dist, risk_usd,
            risk_usd / equity_now * 100.0 if sd_ok else math.nan,
            gross, qty * sp, qty * sl, qty * (comm_e + comm_x), qty * fund, pnl,
            pnl / risk_usd if sd_ok else math.nan,
            gross / risk_usd if sd_ok else math.nan,
            mae / tp.stop_dist if sd_ok else math.nan,
            mfe / tp.stop_dist if sd_ok else math.nan,
            tp.bars_held, tp.reason_text, tp.gap, tp.ambiguous, tp.resolved_by, equity_now, after,
            int(round((t_ns[x] - t_ns[s]) / bar_ns)) - (x - s) if bar_ns else 0,
        ))
        balance = after
        free_from = max(tp.free_idx, s + 1)
        if reverse and tp.reason == R_OPPOSITE:
            forced = (tp.decision_idx, -d)

    equity = pd.Series(eq, index=index, name="equity").ffill().fillna(float(cfg.initial_capital))
    trades = pd.DataFrame(rows, columns=TRADE_COLUMNS)
    rejected = pd.DataFrame(rejects, columns=REJECT_COLUMNS)
    metrics = _metrics.compute_metrics(trades, equity, cfg.initial_capital, rejected=rejected)
    meta = {
        "n_bars": n,
        "start": index[0], "end": index[-1],
        "n_signal_bars": int(candidates.size),
        "n_signals_long": int(P.long.sum()), "n_signals_short": int(P.short.sum()),
        # entry-signal bars that were not acted on: a position was open, or no bar left to fill
        "n_signals_skipped": int(candidates.size - n_processed),
        "n_ambiguous": int(trades["ambiguous"].sum()) if len(trades) else 0,
        "n_magnified": int((trades["resolved_by"] == "magnifier").sum()) if len(trades) else 0,
        "n_trades_across_gaps": int((trades["missing_bars"] > 0).sum()) if len(trades) else 0,
        "open_trade_at_end": open_trade,
        "buy_hold_return_pct": (C[-1] / P.o[0] - 1.0) * 100.0,
        "costs": cfg.costs.name,
        "elapsed_s": _time.perf_counter() - t_start,
    }
    return BacktestResult(trades=trades, equity=equity, metrics=metrics, rejected=rejected, cfg=cfg, meta=meta)


# =========================================================================== lookahead check

def _signal_difference(part: Signals, full: Signals, k: int, rtol: float):
    """First difference between the signals of a truncated run (k bars) and rows < k of the full
    run: (field name, bar position, truncated value, full value), or None when they agree."""
    for f in fields(Signals):
        a, b = getattr(part, f.name), getattr(full, f.name)
        if (a is None) != (b is None):
            return f.name, -1, a is not None, b is not None
        if a is None:
            continue
        b = b[:k]
        same = (a == b) if a.dtype == bool else (np.isclose(a, b, rtol=rtol, atol=0.0) | (np.isnan(a) & np.isnan(b)))
        if not same.all():
            bad = int(np.flatnonzero(~same)[0])
            return f.name, bad, a[bad], b[bad]
    return None


def verify_no_lookahead(df: pd.DataFrame, strategy, cfg: BTConfig | None = None, *,
                        cuts: list[int] | None = None, n_cuts: int = 4, rtol: float = 1e-9,
                        n_signal_cuts: int | None = 200, n_random_cuts: int | None = None,
                        seed: int = 0, first_cut: int = 0) -> dict:
    """Re-run ``strategy`` on truncated histories and check that the past does not change.

    For a cut k the strategy only receives ``df.iloc[:k]``; whatever it says about bars < k must
    equal what the full run says about them. A k-bar peek changes only the LAST k rows before a
    cut, and only on bars where the peek matters, so a handful of cuts cannot see a sparse leak
    (independent review, 2026-12: with 4 cuts a one-bar peek with PF 3.3 and the classic
    higher-timeframe open-time forward-fill with PF 6.7 passed in 68-75 % of the cut sets).
    Three layers are therefore used:

      1. signal-anchored cuts (signals only, cheap): k = s + 1 for a random sample of
         ``n_signal_cuts`` event bars s (bars where the full run has an entry or an exit signal;
         None = every event bar). The truncated run ends on bar s and must still show the same
         row s. This is what catches a peek that CREATES signals: nearly every leaked signal
         disappears or moves when its future is cut off.
      2. random cuts (signals only): ``n_random_cuts`` cuts drawn uniformly. They catch what
         layer 1 cannot: a peek that only SUPPRESSES signals (the full run is silent on the bar,
         the truncated run fires on it) and full-sample statistics. Default (None):
         max(300, 3 / event rate), so that a peek which suppresses about as many signals as it
         leaves is caught about 95 % of the time whatever the signal frequency.
      3. full re-runs on ``cuts`` (default ``n_cuts`` evenly spaced): signals as above, plus
         every trade the truncated backtest closed for a real reason (not "end") must equal the
         corresponding trade of the full run.

    ``first_cut`` (default 0 = the behaviour described above) places every cut AFTER bar
    ``first_cut``: the default full re-runs are spread evenly over (first_cut, n), only event
    bars from ``first_cut`` on anchor a cut, and the random cuts are drawn from
    max(2, n // 20, first_cut + 1) on. For a judged window that starts after a warm-up span
    (the bars before it are never traded) this puts all cuts where a leak could matter; rows
    before ``first_cut`` are still compared at every cut.

    Raises AssertionError with the first difference; returns a report otherwise:
    {"cuts", "trades_compared", "full_trades", "event_bars", "signal_cuts", "random_cuts",
    "signal_checks", "min_share_detected_95", "first_cut"}.

    What a pass does and does not mean (stated, not hidden)
    * Layer 2 is a sample. A leak that changes the last rows on a share q of all bars is missed
      by the random cuts with probability (1 - q) ** n_random_cuts; ``min_share_detected_95`` is
      the q that is caught 95 % of the time (1 % with 300 cuts). ``n_random_cuts=len(df)`` cuts
      after every bar (exhaustive from bar len(df)/20 on); the cost is one strategy call per cut.
    * Only the ``df`` argument is truncated. Data the strategy takes from anywhere else (a
      higher-timeframe frame captured in a closure, a macro series, a model fitted on the whole
      sample) is NOT truncated and a leak through it is invisible here. Build such inputs from
      ``df`` inside the strategy, or join them with ``ta.htf_asof`` / ``data.macro_asof``.
    * ``strategy`` must be a callable or an object with ``generate_signals`` (pre-computed
      signals cannot be checked) and must be deterministic.
    """
    if isinstance(strategy, (Signals, pd.DataFrame, Mapping)):
        raise TypeError("verify_no_lookahead needs the strategy callable, not precomputed signals")
    cfg = cfg or BTConfig()
    n = len(df)
    first_cut = min(max(int(first_cut), 0), max(n - 1, 0))
    if cuts is None:
        cuts = sorted({int(first_cut + (n - first_cut) * (i + 1) / (n_cuts + 1)) for i in range(n_cuts)} - {0, n, first_cut})
    full_sig = as_signals(strategy, df)

    def check(k: int, layer: str) -> Signals:
        sig = as_signals(strategy, df.iloc[:k])
        diff = _signal_difference(sig, full_sig, k, rtol)
        if diff is not None:
            name, bad, a, b = diff
            if bad < 0:
                raise AssertionError(f"lookahead check: column {name} appears/disappears at cut {k}")
            raise AssertionError(
                f"lookahead: signal column {name!r} at bar {bad} ({df.index[bad]}) changes when the history "
                f"is cut at bar {k} ({layer} cut; {k - 1 - bad} bars before the cut): {a!r} vs {b!r}")
        return sig

    # ---- layers 1 and 2: signals only, many cuts
    rng = np.random.default_rng(seed)
    event = full_sig.long | full_sig.short
    for extra in (full_sig.exit_long, full_sig.exit_short):
        if extra is not None:
            event = event | extra
    event_bars = np.flatnonzero(event)
    event_bars = event_bars[(event_bars < n - 1) & (event_bars >= first_cut)]   # the cut after the last bar is the full run
    n_events = int(event_bars.size)
    if n_signal_cuts is not None and event_bars.size > n_signal_cuts:
        event_bars = np.sort(rng.choice(event_bars, size=int(n_signal_cuts), replace=False))
    signal_cuts = (event_bars + 1).tolist()
    lo = max(2, n // 20, first_cut + 1)
    random_cuts: list[int] = []
    if n_random_cuts is None:
        n_random_cuts = max(300, math.ceil(3.0 * (n - first_cut) / n_events)) if n_events else 300
    if n_random_cuts > 0 and n - 1 >= lo:
        pool = n - lo                                    # cuts lo .. n-1
        if n_random_cuts >= pool:
            random_cuts = list(range(lo, n))
        else:
            random_cuts = sorted(int(x) for x in rng.choice(pool, size=int(n_random_cuts), replace=False) + lo)
    seen = set(cuts)
    for k in signal_cuts:
        if k not in seen:
            check(k, "signal-anchored")
            seen.add(k)
    for k in random_cuts:
        if k not in seen:
            check(k, "random")
            seen.add(k)

    # ---- layer 3: full re-runs, signals and trades
    full = run_backtest(df, full_sig, cfg)
    compared = 0
    for k in cuts:
        part = df.iloc[:k]
        sig = check(k, "full re-run")
        res = run_backtest(part, sig, cfg)
        done = res.trades[res.trades["exit_reason"] != "end"].reset_index(drop=True)
        ref = full.trades.iloc[:len(done)].reset_index(drop=True)
        if len(ref) < len(done):
            raise AssertionError(f"lookahead: cut {k} produced more closed trades than the full run")
        for col in TRADE_COLUMNS:
            x, y = done[col], ref[col]
            if pd.api.types.is_float_dtype(x):
                ok = np.isclose(x.to_numpy(), y.to_numpy(), rtol=rtol, atol=1e-9, equal_nan=True)
            else:
                ok = (x == y).to_numpy()
            if not ok.all():
                bad = int(np.flatnonzero(~ok)[0])
                raise AssertionError(
                    f"lookahead: trade {bad} column {col!r} differs at cut {k}: {x[bad]!r} vs {y[bad]!r}")
        compared += len(done)
    m = len(random_cuts)
    return {"cuts": cuts, "trades_compared": compared, "full_trades": len(full.trades),
            "event_bars": n_events, "signal_cuts": len(signal_cuts), "random_cuts": m,
            "signal_checks": len(seen),
            # share of bars a leak must touch to be caught by the random cuts 95 % of the time
            "min_share_detected_95": (1.0 - 0.05 ** (1.0 / m)) if m else math.nan,
            "first_cut": first_cut}
