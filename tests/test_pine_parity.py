"""Parity of btcpro.quant.pine_port with TradingView (Phase 2) + mechanics of the emulator.

The pinned numbers need the local Binance data (data/market, git-ignored) and the raw TradingView
responses under research/forensics/tv_raw; those tests skip when either is absent. The mechanics
tests run on synthetic bars and never skip.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from btcpro.quant import engine
from btcpro.quant import pine_port as pp

ROOT = Path(__file__).resolve().parents[1]
TV_RAW = ROOT / "research" / "forensics" / "tv_raw"
TV_MODE1 = TV_RAW / "tv_mode1_1h_2024-01-01_2025-06-30.json"
TV_MODE4 = TV_RAW / "tv_mode4_1h_2024-01-01_2025-06-30.json"
TV_MODE5_M20 = TV_RAW / "tv_mode5_margin20_1h_2024-01-01_2025-06-30.json"

# What the emulator must reproduce (TradingView Deep Backtesting, BINANCE:BTCUSDT 1h,
# 2024-01-01..2025-06-30, capital 10000, risk 1%, commission 0.03%/side). Modes 1 and 4 are pinned
# to the raw responses; 2, 3, 5 to the rounded Phase-2 figures of docs/STRATEGY_LAB.md.
PINNED = {
    1: {"trades": 203, "net": -1038.3264158, "pf": 0.9151968, "wins": 71, "margin_calls": 2,
        "orders": 526, "rejected": 325, "commission": 804.6285398},
    2: {"trades": 225, "net": -2671.3236, "pf": 0.8135, "wins": 71, "margin_calls": 4,
        "orders": 434, "rejected": 212, "commission": 901.3274},
    3: {"trades": 27, "net": -834.0775, "pf": 0.5949, "wins": 7, "margin_calls": 1,
        "orders": 63, "rejected": 37, "commission": 122.0309},
    4: {"trades": 245, "net": -1502.3576992, "pf": 0.8980970, "wins": 84, "margin_calls": 4,
        "orders": 564, "rejected": 323, "commission": 914.2399486},
    5: {"trades": 211, "net": -2007.2365, "pf": 0.8499, "wins": 71, "margin_calls": 3,
        "orders": 512, "rejected": 304, "commission": 828.8956},
}


# --------------------------------------------------------------------------- fixtures

@pytest.fixture(scope="module")
def tv_bars() -> pd.DataFrame:
    try:
        from btcpro.quant import data
        df = data.load_klines("1h", "val")
    except Exception as exc:                                  # no local market data: skip, never fail
        pytest.skip(f"local Binance data not available: {exc!r}")
    bars = pp.tv_phase2_bars(df)
    if len(bars) != 13_105:
        pytest.skip(f"expected 13105 bars for the Phase-2 window, found {len(bars)}")
    return bars


def synthetic_bars(n: int = 3000, seed: int = 7, start: float = 50_000.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0, 0.006, n) + 0.002 * np.sin(np.arange(n) / 40.0)
    close = start * np.exp(np.cumsum(ret))
    open_ = np.concatenate(([start], close[:-1])) * (1 + rng.normal(0, 0.0003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, n)))
    vol = rng.uniform(50, 500, n)
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx).round(2)


# --------------------------------------------------------------------------- pinned parity

@pytest.mark.parametrize("mode", [1, 2, 3, 4, 5])
def test_emulator_reproduces_tradingview_phase2(tv_bars, mode):
    res = pp.emulate_tv(tv_bars, mode)
    s, pin, rep = res.summary, PINNED[mode], pp.TV_PHASE2["reported"][mode]
    assert s["trades"] == pin["trades"] == rep["trades"]
    assert s["wins"] == pin["wins"]
    assert s["margin_calls"] == pin["margin_calls"]
    assert s["n_entry_orders"] == pin["orders"] and s["n_rejected_margin"] == pin["rejected"]
    assert s["net"] == pytest.approx(pin["net"], abs=2e-4)
    assert s["pf"] == pytest.approx(pin["pf"], abs=1e-4)
    assert s["commission_paid"] == pytest.approx(pin["commission"], abs=1e-4)
    # the rounded figures published in docs/STRATEGY_LAB.md
    assert round(s["net"], 2) == pytest.approx(rep["net"], abs=0.006)
    assert s["pf"] == pytest.approx(rep["pf"], abs=6e-4)
    assert s["win_rate"] == pytest.approx(rep["win_rate"], abs=0.06)


@pytest.mark.parametrize("path, mode, margin", [(TV_MODE1, 1, 100.0), (TV_MODE4, 4, 100.0), (TV_MODE5_M20, 5, 20.0)])
def test_trade_by_trade_reconciliation_with_raw_tradingview_response(tv_bars, path, mode, margin):
    if not path.exists():
        pytest.skip(f"raw TradingView response missing: {path.name}")
    tv, perf = pp.load_tv_trades(path)
    res = pp.emulate_tv(tv_bars, mode, margin_long=margin, margin_short=margin)
    s = res.summary
    assert s["trades"] == perf["total_trades"]
    assert s["wins"] == perf["winning_trades"] and s["losses"] == perf["losing_trades"]
    assert s["margin_calls"] == perf["margin_calls"]
    assert s["net"] == pytest.approx(perf["net_profit"], abs=1e-6)
    assert s["pf"] == pytest.approx(perf["profit_factor"], abs=1e-9)
    assert s["commission_paid"] == pytest.approx(perf["commission_paid"], abs=1e-6)
    assert s["gross_profit"] == pytest.approx(perf["gross_profit"], abs=1e-6)
    assert s["gross_loss"] == pytest.approx(perf["gross_loss"], abs=1e-6)
    # TradingView returns its latest closed lots (ordered by exit): compare those rows one by one
    tail = res.trades.sort_values(["exit_idx", "entry_idx"]).tail(len(tv))
    _, summary = pp.reconcile(tail, tv)
    assert summary["matched"] == len(tv)
    assert summary["differs"] == summary["tv_only"] == summary["py_only"] == 0
    assert summary["max_abs_entry_diff"] < 1e-9 and summary["max_abs_exit_diff"] < 1e-9
    assert summary["max_abs_profit_diff"] < 1e-4          # TradingView prints profits with ~8 digits


def test_margin20_prediction_was_written_before_the_call_and_holds(tv_bars):
    pred_path = ROOT / "research" / "forensics" / "results" / "prediction_margin20.json"
    if not (pred_path.exists() and TV_MODE5_M20.exists()):
        pytest.skip("prediction or raw response missing")
    _, perf = pp.load_tv_trades(TV_MODE5_M20)
    res = pp.emulate_tv(tv_bars, 5, margin_long=20.0, margin_short=20.0)
    assert res.summary["trades"] == perf["total_trades"] == 311
    assert res.summary["net"] == pytest.approx(511.18721, abs=1e-4)
    assert res.summary["n_rejected_margin"] == 0 and res.summary["margin_calls"] == 0
    text = pred_path.read_text(encoding="utf-8")
    assert "311" in text and "511.18" in text               # the stored prediction carries the same figures
    json.loads(text)


def test_tradingview_fills_are_local_binance_opens(tv_bars):
    for path in (TV_MODE1, TV_MODE4, TV_MODE5_M20):
        if not path.exists():
            pytest.skip("raw TradingView response missing")
        tv, _ = pp.load_tv_trades(path)
        opens = tv_bars["open"].reindex(tv["entry_time"]).to_numpy()
        assert np.allclose(opens, tv["entry_price"].to_numpy(), atol=1e-9)
        ts = tv[tv["comment"] == "time-stop"]
        hours = (ts["exit_time"] - ts["entry_time"]).dt.total_seconds() / 3600.0
        assert (hours == 48.0).all()                          # the time stop fills 48 bars after the entry fill
        sign = np.where(tv["side"] == "long", 1.0, -1.0)
        profit = sign * (tv["exit_price"] - tv["entry_price"]) * tv["qty"] - tv["commission"]
        assert np.allclose(profit, tv["profit"], atol=1e-4)
        assert np.allclose(0.0003 * (tv["entry_price"] + tv["exit_price"]) * tv["qty"], tv["commission"], atol=1e-6)


@pytest.mark.parametrize("mode", [1, 2, 3, 4, 5])
def test_generic_engine_matches_emulator_without_margin_calls(tv_bars, mode):
    """The generic engine has no margin calls, quantity step or tick rounding: with the as-run
    settings it must give the same trades as the emulator with margin calls switched off."""
    emu = pp.emulate_tv(tv_bars, mode, margin_calls=False)
    res = engine.run_backtest(tv_bars, pp.strategy(mode), pp.engine_config("tv_as_run"))
    assert len(res.trades) == emu.summary["trades"]
    assert list(res.trades["entry_idx"]) == list(emu.trades["entry_idx"])
    assert list(res.trades["exit_idx"]) == list(emu.trades["exit_idx"])
    assert res.metrics["net_profit"] == pytest.approx(emu.summary["net"], abs=0.5)


def test_the_100pct_margin_rule_only_fills_wide_stops(tv_bars):
    """Phase 2 as run: an order filled only when risk%/stop% <= 1, i.e. stop >= ~1% of price."""
    res = pp.emulate_tv(tv_bars, 5)
    lev = res.trades["qty"] * res.trades["entry_price"] / res.trades["equity_before"]
    assert lev.max() <= 1.0 + 1e-9
    assert (res.rejected["notional_over_equity"] > 1.0).all()
    assert res.rejected["stop_dist_pct"].max() < 1.02
    assert (res.trades["stop_dist"] / res.trades["entry_price"] * 100).min() > 0.98


# --------------------------------------------------------------------------- mechanics (synthetic)

def test_params_validation_and_names():
    p = pp.PineParams(mode=3, stop_atr=2.0)
    assert p.name == "phase2_mode3_meanrev"
    assert p.inputs() == {"mode": 3, "risk_pct": 1.0, "stop_atr": 2.0, "rr": 2.0, "max_bars": 48}
    with pytest.raises(ValueError):
        pp.PineParams(mode=6)
    with pytest.raises(ValueError):
        pp.PineParams(mode=1, stop_atr=0.0)
    with pytest.raises(ValueError):
        pp.engine_config("nope")


def test_tick_rounding_is_away_from_the_market():
    assert pp._tick_down(100.019, 0.01) == pytest.approx(100.01)
    assert pp._tick_up(100.011, 0.01) == pytest.approx(100.02)
    # a level within a hair of a tick is that tick (observed: 98428.76999965 -> 98428.77)
    assert pp._tick_down(98428.76999965338, 0.01) == pytest.approx(98428.77)
    assert pp._tick_up(98428.77000034, 0.01) == pytest.approx(98428.77)


@pytest.mark.parametrize("mode", [1, 2, 3, 4, 5])
def test_signals_do_not_depend_on_the_future(mode):
    df = synthetic_bars()
    full = pp.signal_frame(df, mode)
    for k in (700, 1500, 2600):
        part = pp.signal_frame(df.iloc[:k], mode)
        ref = full.iloc[:k]
        for col in full.columns:
            a, b = part[col].to_numpy(), ref[col].to_numpy()
            if a.dtype == bool:
                assert np.array_equal(a, b)
            else:
                assert np.allclose(a, b, rtol=1e-12, atol=0.0, equal_nan=True)
    cfg = pp.engine_config("research", costs="exness_base")
    engine.verify_no_lookahead(df, pp.strategy(mode), cfg, n_cuts=3)


def test_mode_specific_distances():
    df = synthetic_bars()
    ind = pp.indicators(df)
    f3, f4, f1 = pp.signal_frame(df, 3, rr=5.0), pp.signal_frame(df, 4, stop_atr=9.0), pp.signal_frame(df, 1)
    atr = ind["atr"].to_numpy()
    ok = np.isfinite(atr) & np.isfinite(ind["bb_mid"].to_numpy())
    # mode 3 ignores rr: target = max(distance to the BB mid, 0.5 ATR)
    exp = np.maximum(ind["bb_mid"].to_numpy() - df["close"].to_numpy(), 0.5 * atr)
    assert np.allclose(f3["tp_dist_long"].to_numpy()[ok], exp[ok])
    # mode 4 ignores stop_atr: stop = max(close - low, 0.5 ATR) + 0.3 ATR
    exp = np.maximum(df["close"].to_numpy() - df["low"].to_numpy(), 0.5 * atr) + 0.3 * atr
    assert np.allclose(f4["stop_dist_long"].to_numpy()[ok], exp[ok])
    assert np.allclose(f4["tp_dist_long"].to_numpy()[ok], 2.0 * exp[ok])
    assert np.allclose(f1["stop_dist_long"].to_numpy()[ok], 1.5 * atr[ok])
    assert np.allclose(f1["tp_dist_short"].to_numpy()[ok], 3.0 * atr[ok])


@pytest.mark.parametrize("mode", [1, 2, 4, 5])
def test_emulator_execution_model_on_synthetic_bars(mode):
    df = synthetic_bars()
    res = pp.emulate_tv(df, mode, margin_long=0.0, margin_short=0.0)        # margin rule off
    t = res.trades
    assert len(t) > 10 and len(res.rejected) == 0 and res.summary["margin_calls"] == 0
    o = df["open"].to_numpy()
    assert (t["entry_idx"] == t["signal_idx"] + 1).all()                    # market order: next open
    assert np.allclose(o[t["entry_idx"].to_numpy()], t["entry_price"].to_numpy())
    assert (t["exit_idx"] > t["entry_idx"]).all()                           # the entry bar is unprotected
    ts = t[t["comment"] == "time-stop"]
    assert ((ts["exit_idx"] - ts["entry_idx"]) == 48).all()
    assert ((t["exit_idx"] - t["entry_idx"]) <= 48).all()
    assert (t["entry_idx"].to_numpy()[1:] >= t["exit_idx"].to_numpy()[:-1]).all()   # one position at a time
    sign = np.where(t["side"] == "long", 1.0, -1.0)
    profit = sign * (t["exit_price"] - t["entry_price"]) * t["qty"] - 0.0003 * (t["entry_price"] + t["exit_price"]) * t["qty"]
    assert np.allclose(profit, t["profit"])
    assert res.summary["net"] == pytest.approx(float(t["profit"].sum()))
    steps = t["qty"].to_numpy() / 1e-5
    assert np.allclose(steps, np.round(steps), atol=1e-6)                   # quantity on the 0.00001 grid
    # with the default 100 % margin no filled order may exceed the equity
    res100 = pp.emulate_tv(df, mode)
    lev = res100.trades["qty"] * res100.trades["entry_price"] / res100.trades["equity_before"]
    assert len(res100.trades) == 0 or lev.max() <= 1.0 + 1e-9
    assert len(res100.rejected) > 0


def test_truncated_emulation_reproduces_the_past():
    df = synthetic_bars()
    full = pp.emulate_tv(df, 5, margin_long=20.0, margin_short=20.0).trades
    for k in (900, 2000):
        part = pp.emulate_tv(df.iloc[:k], 5, margin_long=20.0, margin_short=20.0).trades
        ref = full[full["exit_idx"] < k]
        assert len(part) == len(ref)
        assert np.allclose(part["profit"].to_numpy(), ref["profit"].to_numpy())


def test_tv_summary_and_reconcile_roundtrip():
    df = synthetic_bars()
    res = pp.emulate_tv(df, 2, margin_long=0.0, margin_short=0.0)
    s = pp.tv_summary(res.trades)
    assert s["trades"] == len(res.trades) == s["wins"] + s["losses"]
    assert s["net"] == pytest.approx(s["gross_profit"] - s["gross_loss"])
    assert s["gross_before_commission"] == pytest.approx(s["net"] + s["commission_paid"])
    assert math.isclose(s["pf"], s["gross_profit"] / s["gross_loss"])
    tv_like = res.trades[["side", "entry_time", "exit_time", "entry_price", "exit_price", "qty", "comment",
                          "commission", "profit"]].copy()
    merged, summary = pp.reconcile(res.trades, tv_like)
    assert summary["matched"] == len(tv_like) and summary["differs"] == 0
    assert (merged["status"] == "match").all()
    tv_like.loc[tv_like.index[0], "exit_price"] += 5.0
    _, summary = pp.reconcile(res.trades, tv_like)
    assert summary["differs"] == 1


# =========================================================================== script v2.0 (fixed)
# Mechanics of pp.emulate_tv_v2 (the emulator of the FIXED pine/btcpro_strategy_lab.pine).
# Hand-built bars with an injected signal frame: every number below can be checked by hand.

PINE_FILE = ROOT / "pine" / "btcpro_strategy_lab.pine"
PRED_V2 = ROOT / "research" / "forensics" / "results" / "prediction_fixed_v2.json"
TV_V2_MODE5 = TV_RAW / "tv_fixed_v2_mode5_1h_2024-01-01_2025-06-30.json"
FLAT = (100.0, 100.5, 99.5, 100.0)


def _bars(rows) -> pd.DataFrame:
    idx = pd.date_range("2022-01-01", periods=len(rows), freq="1h", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=100.0)


def _inject(monkeypatch, df, *, long=(), short=(), sd=2.0, td=4.0) -> None:
    """Replace the entry rules by fixed signals (distances in USD) for both emulators."""
    n = len(df)
    lg, sh = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    lg[list(long)] = True
    sh[list(short)] = True
    frame = pd.DataFrame({"long": lg, "short": sh, "stop_dist_long": float(sd), "stop_dist_short": float(sd),
                          "tp_dist_long": float(td), "tp_dist_short": float(td)}, index=df.index)
    monkeypatch.setattr(pp, "signal_frame", lambda *_a, **_k: frame)


def test_v2_stop_is_live_on_the_entry_bar_and_measured_from_the_fill(monkeypatch):
    # signal on bar 2 (close 100); the entry fills at 101 and the same bar trades down to 98.5
    df = _bars([FLAT, FLAT, FLAT, (101.0, 101.5, 98.5, 100.0), (97.0, 97.5, 96.0, 97.0), FLAT, FLAT])
    _inject(monkeypatch, df, long=[2], sd=2.0, td=4.0)
    v2 = pp.emulate_tv_v2(df, 1, warmup_bars=0)
    t = v2.trades.iloc[0]
    assert len(v2.trades) == 1 and v2.summary["same_bar_exits"] == 1
    assert (t["signal_idx"], t["entry_idx"], t["exit_idx"]) == (2, 3, 3)
    assert t["entry_price"] == 101.0 and t["stop"] == 99.0 and t["limit"] == 105.0      # fill -/+ distance
    assert t["exit_price"] == 99.0 and not t["gap"]
    assert t["qty"] == pytest.approx(50.0)                                 # 10000 * 1% / 2.0
    assert t["risk_usd"] == pytest.approx(100.0)                           # exactly 1% of equity
    assert t["profit"] == pytest.approx(-100.0 - 0.0003 * (101.0 + 99.0) * 50.0)        # 1R + commission
    # script v1 on the same bars: no stop on the entry bar, levels from the signal close (98 / 104),
    # so the position is carried into the next bar and closed at its open: a 2R loss
    v1 = pp.emulate_tv(df, 1, margin_long=0.0, margin_short=0.0)
    u = v1.trades.iloc[0]
    assert (u["entry_idx"], u["exit_idx"]) == (3, 4) and u["stop"] == 98.0 and u["exit_price"] == 97.0
    assert u["profit"] < 1.9 * t["profit"]


def test_v2_short_side_and_same_bar_target(monkeypatch):
    # short: fill 99, stop 101, limit 95; the entry bar goes low first (98.5) then to 101.5
    df = _bars([FLAT, FLAT, FLAT, (99.0, 101.5, 98.5, 100.0), FLAT, FLAT])
    _inject(monkeypatch, df, short=[2], sd=2.0, td=4.0)
    t = pp.emulate_tv_v2(df, 1, warmup_bars=0).trades.iloc[0]
    assert t["side"] == "short" and t["comment"] == "xS"
    assert (t["entry_idx"], t["exit_idx"]) == (3, 3)
    assert t["stop"] == 101.0 and t["limit"] == 95.0 and t["exit_price"] == 101.0
    assert t["profit"] == pytest.approx(-100.0 - 0.0003 * (99.0 + 101.0) * 50.0)
    # long with a 1 USD target: fill 101, limit 102, reached inside the entry bar
    df = _bars([FLAT, FLAT, FLAT, (101.0, 102.5, 100.5, 102.0), FLAT, FLAT])
    _inject(monkeypatch, df, long=[2], sd=2.0, td=1.0)
    t = pp.emulate_tv_v2(df, 1, warmup_bars=0).trades.iloc[0]
    assert (t["entry_idx"], t["exit_idx"], t["exit_price"]) == (3, 3, 102.0)
    assert t["profit"] == pytest.approx(50.0 - 0.0003 * (101.0 + 102.0) * 50.0)


@pytest.mark.parametrize("entry_bar, expected", [
    ((101.0, 105.5, 98.5, 100.0), 99.0),     # open nearer to the low: open, low, high -> stop first
    ((101.0, 105.5, 95.0, 100.0), 105.0),    # open nearer to the high: open, high, low -> target first
])
def test_v2_entry_bar_that_touches_both_levels_follows_the_tradingview_path(monkeypatch, entry_bar, expected):
    df = _bars([FLAT, FLAT, FLAT, entry_bar, FLAT, FLAT])
    _inject(monkeypatch, df, long=[2], sd=2.0, td=4.0)
    t = pp.emulate_tv_v2(df, 1, warmup_bars=0).trades.iloc[0]
    assert (t["entry_idx"], t["exit_idx"], t["exit_price"]) == (3, 3, expected)


def test_v2_gap_on_a_later_bar_fills_at_the_open(monkeypatch):
    df = _bars([FLAT, FLAT, FLAT, (101.0, 101.5, 100.5, 101.0), (98.0, 98.5, 97.5, 98.0), FLAT, FLAT])
    _inject(monkeypatch, df, long=[2], sd=2.0, td=4.0)
    res = pp.emulate_tv_v2(df, 1, warmup_bars=0)
    t = res.trades.iloc[0]
    assert (t["entry_idx"], t["exit_idx"]) == (3, 4) and t["stop"] == 99.0
    assert t["exit_price"] == 98.0 and bool(t["gap"]) and res.summary["gap_exits"] == 1


def test_v2_distances_are_whole_ticks_ties_up_and_at_least_one_tick(monkeypatch):
    assert pp._ticks(2.004, 0.01) == 200 and pp._ticks(2.006, 0.01) == 201
    assert pp._ticks(0.125, 0.25) == 1 and pp._ticks(0.0001, 0.01) == 1       # tie rounds up; floor of 1 tick
    df = _bars([FLAT, FLAT, FLAT, (101.0, 101.005, 100.995, 101.0), (101.0, 101.02, 100.99, 101.0), FLAT])
    _inject(monkeypatch, df, long=[2], sd=2.006, td=0.001)
    t = pp.emulate_tv_v2(df, 1, warmup_bars=0).trades.iloc[0]
    assert t["stop"] == pytest.approx(98.99, abs=1e-9) and t["limit"] == pytest.approx(101.01, abs=1e-9)
    assert t["stop_dist"] == pytest.approx(2.01) and (t["exit_idx"], t["exit_price"]) == (4, 101.01)
    # without a tick grid the distances stay as they are
    t = pp.emulate_tv_v2(df, 1, warmup_bars=0, tick=0.0).trades.iloc[0]
    assert t["stop"] == pytest.approx(101.0 - 2.006) and t["limit"] == pytest.approx(101.001)


def test_v2_warmup_guard_blocks_entries_before_the_threshold(monkeypatch):
    df = _bars([FLAT] * 3 + [(100.0, 100.5, 99.5, 100.0)] * 20)
    _inject(monkeypatch, df, long=[2, 10], sd=2.0, td=0.4)
    res = pp.emulate_tv_v2(df, 1, warmup_bars=5)
    assert res.summary["n_entry_orders"] == 1 and list(res.trades["signal_idx"]) == [10]
    assert pp.emulate_tv_v2(df, 1, warmup_bars=10).summary["n_entry_orders"] == 1     # bar_index >= warmBars
    assert pp.emulate_tv_v2(df, 1, warmup_bars=11).summary["n_entry_orders"] == 0
    assert pp.emulate_tv_v2(df, 1, warmup_bars=0).summary["n_entry_orders"] == 2
    assert pp.emulate_tv_v2(df, 1).summary["trades"] == 0                              # default: 1000 bars
    assert pp.emulate_tv_v2(df, 1).summary["warmup_bars"] == pp.PINE_V2["warmup_bars"] == 1000
    with pytest.raises(ValueError):
        pp.emulate_tv_v2(df, 1, warmup_bars=-1)
    with pytest.raises(ValueError):
        pp.signals_v2(df, 1, warmup_bars=-1)


def test_v2_the_5x_cap_limits_size_and_the_10pct_margin_never_interferes(monkeypatch):
    # stop 0.10 USD at price 100: the risk quantity would be 1000 BTC (100x), the cap gives 500 (5x)
    quiet = (100.01, 100.05, 99.95, 100.0)
    df = _bars([FLAT, FLAT, FLAT, quiet, quiet, quiet])
    _inject(monkeypatch, df, long=[2], sd=0.10, td=0.02)
    res = pp.emulate_tv_v2(df, 1, warmup_bars=0)
    assert len(res.rejected) == 0 and res.summary["margin_calls"] == 0
    t = res.trades.iloc[0]
    assert t["qty"] == pytest.approx(500.0) and t["entry_price"] == 100.01
    assert res.summary["max_leverage_at_fill"] == pytest.approx(5.0005)       # 5x of equity at the signal close
    # the same order under a 20% margin: the next open is one tick above the signal close -> refused
    res20 = pp.emulate_tv_v2(df, 1, warmup_bars=0, margin_long=20.0, margin_short=20.0)
    assert len(res20.trades) == 0 and len(res20.rejected) == 1
    assert res20.rejected.iloc[0]["notional_over_equity"] == pytest.approx(5.0005)
    # ... and when the open equals the signal close it fills and is margin-called at once
    flat_open = (100.0, 100.01, 99.95, 100.0)
    df = _bars([FLAT, FLAT, FLAT, flat_open, flat_open, flat_open])
    _inject(monkeypatch, df, long=[2], sd=0.10, td=5.0)
    res20 = pp.emulate_tv_v2(df, 1, warmup_bars=0, margin_long=20.0, margin_short=20.0)
    assert res20.summary["margin_calls"] >= 1 and res20.trades.iloc[0]["comment"] == "Margin call"
    res10 = pp.emulate_tv_v2(df, 1, warmup_bars=0)
    assert res10.summary["margin_calls"] == 0 and len(res10.rejected) == 0


def test_v2_orders_without_a_usable_distance_are_not_issued(monkeypatch):
    df = _bars([FLAT] * 8)
    _inject(monkeypatch, df, long=[2], sd=float("nan"), td=4.0)
    res = pp.emulate_tv_v2(df, 1, warmup_bars=0)
    assert res.summary["n_entry_orders"] == 0 and res.summary["n_skipped_no_qty"] == 1 and len(res.trades) == 0


@pytest.mark.parametrize("mode", [1, 2, 4, 5])
def test_v2_execution_model_on_synthetic_bars(mode):
    df = synthetic_bars()
    res = pp.emulate_tv_v2(df, mode, warmup_bars=300)
    t, s = res.trades, res.summary
    assert len(t) > 10 and len(res.rejected) == 0 and s["margin_calls"] == 0
    assert s["n_entry_orders"] == s["trades"] + s["open_trades"] + s["pending_entry_at_end"]   # nothing dropped
    o, c = df["open"].to_numpy(), df["close"].to_numpy()
    assert (t["signal_idx"] >= 300).all()                                   # warm-up guard
    assert (t["entry_idx"] == t["signal_idx"] + 1).all()                    # market order: next open
    assert np.allclose(o[t["entry_idx"].to_numpy()], t["entry_price"].to_numpy())
    assert (t["exit_idx"] >= t["entry_idx"]).all() and s["same_bar_exits"] > 0      # the entry bar is protected
    assert s["same_bar_exits"] == int((t["exit_idx"] == t["entry_idx"]).sum())
    assert (t["entry_idx"].to_numpy()[1:] > t["exit_idx"].to_numpy()[:-1]).all()    # one position at a time
    ts = t[t["comment"] == "time-stop"]
    assert ((ts["exit_idx"] - ts["entry_idx"]) == 48).all() and ((t["exit_idx"] - t["entry_idx"]) <= 48).all()
    # levels: whole ticks from the FILL price, distance taken from the signal bar
    sf = pp.signal_frame(df, mode)
    sig = t["signal_idx"].to_numpy()
    is_long = (t["side"] == "long").to_numpy()
    sd = np.where(is_long, sf["stop_dist_long"].to_numpy()[sig], sf["stop_dist_short"].to_numpy()[sig])
    td = np.where(is_long, sf["tp_dist_long"].to_numpy()[sig], sf["tp_dist_short"].to_numpy()[sig])
    sign = np.where(is_long, 1.0, -1.0)
    assert np.allclose(sign * (t["entry_price"] - t["stop"]), np.floor(sd / 0.01 + 0.5) * 0.01, atol=1e-9)
    assert np.allclose(sign * (t["limit"] - t["entry_price"]), np.floor(td / 0.01 + 0.5) * 0.01, atol=1e-9)
    # a bracket exit fills at its level, or at the open when a later bar gaps through it
    br = t[t["comment"].isin(["xL", "xS"])]
    at_level = np.isclose(br["exit_price"], br["stop"]) | np.isclose(br["exit_price"], br["limit"])
    assert (at_level | br["gap"].to_numpy(dtype=bool)).all()
    assert not br.loc[br["exit_idx"] == br["entry_idx"], "gap"].any()        # never a gap on the entry bar
    # a stop that is not a gap loses exactly the planned risk before commission
    stopped = br[np.isclose(br["exit_price"], br["stop"]) & ~br["gap"].to_numpy(dtype=bool)]
    gross = np.where(stopped["side"] == "long", 1.0, -1.0) * (stopped["exit_price"] - stopped["entry_price"]) * stopped["qty"]
    assert len(stopped) > 0 and np.allclose(gross, -stopped["risk_usd"])
    # sizing: 1% of equity on the stop distance unless the 5x cap (at the signal close) binds
    lev_signal = t["qty"].to_numpy() * c[sig] / t["equity_before"].to_numpy()
    assert lev_signal.max() <= 5.0 + 1e-9
    free = lev_signal < 4.999
    assert np.allclose((t["risk_usd"] / t["equity_before"]).to_numpy()[free], 0.01, atol=2e-5)
    profit = sign * (t["exit_price"] - t["entry_price"]) * t["qty"] - 0.0003 * (t["entry_price"] + t["exit_price"]) * t["qty"]
    assert np.allclose(profit, t["profit"]) and s["net"] == pytest.approx(float(t["profit"].sum()))
    steps = t["qty"].to_numpy() / 1e-5
    assert np.allclose(steps, np.round(steps), atol=1e-6)                   # quantity on the 0.00001 grid


@pytest.mark.parametrize("mode", [1, 2, 3, 4, 5])
def test_v2_generic_engine_gives_the_same_trades(mode):
    """Two independent implementations of script v2 (bar loop here, trade paths in the engine)."""
    df = synthetic_bars()
    emu = pp.emulate_tv_v2(df, mode, warmup_bars=300)
    res = engine.run_backtest(df, pp.signals_v2(df, mode, warmup_bars=300), pp.engine_config("tv_v2"))
    assert len(res.trades) == emu.summary["trades"] and len(res.rejected) == 0
    assert list(res.trades["entry_idx"]) == list(emu.trades["entry_idx"])
    assert list(res.trades["exit_idx"]) == list(emu.trades["exit_idx"])
    # the engine has no quantity step and no tick rounding: a few cents per trade at most
    assert res.metrics["net_profit"] == pytest.approx(emu.summary["net"], abs=0.5)


def test_v2_engine_config_and_signals():
    cfg = pp.engine_config("tv_v2")
    assert (cfg.anchor, cfg.exit_active_from, cfg.intrabar, cfg.fill) == ("fill", "entry_bar", "tv", "next_open")
    assert (cfg.max_leverage, cfg.on_leverage_cap, cfg.leverage_price) == (5.0, "cap", "signal_close")
    assert cfg.costs.name == "tv_phase2" and cfg.time_stop_bars == 48 and cfg.risk_pct == 1.0
    assert pp.engine_config("tv_v2", pp.PineParams(mode=2, max_bars=24)).time_stop_bars == 24
    df = synthetic_bars()
    plain, warm = pp.signals(df, 5), pp.signals_v2(df, 5, warmup_bars=700)
    assert not warm.long[:700].any() and not warm.short[:700].any()
    assert np.array_equal(warm.long[700:], plain.long[700:]) and np.array_equal(warm.short[700:], plain.short[700:])
    assert plain.long[:700].any() or plain.short[:700].any()                 # the guard really removes something


def test_v2_truncated_emulation_reproduces_the_past():
    df = synthetic_bars()
    full = pp.emulate_tv_v2(df, 5, warmup_bars=300).trades
    for k in (900, 2000):
        part = pp.emulate_tv_v2(df.iloc[:k], 5, warmup_bars=300).trades
        ref = full[full["exit_idx"] < k]
        assert len(part) == len(ref)
        assert np.allclose(part["profit"].to_numpy(), ref["profit"].to_numpy())


def test_v2_pine_source_declares_what_the_emulator_assumes():
    """The emulator's constants are only worth something if the .pine file says the same."""
    src = PINE_FILE.read_text(encoding="utf-8")
    code = "\n".join(line for line in src.splitlines() if not line.lstrip().startswith("//"))
    v2 = pp.PINE_V2
    assert src.startswith("//@version=6\n") and f"BTCPRO Strategy Lab - v{v2['version']}" in src
    assert "NOT a recommendation and NOT a validated strategy" in src        # the header stays honest
    assert f"margin_long={v2['margin_long']:g}, margin_short={v2['margin_short']:g}" in code
    assert f"commission_value={v2['commission_pct']:g}" in code and "initial_capital=10000" in code
    assert f"float LEV_CAP = {v2['leverage_cap']:.1f}" in code
    assert f"warmBars = input.int({v2['warmup_bars']}, " in code and f"minval={v2['warmup_bars_min']}" in code
    assert "bool warm = bar_index >= warmBars" in code and "if strategy.position_size == 0 and warm" in code
    assert f"maxval={v2['risk_pct_max']:.1f}" in code
    # the bracket is issued with the entry, as tick distances from the fill; no absolute levels
    for side, entry_id in (("xL", "L"), ("xS", "S")):
        assert f'strategy.exit("{side}", from_entry = "{entry_id}", loss = ticksOf(' in code
    assert "stop =" not in code and "limit =" not in code
    assert code.index('strategy.entry("L"') < code.index('strategy.exit("xL"') < code.index('strategy.entry("S"')
    assert "math.max(math.round(d / syminfo.mintick), 1)" in code
    # inputs in_0 .. in_4 keep their order; the dead inputs are labelled
    names = [line.split("=")[0].strip() for line in code.splitlines() if "= input." in line]
    assert names == ["mode", "riskPct", "stopAtr", "rr", "maxBars", "warmBars"]
    assert "NOT used in mode 4" in code and "NOT used in mode 3" in code
    assert "alert" not in code.lower()                                        # analysis only: no alerts


# --------------------------------------------------------------------------- v2 on the Phase-2 window

# emulate_tv_v2 with the script's defaults on the 13,105 bars of the Phase-2 window. Mode 5 is the
# figure written to prediction_fixed_v2.json BEFORE the TradingView run of the fixed script.
PINNED_V2 = {
    1: {"trades": 358, "wins": 128, "net": -1359.2137, "pf": 0.9422, "orders": 359, "same_bar": 24},
    2: {"trades": 326, "wins": 120, "net": 457.4433, "pf": 1.0195, "orders": 327, "same_bar": 33},
    3: {"trades": 51, "wins": 13, "net": -1510.6865, "pf": 0.5977, "orders": 51, "same_bar": 8},
    4: {"trades": 487, "wins": 164, "net": -3670.0288, "pf": 0.8754, "orders": 487, "same_bar": 56},
    5: {"trades": 291, "wins": 108, "net": 284.9488, "pf": 1.0147, "orders": 291, "same_bar": 25},
}


@pytest.mark.parametrize("mode", [1, 2, 3, 4, 5])
def test_v2_emulator_on_the_phase2_window(tv_bars, mode):
    res = pp.emulate_tv_v2(tv_bars, mode)
    s, pin = res.summary, PINNED_V2[mode]
    assert s["trades"] == pin["trades"] and s["wins"] == pin["wins"]
    assert s["net"] == pytest.approx(pin["net"], abs=1e-3) and s["pf"] == pytest.approx(pin["pf"], abs=1e-4)
    assert s["n_entry_orders"] == pin["orders"] and s["same_bar_exits"] == pin["same_bar"]
    # the purpose of the fix: no order dropped, no margin call, the cap is the only limit on size
    assert s["n_rejected_margin"] == 0 and s["margin_calls"] == 0 and s["n_skipped_no_qty"] == 0
    assert s["n_entry_orders"] == s["trades"] + s["open_trades"] + s["pending_entry_at_end"]
    assert s["max_leverage_at_fill"] <= 5.0 * 1.01
    assert (res.trades["signal_idx"] >= 1000).all()
    # and the generic engine agrees trade by trade
    eng = engine.run_backtest(tv_bars, pp.signals_v2(tv_bars, mode), pp.engine_config("tv_v2"))
    assert list(eng.trades["entry_idx"]) == list(res.trades["entry_idx"])
    assert list(eng.trades["exit_idx"]) == list(res.trades["exit_idx"])
    assert eng.metrics["net_profit"] == pytest.approx(s["net"], abs=0.5)


def test_v2_a_20pct_margin_would_still_interfere_at_the_cap(tv_bars):
    """Why the script declares 10 % and not 20 %: in mode 4 one order sits on the 5x cap."""
    res10, res20 = pp.emulate_tv_v2(tv_bars, 4), pp.emulate_tv_v2(tv_bars, 4, margin_long=20.0, margin_short=20.0)
    assert res10.summary["margin_calls"] == 0 and res10.summary["n_rejected_margin"] == 0
    assert res20.summary["margin_calls"] + res20.summary["n_rejected_margin"] >= 1


def test_v2_prediction_file_matches_the_emulator(tv_bars):
    if not PRED_V2.exists():
        pytest.skip("prediction_fixed_v2.json missing")
    pred = json.loads(PRED_V2.read_text(encoding="utf-8"))
    assert pred["made_before_tv_call"] is True
    p5 = pred["pred"]["5"]
    s = pp.emulate_tv_v2(tv_bars, 5).summary
    assert p5["trades"] == s["trades"] == PINNED_V2[5]["trades"]
    assert p5["net"] == pytest.approx(s["net"], abs=1e-6) and p5["pf"] == pytest.approx(s["pf"], abs=1e-9)
    assert p5["commission_paid"] == pytest.approx(s["commission_paid"], abs=1e-6)


# --------------------------------------------------------------------------- v2 against TradingView
# ONE TradingView run of the saved v2.0 script (mode 5), made after prediction_fixed_v2.json was
# written. It is a parity check of the instrument on an already-explored period, not evidence
# about the strategy.

def test_v2_raw_response_is_masked_and_belongs_to_the_script_in_the_repo():
    if not TV_V2_MODE5.exists():
        pytest.skip("raw TradingView response of the fixed script missing")
    text = TV_V2_MODE5.read_text(encoding="utf-8")
    raw = json.loads(text)
    assert raw["script_id"] == "USER;<masked>" and text.count("USER;") == 1       # public repository
    assert raw["version"] == pp.PINE_V2["version"] and raw["mode"] == "deep_backtesting"
    assert (raw["symbol"], raw["timeframe"]) == ("BINANCE:BTCUSDT", "1h")
    assert raw["request"]["inputs"] == {"in_0": 5}
    assert raw["report"]["range"]["backtest"] == {"from": "2024-01-01T00:00:00Z", "to": "2025-06-30T00:00:00Z"}
    inputs = {i.get("internal_id", i["id"]): i for i in raw["metainfo"]["inputs"]}
    assert inputs["margin_long"]["defval"] == inputs["margin_short"]["defval"] == pp.PINE_V2["margin_long"]
    assert inputs["commission_value"]["defval"] == pp.PINE_V2["commission_pct"]
    assert inputs["initial_capital"]["defval"] == pp.PINE_V2["initial_capital"]
    assert inputs["in_5"]["defval"] == pp.PINE_V2["warmup_bars"] and inputs["in_5"]["min"] == pp.PINE_V2["warmup_bars_min"]
    assert inputs["in_1"]["max"] == pp.PINE_V2["risk_pct_max"]
    src = PINE_FILE.read_text(encoding="utf-8")
    for k in range(6):                                           # the six script inputs, by title
        assert f'"{inputs[f"in_{k}"]["name"]}"' in src
    assert [inputs[f"in_{k}"]["defval"] for k in range(5)] == [1, 1, 1.5, 2, 48]


def test_v2_prediction_written_before_the_call_equals_tradingview():
    """Needs no market data: the stored prediction against the stored TradingView response."""
    if not (PRED_V2.exists() and TV_V2_MODE5.exists()):
        pytest.skip("prediction or raw response missing")
    pred = json.loads(PRED_V2.read_text(encoding="utf-8"))
    tv, perf = pp.load_tv_trades(TV_V2_MODE5)
    p5 = pred["pred"]["5"]
    assert pred["made_before_tv_call"] is True and pred["config"]["inputs"] == {"in_0": 5}
    assert p5["trades"] == perf["total_trades"] == 291
    assert (p5["wins"], p5["losses"]) == (perf["winning_trades"], perf["losing_trades"]) == (108, 183)
    assert p5["margin_calls"] == perf["margin_calls"] == 0 and p5["n_rejected_margin"] == 0
    assert p5["net"] == pytest.approx(perf["net_profit"], abs=1e-6)
    assert p5["pf"] == pytest.approx(perf["profit_factor"], abs=1e-9)
    assert p5["commission_paid"] == pytest.approx(perf["commission_paid"], abs=1e-6)
    assert p5["gross_profit"] == pytest.approx(perf["gross_profit"], abs=1e-6)
    assert p5["gross_loss"] == pytest.approx(perf["gross_loss"], abs=1e-6)
    assert pd.Timestamp(pred["pred_first_trade_entry"]) == pd.Timestamp(perf["range"]["trade"]["from"])
    assert pd.Timestamp(pred["pred_last_trade_exit"]) == pd.Timestamp(perf["range"]["last_trade_exit"])
    rows = pd.DataFrame(pred["pred_last_200_trades_by_exit"]).tail(len(tv)).reset_index(drop=True)
    assert len(tv) == 124 and len(rows) == len(tv)
    assert list(pd.to_datetime(rows["entry_time"])) == list(tv["entry_time"])
    assert list(pd.to_datetime(rows["exit_time"])) == list(tv["exit_time"])
    assert list(rows["side"]) == list(tv["side"]) and list(rows["comment"]) == list(tv["comment"])
    assert np.allclose(rows["entry_price"], tv["entry_price"], atol=1e-9)
    assert np.allclose(rows["exit_price"], tv["exit_price"], atol=1e-9)
    assert np.allclose(rows["qty"], tv["qty"], atol=1e-9)
    assert np.allclose(rows["profit"], tv["profit"], atol=1e-4)
    # the run does not show a profitable strategy: the profit factor is far below the gate (1.15)
    assert perf["profit_factor"] < 1.05 and perf["net_profit"] < 0.03 * 10_000


def test_v2_trade_by_trade_reconciliation_with_tradingview(tv_bars):
    if not TV_V2_MODE5.exists():
        pytest.skip("raw TradingView response of the fixed script missing")
    tv, perf = pp.load_tv_trades(TV_V2_MODE5)
    res = pp.emulate_tv_v2(tv_bars, 5)
    s = res.summary
    assert s["trades"] == perf["total_trades"] == 291
    assert s["wins"] == perf["winning_trades"] and s["losses"] == perf["losing_trades"]
    assert s["margin_calls"] == perf["margin_calls"] == 0 and s["n_rejected_margin"] == 0
    assert s["net"] == pytest.approx(perf["net_profit"], abs=1e-6)
    assert s["pf"] == pytest.approx(perf["profit_factor"], abs=1e-9)
    assert s["commission_paid"] == pytest.approx(perf["commission_paid"], abs=1e-6)
    assert s["gross_profit"] == pytest.approx(perf["gross_profit"], abs=1e-6)
    assert s["gross_loss"] == pytest.approx(perf["gross_loss"], abs=1e-6)
    tail = res.trades.sort_values(["exit_idx", "entry_idx"]).tail(len(tv))
    _, summary = pp.reconcile(tail, tv)
    assert summary["matched"] == len(tv) == 124
    assert summary["differs"] == summary["tv_only"] == summary["py_only"] == 0
    assert summary["max_abs_entry_diff"] < 1e-9 and summary["max_abs_exit_diff"] < 1e-9
    assert summary["max_abs_profit_diff"] < 1e-4
    # the three rules that are new in v2, read from TradingView's own rows:
    # 1. the bracket is live on the entry bar
    same_bar = tv["entry_time"] == tv["exit_time"]
    assert int(same_bar.sum()) == int((tail["entry_idx"] == tail["exit_idx"]).sum()) == 8
    assert set(tv.loc[same_bar, "comment"]) <= {"xL", "xS"}
    # 2. levels are whole ticks from the FILL: every bracket exit sits on the emulator's level, also
    #    where the fill differs from the signal close (levels from the signal close would miss)
    br = tail[tail["comment"].isin(["xL", "xS"])]
    assert (np.isclose(br["exit_price"], br["stop"], atol=1e-9) | np.isclose(br["exit_price"], br["limit"], atol=1e-9)).all()
    shift = br["entry_price"].to_numpy() - tv_bars["close"].to_numpy()[br["signal_idx"].to_numpy()]
    assert int((np.abs(shift) > 0.005).sum()) >= 50
    # 3. warm-up counted from the first bar of the range: no entry before bar 1000 has closed
    first = pd.Timestamp(perf["range"]["trade"]["from"])
    assert first == res.trades["entry_time"].min() and first > tv_bars.index[1000]
    opens = tv_bars["open"].reindex(tv["entry_time"]).to_numpy()
    assert np.allclose(opens, tv["entry_price"].to_numpy(), atol=1e-9)
    ts = tv[tv["comment"] == "time-stop"]
    assert len(ts) == 4 and ((ts["exit_time"] - ts["entry_time"]).dt.total_seconds() / 3600.0 == 48.0).all()
