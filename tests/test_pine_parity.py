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
