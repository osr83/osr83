"""اختبارات محرك الاختبار الخلفي: كل قاعدة تنفيذ بسيناريو محسوب يدويًا.

Hand-computed scenarios for every fill rule of btcpro.quant.engine plus metrics on known
inputs. No real market data is used: every frame is a handful of hand-made bars.
"""
import math

import numpy as np
import pandas as pd
import pytest

from btcpro.quant import metrics as M
from btcpro.quant.engine import (COST_PRESETS, BTConfig, CostModel, Signals, as_signals, make_signals,
                                 prepare, run_backtest, simulate_trade, verify_no_lookahead)


# --------------------------------------------------------------------------- helpers

def bars(rows, start="2024-01-01 00:00", freq="1h"):
    idx = pd.date_range(start, periods=len(rows), freq=freq, tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).astype("float64")


def at(df, *positions):
    a = np.zeros(len(df), dtype=bool)
    a[list(positions)] = True
    return a


def flat(price=100.0, n=1):
    return [(price, price + 0.5, price - 0.5, price)] * n


# no costs, 1 BTC per trade: isolates the price logic
FREE = dict(costs=CostModel(), sizing="fixed", fixed_qty=1.0, max_leverage=None)


def one(res):
    assert len(res.trades) == 1, res.trades
    return res.trades.iloc[0]


# =========================================================================== entry fill

FILL_ROWS = [
    (100, 101, 99, 100),        # 0  signal bar, close 100
    (102, 103, 101, 102.5),     # 1
    (102.5, 104, 102, 103),     # 2
    (105, 106, 104, 105.5),     # 3
    (105.5, 106, 105, 105.5),   # 4
]


def test_next_open_fill_and_time_stop_at_next_open():
    df = bars(FILL_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=50.0)
    t = one(run_backtest(df, sig, BTConfig(fill="next_open", time_stop_bars=2, **FREE)))
    # signal at close of bar 0 -> entry at open of bar 1 = 102; closes of bars 1 and 2 are the
    # two held bars -> market exit at open of bar 3 = 105
    assert (t.signal_idx, t.entry_idx, t.exit_idx) == (0, 1, 3)
    assert t.entry_price == 102.0 and t.exit_price == 105.0
    assert t.pnl == pytest.approx(3.0)
    assert t.bars_held == 2 and t.exit_reason == "time"
    assert t.signal_time == df.index[0] and t.entry_time == df.index[1] and t.exit_time == df.index[3]


def test_close_fill_and_time_stop_at_close():
    df = bars(FILL_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=50.0)
    t = one(run_backtest(df, sig, BTConfig(fill="close", time_stop_bars=2, **FREE)))
    # entry at close of bar 0 = 100; held bars 1 and 2 -> exit at close of bar 2 = 103
    assert (t.entry_idx, t.exit_idx) == (0, 2)
    assert t.entry_price == 100.0 and t.exit_price == 103.0 and t.pnl == pytest.approx(3.0)
    assert t.bars_held == 2


def test_time_stop_fill_flag_is_independent_of_entry_fill():
    df = bars(FILL_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=50.0)
    t = one(run_backtest(df, sig, BTConfig(fill="close", time_stop_bars=2, time_stop_fill="next_open", **FREE)))
    assert t.exit_idx == 3 and t.exit_price == 105.0 and t.pnl == pytest.approx(5.0)
    t = one(run_backtest(df, sig, BTConfig(fill="next_open", time_stop_bars=2, time_stop_fill="close", **FREE)))
    # entry 102 at bar 1, closes of bars 1 and 2 -> exit at close of bar 2 = 103
    assert t.exit_idx == 2 and t.exit_price == 103.0 and t.pnl == pytest.approx(1.0)


def test_time_stop_matches_pine_bar_count():
    # Pine: entryBar = signal bar t; close_all when bar_index - entryBar >= N, filled next open.
    # With N = 3 and t = 0 the exit order is issued on bar 3 and fills at the open of bar 4.
    df = bars(flat(100, 8))
    sig = make_signals(df, long=at(df, 0), stop_dist=50.0)
    t = one(run_backtest(df, sig, BTConfig(time_stop_bars=3, **FREE)))
    assert t.entry_idx == 1 and t.exit_idx == 4 and t.bars_held == 3


def test_signal_on_last_bar_is_not_filled():
    df = bars(flat(100, 3))
    sig = make_signals(df, long=at(df, 2), stop_dist=5.0)
    assert len(run_backtest(df, sig, BTConfig(**FREE)).trades) == 0
    assert len(run_backtest(df, sig, BTConfig(fill="close", **FREE)).trades) == 0


# =========================================================================== gaps

def test_gap_through_stop_fills_at_open_long():
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100), (93, 94, 92, 93.5), *flat(93, 1)])
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0)          # stop 95
    t = one(run_backtest(df, sig, BTConfig(**FREE)))
    assert t.exit_idx == 2 and t.exit_price == 93.0                # the open, not the stop level
    assert t.gap and t.exit_reason == "stop"
    assert t.pnl == pytest.approx(-7.0) and t.r_multiple == pytest.approx(-1.4)
    assert t.stop_init == 95.0 and t.stop_dist == 5.0


def test_gap_through_stop_fills_at_open_short():
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100), (107, 108, 106, 107), *flat(107, 1)])
    sig = make_signals(df, short=at(df, 0), stop_dist=5.0)         # stop 105
    t = one(run_backtest(df, sig, BTConfig(**FREE)))
    assert t.side == "short" and t.exit_price == 107.0 and t.gap
    assert t.pnl == pytest.approx(-7.0)


def test_gap_through_target_fills_at_open_with_price_improvement():
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100), (108, 109, 107, 108), *flat(108, 1)])
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0, tp_dist=5.0)   # target 105
    t = one(run_backtest(df, sig, BTConfig(**FREE)))
    assert t.exit_reason == "target" and t.exit_price == 108.0 and t.gap
    assert t.pnl == pytest.approx(8.0)


def test_stop_touched_inside_bar_fills_at_stop_level():
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100), (99, 99.5, 94, 96), *flat(96, 1)])
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0)
    t = one(run_backtest(df, sig, BTConfig(**FREE)))
    assert t.exit_price == 95.0 and not t.gap and t.pnl == pytest.approx(-5.0)
    assert t.r_multiple == pytest.approx(-1.0)


def test_low_exactly_at_stop_triggers():
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100), (99, 99.5, 95, 96), *flat(96, 1)])
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0)
    assert one(run_backtest(df, sig, BTConfig(**FREE))).exit_price == 95.0


# =========================================================================== same-bar ambiguity

def _ambiguous(side, bar, policy, **kw):
    df = bars([(100, 100.5, 99.5, 100), bar, *flat(100, 2)])
    args = dict(long=at(df, 0)) if side == "long" else dict(short=at(df, 0))
    sig = make_signals(df, stop_dist=5.0, tp_dist=10.0, **args)
    return one(run_backtest(df, sig, BTConfig(intrabar=policy, exit_active_from="entry_bar", **FREE, **kw)))


@pytest.mark.parametrize("policy, exit_price, reason", [
    ("worst", 95.0, "stop"),
    ("best", 110.0, "target"),
    ("tv", 95.0, "stop"),       # high-open = 11 > open-low = 6: open->low->high->close, stop first
])
def test_long_stop_and_target_same_bar_low_nearer(policy, exit_price, reason):
    t = _ambiguous("long", (100, 111, 94, 105), policy)            # stop 95, target 110
    assert t.exit_price == exit_price and t.exit_reason == reason
    assert t.ambiguous and t.resolved_by == "policy" and not t.gap


@pytest.mark.parametrize("policy, exit_price, reason", [
    ("worst", 95.0, "stop"),
    ("best", 110.0, "target"),
    ("tv", 110.0, "target"),    # high-open = 10.5 < open-low = 20: open->high->low->close, target first
])
def test_long_stop_and_target_same_bar_high_nearer(policy, exit_price, reason):
    t = _ambiguous("long", (100, 110.5, 80, 105), policy)
    assert t.exit_price == exit_price and t.exit_reason == reason and t.ambiguous


@pytest.mark.parametrize("policy, exit_price, reason", [
    ("worst", 105.0, "stop"),
    ("best", 90.0, "target"),
    ("tv", 105.0, "stop"),      # short: stop is above. high-open = 6 < open-low = 11: high first
])
def test_short_stop_and_target_same_bar_high_nearer(policy, exit_price, reason):
    t = _ambiguous("short", (100, 106, 89, 95), policy)            # stop 105, target 90
    assert t.exit_price == exit_price and t.exit_reason == reason and t.ambiguous


@pytest.mark.parametrize("policy, exit_price, reason", [
    ("worst", 105.0, "stop"),
    ("tv", 90.0, "target"),     # high-open = 20 > open-low = 10.5: low first, target first
])
def test_short_stop_and_target_same_bar_low_nearer(policy, exit_price, reason):
    t = _ambiguous("short", (100, 120, 89.5, 95), policy)
    assert t.exit_price == exit_price and t.exit_reason == reason


def test_tv_tie_uses_low_first():
    # open exactly in the middle: documented choice open->low->high->close (stop first for a long)
    t = _ambiguous("long", (100, 111, 89, 105), "tv")
    assert t.exit_reason == "stop"


def test_only_one_level_touched_is_never_ambiguous():
    t = _ambiguous("long", (100, 111, 96, 105), "worst")
    assert t.exit_reason == "target" and t.exit_price == 110.0 and not t.ambiguous and t.resolved_by == ""


# =========================================================================== magnifier

def _minute_bars(start, rows):
    return bars(rows, start=start, freq="1min")


def test_magnifier_orders_stop_and_target_from_lower_timeframe():
    # hourly bar 1 touches both stop 95 and target 110; minute bars show the target came first
    df = bars([(100, 100.5, 99.5, 100), (100, 111, 94, 105), *flat(100, 2)])
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0, tp_dist=10.0)
    ltf = _minute_bars("2024-01-01 01:00", [(100, 104, 99, 103), (103, 111, 102, 108), (108, 109, 94, 96)])
    cfg = BTConfig(intrabar="worst", **FREE)
    t = one(run_backtest(df, sig, cfg, ltf=ltf))
    assert t.exit_reason == "target" and t.exit_price == 110.0
    assert t.ambiguous and t.resolved_by == "magnifier"
    # without the magnifier the worst-case policy says stop
    assert one(run_backtest(df, sig, cfg)).exit_reason == "stop"


def test_magnifier_stop_first_and_fallback_when_no_subbars():
    df = bars([(100, 100.5, 99.5, 100), (100, 111, 94, 105), *flat(100, 2)])
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0, tp_dist=10.0)
    ltf = _minute_bars("2024-01-01 01:00", [(100, 101, 94.5, 96), (96, 111, 95.5, 108)])
    t = one(run_backtest(df, sig, BTConfig(intrabar="best", **FREE), ltf=ltf))
    assert t.exit_reason == "stop" and t.exit_price == 95.0 and t.resolved_by == "magnifier"
    # minute data from another hour: nothing to read, the policy decides
    far = _minute_bars("2024-01-01 09:00", [(100, 101, 99, 100)])
    t = one(run_backtest(df, sig, BTConfig(intrabar="best", **FREE), ltf=far))
    assert t.exit_reason == "target" and t.resolved_by == "policy"


def test_magnifier_subbar_touching_both_falls_back_to_policy_on_that_subbar():
    df = bars([(100, 100.5, 99.5, 100), (100, 111, 94, 105), *flat(100, 2)])
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0, tp_dist=10.0)
    ltf = _minute_bars("2024-01-01 01:00", [(100, 111, 94, 105)])
    assert one(run_backtest(df, sig, BTConfig(intrabar="worst", **FREE), ltf=ltf)).exit_reason == "stop"
    assert one(run_backtest(df, sig, BTConfig(intrabar="best", **FREE), ltf=ltf)).exit_reason == "target"


def test_magnifier_agrees_with_a_minute_by_minute_replay():
    """Property: on hourly bars built from minute bars, bracket exits resolved with the magnifier
    are the exits a minute-by-minute replay of the same orders gives."""
    rng = np.random.default_rng(21)
    m1 = _random_walk(rng, 60 * 24 * 20, start="2024-02-01", freq="1min", vol=0.0012)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    h1 = m1.resample("1h").agg(agg)
    n = len(h1)
    dist = h1["close"].to_numpy() * 0.004                              # tight bracket: many double touches
    sig = make_signals(h1, long=rng.random(n) < 0.15, short=rng.random(n) < 0.15, stop_dist=dist, tp_dist=dist)
    cfg = BTConfig(**FREE, intrabar="worst")
    res = run_backtest(h1, sig, cfg, ltf=m1)
    plain = run_backtest(h1, sig, cfg)
    tr = res.trades[res.trades.exit_reason != "end"]
    assert len(tr) > 80 and res.meta["n_ambiguous"] >= 10 and res.meta["n_magnified"] >= 10
    assert (plain.trades.exit_reason == "target").sum() < (res.trades.exit_reason == "target").sum()
    mo, mh, ml = (m1[c].to_numpy() for c in ("open", "high", "low"))
    checked = 0
    for t in tr.itertuples():
        d = 1 if t.side == "long" else -1
        k = int(m1.index.searchsorted(t.entry_time))                   # first minute of the entry hour
        assert mo[k] == t.entry_price
        while True:                                                    # replay minute by minute
            hit_stop = ml[k] <= t.stop_init if d > 0 else mh[k] >= t.stop_init
            hit_target = mh[k] >= t.target_init if d > 0 else ml[k] <= t.target_init
            if hit_stop or hit_target:
                break
            k += 1
        if hit_stop and hit_target:
            continue                                                   # undecidable even on minutes
        assert m1.index[k].floor("1h") == t.exit_time
        assert t.exit_reason == ("stop" if hit_stop else "target")
        level = t.stop_init if hit_stop else t.target_init
        assert t.exit_price == (h1["open"].loc[t.exit_time] if t.gap else level)
        checked += 1
    assert checked > 80


# =========================================================================== entry-bar protection

PROTECT_ROWS = [
    (100, 100.5, 99.5, 100),    # 0 signal
    (100, 101, 94, 98),         # 1 entry bar: low 94 is below the stop 95
    (98, 111, 97, 110),         # 2 reaches the target 110
    (110, 110.5, 109.5, 110),   # 3
]


def test_exit_active_from_entry_bar_stops_out_on_the_entry_bar():
    df = bars(PROTECT_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0, tp_dist=10.0)
    t = one(run_backtest(df, sig, BTConfig(exit_active_from="entry_bar", **FREE)))
    assert t.exit_idx == 1 and t.exit_price == 95.0 and t.exit_reason == "stop"
    assert t.bars_held == 0 and t.pnl == pytest.approx(-5.0)


def test_exit_active_from_next_bar_leaves_the_entry_bar_unprotected():
    df = bars(PROTECT_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0, tp_dist=10.0)
    t = one(run_backtest(df, sig, BTConfig(exit_active_from="next_bar", **FREE)))
    # Pine: strategy.exit is only issued once position_size != 0, i.e. at the close of bar 1
    assert t.exit_idx == 2 and t.exit_price == 110.0 and t.exit_reason == "target"
    assert t.pnl == pytest.approx(10.0)
    # the dip of the entry bar still counts as adverse excursion: (100-94)/5
    assert t.mae_r == pytest.approx(1.2)


def test_next_bar_bracket_fills_at_open_when_price_is_already_beyond_the_stop():
    rows = [PROTECT_ROWS[0], (100, 101, 93, 94), (94, 96, 93, 95), *flat(95, 1)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0, tp_dist=10.0)
    t = one(run_backtest(df, sig, BTConfig(exit_active_from="next_bar", **FREE)))
    assert t.exit_idx == 2 and t.exit_price == 94.0 and t.gap and t.exit_reason == "stop"


def test_exit_active_from_with_close_fill():
    df = bars(PROTECT_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0, tp_dist=10.0)
    # entry at close of bar 0 = 100. "entry_bar": bracket live from bar 1 -> stopped at 95
    t = one(run_backtest(df, sig, BTConfig(fill="close", exit_active_from="entry_bar", **FREE)))
    assert t.entry_idx == 0 and t.exit_idx == 1 and t.exit_price == 95.0
    # "next_bar": the exit order is placed at the close of bar 1, live from bar 2 -> target 110
    t = one(run_backtest(df, sig, BTConfig(fill="close", exit_active_from="next_bar", **FREE)))
    assert t.exit_idx == 2 and t.exit_price == 110.0


# =========================================================================== anchor

def test_anchor_signal_close_vs_fill():
    rows = [(100, 100.5, 99.5, 100), (102, 103, 101.5, 102), (102, 113, 96.5, 100), *flat(100, 2)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0, tp_dist=10.0)
    a = one(run_backtest(df, sig, BTConfig(anchor="signal_close", intrabar="best", **FREE)))
    # levels from the signal close 100: stop 95, target 110; entry at 102
    assert (a.stop_init, a.target_init) == (95.0, 110.0)
    assert a.exit_price == 110.0 and a.pnl == pytest.approx(8.0)
    b = one(run_backtest(df, sig, BTConfig(anchor="fill", intrabar="best", **FREE)))
    # levels from the fill 102: stop 97, target 112; bar 2 touches both (low 96.5, high 113)
    assert (b.stop_init, b.target_init) == (97.0, 112.0)
    assert b.exit_price == 112.0 and b.pnl == pytest.approx(10.0)
    c = one(run_backtest(df, sig, BTConfig(anchor="fill", intrabar="worst", **FREE)))
    assert c.exit_price == 97.0 and c.r_multiple == pytest.approx(-1.0)
    d = one(run_backtest(df, sig, BTConfig(anchor="signal_close", intrabar="worst", **FREE)))
    assert d.exit_reason == "target"      # low 96.5 never reaches the signal-anchored stop 95


def test_absolute_levels_are_converted_to_distances():
    df = bars([(100, 100.5, 99.5, 100), *flat(100, 3)])
    sig = make_signals(df, long=at(df, 0), stop_long=96.0, tp_long=108.0)
    assert sig.stop_dist_long[0] == 4.0 and sig.tp_dist_long[0] == 8.0
    sig = make_signals(df, short=at(df, 0), stop_short=103.0, tp_short=94.0)
    assert sig.stop_dist_short[0] == 3.0 and sig.tp_dist_short[0] == 6.0
    wrong = make_signals(df, long=at(df, 0), stop_long=101.0)     # a long stop above the close
    assert math.isnan(wrong.stop_dist_long[0])


# =========================================================================== costs, to the cent

COST_ROWS = [
    (50000, 50010, 49990, 50000),   # 0 signal, close 50,000
    (50000, 50400, 49900, 50300),   # 1 entry at 50,000
    (50300, 51100, 50200, 51000),   # 2 target 51,000
    (51000, 51010, 50990, 51000),   # 3
]
EXNESS_PLUS_COMM = CostModel(commission_pct=0.03, spread_usd=6.4, spread_bps=1.5, slippage_bps=1.0)


def test_costs_long_target_to_the_cent():
    df = bars(COST_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=500.0, tp_dist=1000.0)
    cfg = BTConfig(costs=EXNESS_PLUS_COMM, sizing="fixed", fixed_qty=2.0, max_leverage=None)
    t = one(run_backtest(df, sig, cfg))
    # entry 50,000: spread = max(6.4, 50,000*1.5bp = 7.5) -> half 3.75; slippage 1bp = 5.00
    assert t.entry_fill == pytest.approx(50008.75, abs=1e-9)
    # target (limit) 51,000: spread = max(6.4, 7.65) -> half 3.825; no slippage on a limit fill
    assert t.exit_fill == pytest.approx(50996.175, abs=1e-9)
    assert t.pnl_gross == pytest.approx(2000.00, abs=1e-9)
    assert t.cost_spread == pytest.approx(2 * (3.75 + 3.825), abs=1e-9)          # 15.15
    assert t.cost_slippage == pytest.approx(10.00, abs=1e-9)
    # commission 0.03% per side on the filled notional: 2*0.0003*(50,008.75 + 50,996.175)
    assert t.commission == pytest.approx(60.602955, abs=1e-9)
    assert t.pnl == pytest.approx(1914.247045, abs=1e-9)
    assert t.pnl == pytest.approx(t.pnl_gross - t.cost_spread - t.cost_slippage - t.commission - t.funding)
    assert t.notional == pytest.approx(100017.50, abs=1e-9)
    assert t.r_multiple == pytest.approx(1914.247045 / 1000.0)                    # risk = 2 * 500


def test_costs_long_stop_to_the_cent():
    rows = [COST_ROWS[0], COST_ROWS[1], (50300, 50350, 49400, 49600), (49600, 49610, 49590, 49600)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), stop_dist=500.0, tp_dist=1000.0)
    cfg = BTConfig(costs=EXNESS_PLUS_COMM, sizing="fixed", fixed_qty=2.0, max_leverage=None)
    t = one(run_backtest(df, sig, cfg))
    # stop 49,500: half spread = max(6.4, 7.425)/2 = 3.7125, slippage 1bp = 4.95 (stop fills slip)
    assert t.exit_price == 49500.0
    assert t.exit_fill == pytest.approx(49491.3375, abs=1e-9)
    assert t.commission == pytest.approx(2 * 0.0003 * (50008.75 + 49491.3375), abs=1e-9)   # 59.7000525
    assert t.pnl == pytest.approx(-1094.5250525, abs=1e-9)


def test_costs_short_mirror_and_absolute_spread_floor():
    # price 20,000: 1.5bp = 3.0 < 6.4, so the absolute spread applies
    rows = [(20000, 20010, 19990, 20000), (20000, 20050, 19950, 19980), (19980, 19990, 19500, 19600),
            (19600, 19610, 19590, 19600)]
    df = bars(rows)
    sig = make_signals(df, short=at(df, 0), stop_dist=200.0, tp_dist=400.0)       # stop 20,200, target 19,600
    t = one(run_backtest(df, sig, BTConfig(costs=COST_PRESETS["exness_base"], sizing="fixed", fixed_qty=1.0,
                                            max_leverage=None)))
    assert t.entry_fill == pytest.approx(20000 - 3.2 - 2.0, abs=1e-9)             # sells lower: 19,994.80
    assert t.exit_fill == pytest.approx(19600 + 3.2, abs=1e-9)                     # buys back higher, limit
    assert t.pnl == pytest.approx(19994.80 - 19603.20, abs=1e-9)                   # 391.60
    assert t.cost_spread == pytest.approx(6.4) and t.cost_slippage == pytest.approx(2.0)
    assert t.commission == 0.0


def test_spread_all_on_entry_and_sum_combination():
    df = bars(COST_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=500.0, tp_dist=1000.0)
    cm = CostModel(spread_usd=6.4, spread_bps=1.5, spread_combine="sum", spread_split="entry")
    t = one(run_backtest(df, sig, BTConfig(costs=cm, sizing="fixed", fixed_qty=1.0, max_leverage=None)))
    assert t.entry_fill == pytest.approx(50000 + 6.4 + 7.5, abs=1e-9)
    assert t.exit_fill == 51000.0
    assert t.pnl == pytest.approx(1000 - 13.9, abs=1e-9)


def test_slippage_on_market_exit_and_optional_on_limit():
    df = bars([(50000, 50010, 49990, 50000)] * 5)
    sig = make_signals(df, long=at(df, 0), stop_dist=500.0)
    cm = CostModel(slippage_bps=2.0)
    t = one(run_backtest(df, sig, BTConfig(costs=cm, sizing="fixed", fixed_qty=1.0, max_leverage=None,
                                            time_stop_bars=2)))
    assert t.exit_reason == "time"
    assert t.pnl == pytest.approx(-(10.0 + 10.0), abs=1e-9)                        # 2bp on each market fill
    df2 = bars(COST_ROWS)
    sig2 = make_signals(df2, long=at(df2, 0), stop_dist=500.0, tp_dist=1000.0)
    lim = CostModel(slippage_bps=2.0, slippage_on_limit=True)
    t2 = one(run_backtest(df2, sig2, BTConfig(costs=lim, sizing="fixed", fixed_qty=1.0, max_leverage=None)))
    assert t2.cost_slippage == pytest.approx(10.0 + 10.2, abs=1e-9)


def test_tv_phase2_commission_arithmetic():
    rows = [(60000, 60010, 59990, 60000), (60000, 60500, 59900, 60400), (60400, 61300, 60300, 61200),
            (61200, 61210, 61190, 61200)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), stop_dist=600.0, tp_dist=1200.0)
    cfg = BTConfig(costs=CostModel.preset("tv_phase2"), sizing="fixed", fixed_qty=0.5, max_leverage=None)
    t = one(run_backtest(df, sig, cfg))
    assert t.commission == pytest.approx(0.0003 * 0.5 * (60000 + 61200), abs=1e-9)   # 18.18
    assert t.pnl == pytest.approx(600.0 - 18.18, abs=1e-9)


def test_cost_presets_match_the_research_protocol():
    tv, base, s2, s3 = (CostModel.preset(k) for k in ("tv_phase2", "exness_base", "stress2x", "stress3x"))
    assert (tv.commission_pct, tv.spread_usd, tv.spread_bps, tv.slippage_bps) == (0.03, 0.0, 0.0, 0.0)
    assert (base.commission_pct, base.spread_usd, base.spread_bps, base.slippage_bps) == (0.0, 6.4, 1.5, 1.0)
    assert base.spread_combine == "max" and base.spread_split == "half_half"
    assert (s2.spread_usd, s2.spread_bps, s2.slippage_bps) == (12.8, 3.0, 2.0)
    assert (s3.spread_usd, s3.spread_bps, s3.slippage_bps) == pytest.approx((19.2, 4.5, 3.0))
    assert base.spread_at(100_000) == pytest.approx(15.0) and base.spread_at(30_000) == pytest.approx(6.4)
    assert s2.name == "stress2x" and s3.name == "stress3x"
    with pytest.raises(ValueError):
        CostModel.preset("nope")
    assert BTConfig().costs is COST_PRESETS["exness_base"]        # the default is never "free trading"
    assert BTConfig(costs="stress2x").costs is s2


def test_stress_costs_cost_exactly_twice_and_three_times():
    df = bars(COST_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=500.0, tp_dist=1000.0)
    cost = {}
    for name in ("exness_base", "stress2x", "stress3x"):
        t = one(run_backtest(df, sig, BTConfig(costs=name, sizing="fixed", fixed_qty=1.0, max_leverage=None)))
        cost[name] = t.pnl_gross - t.pnl
    # base: 3.75 + 5.00 on entry, 3.825 on the limit exit = 12.575
    assert cost["exness_base"] == pytest.approx(12.575, abs=1e-9)
    assert cost["stress2x"] == pytest.approx(2 * 12.575, abs=1e-9)
    assert cost["stress3x"] == pytest.approx(3 * 12.575, abs=1e-9)


# =========================================================================== carry / funding

def test_carry_is_charged_at_each_8h_boundary_crossed():
    df = bars([(50000, 50010, 49990, 50000)] * 20)                  # hourly from 00:00 UTC
    cm = CostModel(carry_long_bps_8h=1.0, carry_short_bps_8h=-0.5)
    base = dict(costs=cm, sizing="fixed", fixed_qty=1.0, max_leverage=None)
    # signal bar 0 -> entry 01:00, 16 held bars -> exit at the open of bar 17 (17:00):
    # the position is open across 08:00 and 16:00 -> 2 * 1bp * 50,000 = 10.00
    sig = make_signals(df, long=at(df, 0), stop_dist=5000.0)
    t = one(run_backtest(df, sig, BTConfig(time_stop_bars=16, **base)))
    assert t.exit_idx == 17 and t.funding == pytest.approx(10.0) and t.pnl == pytest.approx(-10.0)
    # entry exactly at 08:00 (signal bar 7) is not charged for 08:00; exit at the open of 16:00 is
    sig = make_signals(df, long=at(df, 7), stop_dist=5000.0)
    t = one(run_backtest(df, sig, BTConfig(time_stop_bars=8, **base)))
    assert (t.entry_idx, t.exit_idx) == (8, 16) and t.funding == pytest.approx(5.0)
    # a short receives 0.5bp per boundary under this model
    sig = make_signals(df, short=at(df, 0), stop_dist=5000.0)
    t = one(run_backtest(df, sig, BTConfig(time_stop_bars=16, **base)))
    assert t.funding == pytest.approx(-5.0) and t.pnl == pytest.approx(5.0)


def test_funding_series_long_pays_short_receives_and_equity_marks_it():
    df = bars([(50000, 50010, 49990, 50000)] * 20)
    rates = pd.Series([0.0001, 0.0003], index=pd.to_datetime(["2024-01-01 08:00", "2024-01-01 16:00"], utc=True))
    base = dict(costs=CostModel(), sizing="fixed", fixed_qty=2.0, max_leverage=None, time_stop_bars=16)
    long_ = run_backtest(df, make_signals(df, long=at(df, 0), stop_dist=5000.0), BTConfig(**base), funding=rates)
    t = one(long_)
    assert t.funding == pytest.approx(2 * 50000 * 0.0004) and t.pnl == pytest.approx(-40.0)
    # mark-to-market: nothing before 08:00, -10 from the 08:00 bar, -40 from the 16:00 bar
    assert long_.equity.iloc[7] == pytest.approx(10000.0)
    assert long_.equity.iloc[8] == pytest.approx(9990.0)
    assert long_.equity.iloc[16] == pytest.approx(9960.0)
    short = one(run_backtest(df, make_signals(df, short=at(df, 0), stop_dist=5000.0), BTConfig(**base), funding=rates))
    assert short.pnl == pytest.approx(40.0)


# =========================================================================== sizing

SIZE_ROWS = [(30000, 30010, 29990, 30000)] * 4


def test_risk_sizing_one_percent():
    df = bars(SIZE_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=100.0)
    t = one(run_backtest(df, sig, BTConfig(costs=CostModel(), time_stop_bars=1)))
    # 1% of 10,000 = 100 USD over a 100 USD stop -> 1 BTC = 3x leverage, under the 5x cap
    assert t.qty == pytest.approx(1.0) and t.risk_usd == pytest.approx(100.0) and t.risk_pct == pytest.approx(1.0)


def test_risk_sizing_capped_by_leverage():
    df = bars(SIZE_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=50.0)
    res = run_backtest(df, sig, BTConfig(costs=CostModel(), time_stop_bars=1, max_leverage=5.0))
    t = one(res)
    # wanted 100/50 = 2 BTC = 60,000 notional = 6x; cap 5x -> 50,000 / 30,000 = 1.6667 BTC
    assert t.qty == pytest.approx(5 * 10000 / 30000)
    assert t.risk_usd == pytest.approx(83.3333333333) and t.risk_pct == pytest.approx(0.833333333333)
    assert t.notional == pytest.approx(50000.0)
    assert len(res.rejected) == 0


def test_leverage_cap_can_reject_instead():
    df = bars(SIZE_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=50.0)
    res = run_backtest(df, sig, BTConfig(costs=CostModel(), time_stop_bars=1, on_leverage_cap="reject"))
    assert len(res.trades) == 0 and len(res.rejected) == 1
    assert res.rejected.iloc[0].reason == "leverage_cap" and res.metrics["n_rejected"] == 1
    free = one(run_backtest(df, sig, BTConfig(costs=CostModel(), time_stop_bars=1, max_leverage=None)))
    assert free.qty == pytest.approx(2.0)


def test_fraction_and_fixed_sizing():
    df = bars(SIZE_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=100.0)
    t = one(run_backtest(df, sig, BTConfig(costs=CostModel(), sizing="fraction", fraction=0.6, time_stop_bars=1)))
    assert t.qty == pytest.approx(0.6 * 10000 / 30000)
    t = one(run_backtest(df, sig, BTConfig(costs=CostModel(), sizing="fixed", fixed_qty=0.03, time_stop_bars=1)))
    assert t.qty == pytest.approx(0.03)


def test_size_is_decided_at_the_signal_close_not_at_the_fill():
    # the next open (31,000) is unknown when the order is sized: leverage cap and fraction use 30,000
    rows = [(30000, 30010, 29990, 30000), (31000, 31010, 30990, 31000), (31000, 31010, 30990, 31000),
            (31000, 31010, 30990, 31000)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), stop_dist=50.0)
    t = one(run_backtest(df, sig, BTConfig(costs=CostModel(), time_stop_bars=1, max_leverage=5.0)))
    assert t.entry_price == 31000.0 and t.qty == pytest.approx(5 * 10000 / 30000)
    t = one(run_backtest(df, sig, BTConfig(costs=CostModel(), sizing="fraction", fraction=1.0, time_stop_bars=1)))
    assert t.qty == pytest.approx(10000 / 30000)


def test_min_lot_refusal_returns_a_rejected_record():
    df = bars([(43500, 43510, 43490, 43500)] * 4)
    sig = make_signals(df, long=at(df, 0), stop_dist=400.0)
    cfg = BTConfig(initial_capital=100.0, costs=CostModel(), min_lot=0.01, lot_step=0.01, time_stop_bars=1)
    res = run_backtest(df, sig, cfg)
    # 1% of 100 USD = 1 USD over a 400 USD stop = 0.0025 lot < 0.01: refused, never rounded up
    assert len(res.trades) == 0 and len(res.rejected) == 1
    r = res.rejected.iloc[0]
    assert r.reason == "below_min_lot" and r.side == "long" and r.signal_idx == 0
    assert r.lots_wanted == pytest.approx(0.0025) and r.min_lot == 0.01
    assert r.risk_at_min_lot_usd == pytest.approx(4.0) and r.risk_at_min_lot_pct == pytest.approx(4.0)
    assert res.metrics["n_rejected"] == 1 and res.metrics["rejected_reasons"] == {"below_min_lot": 1}
    assert res.equity.iloc[-1] == 100.0


def test_lot_step_floors_and_never_rounds_up():
    df = bars([(43500, 43510, 43490, 43500)] * 4)
    sig = make_signals(df, long=at(df, 0), stop_dist=400.0)
    cfg = BTConfig(initial_capital=1000.0, costs=CostModel(), min_lot=0.01, lot_step=0.01, time_stop_bars=1)
    t = one(run_backtest(df, sig, cfg))
    # 10 USD / 400 = 0.025 lot -> floored to 0.02 (0.03 would risk 12 USD > 10 USD)
    assert t.qty == pytest.approx(0.02, abs=1e-12) and t.risk_usd == pytest.approx(8.0)


def test_lot_floor_is_robust_to_float_noise_and_contract_size():
    df = bars([(43500, 43510, 43490, 43500)] * 4)
    # 0.29 lot wanted: 0.29/0.01 = 28.999999999999996 in floats, must still floor to 0.29
    sig = make_signals(df, long=at(df, 0), stop_dist=100.0)
    cfg = BTConfig(initial_capital=2900.0, costs=CostModel(), min_lot=0.01, lot_step=0.01, time_stop_bars=1,
                   max_leverage=None)
    assert one(run_backtest(df, sig, cfg)).qty == pytest.approx(0.29, abs=1e-12)
    # cent-style contract: 0.01 BTC per lot -> 0.29 BTC = 29 lots
    cfg = BTConfig(initial_capital=2900.0, costs=CostModel(), min_lot=0.01, lot_step=0.01, contract_size=0.01,
                   time_stop_bars=1, max_leverage=None)
    assert one(run_backtest(df, sig, cfg)).qty == pytest.approx(0.29, abs=1e-12)


def test_leverage_cap_then_min_lot():
    df = bars([(43500, 43510, 43490, 43500)] * 4)
    sig = make_signals(df, long=at(df, 0), stop_dist=20.0)
    cfg = BTConfig(initial_capital=100.0, costs=CostModel(), min_lot=0.01, lot_step=0.01, time_stop_bars=1)
    # wanted 1/20 = 0.05; 5x cap = 500/43,500 = 0.01149 -> floored to 0.01, accepted
    t = one(run_backtest(df, sig, cfg))
    assert t.qty == pytest.approx(0.01, abs=1e-12) and t.risk_usd == pytest.approx(0.2)


def test_missing_stop_is_rejected_for_risk_sizing_only():
    df = bars(SIZE_ROWS)
    sig = make_signals(df, long=at(df, 0))                           # no stop distance at all
    res = run_backtest(df, sig, BTConfig(costs=CostModel(), time_stop_bars=1))
    assert len(res.trades) == 0 and res.rejected.iloc[0].reason == "no_stop"
    t = one(run_backtest(df, sig, BTConfig(costs=CostModel(), sizing="fixed", fixed_qty=1.0, time_stop_bars=1,
                                            max_leverage=None)))
    assert math.isnan(t.r_multiple) and math.isnan(t.stop_init)


def test_compounding_uses_current_equity():
    rows = [(100, 100.5, 99.5, 100), (100, 111, 99, 110), (110, 110.5, 109.5, 110), (110, 121, 109, 120),
            (120, 120.5, 119.5, 120)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0, 2), stop_dist=10.0, tp_dist=10.0)
    res = run_backtest(df, sig, BTConfig(costs=CostModel(), max_leverage=None))
    a, b = res.trades.iloc[0], res.trades.iloc[1]
    # trade 1: risk 100 over 10 -> 10 BTC, +10 -> +100. Trade 2 risks 1% of 10,100 = 101
    assert a.qty == pytest.approx(10.0) and a.pnl == pytest.approx(100.0)
    assert b.equity_before == pytest.approx(10100.0) and b.qty == pytest.approx(10.1)
    assert b.pnl == pytest.approx(101.0) and res.equity.iloc[-1] == pytest.approx(10201.0)
    flat_size = run_backtest(df, sig, BTConfig(costs=CostModel(), max_leverage=None, compounding=False))
    assert flat_size.trades.iloc[1].qty == pytest.approx(10.0)


# =========================================================================== one position at a time

def test_signals_while_in_position_are_ignored_and_exit_bar_signal_is_taken():
    rows = [
        (100, 100.5, 99.5, 100),   # 0 long signal
        (100, 101, 99, 100),       # 1 entry; another long signal here is ignored
        (100, 100.5, 94, 95),      # 2 stop 95 hit; a signal on this bar is accepted (flat at its close)
        (96, 97, 95.5, 96),        # 3 entry of the second trade at 96
        (96, 96.5, 95.5, 96),      # 4
        (96, 96.5, 95.5, 96),      # 5
    ]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0, 1, 2), stop_dist=5.0)
    res = run_backtest(df, sig, BTConfig(**FREE, time_stop_bars=2))
    assert len(res.trades) == 2
    assert list(res.trades.signal_idx) == [0, 2] and list(res.trades.entry_idx) == [1, 3]
    assert res.meta["n_signals_skipped"] == 1


def test_signal_on_time_stop_decision_bar_is_not_taken_but_next_bar_is():
    df = bars(flat(100, 9))
    # trade 1: signal 0, entry 1, time stop decided at the close of bar 2, exit at the open of bar 3.
    # Signal on bar 2 arrives while still in the position -> ignored. Signal on bar 3 -> taken.
    sig = make_signals(df, long=at(df, 0, 2, 3), stop_dist=5.0)
    res = run_backtest(df, sig, BTConfig(**FREE, time_stop_bars=2))
    assert list(res.trades.signal_idx) == [0, 3]
    assert list(res.trades.exit_idx) == [3, 6]
    # with a close-fill time stop the position ends AT the close of bar 2: its signal is still not taken
    res = run_backtest(df, make_signals(df, long=at(df, 0, 2, 3), stop_dist=5.0),
                       BTConfig(**FREE, time_stop_bars=2, time_stop_fill="close"))
    assert list(res.trades.signal_idx) == [0, 3] and list(res.trades.exit_idx) == [2, 5]


def test_long_wins_when_both_sides_signal_and_side_filters():
    df = bars(flat(100, 5))
    sig = make_signals(df, long=at(df, 0), short=at(df, 0), stop_dist=5.0)
    assert one(run_backtest(df, sig, BTConfig(**FREE, time_stop_bars=1))).side == "long"
    assert one(run_backtest(df, sig, BTConfig(**FREE, time_stop_bars=1, allow_long=False))).side == "short"
    assert len(run_backtest(df, sig, BTConfig(**FREE, allow_long=False, allow_short=False)).trades) == 0


# =========================================================================== exit signals / opposite

def test_custom_exit_signal_fills_at_next_open_or_close():
    rows = [(100, 100.5, 99.5, 100), (100, 102, 99.5, 101), (101, 103, 100.5, 102), (104, 105, 103, 104),
            (104, 104.5, 103.5, 104)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), stop_dist=50.0, exit_long=at(df, 2))
    t = one(run_backtest(df, sig, BTConfig(**FREE)))
    assert t.exit_reason == "signal" and t.exit_idx == 3 and t.exit_price == 104.0 and t.pnl == pytest.approx(4.0)
    t = one(run_backtest(df, sig, BTConfig(fill="close", **FREE)))
    assert t.entry_price == 100.0 and t.exit_idx == 2 and t.exit_price == 102.0


def test_opposite_signal_ignore_close_reverse():
    rows = [(100, 100.5, 99.5, 100), (100, 102, 99.5, 101), (101, 103, 100.5, 102), (104, 105, 103, 104),
            (104, 104.5, 97, 98), (98, 98.5, 97.5, 98), (98, 98.5, 97.5, 98)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), short=at(df, 2), stop_dist=50.0)
    ignore = run_backtest(df, sig, BTConfig(**FREE, on_opposite="ignore"))
    assert len(ignore.trades) == 1 and ignore.trades.iloc[0].exit_reason == "end"
    close = run_backtest(df, sig, BTConfig(**FREE, on_opposite="close"))
    t = one(close)
    assert t.exit_reason == "opposite" and t.exit_idx == 3 and t.exit_price == 104.0
    rev = run_backtest(df, sig, BTConfig(**FREE, on_opposite="reverse"))
    assert len(rev.trades) == 2
    a, b = rev.trades.iloc[0], rev.trades.iloc[1]
    assert a.side == "long" and a.exit_reason == "opposite" and a.pnl == pytest.approx(4.0)
    # the short is opened by the same signal bar, at the same open as the long's exit
    assert b.side == "short" and b.signal_idx == 2 and b.entry_idx == 3 and b.entry_price == 104.0
    assert b.exit_reason == "end" and b.pnl == pytest.approx(104.0 - 98.0)
    assert b.equity_before == pytest.approx(10004.0)
    assert rev.equity.iloc[-1] == pytest.approx(10010.0)


def test_reverse_sizes_from_equity_known_at_the_signal_close():
    rows = [(100, 100.5, 99.5, 100), (100, 102, 99.5, 101), (101, 103, 100.5, 102), (104, 105, 103, 104),
            (104, 104.5, 103.5, 104), (104, 104.5, 103.5, 104)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), short=at(df, 2), stop_dist=10.0)
    res = run_backtest(df, sig, BTConfig(costs=CostModel(), max_leverage=None, on_opposite="reverse"))
    a, b = res.trades.iloc[0], res.trades.iloc[1]
    # long: 1% of 10,000 over 10 = 10 BTC from 100. At the close of bar 2 (102) equity is 10,020.
    # The short is sized from that (10.02 BTC); the balance it starts from is 10,040 (exit at 104).
    assert a.qty == pytest.approx(10.0) and a.pnl == pytest.approx(40.0)
    assert b.qty == pytest.approx(10.02) and b.equity_before == pytest.approx(10040.0)


# =========================================================================== stop management

def test_breakeven_moves_stop_to_entry_from_the_next_bar():
    rows = [(100, 100.5, 99.5, 100), (100, 106, 99, 105), (105, 105.5, 99.5, 101), (101, 101.5, 100.5, 101)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0, tp_dist=50.0)
    t = one(run_backtest(df, sig, BTConfig(**FREE, breakeven_at_r=1.0)))
    # bar 1 reaches +6 >= 1R (5): the stop goes to the entry 100 and is hit on bar 2
    assert t.exit_reason == "breakeven" and t.exit_price == 100.0 and t.pnl == pytest.approx(0.0)
    # without breakeven the same bars do not touch the original stop 95
    assert one(run_backtest(df, sig, BTConfig(**FREE))).exit_reason == "end"
    t = one(run_backtest(df, sig, BTConfig(**FREE, breakeven_at_r=1.0, breakeven_offset_r=0.2)))
    assert t.exit_price == 101.0                                    # entry + 0.2R


def test_trailing_stop_follows_the_extreme_and_only_tightens():
    rows = [(100, 100.5, 99.5, 100), (100, 106, 99.6, 105), (105, 108, 102, 107), (107, 107.5, 102.5, 103),
            (103, 103.5, 102.5, 103)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0)
    t = one(run_backtest(df, sig, BTConfig(**FREE, trail_r=1.0)))
    # after bar 1: high 106 -> stop 101. after bar 2: high 108 -> stop 103. bar 3 low 102.5 -> out at 103
    assert t.exit_reason == "trail" and t.exit_idx == 3 and t.exit_price == 103.0 and t.pnl == pytest.approx(3.0)
    # per-bar trailing distance from the signals overrides trail_r
    sig2 = make_signals(df, long=at(df, 0), stop_dist=5.0, trail_dist=2.0)
    t2 = one(run_backtest(df, sig2, BTConfig(**FREE)))
    # after bar 1: 106-2 = 104 -> bar 2 (open 105, low 102) is stopped at 104
    assert t2.exit_idx == 2 and t2.exit_price == 104.0
    # activation threshold: trailing starts only after +1.5R = 7.5 (high 108 on bar 2)
    t3 = one(run_backtest(df, sig, BTConfig(**FREE, trail_r=1.0, trail_activate_r=1.5)))
    assert t3.exit_idx == 3 and t3.exit_price == 103.0


def test_trailing_on_close_reference_short():
    rows = [(100, 100.5, 99.5, 100), (100, 100.4, 94, 95), (95, 98.5, 94.5, 98), (98, 98.5, 97.5, 98)]
    df = bars(rows)
    sig = make_signals(df, short=at(df, 0), stop_dist=5.0)
    t = one(run_backtest(df, sig, BTConfig(**FREE, trail_r=0.6, trail_ref="close")))
    # short from 100, stop 105. close of bar 1 = 95 -> stop 95 + 3 = 98. bar 2 high 98.5 -> out at 98
    assert t.exit_reason == "trail" and t.exit_price == 98.0 and t.pnl == pytest.approx(2.0)


def test_position_hook_can_move_the_stop_and_force_an_exit():
    rows = [(100, 100.5, 99.5, 100), (100, 103, 99.5, 102), (102, 104, 101.5, 103), (103, 103.5, 100.5, 101),
            (101, 101.5, 100.5, 101)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0)
    seen = []

    def hook(pos):
        seen.append((pos.i, pos.bars_held, pos.stop, pos.close, pos.high_since))
        if pos.bars_held == 1:
            pos.stop = 101.0

    t = one(run_backtest(df, sig, BTConfig(**FREE, position_hook=hook)))
    assert seen[0] == (1, 1, 95.0, 102.0, 103.0)
    # the new stop 101 acts from bar 2 (low 101.5: safe) and is hit on bar 3 (low 100.5)
    assert t.exit_idx == 3 and t.exit_price == 101.0 and t.pnl == pytest.approx(1.0)

    def bail(pos):
        pos.exit_now = pos.bars_held == 2

    t = one(run_backtest(df, sig, BTConfig(**FREE, position_hook=bail)))
    assert t.exit_reason == "signal" and t.exit_idx == 3 and t.exit_price == 103.0


# =========================================================================== MAE / MFE, end of data

def test_mae_mfe_in_r():
    rows = [(100, 100.5, 99.5, 100), (100, 103, 98, 102), (102, 104, 101, 103), (104, 111, 103, 110),
            (110, 110.5, 109.5, 110)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), stop_dist=5.0, tp_dist=10.0)
    t = one(run_backtest(df, sig, BTConfig(**FREE)))
    assert t.exit_price == 110.0
    assert t.mae_r == pytest.approx((100 - 98) / 5)                 # 0.4
    assert t.mfe_r == pytest.approx((110 - 100) / 5)                # 2.0: the fill itself on the exit bar
    assert t.r_gross == pytest.approx(2.0) and t.bars_held == 2


def test_close_at_end_true_and_false():
    df = bars([(100, 100.5, 99.5, 100), (100, 101, 99, 100), (100, 103, 99.5, 102)])
    sig = make_signals(df, long=at(df, 0), stop_dist=50.0)
    res = run_backtest(df, sig, BTConfig(**FREE))
    t = one(res)
    assert t.exit_reason == "end" and t.exit_price == 102.0 and t.exit_idx == 2 and t.pnl == pytest.approx(2.0)
    assert res.equity.iloc[-1] == pytest.approx(10002.0)
    res = run_backtest(df, sig, BTConfig(**FREE, close_at_end=False))
    assert len(res.trades) == 0 and res.meta["open_trade_at_end"]
    assert res.equity.iloc[-1] == pytest.approx(10002.0)            # still marked to market
    assert res.metrics["net_profit"] == 0.0


def test_forced_close_at_end_pays_costs():
    df = bars([(50000, 50010, 49990, 50000)] * 3)
    sig = make_signals(df, long=at(df, 0), stop_dist=5000.0)
    t = one(run_backtest(df, sig, BTConfig(costs="exness_base", sizing="fixed", fixed_qty=1.0, max_leverage=None)))
    # 3.75 + 5.00 on entry and 3.75 + 5.00 on the market close at the end
    assert t.exit_reason == "end" and t.pnl == pytest.approx(-17.5, abs=1e-9)


# =========================================================================== equity curve

def test_equity_is_marked_to_market_at_bar_closes():
    rows = [(100, 100.5, 99.5, 100), (101, 104, 100.5, 103), (103, 103.5, 97, 98), (98, 111.5, 97.5, 111),
            (111, 111.5, 110.5, 111)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), stop_dist=10.0, tp_dist=10.0)
    cm = CostModel(commission_pct=0.1)
    res = run_backtest(df, sig, BTConfig(costs=cm, sizing="fixed", fixed_qty=2.0, max_leverage=None))
    t = one(res)
    # entry 101 (commission 2*0.001*101 = 0.202), target 110 on bar 3 (commission 0.22)
    assert t.exit_price == 110.0 and t.pnl == pytest.approx(18.0 - 0.202 - 0.22)
    eq = res.equity.to_numpy()
    assert eq[0] == 10000.0
    assert eq[1] == pytest.approx(10000 + 2 * (103 - 101) - 0.202)   # open trade: entry commission only
    assert eq[2] == pytest.approx(10000 + 2 * (98 - 101) - 0.202)
    assert eq[3] == pytest.approx(10000 + 18 - 0.422) and eq[4] == eq[3]
    assert res.metrics["final_equity"] == pytest.approx(10000 + t.pnl)
    # equity path 10,000 -> 10,003.798 -> 9,993.798 -> 10,017.578: the fall from the peak is 10.00
    assert res.metrics["max_drawdown_usd"] == pytest.approx(10.0)


def test_final_equity_equals_initial_plus_sum_of_pnl():
    rng = np.random.default_rng(7)
    df = _random_walk(rng, 400)
    sig = _random_signals(rng, df)
    for cfg in (BTConfig(time_stop_bars=10), BTConfig(costs="stress3x", time_stop_bars=5, intrabar="tv"),
                BTConfig(fill="close", on_opposite="reverse", time_stop_bars=7)):
        res = run_backtest(df, sig, cfg)
        assert len(res.trades) > 5
        assert res.equity.iloc[-1] == pytest.approx(cfg.initial_capital + res.trades.pnl.sum(), rel=1e-12)
        tr = res.trades
        np.testing.assert_allclose(tr.pnl, tr.pnl_gross - tr.cost_spread - tr.cost_slippage - tr.commission - tr.funding,
                                   rtol=0, atol=1e-9)
        np.testing.assert_allclose(tr.equity_after.to_numpy()[:-1], tr.equity_before.to_numpy()[1:], rtol=0, atol=1e-9)
        assert (tr.entry_idx.to_numpy()[1:] >= tr.exit_idx.to_numpy()[:-1]).all()      # never two positions


# =========================================================================== no lookahead (property)

def _random_walk(rng, n, start="2023-01-01", freq="1h", p0=30000.0, vol=0.004):
    close = p0 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    open_ = np.concatenate(([p0], close[:-1])) * (1 + rng.normal(0, vol / 10, n))   # small gaps
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.uniform(1, 10, n)}, index=idx)


def _random_signals(rng, df, p=0.08):
    n = len(df)
    dist = df["close"].to_numpy() * rng.uniform(0.003, 0.01, n)
    return make_signals(df, long=rng.random(n) < p, short=rng.random(n) < p, stop_dist=dist,
                        tp_dist=dist * rng.uniform(0.8, 2.5, n), exit_long=rng.random(n) < 0.02,
                        exit_short=rng.random(n) < 0.02, trail_dist=dist * 1.5)


def _cut(sig, k):
    return Signals(*(None if v is None else v[:k] for v in (
        sig.long, sig.short, sig.stop_dist_long, sig.stop_dist_short, sig.tp_dist_long, sig.tp_dist_short,
        sig.exit_long, sig.exit_short, sig.trail_dist)))


LOOKAHEAD_CONFIGS = [
    BTConfig(time_stop_bars=12),
    BTConfig.tv_phase2(as_run=False, time_stop_bars=9),
    BTConfig.tv_phase2(time_stop_bars=30, risk_pct=0.3),
    BTConfig(fill="close", intrabar="tv", time_stop_bars=6, exit_active_from="next_bar"),
    BTConfig(anchor="fill", intrabar="best", breakeven_at_r=1.0, trail_r=1.5, costs="stress2x"),
    BTConfig(on_opposite="reverse", time_stop_bars=20, time_stop_fill="close", min_lot=0.01, lot_step=0.01),
    BTConfig(on_opposite="close", sizing="fraction", fraction=0.5, costs=CostModel(carry_long_bps_8h=1.0)),
]


@pytest.mark.parametrize("cfg_i", range(len(LOOKAHEAD_CONFIGS)))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_truncating_the_future_never_changes_past_trades(cfg_i, seed):
    cfg = LOOKAHEAD_CONFIGS[cfg_i]
    rng = np.random.default_rng(seed)
    df = _random_walk(rng, 500)
    sig = _random_signals(rng, df)
    full = run_backtest(df, sig, cfg)
    assert len(full.trades) >= 10
    for k in rng.integers(30, 499, size=12):
        k = int(k)
        part = run_backtest(df.iloc[:k], _cut(sig, k), cfg)
        done = part.trades[part.trades.exit_reason != "end"].reset_index(drop=True)
        ref = full.trades.iloc[:len(done)].reset_index(drop=True)
        pd.testing.assert_frame_equal(done, ref, check_exact=False, rtol=1e-12, atol=1e-9)
        # trades of the full run that were finished before the cut must all be there
        finished_before = int((full.trades.exit_idx < k - 1).sum())
        assert len(done) >= finished_before
        # the equity path before the last bar of the truncated run is identical
        np.testing.assert_allclose(part.equity.to_numpy()[:k - 1], full.equity.to_numpy()[:k - 1], rtol=1e-12)
        # rejected signals of the past are identical too
        rej = full.rejected[full.rejected.signal_idx < k - 1].reset_index(drop=True)
        pd.testing.assert_frame_equal(part.rejected[part.rejected.signal_idx < k - 1].reset_index(drop=True), rej)


def test_trade_path_does_not_depend_on_bars_after_its_exit():
    rng = np.random.default_rng(11)
    df = _random_walk(rng, 300)
    sig = _random_signals(rng, df)
    cfg = BTConfig(time_stop_bars=15)
    P = prepare(df, sig, cfg)
    s = int(np.flatnonzero(sig.long)[3])
    tp = simulate_trade(P, s, 1)
    k = tp.exit_idx + 1
    P2 = prepare(df.iloc[:k], _cut(sig, k), cfg)
    tp2 = simulate_trade(P2, s, 1)
    assert (tp2.exit_idx, tp2.exit_price, tp2.reason, tp2.bars_held) == (tp.exit_idx, tp.exit_price, tp.reason, tp.bars_held)


def test_verify_no_lookahead_accepts_causal_and_catches_peeking():
    from btcpro.quant import ta
    rng = np.random.default_rng(5)
    df = _random_walk(rng, 600)

    def causal(d):
        atr = ta.atr(d, 14)
        fast = ta.ema(d["close"], 5)
        return make_signals(d, long=ta.crossover(d["close"], fast), short=ta.crossunder(d["close"], fast),
                            stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    report = verify_no_lookahead(df, causal, BTConfig(time_stop_bars=24))
    assert report["trades_compared"] > 0 and report["full_trades"] > 10

    def peeking(d):
        atr = ta.atr(d, 14)
        tomorrow_up = d["close"].shift(-1) > d["close"]              # uses the NEXT bar
        return make_signals(d, long=tomorrow_up, stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    with pytest.raises(AssertionError, match="lookahead"):
        verify_no_lookahead(df, peeking, BTConfig(time_stop_bars=24))

    def normalised_on_whole_sample(d):                               # a subtler leak: full-sample statistic
        z = (d["close"] - d["close"].mean()) / d["close"].std()
        return make_signals(d, long=z < -1.0, stop_dist=0.01 * d["close"], tp_dist=0.02 * d["close"])

    with pytest.raises(AssertionError, match="lookahead"):
        verify_no_lookahead(df, normalised_on_whole_sample, BTConfig(time_stop_bars=24))
    with pytest.raises(TypeError):
        verify_no_lookahead(df, causal(df))


def _sparse_leaks():
    """Three leaks that touch only the last rows before a cut, on a few percent of the bars."""
    from btcpro.quant import ta

    def peek_one_bar(d):                                             # CREATES signals from the next close
        atr = ta.atr(d, 14)
        return make_signals(d, long=d["close"].shift(-1) > d["close"] * 1.006, stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    def htf_open_time_ffill(d):                                      # 4h close visible up to 3 hours early
        atr = ta.atr(d, 14)
        h4 = d["close"].resample("4h", label="left", closed="left").last()
        return make_signals(d, long=h4.reindex(d.index, method="ffill") > d["close"] * 1.008,
                            stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    def suppress_on_next_bar(d):                                     # only REMOVES causal signals
        atr = ta.atr(d, 14)
        go = ta.crossover(d["close"], ta.ema(d["close"], 20)) & ~(d["close"].shift(-1) < d["close"])
        return make_signals(d, long=go, stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    def stop_from_the_next_bar(d):                                   # causal entries, leaked distance
        atr = ta.atr(d, 14)
        return make_signals(d, long=ta.crossover(d["close"], ta.ema(d["close"], 20)),
                            stop_dist=1.5 * atr.shift(-1), tp_dist=3.0 * atr)

    return peek_one_bar, htf_open_time_ffill, suppress_on_next_bar, stop_from_the_next_bar


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_verify_no_lookahead_catches_sparse_leaks_that_a_few_cuts_miss(seed):
    """Regression for the post-review fix: with 4 evenly spaced cuts (the gate before the fix,
    reproduced here by switching layers 1 and 2 off) a sparse leak passes; the default gate must
    catch every one of them on every series."""
    df = _random_walk(np.random.default_rng(seed), 3000, start="2022-01-01")
    cfg = BTConfig(time_stop_bars=48)
    passed_by_four_cuts = 0
    for leak in _sparse_leaks():
        with pytest.raises(AssertionError, match="lookahead"):
            verify_no_lookahead(df, leak, cfg)
        with pytest.raises(AssertionError, match="lookahead"):
            verify_no_lookahead(df, leak, cfg, seed=seed + 100)       # not an accident of one seed
        try:
            verify_no_lookahead(df, leak, cfg, n_signal_cuts=0, n_random_cuts=0)
            passed_by_four_cuts += 1
        except AssertionError:
            pass
    assert passed_by_four_cuts >= 1, "the four-cut layer alone was expected to miss at least one sparse leak"


def test_verify_no_lookahead_layers_and_report():
    from btcpro.quant import ta
    df = _random_walk(np.random.default_rng(8), 1500)

    def causal(d):
        atr = ta.atr(d, 14)
        fast = ta.ema(d["close"], 5)
        return make_signals(d, long=ta.crossover(d["close"], fast), short=ta.crossunder(d["close"], fast),
                            stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    cfg = BTConfig(time_stop_bars=24)
    rep = verify_no_lookahead(df, causal, cfg)
    assert rep["event_bars"] > 200 and rep["signal_cuts"] == 200          # sample of the event bars
    assert rep["random_cuts"] == 300                                       # max(300, 3 / event rate)
    assert rep["signal_checks"] >= 450 and len(rep["cuts"]) == 4
    assert rep["min_share_detected_95"] == pytest.approx(1 - 0.05 ** (1 / 300))
    # None = every event bar; a number >= the pool = every cut (exhaustive)
    rep_all = verify_no_lookahead(df, causal, cfg, n_signal_cuts=None, n_random_cuts=len(df))
    assert rep_all["signal_cuts"] == rep_all["event_bars"]
    assert rep_all["random_cuts"] == len(df) - len(df) // 20
    # few events -> more random cuts, so a peek that suppresses signals is still found
    def rare(d):
        c = causal(d)
        keep = np.zeros(len(d), dtype=bool)
        keep[::25] = True
        return make_signals(d, long=c.long & keep, stop_dist=c.stop_dist_long, tp_dist=c.tp_dist_long)
    rep_rare = verify_no_lookahead(df, rare, cfg)
    assert rep_rare["random_cuts"] == max(300, math.ceil(3 * len(df) / rep_rare["event_bars"])) > 300
    # same seed -> same cuts (deterministic gate)
    assert verify_no_lookahead(df, causal, cfg, seed=3) == verify_no_lookahead(df, causal, cfg, seed=3)


# =========================================================================== post-review fixes

def test_leverage_cap_uses_the_realised_balance_when_compounding_is_off():
    """compounding=False fixes the RISK base at the initial capital; the leverage cap is a margin
    rule and must follow the real balance. Capital 10,000, cap 5x: trade 1 = 500 units at 100,
    stopped through a gap at 90 (-5,000). Trade 2 at 90 may carry 5 x 5,000 = 25,000, not 50,000."""
    df = bars([(100, 100.2, 99.95, 100), (100, 100.2, 99.95, 100), (90, 90.2, 89.8, 90),
               (90, 90.2, 89.95, 90), (90, 90.2, 89.95, 90.1), (90.1, 90.3, 89.95, 90.2), (90.2, 90.4, 90.0, 90.3)])
    sig = make_signals(df, long=at(df, 0, 3), stop_dist=0.1, tp_dist=50.0)
    for compounding in (False, True):
        cfg = BTConfig(initial_capital=10_000.0, costs=CostModel(), risk_pct=1.0, max_leverage=5.0,
                       on_leverage_cap="cap", compounding=compounding, anchor="fill",
                       exit_active_from="entry_bar", intrabar="worst")
        t = run_backtest(df, sig, cfg).trades
        assert len(t) == 2 and t["equity_before"].iloc[1] == pytest.approx(5_000.0)
        lev = (t["qty"] * t["entry_price"] / t["equity_before"]).to_numpy()
        assert lev == pytest.approx([5.0, 5.0]), (compounding, lev)
    # while the balance is above the initial capital the risk base stays fixed and the cap does not bind
    df2 = bars([(100, 100.5, 99.5, 100)] + [(100, 100.5, 99.5, 100)] * 2)
    free = BTConfig(initial_capital=10_000.0, costs=CostModel(), risk_pct=1.0, max_leverage=5.0, compounding=False)
    q = one(run_backtest(df2, make_signals(df2, long=at(df2, 0), stop_dist=1.0), free)).qty
    assert q == pytest.approx(100.0)                                 # 1 % of 10,000 / 1.0, far below the cap


def test_trades_that_span_missing_bars_are_flagged():
    """A venue outage is an absent row. The engine keeps counting existing bars (documented), so a
    trade can be held longer in clock time than time_stop_bars says; ``missing_bars`` makes that
    visible per trade and ``meta["n_trades_across_gaps"]`` in total."""
    df = bars(flat(100.0, 12))
    holed = df.drop(df.index[[4, 5, 6]])                              # three hourly bars absent
    sig = make_signals(holed, long=at(holed, 1, 6), stop_dist=50.0)
    cfg = BTConfig(time_stop_bars=3, **FREE)
    res = run_backtest(holed, sig, cfg)
    t = res.trades
    assert list(t["missing_bars"]) == [3, 0]
    assert res.meta["n_trades_across_gaps"] == 1
    # the first trade: signal 01:00, exit bar 08:00 = 7 hours for 4 bar steps (3 bars held)
    assert t["bars_held"].iloc[0] == 3
    assert (t["exit_time"].iloc[0] - t["signal_time"].iloc[0]) == pd.Timedelta(hours=7)
    # a complete index never flags anything
    full = run_backtest(df, make_signals(df, long=at(df, 1, 6), stop_dist=50.0), cfg)
    assert (full.trades["missing_bars"] == 0).all() and full.meta["n_trades_across_gaps"] == 0


# =========================================================================== Pine mirror preset

def test_tv_phase2_preset_mirrors_the_pine_script():
    cfg = BTConfig.tv_phase2()
    assert cfg.costs.name == "tv_phase2" and cfg.costs.commission_pct == 0.03
    assert (cfg.fill, cfg.anchor, cfg.intrabar, cfg.exit_active_from) == ("next_open", "signal_close", "tv", "next_bar")
    assert (cfg.risk_pct, cfg.time_stop_bars, cfg.initial_capital) == (1.0, 48, 10000.0)
    assert not cfg.close_at_end
    # as run by TradingView: default margin 100% -> orders above 1x equity are not filled
    assert (cfg.max_leverage, cfg.on_leverage_cap, cfg.leverage_price) == (1.0, "reject", "fill")
    intended = BTConfig.tv_phase2(as_run=False)
    assert (intended.max_leverage, intended.on_leverage_cap, intended.leverage_price) == (5.0, "cap", "signal_close")
    research = BTConfig.research("stress2x", time_stop_bars=48)
    assert (research.intrabar, research.exit_active_from, research.costs.name) == ("worst", "entry_bar", "stress2x")
    d = cfg.to_dict()
    assert d["costs"]["commission_pct"] == 0.03 and d["position_hook"] is None and d["max_leverage"] == 1.0


TV_ROWS = [(60000, 60050, 59950, 60000), (60020, 60100, 59000, 59900), (59900, 61500, 59850, 61450),
           (61450, 61460, 61440, 61450)]


def test_tv_phase2_sizing_formula_and_unprotected_entry_bar():
    # Pine: qty = equity*1%/d ; stop = close - d ; target = close + 2d ; commission 0.03% per side
    df = bars(TV_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=700.0, tp_dist=1400.0)
    t = one(run_backtest(df, sig, BTConfig.tv_phase2()))
    assert t.qty == pytest.approx(10000 * 0.01 / 700)                  # 0.142857 BTC = 0.857x equity: filled
    # bar 1 (the entry bar) trades down to 59,000 < stop 59,300 but the exit order is not live yet
    assert t.exit_idx == 2 and t.exit_price == 61400.0 and t.exit_reason == "target"
    gross = t.qty * (61400 - 60020)
    assert t.pnl == pytest.approx(gross - 0.0003 * t.qty * (60020 + 61400))


def test_tv_phase2_as_run_drops_orders_above_one_times_equity():
    # stop 600 -> qty 0.16667 BTC -> 10,003 USD at the fill 60,020 > equity 10,000: TradingView does not fill it
    df = bars(TV_ROWS)
    sig = make_signals(df, long=at(df, 0), stop_dist=600.0, tp_dist=1200.0)
    res = run_backtest(df, sig, BTConfig.tv_phase2())
    assert len(res.trades) == 0 and res.rejected.iloc[0].reason == "leverage_cap"
    # the script's intention (5x cap) takes the trade
    t = one(run_backtest(df, sig, BTConfig.tv_phase2(as_run=False)))
    assert t.qty == pytest.approx(min(10000 * 0.01 / 600, 10000 * 5 / 60000))


def test_leverage_price_fill_checks_the_notional_at_the_fill():
    # equity 10,000; qty 0.166 BTC: 9,960 USD at the signal close 60,000 but 10,043 at the open 60,500
    rows = [(60000, 60050, 59950, 60000), (60500, 60600, 60400, 60500), (60500, 60600, 60400, 60500),
            (60500, 60600, 60400, 60500)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0), stop_dist=100 / 0.166)
    base = dict(costs=CostModel(), max_leverage=1.0, on_leverage_cap="reject", time_stop_bars=1)
    assert len(run_backtest(df, sig, BTConfig(leverage_price="signal_close", **base)).trades) == 1
    res = run_backtest(df, sig, BTConfig(leverage_price="fill", **base))
    assert len(res.trades) == 0 and res.rejected.iloc[0].reason == "leverage_cap"
    capped = one(run_backtest(df, sig, BTConfig(costs=CostModel(), max_leverage=1.0, leverage_price="fill",
                                                 time_stop_bars=1)))
    assert capped.qty == pytest.approx(10000 / 60500) and capped.notional == pytest.approx(10000.0)


# =========================================================================== inputs

def test_signal_inputs_frame_dict_callable_object():
    df = bars(flat(100, 6))
    frame = pd.DataFrame({"long": at(df, 0), "stop_dist": 5.0}, index=df.index)
    a = run_backtest(df, frame, BTConfig(**FREE, time_stop_bars=1))
    b = run_backtest(df, {"long": pd.Series(at(df, 0), index=df.index), "stop_dist": 5.0}, BTConfig(**FREE, time_stop_bars=1))
    c = run_backtest(df, lambda d: {"long": at(d, 0), "stop_dist": 5.0}, BTConfig(**FREE, time_stop_bars=1))

    class Strat:
        def generate_signals(self, d):
            return make_signals(d, long=at(d, 0), stop_dist=5.0)

    d_ = run_backtest(df, Strat(), BTConfig(**FREE, time_stop_bars=1))
    for r in (a, b, c, d_):
        assert len(r.trades) == 1 and r.trades.iloc[0].entry_idx == 1
    s = as_signals(frame, df)
    assert s.long.dtype == bool and s.stop_dist_short[0] == 5.0 and np.isnan(s.tp_dist_long).all()


def test_bad_inputs_are_refused():
    df = bars(flat(100, 5))
    with pytest.raises(ValueError, match="unknown signal columns"):
        run_backtest(df, {"lng": at(df, 0)})
    with pytest.raises(ValueError):
        run_backtest(df, {"long": np.zeros(3, dtype=bool)})
    with pytest.raises(ValueError, match="index"):
        run_backtest(df, pd.DataFrame({"long": at(df, 0)}, index=df.index + pd.Timedelta(hours=1)))
    bad = df.copy()
    bad.iloc[2, bad.columns.get_loc("high")] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        run_backtest(bad, {"long": at(df, 0)})
    with pytest.raises(ValueError, match="increasing"):
        run_backtest(df.iloc[::-1], {"long": at(df, 0)})
    broken = df.copy()
    broken.iloc[1, broken.columns.get_loc("low")] = 101.0            # low above open/close
    with pytest.raises(ValueError, match="violate"):
        run_backtest(broken, {"long": at(df, 0)})
    for kw in (dict(fill="open"), dict(intrabar="random"), dict(exit_active_from="now"), dict(anchor="mid"),
               dict(sizing="kelly"), dict(time_stop_bars=0), dict(initial_capital=0), dict(on_opposite="flip")):
        with pytest.raises(ValueError):
            BTConfig(**kw)
    with pytest.raises(ValueError):
        CostModel(spread_combine="avg")
    with pytest.raises(ValueError):
        CostModel(slippage_bps=-1)


def test_inputs_are_not_modified_and_plain_integer_index_works():
    rng = np.random.default_rng(13)
    df = _random_walk(rng, 200)
    sig = _random_signals(rng, df)
    df_copy = df.copy(deep=True)
    snapshot = {k: (None if v is None else v.copy()) for k, v in vars(sig).items()}
    a = run_backtest(df, sig, BTConfig(time_stop_bars=8, trail_r=1.0, allow_short=False))
    pd.testing.assert_frame_equal(df, df_copy)
    for k, v in snapshot.items():
        assert v is None or np.array_equal(getattr(sig, k), v, equal_nan=True)
    assert (a.trades.side == "long").all()
    # bars without timestamps: same trades, no calendar tables, no Sharpe
    plain = df.reset_index(drop=True)
    b = run_backtest(plain, sig, BTConfig(time_stop_bars=8, trail_r=1.0, allow_short=False))
    np.testing.assert_allclose(b.trades.pnl.to_numpy(), a.trades.pnl.to_numpy())
    assert b.metrics["per_year"] == {} and math.isnan(b.metrics["sharpe"])
    with pytest.raises(ValueError, match="DatetimeIndex"):
        run_backtest(plain, sig, BTConfig(costs=CostModel(carry_long_bps_8h=1.0)))


def test_no_signals_gives_flat_equity_and_empty_tables():
    df = bars(flat(100, 5))
    res = run_backtest(df, make_signals(df))
    assert len(res.trades) == 0 and len(res.rejected) == 0
    assert (res.equity == 10000.0).all()
    m = res.metrics
    assert m["n_trades"] == 0 and m["net_profit"] == 0.0 and math.isnan(m["profit_factor"])
    assert m["max_drawdown_usd"] == 0.0 and m["exposure_pct"] == 0.0
    assert isinstance(res.summary(), str)


# =========================================================================== metrics on known inputs

def test_trade_stats_known_values():
    s = M.trade_stats([100.0, -50.0, 200.0, -50.0, 0.0], [1.0, -0.5, 2.0, -0.5, 0.0])
    assert s["n_trades"] == 5 and s["net_profit"] == 200.0
    assert s["gross_profit"] == 300.0 and s["gross_loss"] == 100.0 and s["profit_factor"] == 3.0
    assert s["win_rate"] == pytest.approx(40.0)                      # 2 of 5; the zero trade is not a win
    assert s["expectancy_usd"] == pytest.approx(40.0) and s["expectancy_r"] == pytest.approx(0.4)
    assert s["avg_win"] == 150.0 and s["avg_loss"] == -50.0 and s["payoff_ratio"] == 3.0
    assert s["net_r"] == pytest.approx(2.0)
    assert M.trade_stats([10.0, 5.0])["profit_factor"] == math.inf
    assert math.isnan(M.trade_stats([])["profit_factor"])
    assert M.trade_stats([-1.0])["profit_factor"] == 0.0


def test_drawdown_known_curve():
    usd, pct = M.drawdown([100, 120, 90, 110, 130, 104], initial_capital=100)
    assert usd == pytest.approx(30.0) and pct == pytest.approx(25.0)            # 120 -> 90
    usd, pct = M.drawdown([90, 95], initial_capital=100)                         # the start is a peak
    assert usd == pytest.approx(10.0) and pct == pytest.approx(10.0)
    # USD and % maxima may come from different episodes
    usd, pct = M.drawdown([100, 50, 1000, 800])
    assert usd == pytest.approx(200.0) and pct == pytest.approx(50.0)


def test_sharpe_sortino_from_daily_equity_known_curve():
    # four UTC days, two bars each; the last bar of each day: 10,100 / 9,999 / 10,498.95 / 10,498.95
    idx = pd.date_range("2024-03-01", periods=8, freq="12h", tz="UTC")
    eq = pd.Series([10050, 10100, 10000, 9999, 10200, 10498.95, 10498.95, 10498.95], index=idx, dtype="float64")
    r = M.daily_returns(eq, initial_capital=10000)
    np.testing.assert_allclose(r.to_numpy(), [0.01, -0.01, 0.05, 0.0], atol=1e-12)
    sharpe, sortino = M.sharpe_sortino(r)
    mean = 0.0125
    sd = math.sqrt((0.0025 ** 2 + 0.0225 ** 2 + 0.0375 ** 2 + 0.0125 ** 2) / 3)   # ddof = 1
    assert sharpe == pytest.approx(mean / sd * math.sqrt(365))
    assert sortino == pytest.approx(mean / math.sqrt(0.01 ** 2 / 4) * math.sqrt(365))   # 47.76
    assert sharpe == pytest.approx(9.0805, abs=1e-3)
    # a gap day carries the previous equity (return 0)
    gap = pd.Series([100.0, 110.0], index=pd.to_datetime(["2024-01-01", "2024-01-03"], utc=True))
    np.testing.assert_allclose(M.daily_returns(gap, 100.0).to_numpy(), [0.0, 0.0, 0.1])
    assert all(math.isnan(v) for v in M.sharpe_sortino([0.01]))
    assert math.isnan(M.sharpe_sortino([0.01, 0.01, 0.01])[0])                  # zero variance


def _trade_frame():
    t = pd.to_datetime
    return pd.DataFrame({
        "side": ["long", "short", "long", "short"],
        "exit_time": t(["2023-03-01", "2023-11-15", "2024-01-10", "2024-01-20"], utc=True),
        "pnl": [100.0, -40.0, 60.0, -20.0],
        "r_multiple": [1.0, -0.4, 0.6, -0.2],
        "bars_held": [4, 2, 6, 0],
        "exit_reason": ["target", "stop", "time", "stop"],
        "mae_r": [0.2, 1.0, 0.5, 1.0], "mfe_r": [1.0, 0.1, 0.9, 0.0],
        "cost_spread": [1.0, 1.0, 1.0, 1.0], "cost_slippage": [0.5, 0.5, 0.5, 0.5],
        "commission": [0.0, 0.0, 0.0, 0.0], "funding": [0.0, 0.0, 0.25, 0.0],
        "ambiguous": [False, True, False, False], "gap": [False, False, False, True],
    })


def test_compute_metrics_breakdowns():
    trades = _trade_frame()
    idx = pd.date_range("2023-01-01", periods=48, freq="1D", tz="UTC")
    equity = pd.Series(np.linspace(10000, 10100, 48), index=idx)
    m = M.compute_metrics(trades, equity, 10000.0)
    assert m["n_trades"] == 4 and m["net_profit"] == pytest.approx(100.0) and m["return_pct"] == pytest.approx(1.0)
    assert m["profit_factor"] == pytest.approx(160 / 60) and m["win_rate"] == pytest.approx(50.0)
    assert m["expectancy_usd"] == pytest.approx(25.0) and m["expectancy_r"] == pytest.approx(0.25)
    assert m["avg_win"] == pytest.approx(80.0) and m["avg_loss"] == pytest.approx(-30.0)
    assert m["payoff_ratio"] == pytest.approx(80 / 30)
    assert m["avg_bars_held"] == pytest.approx(3.0) and m["exposure_pct"] == pytest.approx(12 / 48 * 100)
    assert m["long"]["n_trades"] == 2 and m["long"]["net_profit"] == pytest.approx(160.0)
    assert m["short"]["n_trades"] == 2 and m["short"]["net_profit"] == pytest.approx(-60.0)
    assert m["short"]["win_rate"] == 0.0 and m["long"]["expectancy_r"] == pytest.approx(0.8)
    assert m["exit_reasons"]["stop"] == {"trades": 2, "net": pytest.approx(-60.0), "net_r": pytest.approx(-0.6),
                                         "win_rate": 0.0}
    assert m["exit_reasons"]["target"]["net"] == pytest.approx(100.0)
    assert m["per_year"] == {"2023": {"net": pytest.approx(60.0), "trades": 2, "net_r": pytest.approx(0.6)},
                             "2024": {"net": pytest.approx(40.0), "trades": 2, "net_r": pytest.approx(0.4)}}
    assert set(m["per_month"]) == {"2023-03", "2023-11", "2024-01"}
    assert m["per_month"]["2024-01"]["net"] == pytest.approx(40.0)
    assert m["largest_year_profit_share"] == pytest.approx(60.0)
    assert m["costs"] == {"spread": 4.0, "slippage": 2.0, "commission": 0.0, "funding": 0.25}
    assert m["total_costs"] == pytest.approx(6.25)
    assert m["avg_mae_r"] == pytest.approx(0.675) and m["avg_mfe_r"] == pytest.approx(0.5)
    assert m["avg_mae_r_winners"] == pytest.approx(0.35) and m["avg_mae_r_losers"] == pytest.approx(1.0)
    assert m["n_ambiguous"] == 1 and m["n_gap_exits"] == 1 and m["n_rejected"] == 0
    assert m["max_drawdown_usd"] == 0.0
    head = M.headline(m)
    assert set(head) <= set(M.HEADLINE_KEYS) and head["n_trades"] == 4
    assert all(not isinstance(v, dict) for v in head.values())
    text = M.format_summary(m)
    assert "Profit Factor" in text and "ليست دليل ربحية" in text


def test_engine_metrics_on_a_two_trade_run():
    rows = [(100, 100.5, 99.5, 100), (100, 111, 99, 110), (110, 110.5, 109.5, 110), (110, 111, 104, 105),
            (105, 105.5, 104.5, 105), (105, 105.5, 104.5, 105)]
    df = bars(rows)
    sig = make_signals(df, long=at(df, 0, 2), stop_dist=5.0, tp_dist=10.0)
    res = run_backtest(df, sig, BTConfig(**FREE))
    assert list(res.trades.pnl) == [pytest.approx(10.0), pytest.approx(-5.0)]
    m = res.metrics
    assert m["n_trades"] == 2 and m["net_profit"] == pytest.approx(5.0) and m["profit_factor"] == pytest.approx(2.0)
    assert m["win_rate"] == 50.0 and m["expectancy_r"] == pytest.approx(0.5)
    assert m["exit_reasons"]["target"]["trades"] == 1 and m["exit_reasons"]["stop"]["trades"] == 1
    assert m["max_drawdown_usd"] == pytest.approx(5.0)               # 10,010 -> 10,005
    assert m["exposure_pct"] == pytest.approx(0.0)                   # both trades end on their entry bar
    assert res.meta["n_bars"] == 6 and res.meta["buy_hold_return_pct"] == pytest.approx(5.0)


# =========================================================================== speed

def test_half_a_million_bars_run_in_seconds():
    import time
    rng = np.random.default_rng(3)
    df = _random_walk(rng, 525_600, start="2019-01-01", freq="5min", vol=0.0015)
    n = len(df)
    dist = df["close"].to_numpy() * 0.004
    sig = make_signals(df, long=rng.random(n) < 0.02, short=rng.random(n) < 0.02, stop_dist=dist, tp_dist=2 * dist)
    t0 = time.perf_counter()
    res = run_backtest(df, sig, BTConfig(time_stop_bars=48))
    elapsed = time.perf_counter() - t0
    assert len(res.trades) > 5000
    assert elapsed < 10.0, f"5m x 5y took {elapsed:.1f}s"
