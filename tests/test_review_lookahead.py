"""مراجعة مستقلة (عدسة: تسرب المستقبل والتوقيت) - اختبارات تُثبت ما وُجد.

Independent adversarial review, lens = future leakage and timing. Analysis only.

Two kinds of tests live here:

* ``test_DEFECT_*``  demonstrate a CONFIRMED defect. Each one asserts the CORRECT behaviour. They
  were marked ``xfail`` while the defect existed; all five were FIXED in the post-review pass
  (engine.verify_no_lookahead rewritten, data.resample_ohlcv and ta.htf_asof now validate the bar
  length), the markers were removed and the tests are now ordinary regression tests. The
  docstring of each test says what was wrong, where, and what was measured on real data.
* the other tests are guards that PASS today. They pin the properties the review could not
  break (pine signals causal on every signal bar, engine equal to an independent per-bar
  reference, entry at the next open) so that a later change which breaks them is noticed.

Scratch scripts with the full measurements: research/review/lookahead/01..08_*.py.
Nothing here loads the HOLDOUT split. Tests that need data/market are skipped when it is absent.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from btcpro.quant import data, engine, ta
from btcpro.quant import pine_port as pp

ROOT = Path(__file__).resolve().parent.parent
REVIEW = ROOT / "research" / "review" / "lookahead"
HOLDOUT_START = pd.Timestamp("2025-07-01", tz="UTC")
LEAK_SEEDS = (1, 2, 3, 4, 6, 7)


# --------------------------------------------------------------------------- helpers

def _review_module(name: str):
    path = REVIEW / f"{name}.py"
    if not path.exists():
        pytest.skip(f"review script {path.name} not present")
    spec = importlib.util.spec_from_file_location(f"review_lookahead_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic_bars(seed: int, n: int = 3000) -> pd.DataFrame:
    """Hourly random walk, open = previous close (no gaps), deterministic."""
    rng = np.random.default_rng(seed)
    close = 30_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, n)))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0015, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0015, n)))
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": 1.0}, index=idx)


def rich_bars(seed: int, n: int = 5000) -> pd.DataFrame:
    """Hourly bars with slow cycles, small opening gaps and uneven volume, so that all five pine
    modes (including the rare volume-driven mode 3) produce signals."""
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0, 0.006, n) + 0.002 * np.sin(np.arange(n) / 40.0)
    close = 50_000.0 * np.exp(np.cumsum(ret))
    open_ = np.concatenate(([50_000.0], close[:-1])) * (1 + rng.normal(0, 0.0003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, n)))
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.uniform(50, 500, n)}, index=idx).round(2)


def peek_next_close(df: pd.DataFrame):
    """LEAK: long when the NEXT close is 0.6 % above this close (a sparse boolean)."""
    atr = ta.atr(df, 14)
    return engine.make_signals(df, long=(df["close"].shift(-1) > df["close"] * 1.006),
                               stop_dist=1.5 * atr, tp_dist=3.0 * atr)


def htf_ffill_leak(df: pd.DataFrame):
    """LEAK: the classic one. A 4h close labelled by OPEN time, forward-filled onto 1h bars, is
    visible from the first hour of the 4h bar, up to 3 hours before it exists."""
    atr = ta.atr(df, 14)
    h4 = df["close"].resample("4h", label="left", closed="left").last()
    leaked = h4.reindex(df.index, method="ffill")
    return engine.make_signals(df, long=(leaked > df["close"] * 1.008), stop_dist=1.5 * atr, tp_dist=3.0 * atr)


def causal_control(df: pd.DataFrame):
    atr = ta.atr(df, 14)
    e = ta.ema(df["close"], 20)
    return engine.make_signals(df, long=ta.crossover(df["close"], e), short=ta.crossunder(df["close"], e),
                               stop_dist=1.5 * atr, tp_dist=3.0 * atr)


def _cfg() -> engine.BTConfig:
    return engine.BTConfig.research("exness_base", time_stop_bars=48)


def gate_catches(df: pd.DataFrame, strat, **kw) -> bool:
    """True when engine.verify_no_lookahead raises for ``strat``."""
    try:
        engine.verify_no_lookahead(df, strat, _cfg(), **kw)
    except AssertionError:
        return True
    return False


def signal_anchored_leak(df: pd.DataFrame, strat, max_cuts: int = 200) -> int:
    """Number of signal bars s whose signal disappears when the strategy only sees bars <= s."""
    full = engine.as_signals(strat, df)
    bars = np.flatnonzero(full.long | full.short)
    bars = bars[bars < len(df) - 1][:max_cuts]
    gone = 0
    for s in bars:
        part = engine.as_signals(strat, df.iloc[: s + 1])
        gone += int(bool(part.long[s]) != bool(full.long[s]) or bool(part.short[s]) != bool(full.short[s]))
    return gone


@pytest.fixture(scope="module")
def val_1h() -> pd.DataFrame:
    try:
        df = data.load_klines("1h", "val")
    except Exception as exc:                                  # no local market data: skip, never fail
        pytest.skip(f"local Binance data not available: {exc!r}")
    assert df.index[-1] < HOLDOUT_START                       # VAL only, the HOLDOUT stays sealed
    return df


# =========================================================================== confirmed defects

def test_the_leaking_strategies_really_leak_and_look_profitable():
    """Precondition of the two gate defects below (this test PASSES): on every synthetic series
    used there, both strategies lose signals when the future is cut off, and their backtests look
    excellent (profit factor > 2 after Exness-like costs on a driftless random walk)."""
    for seed in LEAK_SEEDS:
        df = synthetic_bars(seed)
        for strat in (peek_next_close, htf_ffill_leak):
            assert signal_anchored_leak(df, strat) > 20, (seed, strat.__name__)
            m = engine.run_backtest(df, strat, _cfg()).metrics
            assert m["n_trades"] >= 40 and m["profit_factor"] > 2.0, (seed, strat.__name__, m["profit_factor"])
        assert signal_anchored_leak(df, causal_control) == 0


def test_DEFECT_gate_passes_a_one_bar_peek():
    """DEFECT (major) in btcpro/quant/engine.py::verify_no_lookahead. FIXED: the gate now cuts right
    after a sample of signal bars and on hundreds of random bars (signals only), then re-runs the
    backtest on a few cuts. The text below describes the gate as it was before the fix.

    A strategy that reads the next close changes only the LAST row of each truncated run, and
    only when that row would have been a signal. With the default 4 cuts and a signal on a few
    percent of bars the gate almost never looks at such a row, so it passes a strategy that
    plainly uses the future. Measured on real VAL 1h bars (research/review/lookahead/02_*.py):
    the strategy below shows PF 3.29 and +6,590 % and the gate passes it with the default cuts,
    with n_cuts=5, and with 226 of 300 random 4-cut sets (75 % false negatives).

    Correct behaviour asserted here: the gate rejects it on every series."""
    caught = [gate_catches(synthetic_bars(seed), peek_next_close) for seed in LEAK_SEEDS]
    assert all(caught), f"verify_no_lookahead caught the one-bar peek on {sum(caught)} of {len(caught)} series"


def test_DEFECT_gate_passes_the_htf_open_time_ffill_leak():
    """DEFECT (major) in btcpro/quant/engine.py::verify_no_lookahead, second face. FIXED (see above).

    Joining a higher timeframe by OPEN time (reindex + ffill) is the most common real-world
    leak. It changes at most the last 3 rows before a cut, so 4 cuts miss it. Measured on real
    VAL 1h bars: PF 6.74, +7,202 %, passed by the default gate, by n_cuts=5 and by 203 of 300
    random 4-cut sets (68 % false negatives).

    Correct behaviour asserted here: the gate rejects it on every series."""
    caught = [gate_catches(synthetic_bars(seed), htf_ffill_leak) for seed in LEAK_SEEDS]
    assert all(caught), f"verify_no_lookahead caught the HTF ffill leak on {sum(caught)} of {len(caught)} series"


def test_DEFECT_gate_passes_leaks_on_real_val_bars(val_1h):
    """DEFECT (major, FIXED), same as above on the real VAL 1h bars with the default cuts and with
    the n_cuts=5 used by research/forensics/06_integrity.py. Skipped without data/market."""
    missed = [(s.__name__, kw) for s in (peek_next_close, htf_ffill_leak) for kw in ({}, {"n_cuts": 5})
              if not gate_catches(val_1h, s, **kw)]
    assert not missed, f"leaking strategies passed by verify_no_lookahead on VAL 1h: {missed}"


def test_many_signal_anchored_cuts_catch_what_the_gate_misses():
    """The reviewer's prototype of the fix (this test PASSES; "the gate" in its name is the old
    4-cut gate): compare SIGNALS only, on many cuts, including the cut right after a sample of
    signal bars. research/review/lookahead/08_*.py::strong_lookahead_check flags both leaks on
    every series and never flags the causal control or the five pine modes. The production gate
    now does the same and more; ``test_fixed_gate_*`` below hold it to that."""
    strong = _review_module("08_footguns_and_stronger_gate").strong_lookahead_check
    for seed in LEAK_SEEDS[:3]:
        df = synthetic_bars(seed)
        assert not strong(df, peek_next_close, seed=seed)["ok"]
        assert not strong(df, htf_ffill_leak, seed=seed)["ok"]
        assert strong(df, causal_control, seed=seed)["ok"]
    df = rich_bars(11, n=4000)
    for mode in (1, 2, 3, 4, 5):
        assert strong(df, pp.strategy(mode), n_signal_cuts=60, n_random_cuts=40, seed=mode)["ok"], mode


def suppress_peek(df: pd.DataFrame):
    """LEAK of the other kind: a causal crossover whose signal is DROPPED when the next close is
    lower. No signal is created by the future, so cutting right after the surviving signals shows
    nothing; only a cut right after a dropped bar does."""
    atr = ta.atr(df, 14)
    e = ta.ema(df["close"], 20)
    go = ta.crossover(df["close"], e) & ~(df["close"].shift(-1) < df["close"])
    return engine.make_signals(df, long=go, stop_dist=1.5 * atr, tp_dist=3.0 * atr)


def stop_from_future(df: pd.DataFrame):
    """LEAK in a distance, not in a boolean: causal entries, stop distance read from the next bar."""
    atr = ta.atr(df, 14)
    e = ta.ema(df["close"], 20)
    return engine.make_signals(df, long=ta.crossover(df["close"], e),
                               stop_dist=1.5 * atr.shift(-1), tp_dist=3.0 * atr)


def test_fixed_gate_catches_every_kind_of_peek_and_never_the_causal_control():
    """Regression test of the fix. On every series the gate must reject a peek that creates
    signals, the HTF open-time join, a peek that only SUPPRESSES signals and a peek in the stop
    distance, with the default arguments and with other seeds, and must accept the causal control.
    (Measured before the fix: the first two passed on 75 % and 68 % of random 4-cut sets.)"""
    for seed in LEAK_SEEDS[:4]:
        df = synthetic_bars(seed)
        for strat in (peek_next_close, htf_ffill_leak, suppress_peek, stop_from_future):
            for gate_seed in (0, 1):
                assert gate_catches(df, strat, seed=gate_seed), (seed, strat.__name__, gate_seed)
        rep = engine.verify_no_lookahead(df, causal_control, _cfg())
        assert rep["signal_checks"] >= 300 and rep["trades_compared"] > 0


def test_fixed_gate_reports_what_it_checked_and_its_blind_spot():
    """The report says how many cuts were made and how rare a leak could be and still be caught
    with 95 % probability, so that "passed" is never read as "proved". A leak through data that
    is not in ``df`` (captured in a closure) is NOT truncated and is still invisible: this is
    stated in the docstring and pinned here so nobody assumes otherwise."""
    df = synthetic_bars(1)
    rep = engine.verify_no_lookahead(df, causal_control, _cfg())
    assert {"event_bars", "signal_cuts", "random_cuts", "signal_checks", "min_share_detected_95"} <= set(rep)
    assert rep["signal_cuts"] > 0 and rep["random_cuts"] >= 300
    assert 0.0 < rep["min_share_detected_95"] < 0.02

    future = df["close"].shift(-1)                              # the whole series, captured outside

    def closure_leak(d: pd.DataFrame):
        atr = ta.atr(d, 14)
        return engine.make_signals(d, long=(future.reindex(d.index) > d["close"] * 1.006),
                                   stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    assert not gate_catches(df, closure_leak), "the gate cannot see data that is not truncated with df"
    assert "outside" in engine.verify_no_lookahead.__doc__ or "closure" in engine.verify_no_lookahead.__doc__


def _minute_bars(first: str, last: str) -> pd.DataFrame:
    idx = pd.date_range(first, last, freq="1min", tz="UTC")
    px = 60_000.0 + np.arange(len(idx), dtype=float)          # rises 1 USD per minute
    return pd.DataFrame({"open": px, "high": px + 0.5, "low": px - 0.5, "close": px + 0.25, "volume": 1.0}, index=idx)


def test_resample_drops_the_partial_bar_when_the_source_step_is_declared():
    """Guard (PASSES): with src_minutes=1 the hour that is still forming is not emitted."""
    m1 = _minute_bars("2024-03-05 08:00", "2024-03-05 10:56")
    out = data.resample_ohlcv(m1, "1h", src_minutes=1)
    assert out.index[-1] == pd.Timestamp("2024-03-05 09:00", tz="UTC")


def test_DEFECT_resample_emits_a_partial_last_bar_when_src_minutes_is_wrong():
    """DEFECT (minor) in btcpro/quant/data.py::resample_ohlcv. FIXED: timestamps that are not on the
    src_minutes grid now raise ValueError. The text below describes the behaviour before the fix.

    The end of the covered range is computed as ``last index + src_minutes`` and src_minutes
    defaults to 5. Called on 1-minute bars without src_minutes=1, a source that ends at 10:56 is
    treated as covering up to 11:01, so the 10:00 bar is emitted although 3 minutes of it do not
    exist yet: a partial bar presented as closed. On real VAL data (04_data_layer.py) its close
    was 66,910.16 against a true hourly close of 66,810.18. data.load_klines passes the right
    value itself; the exposure is any direct caller (live feed, notebook, new timeframe).

    Correct behaviour asserted here: raise ValueError (spacing contradicts src_minutes)."""
    m1 = _minute_bars("2024-03-05 08:00", "2024-03-05 10:56")
    with pytest.raises(ValueError, match="src_minutes"):
        data.resample_ohlcv(m1, "1h")                         # the caller forgot src_minutes=1
    # the opposite mistake (source coarser than declared) cannot leak: it only drops the last bar
    m5 = m1[m1.index.minute % 5 == 0]
    assert data.resample_ohlcv(m5, "1h", src_minutes=1).index[-1] <= data.resample_ohlcv(m5, "1h").index[-1]


def test_htf_asof_is_causal_with_the_right_bar_length():
    """Guard (PASSES): with the true bar length a 4h value appears on the 1h bar whose close
    coincides with the 4h close, never earlier (checked on real bars against raw 5m data in
    research/review/lookahead/04_data_layer.py: 56,879 rows, max difference 0.0)."""
    h4_idx = pd.date_range("2024-01-01", periods=50, freq="4h", tz="UTC")
    h4 = pd.Series(np.arange(50, dtype=float), index=h4_idx)
    h1_idx = pd.date_range("2024-01-01", periods=200, freq="1h", tz="UTC")
    got = ta.htf_asof(h4, h1_idx, 240, 60)
    decide = h1_idx + pd.Timedelta(hours=1)
    n_closed = np.asarray((decide - h4_idx[0]) // pd.Timedelta(hours=4))  # 4h bars closed at decision time
    expect = np.where(n_closed >= 1, n_closed - 1.0, np.nan)
    assert np.array_equal(got.to_numpy(), expect, equal_nan=True)


def test_DEFECT_htf_asof_accepts_a_wrong_bar_length():
    """DEFECT (minor) in btcpro/quant/ta.py::htf_asof. FIXED: the declared bar lengths are compared
    with the spacing of both indexes and a mismatch raises ValueError. Text below: before the fix.

    ``htf_minutes`` decides when a higher-timeframe value becomes visible and is never compared
    with the spacing of ``htf.index``. Passing 60 for a 4h series publishes every 4h close 3
    hours early without any error. On real VAL bars (08_footguns_and_stronger_gate.py) 9,846 of
    13,128 hourly rows (75 %) then carry a 4h close that does not exist yet; a strategy built on
    it shows PF 6.74 and +7,202 % and passes verify_no_lookahead.

    Correct behaviour asserted here: raise ValueError."""
    h4 = pd.Series(np.arange(50, dtype=float), index=pd.date_range("2024-01-01", periods=50, freq="4h", tz="UTC"))
    h1_idx = pd.date_range("2024-01-01", periods=200, freq="1h", tz="UTC")
    with pytest.raises(ValueError, match="240 minutes apart"):
        ta.htf_asof(h4, h1_idx, 60, 60)                       # a 4h series declared as 1h bars
    with pytest.raises(ValueError, match="ltf_index"):
        ta.htf_asof(h4, h1_idx, 240, 30)                      # 1h decision bars declared as 30m
    # a strategy that makes the mistake can no longer be backtested at all
    def strat_wrong_htf(df):
        c4 = df["close"].resample("4h", label="left", closed="left").last()
        x = ta.htf_asof(c4, df.index, 60, 60)
        return engine.make_signals(df, long=(x > df["close"] * 1.008), stop_dist=df["close"] * 0.01)
    with pytest.raises(ValueError):
        engine.run_backtest(synthetic_bars(1, 400), strat_wrong_htf, _cfg())


def test_macro_asof_never_shows_a_daily_close_before_it_is_available(val_1h):
    """Finding (minor): data.load_macro is indexed by session DATE, so the natural pandas join
    (reindex + ffill on the index) shows a day's close from 00:00 UTC of that day. Measured here
    on VAL 1h bars: about two thirds of the bars carry a close that is not available yet.
    FIXED by adding data.macro_asof (join on available_at <= bar close) and documenting it as
    the only supported join; this test holds it to its promise on real data."""
    close_t = val_1h.index + pd.Timedelta(hours=1)
    for name in ("ndx", "dxy"):
        try:
            m = data.load_macro(name, "val")
        except Exception as exc:
            pytest.skip(f"macro data not available: {exc!r}")
        j = data.macro_asof(m, val_1h.index, 60, columns=["close"])
        known = j["close"].notna()
        assert known.mean() > 0.99
        assert (j.loc[known, "available_at"] <= close_t[known.to_numpy()]).all()
        assert (j.loc[known, "date"] + pd.Timedelta(days=1) == j.loc[known, "available_at"]).all()
        naive = m["close"].reindex(val_1h.index, method="ffill")
        both = known & naive.notna()
        early = (naive[both] != j.loc[both, "close"]).mean()
        assert 0.60 < early < 0.72, f"{name}: the date join is early on {early:.1%} of the bars"
        with pytest.raises(ValueError, match="bar_minutes"):
            data.macro_asof(m, val_1h.index, 240)             # a wrong bar length would leak 3 hours


# =========================================================================== guards that pass

@pytest.mark.parametrize("mode", [1, 2, 3, 4, 5])
def test_pine_signals_do_not_change_when_the_future_is_cut_off(mode):
    """For every signal bar s of a synthetic series the signal frame computed on bars <= s has
    the same row s as the full run (all columns), and the same for the row before it. The same
    test on real bars found 0 mismatches at 3,004 VAL signal bars and 750 sampled DEV ones."""
    df = rich_bars(7)
    full = pp.signal_frame(df, mode)
    bars = np.flatnonzero((full["long"] | full["short"]).to_numpy())
    bars = bars[bars < len(df) - 1]
    assert bars.size >= (3 if mode == 3 else 100)             # mode 3 is rare by design
    for s in bars[:120]:
        part = pp.signal_frame(df.iloc[: s + 1], mode)
        pd.testing.assert_frame_equal(part.iloc[-2:], full.iloc[s - 1: s + 1], check_exact=True)


def test_pine_signals_are_causal_on_real_val_bars(val_1h):
    """Sample of the exhaustive test of 01_causality_exhaustive.py on the real VAL 1h bars."""
    rng = np.random.default_rng(5)
    for mode in (1, 2, 3, 4, 5):
        full = pp.signal_frame(val_1h, mode)
        bars = np.flatnonzero((full["long"] | full["short"]).to_numpy())
        bars = bars[(bars > 600) & (bars < len(val_1h) - 1)]
        for s in rng.choice(bars, size=min(25, bars.size), replace=False):
            part = pp.signal_frame(val_1h.iloc[: s + 1], mode)
            pd.testing.assert_frame_equal(part.iloc[-3:], full.iloc[s - 2: s + 1], check_exact=True)


def test_engine_equals_an_independent_per_bar_reference():
    """The engine (a per-trade loop) against a per-bar state machine written only from the
    timeline in the engine docstring, on random configurations (fill mode, bracket start, anchor,
    intrabar policy, time stop, breakeven, trailing, exit signals, opposite-signal policy). Any
    disagreement in signal bar, entry bar, exit bar, prices, size or P&L fails. The full run
    (600 configurations, 67,749 trades) found no difference."""
    ref = _review_module("07_reference_state_machine_fuzz")
    trades = 0
    for seed in range(60):
        df, sig, cfg = ref.random_case(seed)
        eng = engine.run_backtest(df, sig, cfg).trades
        assert ref.compare(ref.ref_sim(df, sig, cfg), eng) is None, f"seed {seed}"
        trades += len(eng)
    assert trades > 3000


def test_entry_is_the_open_after_the_signal_bar_and_earns_nothing_from_it():
    """Entry-timing canary. Signal = "this bar closed up", exit after one bar, no costs. A correct
    engine enters at the NEXT open, so each trade earns exactly close[s+1]/open[s+1]-1 and the
    return of the signal bar itself is never collected. An engine that filled inside the signal
    bar would earn open[s]->close[s], which is positive by construction."""
    df = synthetic_bars(21, n=4000)
    o, c = df["open"].to_numpy(), df["close"].to_numpy()
    sig = engine.make_signals(df, long=(df["close"] > df["open"]), stop_dist=0.5 * df["close"])
    cfg = engine.BTConfig(costs="zero", sizing="fixed", fixed_qty=0.001, time_stop_bars=1, time_stop_fill="close",
                          compounding=False, max_leverage=None)
    tr = engine.run_backtest(df, sig, cfg).trades
    s, e, x = (tr[k].to_numpy() for k in ("signal_idx", "entry_idx", "exit_idx"))
    assert len(tr) > 800
    assert np.array_equal(e, s + 1) and np.array_equal(tr["entry_price"].to_numpy(), o[e])
    assert np.all(c[s] > o[s])                                  # every trade follows an up bar
    got = tr["exit_price"].to_numpy() / tr["entry_price"].to_numpy() - 1.0
    assert np.allclose(got, c[x] / o[e] - 1.0, rtol=0, atol=1e-12)
    peek = (c[s] / o[s] - 1.0).mean()                           # what a same-bar fill would collect
    assert peek > 0.002 and abs(got.mean()) < peek / 5


def test_shifting_the_signals_one_bar_into_the_future_would_be_obvious(val_1h):
    """Sensitivity of the tests above on real VAL bars: if pine signals were known one bar early
    (shift -1) the gross result per trade jumps by an order of magnitude for the trend modes. The
    as-computed signals show nothing of the kind (measured: mode 1 0.03 R per trade as computed
    against 0.58 R with a one-bar peek; mode 2 0.07 against 0.96)."""
    p = pp.PineParams(mode=2)
    f = pp.signal_frame(val_1h, p)
    cfg = pp.engine_config("research", p, costs="zero")

    def mean_r(shift: int) -> float:
        g = f.shift(shift)
        sig = engine.make_signals(val_1h, long=g["long"].fillna(False).astype(bool), short=g["short"].fillna(False).astype(bool),
                                  stop_dist_long=g["stop_dist_long"], stop_dist_short=g["stop_dist_short"],
                                  tp_dist_long=g["tp_dist_long"], tp_dist_short=g["tp_dist_short"])
        return float(engine.run_backtest(val_1h, sig, cfg).trades["r_multiple"].mean())

    as_computed, peeked = mean_r(0), mean_r(-1)
    assert peeked > 0.5 and peeked > 5 * abs(as_computed)
