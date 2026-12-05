"""مراجعة مستقلة (عدسة: مطابقة TradingView وصدق الادعاءات المكتوبة) - اختبارات تُثبت ما وُجد.

Independent adversarial review, lens = TradingView parity and the truth of written claims
(btcpro/quant/ta.py against the Pine v6 definitions; docs/FORENSICS.md and docs/DATA_QUALITY.md
read as a hostile referee). Analysis only: nothing here places, sizes or routes an order.

Three kinds of tests live here:

* ``test_DEFECT_*``   assert the CORRECT behaviour. They were marked ``xfail`` while the defect
  existed. All four were FIXED in the post-review pass (05_significance.py runs 40,000 histories
  with a 400,000-run second stage; section 11 of docs/FORENSICS.md gives the measured 15 %;
  ta._recursive seeds from the first n non-NaN values): the markers are gone and the tests are
  ordinary regression tests now.
* ``test_EVIDENCE_*`` PASS. A sentence in a document cannot be unit-tested, the measurement
  that contradicts or weakens it can. Each of these pins such a measurement; the docstring names
  the claim as it was written BEFORE the review, and what was measured instead. Where the
  forensic numbers were regenerated after the review (results/significance.json), the test also
  holds the regenerated file to the corrected behaviour.
* the remaining tests are guards that PASS today: what the review tried to break and could not
  (ta.py equal to a literal Pine transcription, the SMA seed supported by TradingView's own
  totals, no HOLDOUT timestamp in the tracked TradingView responses).

Scratch scripts with the full measurements: research/review/parity-and-claims/01..05_*.py.
Nothing here loads the HOLDOUT split or writes to research/trials.jsonl. Tests that need
data/market (git-ignored) are skipped when it is absent.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from btcpro.quant import engine, registry, stats, ta
from btcpro.quant import pine_port as pp

ROOT = Path(__file__).resolve().parent.parent
FORENSICS = ROOT / "research" / "forensics"
RESULTS = FORENSICS / "results"
TV_RAW = FORENSICS / "tv_raw"
DOC = ROOT / "docs" / "FORENSICS.md"
HOLDOUT_START = pd.Timestamp("2025-07-01", tz="UTC")
NA = float("nan")


# --------------------------------------------------------------------------- helpers and fixtures

def _klines(tf: str, split: str) -> pd.DataFrame:
    assert split in ("dev", "val"), "the HOLDOUT split is sealed"
    try:
        from btcpro.quant import data
        df = data.load_klines(tf, split)
    except Exception as exc:                               # no local market data: skip, never fail
        pytest.skip(f"local market data not available: {exc}")
    assert df.index.max() < HOLDOUT_START
    return df


def _saved(name: str) -> dict:
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"{path.name} not present")
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def dev_1h() -> pd.DataFrame:
    return _klines("1h", "dev")


@pytest.fixture(scope="module")
def val_1h() -> pd.DataFrame:
    return _klines("1h", "val")


@pytest.fixture(scope="module")
def dev_4h() -> pd.DataFrame:
    return _klines("4h", "dev")


@pytest.fixture(scope="module")
def tv_bars(val_1h) -> pd.DataFrame:
    return pp.tv_phase2_bars(val_1h)


def _signals(df: pd.DataFrame, frame: pd.DataFrame) -> engine.Signals:
    return engine.make_signals(df, long=frame["long"], short=frame["short"],
                               stop_dist_long=frame["stop_dist_long"], stop_dist_short=frame["stop_dist_short"],
                               tp_dist_long=frame["tp_dist_long"], tp_dist_short=frame["tp_dist_short"])


def _kept_dropped(trades: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """R of the trades the 100%-margin rule keeps (notional <= equity) and of those it rejects."""
    lev = (trades["qty"] * trades["entry_price"] / trades["equity_before"]).to_numpy()
    r = trades["r_multiple"].to_numpy()
    return r[lev <= 1.0], r[lev > 1.0]


def _welch_t(a: np.ndarray, b: np.ndarray) -> float:
    return float((a.mean() - b.mean()) / math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))


def synthetic_bars(seed: int = 7, n: int = 700) -> pd.DataFrame:
    """Hourly random walk with opening gaps and one stretch of flat bars (TR = 0, no change)."""
    rng = np.random.default_rng(seed)
    close = 30_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, n)))
    open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.0003, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0015, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0015, n)))
    flat = slice(300, 312)                               # an exchange outage: twelve identical bars
    px = close[299]
    open_[flat] = high[flat] = low[flat] = close[flat] = px
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.uniform(1.0, 9.0, n)}, index=idx)


# ----- literal, loop-based transcriptions of the Pine v6 reference pseudo-code (no pandas, no ta.py)

def _isna(x) -> bool:
    return x != x


def ref_sma(x, n):
    out = [NA] * len(x)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        out[i] = NA if any(_isna(v) for v in w) else sum(w) / n
    return out


def ref_recursive(x, n, alpha):
    """sum := na(sum[1]) ? ta.sma(src, length) : alpha * src + (1 - alpha) * nz(sum[1])"""
    s, out, prev = ref_sma(x, n), [NA] * len(x), NA
    for i in range(len(x)):
        prev = s[i] if _isna(prev) else alpha * x[i] + (1 - alpha) * prev
        out[i] = prev
    return out


def ref_rma(x, n):
    f = next((i for i, v in enumerate(x) if not _isna(v)), len(x))     # starts at the first non-na value
    return [NA] * f + ref_recursive(x[f:], n, 1.0 / n)


def ref_ema(x, n):
    return ref_recursive(x, n, 2.0 / (n + 1.0))


def ref_tr(h, l, c, handle_na):
    out = [(h[0] - l[0]) if handle_na else NA]
    for i in range(1, len(h)):
        out.append(max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1])))
    return out


def ref_rsi(x, n):
    u = [NA] + [max(x[i] - x[i - 1], 0.0) for i in range(1, len(x))]
    d = [NA] + [max(x[i - 1] - x[i], 0.0) for i in range(1, len(x))]
    up, dn = ref_rma(u, n), ref_rma(d, n)
    out = [NA] * len(x)
    for i in range(len(x)):
        if not (_isna(up[i]) or _isna(dn[i])):
            out[i] = 100.0 if dn[i] == 0 else (0.0 if up[i] == 0 else 100.0 - 100.0 / (1.0 + up[i] / dn[i]))
    return out


def ref_dmi(h, l, c, di_len, adx_len):
    n = len(h)
    pdm, mdm = [NA] * n, [NA] * n
    for i in range(1, n):
        up, down = h[i] - h[i - 1], -(l[i] - l[i - 1])
        pdm[i] = up if (up > down and up > 0) else 0.0
        mdm[i] = down if (down > up and down > 0) else 0.0
    trur, sp, sm = ref_rma(ref_tr(h, l, c, False), di_len), ref_rma(pdm, di_len), ref_rma(mdm, di_len)
    plus, minus, lp, lm = [NA] * n, [NA] * n, NA, NA
    for i in range(n):                                     # fixnan(100 * rma(dm) / rma(tr))
        ok = not (_isna(trur[i]) or trur[i] == 0)
        a = 100.0 * sp[i] / trur[i] if ok and not _isna(sp[i]) else NA
        b = 100.0 * sm[i] / trur[i] if ok and not _isna(sm[i]) else NA
        lp, lm = (lp if _isna(a) else a), (lm if _isna(b) else b)
        plus[i], minus[i] = lp, lm
    dx = [NA] * n
    for i in range(n):
        if not (_isna(plus[i]) or _isna(minus[i])):
            s = plus[i] + minus[i]
            dx[i] = abs(plus[i] - minus[i]) / (1.0 if s == 0 else s)
    return plus, minus, [100.0 * v for v in ref_rma(dx, adx_len)]


def ref_stdev(x, n):
    out = [NA] * len(x)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        m = sum(w) / n
        out[i] = math.sqrt(sum((v - m) ** 2 for v in w) / n)          # population (Pine default)
    return out


def ref_extreme_prev(x, n, fn):
    """ta.highest(x, n)[1] / ta.lowest(x, n)[1]: the n bars BEFORE the current one."""
    return [NA] * n + [fn(x[i - n:i]) for i in range(n, len(x))]


def _same(got, want, *, first_valid: int) -> None:
    got, want = np.asarray(got, dtype="float64"), np.asarray(want, dtype="float64")
    assert np.array_equal(np.isnan(got), np.isnan(want)), "warm-up / NaN pattern differs from Pine"
    assert int(np.flatnonzero(~np.isnan(got))[0]) == first_valid
    ok = ~np.isnan(want)
    np.testing.assert_allclose(got[ok], want[ok], rtol=1e-11, atol=1e-9)


# =========================================================================== guards (pass today)

def test_ta_equals_a_literal_pine_transcription():
    """ta.py against loop transcriptions of the Pine v6 reference pseudo-code, value by value and
    warm-up bar by warm-up bar: ema (na for n-1 bars, SMA seed), rma/atr, rsi, dmi/adx (fixnan,
    zero-sum guard), population stdev / bb, highest/lowest with [1], crossover/crossunder.

    The review could not separate them (max relative difference 4.4e-16 on DEV 2019 and on the
    13,105 Phase-2 bars as well: research/review/parity-and-claims/03_ta_pine_parity.py).
    """
    df = synthetic_bars()
    h, l, c, v = (df[k].to_numpy().tolist() for k in ("high", "low", "close", "volume"))
    for n in (20, 50, 200):
        _same(ta.ema(df["close"], n), ref_ema(c, n), first_valid=n - 1)
    _same(ta.sma(df["volume"], 20), ref_sma(v, 20), first_valid=19)
    _same(ta.atr(df, 14), ref_recursive(ref_tr(h, l, c, True), 14, 1.0 / 14), first_valid=13)
    _same(ta.rsi(df["close"], 14), ref_rsi(c, 14), first_valid=14)
    plus, minus, adx = ta.dmi(df, 14, 14)
    rp, rm, ra = ref_dmi(h, l, c, 14, 14)
    _same(plus, rp, first_valid=14)
    _same(minus, rm, first_valid=14)
    _same(adx, ra, first_valid=27)
    mid, up, lo = ta.bb(df["close"], 20, 2.0)
    rs, rd = ref_sma(c, 20), ref_stdev(c, 20)
    _same(mid, rs, first_valid=19)
    _same(up, [a + 2.0 * b for a, b in zip(rs, rd)], first_valid=19)
    _same(lo, [a - 2.0 * b for a, b in zip(rs, rd)], first_valid=19)
    _same(ta.shift(ta.highest(df["high"], 20), 1), ref_extreme_prev(h, 20, max), first_valid=20)
    _same(ta.shift(ta.lowest(df["low"], 20), 1), ref_extreme_prev(l, 20, min), first_valid=20)
    e20 = ref_ema(c, 20)
    over = [False] + [(c[i] > e20[i]) and (c[i - 1] <= e20[i - 1]) for i in range(1, len(c))]
    under = [False] + [(c[i] < e20[i]) and (c[i - 1] >= e20[i - 1]) for i in range(1, len(c))]
    assert np.array_equal(np.asarray(ta.crossover(df["close"], ta.ema(df["close"], 20)), dtype=bool), np.array(over))
    assert np.array_equal(np.asarray(ta.crossunder(df["close"], ta.ema(df["close"], 20)), dtype=bool), np.array(under))


def test_ta_edge_cases_follow_pine():
    """Flat series: RSI = 100 (down == 0), ATR = 0, +DI / ADX stay na (0/0 under fixnan), bands
    collapse. Strictly rising / falling closes: RSI = 100 / 0."""
    idx = pd.date_range("2024-01-01", periods=60, freq="1h", tz="UTC")
    flat = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 0.0}, index=idx)
    assert ta.rsi(flat["close"], 14).iloc[-1] == 100.0
    assert ta.atr(flat, 14).iloc[-1] == 0.0
    plus, _, adx = ta.dmi(flat, 14, 14)
    assert np.isnan(plus.iloc[-1]) and np.isnan(adx.iloc[-1])
    _, up, lo = ta.bb(flat["close"], 20, 2.0)
    assert up.iloc[-1] - lo.iloc[-1] == 0.0
    assert ta.rsi(pd.Series(np.arange(1.0, 61.0), index=idx), 14).iloc[-1] == 100.0
    assert ta.rsi(pd.Series(np.arange(60.0, 0.0, -1.0), index=idx), 14).iloc[-1] == 0.0


def test_tradingview_totals_support_the_sma_seed_of_ema(tv_bars, monkeypatch):
    """ta.py seeds ta.ema with the SMA of the first n values (the built-in), not with the first
    value (the manual's pseudo-code). TradingView's own totals discriminate between the two: with
    the shipped seed the emulator gives TradingView's 203 trades and -1,038.33 for mode 1; with a
    first-value seed it gives 207 trades. So the seeding claim in ta.py rests on evidence."""
    reported = pp.TV_PHASE2["reported"][1]
    shipped = pp.emulate_tv(tv_bars, 1).summary
    assert shipped["trades"] == reported["trades"] == 203
    assert abs(shipped["net"] - reported["net"]) < 0.006
    original = ta.ema
    monkeypatch.setattr(ta, "ema", lambda src, n, seed="sma": original(src, n, seed="first"))
    assert pp.emulate_tv(tv_bars, 1).summary["trades"] != reported["trades"]


def test_tracked_tradingview_responses_hold_no_holdout_timestamp():
    """The raw TradingView responses are tracked in a public repo: no trade in them may enter or
    exit on or after 2025-07-01 (the sealed HOLDOUT)."""
    files = sorted(TV_RAW.glob("*.json"))
    if not files:
        pytest.skip("no raw TradingView responses present")
    limit = HOLDOUT_START.timestamp()
    for path in files:
        trades = json.loads(path.read_text(encoding="utf-8")).get("report", {}).get("trades", [])
        assert trades, f"{path.name}: no trade list"
        assert max(max(t["entry"]["t"], t["exit"]["t"]) for t in trades) < limit, path.name


def test_forensics_scripts_cannot_name_the_holdout_split():
    """Static check: the only data loader of research/forensics is common.load, which refuses every
    split except dev / val / dev+val, and no forensics script passes a "holdout" literal."""
    common = (FORENSICS / "common.py").read_text(encoding="utf-8")
    assert 'ALLOWED_SPLITS = ("dev", "val", "dev+val")' in common
    assert "if split not in ALLOWED_SPLITS:" in common
    for path in sorted(FORENSICS.glob("*.py")):
        src = path.read_text(encoding="utf-8")
        assert not re.search(r"""["']holdout["']""", src, flags=re.I), path.name
        if path.name != "common.py":
            assert "load_klines(" not in src, f"{path.name} bypasses common.load"


# =========================================================================== section 9: significance

def _n_runs_of_the_forensics_benchmark() -> int:
    src = (FORENSICS / "05_significance.py").read_text(encoding="utf-8")
    m = re.search(r"^N_RUNS\s*=\s*([\d_]+)", src, flags=re.M)
    if not m:
        pytest.skip("N_RUNS not found in 05_significance.py")
    return int(m.group(1).replace("_", ""))


def test_DEFECT_registry_holm_gate_is_unreachable_with_the_configured_number_of_runs():
    """FIXED: N_RUNS is 40,000 (floor 486 / 40,001 = 0.012) and the script refuses to run when the
    floor is not below 0.05. What was wrong before the fix:

    research/forensics/05_significance.py, docs/FORENSICS.md section 9, column
    "p بعد Holm (486 تجربة)" and the verdict "بمقام البروتوكول ... لا يجتاز أي اختبار".

    A Monte Carlo with N runs cannot return less than 1 / (N + 1). With N_RUNS = 2000 that floor is
    0.0005, and Holm over the registry multiplies it by the number of registered trials (486 when
    reviewed): 486 / 2001 = 0.243. Whatever the data say, no test can come out below 0.243, so
    "nothing passes with the protocol denominator" is true by construction, not by measurement.
    Correct behaviour: the benchmark must be able to resolve alpha / registry_trials, i.e.
    registry_trials / (N_RUNS + 1) < 0.05 (about 10,000 runs per test at 486 trials; more as the
    registry grows), or the column must be labelled as a floor.
    """
    n_registry = registry.count_trials()
    if n_registry == 0:
        pytest.skip("research/trials.jsonl not present")
    assert n_registry / (_n_runs_of_the_forensics_benchmark() + 1) < 0.05
    src = (FORENSICS / "05_significance.py").read_text(encoding="utf-8")
    assert "raise SystemExit" in src and "floor_registry >= ALPHA" in src      # the guard, not only today's count
    saved = _saved("significance.json")
    assert saved["n_runs"] == _n_runs_of_the_forensics_benchmark()               # the saved numbers come from this setting
    assert saved["holm"]["smallest_adjusted_p_possible_registry"] < 0.05
    for name, row in saved["tests"].items():                                     # no saved p sits on the floor any more
        assert row["n_exceed"] > 0 and row["p_value"] > 1.0 / (row["n_runs"] + 1), name


def _research_run(df: pd.DataFrame, mode: int):
    p = pp.PineParams(mode=mode)
    cfg = pp.engine_config("research", p, costs="exness_base")
    sig = _signals(df, pp.signal_frame(df, p))
    return sig, cfg, engine.run_backtest(df, sig, cfg)


def test_EVIDENCE_the_4h_mode2_dev_p_value_is_the_monte_carlo_floor(dev_4h):
    """Claim before the review (docs/FORENSICS.md section 9, row "بروتوكول 4h، DEV | 2"): p < 0.0005,
    0.012 after Holm on 25 tests, 0.243 after Holm on 486 trials, hence not significant at the
    registry level.

    Measured: with 2,000 histories the p was exactly 1 / 2001 (no random history reached the
    strategy) and the 0.243 exactly 486 / 2001: a floor, not a measurement. With 400,000 histories
    (research/review/parity-and-claims/02_significance_resolution.py) p = 3.0e-5 (11 histories),
    i.e. 0.0146 after multiplying by 486: below 0.05. The printed 0.243 understated the DEV
    evidence by a factor of about 17. (The verdict on this candidate does not change: VAL
    p = 0.47 and the 4h timeframe was looked at after 1h had failed.)

    After the fix the regenerated file must show a RESOLVED p for this row: the first stage
    (40,000 runs) counts no history at or above the strategy, so the 400,000-run second stage is
    the one reported, with a registry-level Holm figure below 0.05.
    """
    saved = _saved("significance.json")
    row, n_registry = saved["tests"]["research_4h/4h/dev/2"], saved["holm"]["registry_trials"]
    sig, cfg, res = _research_run(dev_4h, 2)
    assert len(res.trades) == row["n_trades"]
    coarse = stats.random_entry_benchmark(dev_4h, sig, cfg, n_runs=2000, seed=0, result=res)
    assert coarse.n_exceed == 0 and coarse.p_value == coarse.p_floor == pytest.approx(1.0 / 2001)   # what was printed
    assert n_registry * coarse.p_floor > 0.05                                    # ... could never pass

    assert row["resolution"]["stage"] == 2 and row["resolution"]["first_stage"]["n_exceed"] < 20
    assert row["n_runs"] >= 400_000 and row["n_exceed"] >= 1
    assert row["p_value"] == pytest.approx((1 + row["n_exceed"]) / (row["n_runs"] + 1), rel=1e-12)
    assert row["p_value"] > 1.0 / (row["n_runs"] + 1)                            # resolved, not a floor
    assert row["p_holm_registry"] == pytest.approx(n_registry * row["p_value"], rel=1e-9)
    assert row["p_holm_registry"] < 0.05 < 0.243
    assert saved["holm"]["pass_registry"] == ["research_4h/4h/dev/2"]
    assert saved["tests"]["research_4h/4h/val/2"]["p_value"] > 0.4               # and VAL does not confirm it


def test_EVIDENCE_the_holm_verdict_for_mode5_dev_depends_on_the_seed(dev_1h):
    """Claim before the review (docs/FORENSICS.md section 9 and summary row 8): modes 2 and 5 beat
    random entry on DEV with p = 0.002 raw, "0.06 بعد Holm" on the family of 25.

    Measured: at 2,000 histories the count of random histories that reach the strategy is a single
    digit, so the Holm figure moves across 0.05 with the seed. Seed 0 (the report) gives 5 / 2001
    -> 0.060; seed 2 gives 2 / 2001 -> 0.024, which would have been printed as significant. Over
    ten seeds the counts for mode 5 were 4,5,1,6,2,3,8,3,2,4 (five of ten below 0.05). A 40,000-run
    estimate gives p = 0.0024 -> 0.058, so the printed 0.06 is right, but not because 2,000 runs
    could establish it.

    After the fix the regenerated row rests on about a hundred histories at 40,000 runs: the
    Monte Carlo standard error of the Holm figure is about 0.006, small against the gap between
    the two seeds below.
    """
    sig, cfg, res = _research_run(dev_1h, 5)
    holm, count = {}, {}
    for seed in (0, 2):
        rb = stats.random_entry_benchmark(dev_1h, sig, cfg, n_runs=2000, seed=seed, result=res)
        holm[seed], count[seed] = rb.p_value * 24, rb.n_exceed    # the step-down multiplier this row received
    assert holm[2] < 0.05 < holm[0] and max(count.values()) < 10  # single digits: the seed decides
    for mode in (2, 5):
        row = _saved("significance.json")["tests"][f"research/1h/dev/{mode}"]
        assert row["n_runs"] == 40_000 and row["n_exceed"] >= 50
        assert 0.05 < row["p_holm_family"] < 0.08                 # the regenerated verdict: close, not below 5 %
        assert 24 * row["p_mc_se"] < 0.01
        assert row["p_holm_registry"] == 1.0


def test_EVIDENCE_mode3_random_entries_get_a_third_of_the_strategy_target(dev_1h):
    """Claim (docs/FORENSICS.md section 9): the random-entry benchmark uses "الخروج نفسه" and mode 3
    is "أسوأ من العشوائي بوضوح (p = 1.000 ... أقل من 0.1% من التواريخ العشوائية كانت أسوأ منه في DEV):
    إشارته معكوسة".

    Measured: the mode-3 target is max(|bbMid - close|, 0.5 ATR) against a 1.5 ATR stop. On the
    strategy's own signal bars (close outside the band) the target is about 2 x the stop; on the
    bars a random entry lands on it sits at the 0.5 ATR floor two times out of three, i.e. one third
    of the stop. The null therefore trades a different payoff (many small wins), not "the same
    exits". With a like-for-like null (random bars get target = k x stop, k = DEV median ratio of
    the signal bars) p drops from 0.9995-1.000 to about 0.93: mode 3 still looks worse than random,
    but 6-8% of random histories do worse, not "less than 0.1%", and "signal inverted" is not
    established. On VAL: 0.998 -> 0.956.
    """
    p = pp.PineParams(mode=3)
    cfg = pp.engine_config("research", p, costs="exness_base")
    f = pp.signal_frame(dev_1h, p)
    ratio_long = (f["tp_dist_long"] / f["stop_dist_long"]).to_numpy()
    ratio_short = (f["tp_dist_short"] / f["stop_dist_short"]).to_numpy()
    is_long, is_short = f["long"].to_numpy(), f["short"].to_numpy()
    on_signals = np.concatenate([ratio_long[is_long], ratio_short[is_short]])
    on_all = np.concatenate([ratio_long[np.isfinite(ratio_long)], ratio_short[np.isfinite(ratio_short)]])
    k = float(np.median(on_signals))
    assert 1.8 < k < 2.2                                   # strategy bars: target about 2 x stop
    assert np.median(on_all) == pytest.approx(1.0 / 3.0)    # random bars: target = stop / 3
    assert 0.60 < np.mean(np.isclose(on_all, 1.0 / 3.0)) < 0.72

    sig = _signals(dev_1h, f)
    res = engine.run_backtest(dev_1h, sig, cfg)
    reported = stats.random_entry_benchmark(dev_1h, sig, cfg, n_runs=2000, seed=0, result=res)
    g = f.copy()
    g["tp_dist_long"] = np.where(is_long, g["tp_dist_long"], k * g["stop_dist_long"])
    g["tp_dist_short"] = np.where(is_short, g["tp_dist_short"], k * g["stop_dist_short"])
    like = stats.random_entry_benchmark(dev_1h, _signals(dev_1h, g), cfg, n_runs=2000, seed=0, result=res)
    assert reported.p_value > 0.999
    assert 0.85 < like.p_value < 0.97
    # after the fix: the benchmark takes the exits of the random entries as ``null_signals`` (same
    # numbers as the substitution above) and the regenerated report prints both nulls for mode 3
    api = stats.random_entry_benchmark(dev_1h, sig, cfg, n_runs=2000, seed=0, result=res, null_signals=_signals(dev_1h, g))
    assert np.array_equal(api.null_net_r, like.null_net_r) and api.observed_net_r == reported.observed_net_r
    saved = _saved("significance.json")
    assert saved["mode3_like_for_like_k"]["1h"] == pytest.approx(k, rel=1e-9)
    row = saved["tests"]["research/1h/dev/3"]
    assert row["p_value"] > 0.999 and 0.85 < row["like_for_like"]["p_value"] < 0.97
    assert 5.0 < row["like_for_like"]["share_of_random_histories_worse_pct"] < 9.0
    assert row["tp_over_stop_median_all_bars"] == pytest.approx(1.0 / 3.0)
    for name, other in saved["tests"].items():                 # only mode 3 has the mismatch
        if not name.endswith("/3"):
            assert other["tp_over_stop_median_signal_bars"] == pytest.approx(other["tp_over_stop_median_all_bars"]), name
            assert "like_for_like" not in other


def test_EVIDENCE_mode4_as_run_null_places_half_of_the_strategy_trades(tv_bars):
    """Claim before the review (docs/FORENSICS.md section 9, row "كما نُفِّذ | 4"): random R/trade
    -0.106, excess over random +0.048, p = 0.479, and "الدخول العشوائي نفسه خسر 0.05 إلى 0.11 R للصفقة".

    FIXED: 05_significance.py now gives each side its own mask (stats.random_entry_benchmark
    eligible_long / eligible_short) and prints random trades / strategy trades for every row.

    Measured: the eligibility mask of 05_significance.py asked the long AND the short stop to be
    >= 1% of price. Mode 4's stop depends on the wick of the signal bar, so only 8.4% of bars pass
    and the random histories can place about 131 trades against the strategy's 241: the net-R
    p-value compares 241 losing trades with 131. With per-side eligibility (a long needs only the
    long stop >= 1%: 16.6% / 15.5% of bars) the null places about 222 trades, loses 0.012 R per
    trade instead of 0.105, and p becomes 0.72: the "excess" changes sign (+0.048 -> -0.046) and
    the upper end of "random entry lost 0.05 to 0.11 R" disappears. The verdict "no mode beats
    random as run" survives.
    """
    p = pp.PineParams(mode=4)
    cfg = pp.engine_config("tv_as_run", p)
    f = pp.signal_frame(tv_bars, p)
    sig = _signals(tv_bars, f)
    res = engine.run_backtest(tv_bars, sig, cfg)
    saved = _saved("significance.json")["tests"]["as_run/1h/val_tv/4"]
    assert len(res.trades) == saved["n_trades"] == 241
    close = tv_bars["close"].to_numpy()
    ok_long = (f["stop_dist_long"] / close >= 0.01).to_numpy()
    ok_short = (f["stop_dist_short"] / close >= 0.01).to_numpy()
    both_sides = ok_long & ok_short
    assert both_sides.mean() * 100 == pytest.approx(saved["eligible_share_both_sides_pct"], abs=0.01)
    assert both_sides.mean() < 0.09
    lead = stats.random_entry_benchmark(tv_bars, sig, cfg, n_runs=2000, seed=0, result=res, eligible=both_sides)
    assert lead.p_value == pytest.approx(0.479, abs=0.001)                       # the row printed before the review
    assert lead.null_n_trades.mean() < 0.6 * len(res.trades)                     # about 131 of 241
    assert lead.null_trades_share < 0.6

    g = f.copy()
    g["stop_dist_long"] = np.where(g["stop_dist_long"] / close >= 0.01, g["stop_dist_long"], np.nan)
    g["stop_dist_short"] = np.where(g["stop_dist_short"] / close >= 0.01, g["stop_dist_short"], np.nan)
    per_side = stats.random_entry_benchmark(tv_bars, _signals(tv_bars, g), cfg, n_runs=2000, seed=0, result=res)
    assert per_side.null_n_trades.mean() > 0.9 * len(res.trades)                 # about 222 of 241
    assert per_side.p_value > 0.65 > 0.55 > lead.p_value
    assert np.nanmean(per_side.null_mean_r) > -0.03 > -0.09 > np.nanmean(lead.null_mean_r)
    assert res.trades["r_multiple"].mean() < np.nanmean(per_side.null_mean_r)    # excess is negative
    # after the fix: the per-side masks are an argument of the benchmark and give the same histories
    api = stats.random_entry_benchmark(tv_bars, sig, cfg, n_runs=2000, seed=0, result=res,
                                       eligible_long=ok_long, eligible_short=ok_short)
    assert np.array_equal(api.null_net_r, per_side.null_net_r)
    # ... and the regenerated report uses them: every as-run row places more than 90 % of the trades
    assert saved["p_value"] == pytest.approx(per_side.p_value, abs=0.03) and saved["p_value"] > 0.65
    assert saved["excess_r_per_trade_vs_random"] < 0 and saved["null_mean_r_mean"] > -0.03
    rows = _saved("significance.json")["tests"]
    assert min(r["null_trades_share"] for r in rows.values()) > 0.9


# =========================================================================== sections 2 and 11: the margin story

def _waterfall() -> dict:
    wf = _saved("decomposition.json")["waterfall"]
    out = {}
    for mode, steps in wf.items():
        a = next(v for k, v in steps.items() if k.startswith("A "))
        b = next(v for k, v in steps.items() if k.startswith("B "))
        out[int(mode)] = {"net_a": a["net"], "net_b": b["net"], "gross_a": a["gross_before_costs"],
                          "gross_b": b["gross_before_costs"], "fee_a": a["commission"], "fee_b": b["commission"]}
    return out


def _doc_share_of_the_margin_row() -> float:
    if not DOC.exists():
        pytest.skip("docs/FORENSICS.md not present")
    for line in DOC.read_text(encoding="utf-8").splitlines():
        if line.startswith("|") and "عيب الهامش" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            for cell in cells:
                m = re.fullmatch(r"(\d+(?:\.\d+)?)%", cell)
                if m:
                    return float(m.group(1))
    pytest.skip("the attribution row of section 11 was reworded")


def test_DEFECT_share_of_the_loss_attributed_to_the_margin_flaw_matches_its_measured_effect():
    """FIXED: section 11 now gives the measured A -> B effect (1,220 USD, 15 %) in the row that
    names the margin flaw, and shows the old partition by label as what it is. Before the fix:

    docs/FORENSICS.md section 11, table "كم من الخسارة سببه تصميم الاختبار": the row
    "تصميم الاختبار (عيب الهامش) في النمطين 2 و5 | 2,948$ | 37%".

    The lead's own waterfall (research/forensics/results/decomposition.json, steps A -> B) measures
    what removing the flaw does: the basket goes from -8,053.32 to -6,833.09, an improvement of
    1,220.23 = 15.2% of the published loss. The 2,948 of the table is not a counterfactual effect:
    it is the as-run loss before commission of modes 2 and 5, relabelled as "caused by the test
    design". Correct behaviour: the share written for the flaw is the measured A -> B effect
    (within 5 points), or the row is labelled for what it is.
    """
    wf = _waterfall()
    loss_as_run = -sum(v["net_a"] for v in wf.values())
    measured_pct = (sum(v["net_b"] for v in wf.values()) + loss_as_run) / loss_as_run * 100.0
    assert abs(_doc_share_of_the_margin_row() - measured_pct) <= 5.0
    text = DOC.read_text(encoding="utf-8")
    assert "1,220" in text                                 # the measured effect is written in USD too
    assert "الخسارة صنعها الاختبار" not in text            # the sentence the measurement does not support


def test_EVIDENCE_what_removing_the_margin_flaw_actually_changes():
    """Supports the DEFECT test above with the arithmetic of the lead's own waterfall.

    * the basket improves by +1,220.23 (15.2% of 8,053.32), not by 37%;
    * the table's 2,948 is exactly -(gross of mode 2 + gross of mode 5) as run;
    * the effect has opposite signs: modes 2 and 5 gain +5,076, modes 3 and 4 lose -4,268, so the
      flaw PROTECTED modes 3 and 4 (the table books their smaller as-run loss as "no edge");
    * the classification rule "gross loss turns into gross profit when the margin is fixed" also
      holds for mode 1 (-234 -> +1,735), which the table nevertheless files under "no edge";
    * with the flaw removed the basket still loses 6,833 and four of five modes still lose net,
      mode 2 included (-114); commission goes from 3,571 to 9,380, more than the whole as-run loss.
    """
    wf = _waterfall()
    loss = -sum(v["net_a"] for v in wf.values())
    effect = {m: v["net_b"] - v["net_a"] for m, v in wf.items()}
    assert loss == pytest.approx(8053.32, abs=0.01)
    assert sum(effect.values()) == pytest.approx(1220.23, abs=0.01)
    assert sum(effect.values()) / loss * 100 == pytest.approx(15.15, abs=0.05)
    assert -(wf[2]["gross_a"] + wf[5]["gross_a"]) == pytest.approx(2948.34, abs=0.01)
    assert -(wf[2]["gross_a"] + wf[5]["gross_a"]) / loss * 100 == pytest.approx(36.6, abs=0.05)
    assert effect[2] + effect[5] == pytest.approx(5076.02, abs=0.01)
    assert effect[3] + effect[4] == pytest.approx(-4267.77, abs=0.01)
    assert wf[1]["gross_a"] < 0 < wf[1]["gross_b"]
    assert sorted(m for m, v in wf.items() if v["net_b"] < 0) == [1, 2, 3, 4]
    assert sum(v["net_b"] for v in wf.values()) == pytest.approx(-6833.09, abs=0.01)
    assert sum(v["fee_a"] for v in wf.values()) == pytest.approx(3571.12, abs=0.01)
    assert sum(v["fee_b"] for v in wf.values()) == pytest.approx(9379.67, abs=0.01)
    assert sum(v["fee_b"] for v in wf.values()) > loss


def test_EVIDENCE_the_rejected_trades_are_not_reliably_the_better_ones(dev_1h, tv_bars):
    """Claim (docs/FORENSICS.md sections 2 and 11, and the lead's summary): the 100%-margin rule
    removed the BETTER trades of modes 2 and 5, so their loss "was made by the test".

    Measured, same split as the lead (engine step C trades, kept = notional <= equity):
    * Phase-2 period: rejected minus kept = +0.31 R (mode 2) and +0.27 R (mode 5) per trade, but on
      130 and 113 rejected trades: Welch t = 1.9 and 1.6, permutation p = 0.054 and 0.109, not
      corrected for the five modes that were looked at.
    * DEV 2019-2023, which the Phase-2 test never saw: +0.13 R (t = 1.3) for mode 2 and +0.02 R
      (t = 0.2) for mode 5. For mode 5 the effect is absent out of sample.
    * DEV, mode 5 run exactly as in Phase 2 (100% margin, rejections on): profitable (+2,532,
      PF 1.04). The same flaw that "made the loss" in 2024-2025 leaves a profit in 2019-2023, so
      the loss of the as-run test is not explained by the flaw alone.
    """
    diff, tstat = {}, {}
    for name, df in (("phase2", tv_bars), ("dev", dev_1h)):
        for mode in (2, 5):
            p = pp.PineParams(mode=mode)
            res = engine.run_backtest(df, pp.signals(df, p), pp.engine_config("tv_intended", p))
            kept, dropped = _kept_dropped(res.trades)
            diff[name, mode] = float(dropped.mean() - kept.mean())
            tstat[name, mode] = _welch_t(dropped, kept)
    assert diff["phase2", 2] == pytest.approx(0.309, abs=0.01)
    assert diff["phase2", 5] == pytest.approx(0.273, abs=0.01)
    assert diff["dev", 2] == pytest.approx(0.133, abs=0.01)
    assert diff["dev", 5] == pytest.approx(0.024, abs=0.01)
    assert max(tstat.values()) < 1.96                      # not one of the four splits reaches 5%
    assert tstat["dev", 5] < 0.5

    p5 = pp.PineParams(mode=5)
    as_run_dev = engine.run_backtest(dev_1h, pp.signals(dev_1h, p5), pp.engine_config("tv_as_run", p5))
    assert len(as_run_dev.rejected) > 500
    assert as_run_dev.trades["pnl"].sum() > 2000.0
    assert as_run_dev.metrics["profit_factor"] > 1.0


# =========================================================================== section 3: row-level parity

def test_EVIDENCE_only_252_of_284_tradingview_rows_expose_a_stop_or_target_level(tv_bars):
    """Claim (docs/FORENSICS.md section 3): "مستويات الوقف والهدف (تعتمد على ATR و EMA التراكميين منذ
    أول شمعة) | مطابقة إلى السنت في 284 صفًا".

    Recomputed from the raw responses without pine_port's loaders: 252 rows exit at a bracket
    level and all 252 match the level rebuilt from ta.atr to the cent. The other 32 rows cannot
    confirm any level: 24 time-stops and 3 margin calls exit at a bar open, and 5 bracket exits gap
    through the level and fill at the open. The levels of modes 1, 4 and 5 depend on ATR only (EMA
    decides the signal, not the level). The entry and exit-inside-bar claims do hold for all 284.
    """
    files = {1: "tv_mode1_1h_2024-01-01_2025-06-30.json", 4: "tv_mode4_1h_2024-01-01_2025-06-30.json",
             5: "tv_mode5_margin20_1h_2024-01-01_2025-06-30.json"}
    if not all((TV_RAW / fn).exists() for fn in files.values()):
        pytest.skip("raw TradingView responses not present")
    atr = ta.atr(tv_bars, 14).to_numpy()
    pos = {t: i for i, t in enumerate(tv_bars.index)}
    o, h, l, c = (tv_bars[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = dict(rows=0, entry_at_open=0, exit_inside=0, time_stop=0, margin_call=0, gap=0, level=0, level_ok=0)
    for mode, fn in files.items():
        for t in json.loads((TV_RAW / fn).read_text(encoding="utf-8"))["report"]["trades"]:
            side = 1.0 if t["entry"]["type"] == "le" else -1.0
            ie = pos[pd.Timestamp(t["entry"]["t"], unit="s", tz="UTC")]
            ix = pos[pd.Timestamp(t["exit"]["t"], unit="s", tz="UTC")]
            px = float(t["exit"]["price"])
            n["rows"] += 1
            n["entry_at_open"] += int(abs(o[ie] - float(t["entry"]["price"])) < 0.005)
            n["exit_inside"] += int(l[ix] - 1e-9 <= px <= h[ix] + 1e-9)
            if t["exit"]["comment"] == "time-stop":
                n["time_stop"] += 1
                continue
            if t["exit"]["comment"] == "Margin call":
                n["margin_call"] += 1
                continue
            s = ie - 1                                     # the script ran on the close before the fill
            if mode == 4:
                wick = (c[s] - l[s]) if side > 0 else (h[s] - c[s])
                dist = max(wick, 0.5 * atr[s]) + 0.3 * atr[s]
            else:
                dist = 1.5 * atr[s]
            stop, limit = c[s] - side * dist, c[s] + side * 2.0 * dist
            at_level = min(abs(px - stop), abs(px - limit)) <= 0.0101
            if abs(px - o[ix]) < 0.005 and not at_level:
                n["gap"] += 1
                continue
            n["level"] += 1
            n["level_ok"] += int(at_level)
    assert n["rows"] == n["entry_at_open"] == n["exit_inside"] == 284
    assert (n["time_stop"], n["margin_call"], n["gap"]) == (24, 3, 5)
    assert n["level"] == n["level_ok"] == 252


# =========================================================================== ta.py: latent seeding edge case

@pytest.mark.parametrize("fn", [ta.ema, ta.rma], ids=["ema", "rma"])
def test_DEFECT_sma_seed_survives_a_nan_inside_the_first_window(fn):
    """FIXED: the seed is the SMA of the first n non-NaN values (11.33 below), placed on the bar
    that brings the n-th of them. Which of the two Pine readings the built-in follows is still
    unchecked on TradingView and is stated so in ta.py. Before the fix:

    btcpro/quant/ta.py::_recursive, seed="sma".

    x = [10, 11, na, 13, 14, ...], n = 3. The seed is ``a[f:f + n].mean()``, which is NaN when a NaN
    lies inside the first n values; pandas' ewm then starts from the next raw value, so the output
    at index 3 is 13.0: a FIRST-VALUE seed, the convention this project's own TradingView evidence
    rejects (see test_tradingview_totals_support_the_sma_seed_of_ema). Pine gives either na there
    (pseudo-code: wait until ta.sma has n valid values) or 11.33 (reference manual: "na values in
    the source series are ignored": SMA of the first n non-na values); which of the two the built-in
    does was not checked on TradingView (no calls were allotted to this review).

    Never triggered by the klines (no NaN in DEV / VAL) nor inside rsi / dmi (leading NaN only), but
    the derivatives metrics have tens of thousands of NaN cells (docs/DATA_QUALITY.md), so the first
    ta.ema / ta.rma on one of those columns would be mis-seeded without any warning.
    """
    x = np.array([10.0, 11.0, np.nan, 13.0, 14.0, 15.0, 16.0, 17.0])
    out = np.asarray(fn(x, 3), dtype="float64")
    got = float(out[3])
    assert math.isnan(got) or got == pytest.approx((10.0 + 11.0 + 13.0) / 3.0)
    assert np.isnan(out[:3]).all() and got != 13.0         # never the first-value seed
