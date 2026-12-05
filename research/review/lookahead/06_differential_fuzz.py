"""مراجعة مستقلة: اختبار تفاضلي عشوائي بين المحاكي emulate_tv والمحرك العام، واختبارات خصائص لتقسيمات stats.

Independent adversarial review. Analysis only. Synthetic bars only (no market data needed).

A. Differential fuzz: pine_port.emulate_tv (margin rule off, no qty step, no tick rounding, no
   margin calls) and engine.run_backtest(tv_intended) are two independent implementations of the
   same timeline. On random walks with violent gaps they must produce the same trades. Any
   difference in entry bar, exit bar or exit price points at a timing bug in one of them.
B. An independent third implementation written here (plain loop, protocol rules: bracket active
   on the entry bar, anchor = fill, worst case intrabar) against the engine's research config.
C. Property tests of stats.walk_forward_splits / purged_kfold_splits: no train bar inside
   [test_start - gap, test_end + gap], train strictly before test in walk-forward.

Run:  python research/review/lookahead/06_differential_fuzz.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from btcpro.quant import engine, stats  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402

OUT = Path(__file__).resolve().parent / "scratch_06_fuzz.json"


def random_bars(n: int, seed: int, gap_scale: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ret = rng.standard_t(3, size=n) * 0.004
    gap = rng.standard_t(2, size=n) * gap_scale * (rng.random(n) < 0.15)       # 15 % of bars open with a jump
    close = np.empty(n)
    open_ = np.empty(n)
    prev = 30_000.0
    for i in range(n):
        open_[i] = max(prev * (1 + gap[i]), 50.0)
        close[i] = max(open_[i] * (1 + ret[i]), 50.0)
        prev = close[i]
    hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.002, n)))
    lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.002, n)))
    vol = rng.lognormal(5, 1, n)
    idx = pd.date_range("2021-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close, "volume": vol}, index=idx)


def emulator_vs_engine(n_seeds: int) -> dict:
    total = diff = 0
    examples = []
    for seed in range(n_seeds):
        df = random_bars(3000, seed, gap_scale=0.01 if seed % 2 else 0.03)
        for mode in (1, 2, 3, 4, 5):
            for max_bars in (1, 3, 48):
                p = pp.PineParams(mode=mode, max_bars=max_bars)
                a = pp.emulate_tv(df, p, margin_long=0.0, margin_short=0.0, qty_step=0.0, tick=0.0,
                                  margin_calls=False).trades
                b = engine.run_backtest(df, pp.signals(df, p), pp.engine_config("tv_intended", p)).trades
                total += max(len(a), len(b))
                same = len(a) == len(b)
                if same and len(a):
                    same = (np.array_equal(a["entry_idx"], b["entry_idx"]) and np.array_equal(a["exit_idx"], b["exit_idx"])
                            and np.allclose(a["entry_price"], b["entry_price"], rtol=0, atol=1e-9)
                            and np.allclose(a["exit_price"], b["exit_price"], rtol=0, atol=1e-6)
                            and np.allclose(a["profit"], b["pnl"], rtol=1e-9, atol=1e-6))
                if not same:
                    diff += 1
                    if len(examples) < 5:
                        k = 0
                        m = min(len(a), len(b))
                        while k < m and a["entry_idx"].iloc[k] == b["entry_idx"].iloc[k] and a["exit_idx"].iloc[k] == b["exit_idx"].iloc[k] \
                                and abs(a["exit_price"].iloc[k] - b["exit_price"].iloc[k]) < 1e-6 and abs(a["profit"].iloc[k] - b["pnl"].iloc[k]) < 1e-6:
                            k += 1
                        ex = {"seed": seed, "mode": mode, "max_bars": max_bars, "n_emu": len(a), "n_eng": len(b), "first_diff_trade": k}
                        if k < m:
                            ex["emu"] = a.iloc[k][["side", "signal_idx", "entry_idx", "exit_idx", "entry_price", "exit_price", "qty", "profit", "comment"]].to_dict()
                            ex["eng"] = b.iloc[k][["side", "signal_idx", "entry_idx", "exit_idx", "entry_price", "exit_price", "qty", "pnl", "exit_reason"]].to_dict()
                        examples.append(ex)
    return {"runs": n_seeds * 15, "trades_compared": int(total), "runs_with_any_difference": int(diff), "examples": examples}


def third_implementation(df: pd.DataFrame, sig: engine.Signals, max_bars: int, comm: float = 0.0003):
    """Plain-loop reference of the protocol rules (entry next open, bracket from the fill, levels
    from the fill, stop first when both are touched, time stop at the next open, 1 % risk, 5x cap
    on the signal close, compounding, open trade closed at the last close)."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(df)
    bal = 10_000.0
    rows = []
    i = 0
    while i < n - 1:
        d = 1 if sig.long[i] else (-1 if sig.short[i] else 0)
        if d == 0:
            i += 1
            continue
        sd = (sig.stop_dist_long if d > 0 else sig.stop_dist_short)[i]
        td = (sig.tp_dist_long if d > 0 else sig.tp_dist_short)[i]
        if not (sd == sd and sd > 0) or bal <= 0:
            i += 1
            continue
        qty = min(bal * 0.01 / sd, 5.0 * bal / c[i])
        e = i + 1
        entry = o[e]
        stop = entry - d * sd
        target = entry + d * td if td == td and td > 0 else d * np.inf
        j = e
        held = 0
        while True:
            if d > 0:
                gs, gt, hs, ht = o[j] <= stop, o[j] >= target, l[j] <= stop, h[j] >= target
            else:
                gs, gt, hs, ht = o[j] >= stop, o[j] <= target, h[j] >= stop, l[j] <= target
            if gs or gt:
                px, x, nxt = o[j], j, j
                break
            if hs:
                px, x, nxt = stop, j, j
                break
            if ht:
                px, x, nxt = target, j, j
                break
            held += 1
            if held >= max_bars:
                if j + 1 >= n:
                    px, x, nxt = c[n - 1], n - 1, n
                else:
                    px, x, nxt = o[j + 1], j + 1, j + 1
                break
            if j + 1 >= n:
                px, x, nxt = c[n - 1], n - 1, n
                break
            j += 1
        pnl = qty * (d * (px - entry) - comm * (entry + px))
        bal += pnl
        rows.append((i, e, x, entry, px, qty, pnl))
        i = nxt
    return pd.DataFrame(rows, columns=["signal_idx", "entry_idx", "exit_idx", "entry_price", "exit_price", "qty", "pnl"])


def third_vs_engine(n_seeds: int) -> dict:
    total = bad = 0
    examples = []
    for seed in range(n_seeds):
        df = random_bars(3000, 1000 + seed, gap_scale=0.02)
        for mode in (1, 2, 3, 4, 5):
            for max_bars in (2, 48):
                p = pp.PineParams(mode=mode, max_bars=max_bars)
                sig = pp.signals(df, p)
                cfg = pp.engine_config("research", p, costs="tv_phase2")
                b = engine.run_backtest(df, sig, cfg).trades
                a = third_implementation(df, sig, max_bars)
                total += max(len(a), len(b))
                same = len(a) == len(b) and (len(a) == 0 or (
                    np.array_equal(a["entry_idx"], b["entry_idx"]) and np.array_equal(a["exit_idx"], b["exit_idx"])
                    and np.allclose(a["exit_price"], b["exit_price"], rtol=0, atol=1e-6)
                    and np.allclose(a["pnl"], b["pnl"], rtol=1e-9, atol=1e-6)))
                if not same:
                    bad += 1
                    if len(examples) < 3:
                        examples.append({"seed": seed, "mode": mode, "max_bars": max_bars, "n_ref": len(a), "n_eng": len(b)})
    return {"runs": n_seeds * 10, "trades_compared": int(total), "runs_with_any_difference": int(bad), "examples": examples}


def split_properties() -> dict:
    rng = np.random.default_rng(3)
    wf_bad = kf_bad = n_wf = n_kf = 0
    for _ in range(400):
        n = int(rng.integers(200, 3000))
        train, test = int(rng.integers(20, n // 2)), int(rng.integers(5, n // 4))
        purge, embargo = int(rng.integers(0, 50)), int(rng.integers(0, 50))
        for anchored in (False, True):
            for sp in stats.walk_forward_splits(n, train=train, test=test, purge=purge, embargo=embargo, anchored=anchored):
                n_wf += 1
                if sp.train.max() >= sp.test.min() - purge - embargo or sp.test.max() - sp.test.min() + 1 != test:
                    wf_bad += 1
        k = int(rng.integers(2, 8))
        for sp in stats.purged_kfold_splits(n, k, purge=purge, embargo=embargo):
            n_kf += 1
            lo, hi = sp.test.min(), sp.test.max()
            near = sp.train[(sp.train >= lo - purge) & (sp.train <= hi + purge + embargo)]
            if near.size or np.intersect1d(sp.train, sp.test).size:
                kf_bad += 1
    # time-span mode with missing bars
    idx = pd.date_range("2020-01-01", periods=5000, freq="1h", tz="UTC").delete(slice(1000, 1100))
    t_bad = 0
    folds = stats.walk_forward_splits(idx, train="60D", test="10D", purge="2D", embargo="1D")
    for sp in folds:
        gap = idx[sp.test[0]] - idx[sp.train[-1]]
        if gap <= pd.Timedelta(days=3):
            t_bad += 1
    return {"walk_forward_folds": n_wf, "walk_forward_violations": wf_bad, "kfold_folds": n_kf, "kfold_violations": kf_bad,
            "time_folds": len(folds), "time_fold_gap_violations": t_bad}


def main() -> None:
    out = {"A_emulator_vs_engine": emulator_vs_engine(12)}
    print(json.dumps(out["A_emulator_vs_engine"], indent=1, default=str), flush=True)
    out["B_third_vs_engine"] = third_vs_engine(12)
    print(json.dumps(out["B_third_vs_engine"], indent=1, default=str), flush=True)
    out["C_splits"] = split_properties()
    print(json.dumps(out["C_splits"], indent=1), flush=True)
    OUT.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
