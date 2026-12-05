"""مراجعة مستقلة (تسرب المستقبل): اختبار سببية شامل لمؤشرات ta.py وإشارات pine_port.

Independent adversarial review, lens = future leakage. Analysis only, no order execution.
DEV and VAL only (the HOLDOUT split is never loaded).

What it does (stronger than the 4-5 cuts used by engine.verify_no_lookahead / 06_integrity.py):
  A. signal-anchored cuts: for EVERY bar s where a mode fires (long or short) in the full run,
     recompute the signals on bars[:s+1] only and require the same row s (signal + distances).
     A one-bar peek that creates signals cannot survive this.
  B. random cuts: at K random cut points compare the last W rows of the truncated run with the
     full run, every column, bit for bit (detects peeks that suppress signals or move distances).
  C. the same for every public ta.* function on real closes (last W values at K cuts).

Run:  python research/review/lookahead/01_causality_exhaustive.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from btcpro.quant import data, ta  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402

OUT = Path(__file__).resolve().parent / "scratch_01_causality.json"
W = 80


def same(a: np.ndarray, b: np.ndarray) -> bool:
    if a.dtype == bool or b.dtype == bool:
        return bool(np.array_equal(a, b))
    return bool(np.array_equal(a, b, equal_nan=True))


def signal_anchored(df: pd.DataFrame, mode: int, max_signals: int | None, rng) -> dict:
    full = pp.signal_frame(df, mode)
    sig = np.flatnonzero((full["long"] | full["short"]).to_numpy())
    if max_signals is not None and sig.size > max_signals:
        sig = np.sort(rng.choice(sig, size=max_signals, replace=False))
    bad = []
    for s in sig:
        part = pp.signal_frame(df.iloc[:s + 1], mode)
        for col in full.columns:
            x, y = part[col].to_numpy()[-1], full[col].to_numpy()[s]
            if not ((x == y) or (isinstance(x, float) and np.isnan(x) and np.isnan(y))):
                bad.append((int(s), col, float(x), float(y)))
    return {"signal_bars_checked": int(sig.size), "mismatches": len(bad), "first": bad[:3]}


def random_cuts(df: pd.DataFrame, mode: int, k_cuts: int, rng) -> dict:
    full = pp.signal_frame(df, mode)
    cuts = np.sort(rng.integers(300, len(df), size=k_cuts))
    bad = 0
    for k in cuts:
        part = pp.signal_frame(df.iloc[:k], mode)
        for col in full.columns:
            if not same(part[col].to_numpy()[-W:], full[col].to_numpy()[k - W:k]):
                bad += 1
    return {"cuts": int(k_cuts), "rows_per_cut": W, "column_mismatches": bad}


def ta_functions(df: pd.DataFrame, k_cuts: int, rng) -> dict:
    c, v = df["close"], df["volume"]
    fns = {
        "sma20": lambda d: ta.sma(d["close"], 20), "ema200": lambda d: ta.ema(d["close"], 200),
        "ema20_first": lambda d: ta.ema(d["close"], 20, seed="first"),
        "rma14": lambda d: ta.rma(d["close"], 14), "wma9": lambda d: ta.wma(d["close"], 9),
        "stdev20": lambda d: ta.stdev(d["close"], 20), "highest20": lambda d: ta.highest(d["high"], 20),
        "lowest20": lambda d: ta.lowest(d["low"], 20), "tr": lambda d: ta.tr(d), "atr14": lambda d: ta.atr(d, 14),
        "rsi14": lambda d: ta.rsi(d["close"], 14), "plus_di": lambda d: ta.dmi(d)[0],
        "minus_di": lambda d: ta.dmi(d)[1], "adx": lambda d: ta.dmi(d)[2],
        "bb_up": lambda d: ta.bb(d["close"])[1], "bb_lo": lambda d: ta.bb(d["close"])[2],
        "crossover": lambda d: ta.crossover(d["close"], ta.ema(d["close"], 20)).astype(float),
        "crossunder": lambda d: ta.crossunder(d["close"], ta.ema(d["close"], 20)).astype(float),
        "vwap": lambda d: ta.vwap(d), "change3": lambda d: ta.change(d["close"], 3),
        "fixnan": lambda d: ta.fixnan(ta.sma(d["close"], 5)), "shift2": lambda d: ta.shift(d["close"], 2),
    }
    del c, v
    full = {name: np.asarray(f(df), dtype="float64") for name, f in fns.items()}
    cuts = np.sort(rng.integers(300, len(df), size=k_cuts))
    out = {}
    for name, f in fns.items():
        bad = 0
        worst = 0.0
        for k in cuts:
            part = np.asarray(f(df.iloc[:k]), dtype="float64")[-W:]
            ref = full[name][k - W:k]
            if not np.array_equal(part, ref, equal_nan=True):
                bad += 1
                with np.errstate(invalid="ignore"):
                    worst = max(worst, float(np.nanmax(np.abs(part - ref) / np.maximum(1e-300, np.abs(ref)))))
        out[name] = {"cuts_with_any_difference": bad, "max_rel_diff": worst}
    return out


def main() -> None:
    rng = np.random.default_rng(20261205)
    val = data.load_klines("1h", "val")
    dev = data.load_klines("1h", "dev")
    val4 = data.load_klines("4h", "val")
    out: dict = {"A_signal_anchored": {}, "B_random_cuts": {}, "C_ta": {}}
    for mode in (1, 2, 3, 4, 5):
        out["A_signal_anchored"][f"val_1h/{mode}"] = signal_anchored(val, mode, None, rng)          # every signal
        out["A_signal_anchored"][f"dev_1h/{mode}"] = signal_anchored(dev, mode, 150, rng)           # sample
        out["A_signal_anchored"][f"val_4h/{mode}"] = signal_anchored(val4, mode, None, rng)
        out["B_random_cuts"][f"val_1h/{mode}"] = random_cuts(val, mode, 150, rng)
        out["B_random_cuts"][f"dev_1h/{mode}"] = random_cuts(dev, mode, 40, rng)
        print(mode, out["A_signal_anchored"][f"val_1h/{mode}"], out["A_signal_anchored"][f"dev_1h/{mode}"],
              out["A_signal_anchored"][f"val_4h/{mode}"], out["B_random_cuts"][f"val_1h/{mode}"],
              out["B_random_cuts"][f"dev_1h/{mode}"], flush=True)
    out["C_ta"]["val_1h"] = ta_functions(val, 200, rng)
    out["C_ta"]["dev_1h_with_gaps"] = ta_functions(dev, 60, rng)
    for k, v in out["C_ta"].items():
        print(k, {n: r for n, r in v.items() if r["cuts_with_any_difference"]} or "all identical")
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
