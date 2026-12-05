"""مراجعة مستقلة: (أ) معاملات "مدة الشمعة" غير المتحقَّق منها، (ب) بوابة كشف تسرب أقوى مقترحة.

Independent adversarial review. Analysis only. VAL only.

A. Arguments that decide WHEN a bar counts as closed are trusted blindly:
   * ta.htf_asof(htf, ltf_index, htf_minutes, ltf_minutes): a wrong htf_minutes (60 for a 4h
     series) silently publishes each 4h close 3 hours early;
   * data.load_macro() is indexed by session DATE; joining on that index (reindex/ffill, the
     natural pandas idiom) shows a day's close from 00:00 UTC of the same day, about 21 hours
     before it exists. Only the ``available_at`` column is safe.
   Both are measured here on real VAL bars, together with what engine.verify_no_lookahead says
   about a strategy built on the leaked series.
B. A stronger gate, to show the fix is cheap: many signals-only cuts instead of 4 full re-runs:
   k = s+1 for a sample of signal bars s (catches peeks that CREATE signals) plus random cuts
   compared on their last rows (catches peeks that SUPPRESS signals or move distances).
   Detection rate and runtime on the three leaking strategies of 02_verify_gate_false_negatives.

Run:  python research/review/lookahead/08_footguns_and_stronger_gate.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from btcpro.quant import data, engine, ta  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "scratch_08_footguns.json"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- B. stronger gate

def strong_lookahead_check(df: pd.DataFrame, strategy, *, n_signal_cuts: int = 120, n_random_cuts: int = 120,
                           tail: int = 300, seed: int = 0) -> dict:
    """Signals-only truncation test with many cuts. Returns {"ok", "cuts", "first_failure"}."""
    full = engine.as_signals(strategy, df)
    n = len(df)
    rng = np.random.default_rng(seed)
    sig_bars = np.flatnonzero(full.long | full.short)
    sig_bars = sig_bars[sig_bars < n - 1]
    if sig_bars.size > n_signal_cuts:
        sig_bars = rng.choice(sig_bars, size=n_signal_cuts, replace=False)
    cuts = sorted(set((sig_bars + 1).tolist()) | set(int(x) for x in rng.integers(max(2, n // 20), n, size=n_random_cuts)))
    for k in cuts:
        part = engine.as_signals(strategy, df.iloc[:k])
        lo = max(0, k - tail)
        for f in fields(engine.Signals):
            a, b = getattr(part, f.name), getattr(full, f.name)
            if a is None or b is None:
                if (a is None) != (b is None):
                    return {"ok": False, "cuts": len(cuts), "first_failure": f"{f.name} appears/disappears at cut {k}"}
                continue
            a, b = a[lo:k], b[lo:k]
            same = (a == b) if a.dtype == bool else (np.isclose(a, b, rtol=1e-9, atol=0.0) | (np.isnan(a) & np.isnan(b)))
            if not same.all():
                bad = lo + int(np.flatnonzero(~same)[0])
                return {"ok": False, "cuts": len(cuts), "first_failure": f"{f.name} at bar {bad} changes at cut {k}"}
    return {"ok": True, "cuts": len(cuts), "first_failure": None}


def main() -> None:
    h1 = data.load_klines("1h", "val")
    h4 = data.load_klines("4h", "val")
    out: dict = {}

    # ---- A1. htf_asof with a wrong bar length
    good = ta.htf_asof(h4["close"], h1.index, 240, 60)
    wrong = ta.htf_asof(h4["close"], h1.index, 60, 60)             # 4h series declared as 1h
    differs = (wrong != good) & ~(wrong.isna() & good.isna())
    # is the wrong value the close of the 4h bar that is still forming at the decision time?
    forming_close = h4["close"].reindex(h1.index.floor("4h")).to_numpy()
    decide = h1.index + pd.Timedelta(hours=1)
    still_forming = (decide < h1.index.floor("4h") + pd.Timedelta(hours=4))
    leaked = still_forming & np.isclose(wrong.to_numpy(), forming_close)
    out["htf_asof_wrong_minutes"] = {
        "h1_bars": int(len(h1)), "rows_that_differ_from_correct": int(differs.sum()),
        "rows_showing_a_4h_close_before_it_exists": int(leaked.sum()),
        "share_pct": float(leaked.mean() * 100.0), "error_raised": False,
    }

    def strat_wrong_htf(df):
        atr = ta.atr(df, 14)
        c4 = df["close"].resample("4h", label="left", closed="left").last()
        x = ta.htf_asof(c4, df.index, 60, 60)                      # the mistake
        return engine.make_signals(df, long=(x > df["close"] * 1.008), stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    cfg = engine.BTConfig.research("exness_base", time_stop_bars=48)
    res = engine.run_backtest(h1, strat_wrong_htf, cfg)
    try:
        engine.verify_no_lookahead(h1, strat_wrong_htf, cfg)
        gate = "PASSES"
    except AssertionError as exc:
        gate = "caught: " + str(exc)[:100]
    out["htf_asof_wrong_minutes"].update({"strategy_trades": res.metrics["n_trades"], "strategy_pf": res.metrics["profit_factor"],
                                          "strategy_return_pct": res.metrics["return_pct"], "verify_no_lookahead": gate})

    # ---- A2. macro joined on its index (session date) instead of available_at
    for name in ("ndx", "dxy"):
        m = data.load_macro(name, "val")
        naive = m["close"].reindex(h1.index, method="ffill")                       # join on DATE
        safe = pd.merge_asof(pd.DataFrame({"t": h1.index + pd.Timedelta(hours=1)}),   # decision time
                             m[["available_at", "close"]].sort_values("available_at"),
                             left_on="t", right_on="available_at", direction="backward")["close"].to_numpy()
        nv = naive.to_numpy()
        both = ~np.isnan(nv) & ~np.isnan(safe)
        early = both & (nv != safe)
        # how early: decision time vs available_at of the row the naive join used
        used_date = pd.Series(m.index, index=m.index).reindex(h1.index, method="ffill")
        avail = pd.DatetimeIndex(used_date.to_numpy(), tz="UTC") + pd.Timedelta(days=1)
        lead_h = ((avail - (h1.index + pd.Timedelta(hours=1))) / pd.Timedelta(hours=1)).to_numpy()
        out[f"macro_{name}_naive_date_join"] = {
            "h1_bars_compared": int(both.sum()), "bars_with_a_close_not_yet_available": int(early.sum()),
            "share_pct": float(early.sum() / both.sum() * 100.0),
            "max_hours_before_available": float(np.nanmax(np.where(early, lead_h, np.nan))),
            "median_hours_before_available": float(np.nanmedian(np.where(early, lead_h, np.nan))),
        }
    print(json.dumps(out, indent=1, default=str), flush=True)

    # ---- B. stronger gate on the leaking strategies
    m02 = _load("02_verify_gate_false_negatives")
    strong = {}
    for strat in (m02.peek_next_close, m02.htf_ffill_leak, m02.future_extreme, strat_wrong_htf, m02.causal_control):
        t0 = time.perf_counter()
        caught = 0
        runs = 20
        first = None
        for seed in range(runs):
            r = strong_lookahead_check(h1, strat, seed=seed)
            caught += (not r["ok"])
            first = first or r["first_failure"]
        strong[strat.__name__] = {"runs": runs, "flagged": caught, "seconds_per_run": (time.perf_counter() - t0) / runs,
                                  "cuts": r["cuts"], "example": first}
        print(strat.__name__, strong[strat.__name__], flush=True)
    out["stronger_gate"] = strong
    OUT.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
