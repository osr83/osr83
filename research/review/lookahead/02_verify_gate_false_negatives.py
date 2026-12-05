"""مراجعة مستقلة: هل تكشف بوابة engine.verify_no_lookahead التسرب فعلًا؟

Independent adversarial review. Analysis only. DEV/VAL only.

engine.verify_no_lookahead is the gate the engine docstring tells every researcher to run
("Run verify_no_lookahead on every new strategy"). It re-runs the strategy on a handful of
truncated histories (default n_cuts=4). A k-bar peek can only change the last k rows before a
cut, so with boolean signals that fire rarely the gate almost never looks at a row that differs.

This script builds strategies that DO read the future and measures how often the gate lets them
through, on real VAL 1h bars:
  peek_next_close   long when the NEXT bar closes > +0.6 % above this close (pure foresight)
  htf_ffill_leak    4h close joined on the 4h bar's OPEN time and forward-filled onto 1h bars
                    (the classic resample leak): long when the still-forming 4h bar will close
                    > 0.8 % above the current 1h close
  future_extreme    long on the bar that is the lowest low of the NEXT 24 bars as well as the past 24
For each: net R / PF of the leaking strategy (so nobody doubts that it leaks), the verdict of
the gate with its default cuts, with the n_cuts=5 the forensics used, and the pass rate over
300 random 4-cut sets.

Run:  python research/review/lookahead/02_verify_gate_false_negatives.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from btcpro.quant import data, engine, ta  # noqa: E402

OUT = Path(__file__).resolve().parent / "scratch_02_gate.json"


def peek_next_close(df: pd.DataFrame):
    atr = ta.atr(df, 14)
    nxt = df["close"].shift(-1)                                   # THE FUTURE
    return engine.make_signals(df, long=(nxt > df["close"] * 1.006), stop_dist=1.5 * atr, tp_dist=3.0 * atr)


def htf_ffill_leak(df: pd.DataFrame):
    atr = ta.atr(df, 14)
    h4 = df["close"].resample("4h", label="left", closed="left").last()   # labelled by OPEN time
    leaked = h4.reindex(df.index, method="ffill")                 # visible from the first hour: leak
    return engine.make_signals(df, long=(leaked > df["close"] * 1.008), stop_dist=1.5 * atr, tp_dist=3.0 * atr)


def future_extreme(df: pd.DataFrame):
    atr = ta.atr(df, 14)
    low = df["low"]
    fwd_min = low[::-1].rolling(24, min_periods=1).min()[::-1]    # min of this and the NEXT 23 lows
    back_min = low.rolling(24, min_periods=24).min()
    return engine.make_signals(df, long=(low <= fwd_min) & (low <= back_min), stop_dist=1.5 * atr, tp_dist=3.0 * atr)


def causal_control(df: pd.DataFrame):
    atr = ta.atr(df, 14)
    e = ta.ema(df["close"], 20)
    return engine.make_signals(df, long=ta.crossover(df["close"], e), short=ta.crossunder(df["close"], e),
                               stop_dist=1.5 * atr, tp_dist=3.0 * atr)


def gate(df, strat, cfg, **kw) -> tuple[bool, str]:
    try:
        engine.verify_no_lookahead(df, strat, cfg, **kw)
        return True, ""
    except AssertionError as exc:
        return False, str(exc)[:160]


def main() -> None:
    df = data.load_klines("1h", "val")
    cfg = engine.BTConfig.research("exness_base", time_stop_bars=48)
    rng = np.random.default_rng(7)
    n = len(df)
    random_sets = [sorted(int(x) for x in rng.integers(500, n - 1, size=4)) for _ in range(300)]
    out = {}
    for strat in (peek_next_close, htf_ffill_leak, future_extreme, causal_control):
        res = engine.run_backtest(df, strat, cfg)
        m = res.metrics
        ok_default, why_default = gate(df, strat, cfg)
        ok_5, why_5 = gate(df, strat, cfg, n_cuts=5)
        passed = sum(gate(df, strat, cfg, cuts=c)[0] for c in random_sets)
        sig = engine.as_signals(strat, df)
        out[strat.__name__] = {
            "signal_bars": int((sig.long | sig.short).sum()), "signal_share_pct": float((sig.long | sig.short).mean() * 100),
            "trades": m["n_trades"], "net_r": m["net_r"], "profit_factor": m["profit_factor"], "win_rate": m["win_rate"],
            "return_pct": m["return_pct"],
            "gate_default_4_cuts_passes": ok_default, "gate_default_msg": why_default,
            "gate_5_cuts_passes": ok_5, "gate_5_msg": why_5,
            "random_4_cut_sets": len(random_sets), "random_sets_passed": int(passed),
            "false_negative_rate_pct": float(passed / len(random_sets) * 100.0),
        }
        print(strat.__name__, json.dumps(out[strat.__name__], default=str), flush=True)
    OUT.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
