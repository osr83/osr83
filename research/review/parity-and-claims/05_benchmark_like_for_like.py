"""Reviewer check 05: two rows of docs/FORENSICS.md section 9 where the random-entry benchmark does
not compare like with like.

(i) Mode 3 (mean reversion). The target of a mode-3 trade is max(|bbMid - close|, 0.5*ATR). On the
    strategy's own signal bars (close outside the band) that is about 2 x the stop; on the bars a
    RANDOM entry lands on it is the 0.5*ATR floor two times out of three, i.e. a target of one
    third of the stop. "Same exits" is therefore not true for mode 3. Here the benchmark is
    repeated with a like-for-like null: random bars get target = k * stop, k = the DEV median
    target/stop ratio of the strategy's signal bars (signal bars keep their real target).
(ii) Mode 4 "as run". The lead's eligibility mask requires the long AND the short stop to be
    >= 1% of price; mode 4's stop depends on the wick, so only 8.4% of bars pass and the random
    histories can place ~131 trades against the strategy's 241. Here eligibility is per side
    (a long needs only the long stop >= 1%).

Same function (stats.random_entry_benchmark), same config, 2000 runs x 5 seeds.
DEV / VAL only; no registry writes.  Output: scratch_05_benchmark.json
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from btcpro.quant import data, engine, stats  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)


def warm_frame(full, part, p):
    return pp.signal_frame(full, p).loc[part.index]


def to_signals(part, f):
    return engine.make_signals(part, long=f["long"], short=f["short"],
                               stop_dist_long=f["stop_dist_long"], stop_dist_short=f["stop_dist_short"],
                               tp_dist_long=f["tp_dist_long"], tp_dist_short=f["tp_dist_short"])


def summarise(df, sig_null, cfg, res, eligible=None) -> dict:
    ps, pm, nm, nt = [], [], [], []
    for seed in SEEDS:
        rb = stats.random_entry_benchmark(df, sig_null, cfg, n_runs=2000, seed=seed, result=res, eligible=eligible)
        ps.append(rb.p_value)
        pm.append(rb.p_value_mean_r)
        nm.append(float(np.nanmean(rb.null_mean_r)))
        nt.append(float(rb.null_n_trades.mean()))
    return {"p_net_r_by_seed": ps, "p_mean_r_by_seed": pm, "null_mean_r": float(np.mean(nm)),
            "null_trades_mean": float(np.mean(nt)), "observed_mean_r": float(res.trades["r_multiple"].mean()),
            "observed_trades": int(len(res.trades))}


def main() -> None:
    dev, val = data.load_klines("1h", "dev"), data.load_klines("1h", "val")
    both = pd.concat([dev, val])
    out: dict = {"mode3": {}, "mode4_as_run": {}}

    # ---------------- (i) mode 3
    p3 = pp.PineParams(mode=3)
    cfg = pp.engine_config("research", p3, costs="exness_base")
    f_dev = warm_frame(dev, dev, p3)
    lg, sh = f_dev["long"].to_numpy(), f_dev["short"].to_numpy()
    ratio = np.concatenate([(f_dev["tp_dist_long"] / f_dev["stop_dist_long"]).to_numpy()[lg],
                            (f_dev["tp_dist_short"] / f_dev["stop_dist_short"]).to_numpy()[sh]])
    k = float(np.median(ratio))                           # from DEV only
    out["mode3"]["k_dev_median_tp_over_stop"] = k
    for split, (df, src) in {"dev": (dev, dev), "val": (val, both)}.items():
        f = warm_frame(src, df, p3)
        sig = to_signals(df, f)
        res = engine.run_backtest(df, sig, cfg)
        as_reported = summarise(df, sig, cfg, res)
        g = f.copy()
        is_l, is_s = g["long"].to_numpy(), g["short"].to_numpy()
        g["tp_dist_long"] = np.where(is_l, g["tp_dist_long"], k * g["stop_dist_long"])
        g["tp_dist_short"] = np.where(is_s, g["tp_dist_short"], k * g["stop_dist_short"])
        like = summarise(df, to_signals(df, g), cfg, res)
        out["mode3"][split] = {"benchmark_as_in_the_report": as_reported, "like_for_like_target": like}

    # ---------------- (ii) mode 4 as run, per-side eligibility
    bars = pp.tv_phase2_bars(val)
    p4 = pp.PineParams(mode=4)
    cfg4 = pp.engine_config("tv_as_run", p4)
    f = pp.signal_frame(bars, p4)
    sig = to_signals(bars, f)
    res = engine.run_backtest(bars, sig, cfg4)
    c = bars["close"].to_numpy()
    both_sides = ((f["stop_dist_long"] / c >= 0.01) & (f["stop_dist_short"] / c >= 0.01)).to_numpy()
    lead = summarise(bars, sig, cfg4, res, eligible=both_sides)
    g = f.copy()
    g["stop_dist_long"] = np.where(g["stop_dist_long"] / c >= 0.01, g["stop_dist_long"], np.nan)
    g["stop_dist_short"] = np.where(g["stop_dist_short"] / c >= 0.01, g["stop_dist_short"], np.nan)
    per_side = summarise(bars, to_signals(bars, g), cfg4, res)
    out["mode4_as_run"] = {
        "eligible_share_both_sides_pct": float(both_sides.mean() * 100),
        "eligible_share_long_pct": float(np.isfinite(g["stop_dist_long"]).mean() * 100),
        "eligible_share_short_pct": float(np.isfinite(g["stop_dist_short"]).mean() * 100),
        "benchmark_as_in_the_report": lead, "per_side_eligibility": per_side}
    (HERE / "scratch_05_benchmark.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
