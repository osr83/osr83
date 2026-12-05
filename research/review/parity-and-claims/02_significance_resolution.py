"""Reviewer check 02: are the p-values of docs/FORENSICS.md section 9 measured, or are they the
resolution floor of a 2,000-run Monte Carlo?

With n_runs = 2000 the smallest p the benchmark can return is 1/2001 = 0.0005. Holm with the
registry denominator (486) multiplies it by 486 -> 0.243: no test could pass that correction
whatever the data say. Here the same benchmark (same function, same config) is re-run
  (a) with 10 different seeds at n_runs = 2000  -> spread of p and of the Holm(25) figure,
  (b) once with many more runs                  -> the p-value actually resolved.
Also: (c) is the mode-3 random benchmark "the same exits"?  (target/stop ratio of the strategy's
bars versus the bars a random entry lands on).

DEV / VAL only; no registry writes (the benchmark is not a strategy variant; the strategy runs it
mirrors are already logged by the lead).
Output: scratch_02_significance.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from btcpro.quant import data, engine, stats  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402


def frames(tf: str):
    dev, val = data.load_klines(tf, "dev"), data.load_klines(tf, "val")
    return {"dev": (dev, dev), "val": (val, pd.concat([dev, val]))}


def warm(full, part, p):
    f = pp.signal_frame(full, p).loc[part.index]
    return engine.make_signals(part, long=f["long"], short=f["short"],
                               stop_dist_long=f["stop_dist_long"], stop_dist_short=f["stop_dist_short"],
                               tp_dist_long=f["tp_dist_long"], tp_dist_short=f["tp_dist_short"])


def main() -> None:
    out: dict = {"seed_spread_n2000": {}, "high_resolution": {}, "mode3_payoff": {}}
    targets = [("1h", "dev", 2, 40_000), ("1h", "dev", 5, 40_000), ("4h", "dev", 2, 400_000), ("4h", "dev", 5, 40_000)]
    cache = {}
    for tf, split, mode, n_big in targets:
        if tf not in cache:
            cache[tf] = frames(tf)
        df, src = cache[tf][split]
        p = pp.PineParams(mode=mode)
        cfg = pp.engine_config("research", p, costs="exness_base")
        sig = warm(src, df, p)
        res = engine.run_backtest(df, sig, cfg)
        key = f"{tf}/{split}/{mode}"
        ps = []
        for seed in range(10):
            rb = stats.random_entry_benchmark(df, sig, cfg, n_runs=2000, seed=seed, result=res)
            ps.append(rb.p_value)
        out["seed_spread_n2000"][key] = {"p_values": ps, "counts_ge": [round(x * 2001 - 1) for x in ps],
                                         "min": min(ps), "max": max(ps)}
        t0 = time.time()
        rb = stats.random_entry_benchmark(df, sig, cfg, n_runs=n_big, seed=1234, result=res)
        null = rb.null_net_r
        z = (rb.observed_net_r - null.mean()) / null.std(ddof=1)
        out["high_resolution"][key] = {
            "n_runs": n_big, "p_value": rb.p_value, "count_ge": int(np.sum(null >= rb.observed_net_r)),
            "observed_net_r": rb.observed_net_r, "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
            "z": float(z), "holm_floor_25": 25 / (n_big + 1), "holm_floor_486": 486 / (n_big + 1),
            "p_times_25": min(1.0, rb.p_value * 25), "p_times_24": min(1.0, rb.p_value * 24),
            "p_times_486": min(1.0, rb.p_value * 486), "seconds": time.time() - t0}
        print(key, json.dumps(out["seed_spread_n2000"][key]), json.dumps(out["high_resolution"][key]), flush=True)

    # (c) mode 3: payoff geometry of strategy bars vs all eligible bars
    for split in ("dev", "val"):
        df, src = cache["1h"][split]
        p = pp.PineParams(mode=3)
        f = pp.signal_frame(src, p).loc[df.index]
        ratio_l = (f["tp_dist_long"] / f["stop_dist_long"]).to_numpy()
        ratio_s = (f["tp_dist_short"] / f["stop_dist_short"]).to_numpy()
        lg, sh = f["long"].to_numpy(), f["short"].to_numpy()
        strat = np.concatenate([ratio_l[lg], ratio_s[sh]])
        allb = np.concatenate([ratio_l[np.isfinite(ratio_l)], ratio_s[np.isfinite(ratio_s)]])
        out["mode3_payoff"][split] = {
            "signal_bars": int(strat.size), "tp_over_stop_median_signal_bars": float(np.median(strat)),
            "tp_over_stop_mean_signal_bars": float(strat.mean()),
            "tp_over_stop_median_all_bars": float(np.median(allb)), "tp_over_stop_mean_all_bars": float(allb.mean()),
            "share_all_bars_at_floor_0.5atr_pct": float(np.mean(np.isclose(allb, 0.5 / 1.5)) * 100.0),
            "share_signal_bars_at_floor_pct": float(np.mean(np.isclose(strat, 0.5 / 1.5)) * 100.0)}
    print(json.dumps(out["mode3_payoff"], indent=1))
    (HERE / "scratch_02_significance.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
