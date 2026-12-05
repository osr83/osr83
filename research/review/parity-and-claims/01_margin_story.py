"""Reviewer check 01: is "the margin flaw removed the better trades in modes 2 and 5" a robust
finding or a VAL-period accident?  (docs/FORENSICS.md sections 2 and 11.)

A. Reproduce the lead's kept/dropped split on the Phase-2 period (engine step C trades).
B. Permutation test: is the kept-vs-dropped difference in R/trade larger than a random split of
   the same sizes would give?  Welch t as well.
C. Same split on DEV (2019-2023), which the Phase-2 test never saw.
D. As-run (100% margin, reject) versus intended (5x cap) on DEV: did the flaw hurt there too?
E. The loss attribution arithmetic (44% / 37% / 19%) versus the measured A -> B waterfall.

DEV and VAL only. Nothing is written to research/trials.jsonl (reviewer diagnostics; reported).
Output: scratch_01_margin_story.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from btcpro.quant import data, engine  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402

MODES = (1, 2, 3, 4, 5)


def split_stats(t: pd.DataFrame, rng: np.random.Generator, n_perm: int = 20000) -> dict:
    lev = (t["qty"] * t["entry_price"] / t["equity_before"]).to_numpy()
    r = t["r_multiple"].to_numpy()
    kept, drop = r[lev <= 1.0], r[lev > 1.0]
    out = {"n_kept": int(kept.size), "n_dropped": int(drop.size),
           "r_kept": float(kept.mean()) if kept.size else None,
           "r_dropped": float(drop.mean()) if drop.size else None}
    if kept.size > 1 and drop.size > 1:
        diff = drop.mean() - kept.mean()
        se = np.sqrt(kept.var(ddof=1) / kept.size + drop.var(ddof=1) / drop.size)
        # permutation: random relabelling of the same trades
        perm = np.empty(n_perm)
        k = drop.size
        for i in range(n_perm):
            idx = rng.permutation(r.size)
            perm[i] = r[idx[:k]].mean() - r[idx[k:]].mean()
        out.update({"diff_dropped_minus_kept": float(diff), "welch_t": float(diff / se),
                    "perm_p_two_sided": float((1 + np.sum(np.abs(perm) >= abs(diff))) / (n_perm + 1)),
                    "se_dropped": float(drop.std(ddof=1) / np.sqrt(drop.size)),
                    "t_dropped_vs_zero": float(drop.mean() / (drop.std(ddof=1) / np.sqrt(drop.size)))})
    return out


def main() -> None:
    rng = np.random.default_rng(12345)
    val = data.load_klines("1h", "val")
    bars = pp.tv_phase2_bars(val)
    dev = data.load_klines("1h", "dev")
    out: dict = {"phase2_period": {}, "dev": {}, "dev_as_run_vs_intended": {}, "phase2_as_run_vs_intended": {}}
    n_runs = 0
    for mode in MODES:
        p = pp.PineParams(mode=mode)
        cfg_c = pp.engine_config("tv_intended", p)
        cfg_a = pp.engine_config("tv_as_run", p)
        for name, df in (("phase2_period", bars), ("dev", dev)):
            sig = pp.signals(df, p)
            res_c = engine.run_backtest(df, sig, cfg_c)
            res_a = engine.run_backtest(df, sig, cfg_a)
            n_runs += 2
            out[name][mode] = split_stats(res_c.trades, rng)
            key = "dev_as_run_vs_intended" if name == "dev" else "phase2_as_run_vs_intended"
            ta_, tc = res_a.trades, res_c.trades
            out[key][mode] = {
                "as_run": {"n": int(len(ta_)), "net": float(ta_["pnl"].sum()), "r_per_trade": float(ta_["r_multiple"].mean()),
                           "rejected": int(len(res_a.rejected)), "pf": res_a.metrics["profit_factor"]},
                "intended": {"n": int(len(tc)), "net": float(tc["pnl"].sum()), "r_per_trade": float(tc["r_multiple"].mean()),
                             "pf": res_c.metrics["profit_factor"]},
            }
    out["n_unlogged_backtests"] = n_runs

    # E. attribution arithmetic from the lead's own decomposition.json
    dec = json.loads((ROOT / "research/forensics/results/decomposition.json").read_text(encoding="utf-8"))
    A = "A as run in TradingView (100% margin, emulator)"
    B = "B margin fixed: 5x cap as intended (emulator, margin 20%)"
    att = {}
    for m in map(str, MODES):
        a, b = dec["waterfall"][m][A], dec["waterfall"][m][B]
        att[m] = {"net_A": a["net"], "net_B": b["net"], "margin_fix_effect_net": b["net"] - a["net"],
                  "gross_A": a["gross_before_costs"], "gross_B": b["gross_before_costs"],
                  "commission_A": a["commission"], "commission_B": b["commission"]}
    tot_A = sum(v["net_A"] for v in att.values())
    tot_B = sum(v["net_B"] for v in att.values())
    out["attribution"] = {
        "per_mode": att, "total_net_A": tot_A, "total_net_B": tot_B,
        "margin_fix_effect_basket": tot_B - tot_A,
        "margin_fix_effect_as_share_of_loss_pct": (tot_B - tot_A) / -tot_A * 100.0,
        "doc_margin_bucket_usd": -(att["2"]["gross_A"] + att["5"]["gross_A"]),
        "doc_margin_bucket_pct": -(att["2"]["gross_A"] + att["5"]["gross_A"]) / -tot_A * 100.0,
        "effect_modes_2_5_only": att["2"]["margin_fix_effect_net"] + att["5"]["margin_fix_effect_net"],
        "effect_modes_1_3_4_only": sum(att[m]["margin_fix_effect_net"] for m in "134"),
        "commission_total_A": sum(v["commission_A"] for v in att.values()),
        "commission_total_B": sum(v["commission_B"] for v in att.values()),
    }
    (HERE / "scratch_01_margin_story.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
