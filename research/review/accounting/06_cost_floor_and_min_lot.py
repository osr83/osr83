"""مراجعة مستقلة: أثر أرضية السبريد 6.4$ على أسعار 2019-2023، وأثر أقل لوت على حساب صغير.

Arithmetic on the trade lists of ALREADY-LOGGED runs (protocol rules, 1h, exness_base, DEV and VAL).
No new strategy variant is evaluated: the same trades are only re-costed per trade, in R units
(cost in R = round-trip cost per BTC / stop distance, which does not depend on position size).

A. The protocol's spread is max(6.4 USD, 1.5 bps of price). 6.4 USD was read from one screenshot at
   a BTC price near 43,500 (1.47 bps). On DEV prices (3,400 .. 69,000) the USD floor is the binding
   term: how many bps does the preset charge per year, and how much of the DEV cost is the floor?
B. Exness minimum lot 0.01 BTC (unconfirmed) and lot step 0.01: for an account of K USD risking 1 %,
   which share of the trades could be placed at all, and how far does the 0.01 step move the risk?
   (qty scales linearly with equity, so qty_K = qty_10000 * K / 10000 on the same R path.)

DEV / VAL only. The HOLDOUT split is never loaded. Nothing is appended to research/trials.jsonl.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from btcpro.quant import data, engine  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402


def run(mode: int, df: pd.DataFrame, src: pd.DataFrame) -> pd.DataFrame:
    p = pp.PineParams(mode=mode)
    f = pp.signal_frame(src, p).loc[df.index]
    sig = engine.make_signals(df, long=f["long"], short=f["short"], stop_dist_long=f["stop_dist_long"],
                              stop_dist_short=f["stop_dist_short"], tp_dist_long=f["tp_dist_long"],
                              tp_dist_short=f["tp_dist_short"])
    return engine.run_backtest(df, sig, pp.engine_config("research", p, costs="exness_base")).trades


def main() -> None:
    dev, val = data.load_klines("1h", "dev"), data.load_klines("1h", "val")
    both = pd.concat([dev, val])
    print("== A. exness_base on DEV: what the 6.4 USD floor charges")
    rows = []
    for mode in (1, 2, 3, 4, 5):
        t = run(mode, dev, dev)
        e, x, sd = t["entry_price"].to_numpy(), t["exit_price"].to_numpy(), t["stop_dist"].to_numpy()
        target = (t["exit_reason"] == "target").to_numpy()
        # per BTC, written here (not read from the engine's cost columns)
        spread_floor = (np.maximum(6.4, e * 1.5e-4) + np.maximum(6.4, x * 1.5e-4)) / 2.0
        spread_rel = (e * 1.5e-4 + x * 1.5e-4) / 2.0
        slip = e * 1e-4 + np.where(target, 0.0, x * 1e-4)
        cost_r = (spread_floor + slip) / sd
        cost_r_rel = (spread_rel + slip) / sd
        engine_cost_r = (t["r_gross"] - t["r_multiple"]).to_numpy()
        year = pd.DatetimeIndex(t["exit_time"]).year
        g = pd.DataFrame({"year": year, "price": e, "bps": (spread_floor + slip) / e * 1e4, "bps_rel": (spread_rel + slip) / e * 1e4,
                          "cost_r": cost_r, "cost_r_rel": cost_r_rel, "gross_r": t["r_gross"].to_numpy()})
        by = g.groupby("year").agg(trades=("price", "size"), price=("price", "median"), bps=("bps", "mean"),
                                   bps_no_floor=("bps_rel", "mean"), cost_r=("cost_r", "mean"),
                                   cost_r_no_floor=("cost_r_rel", "mean"), gross_r=("gross_r", "mean"))
        if mode in (2, 5):
            print(f"mode {mode} by exit year (engine cost check: max |cost_r - engine| = {np.abs(cost_r - engine_cost_r).max():.1e})")
            print(by.round(3).to_string())
        rows.append({"mode": mode, "trades": len(t), "gross R/trade": g["gross_r"].mean(),
                     "cost R/trade (preset)": cost_r.mean(), "cost R/trade (1.5 bps only)": cost_r_rel.mean(),
                     "net R/trade (preset)": (g["gross_r"] - cost_r).mean(),
                     "net R/trade stress2x (preset)": (g["gross_r"] - 2 * cost_r).mean(),
                     "net R/trade stress2x (1.5 bps only)": (g["gross_r"] - 2 * cost_r_rel).mean(),
                     "share of cost due to the floor %": (cost_r.sum() - cost_r_rel.sum()) / cost_r.sum() * 100})
    print(pd.DataFrame(rows).set_index("mode").round(4).to_string())

    print("\n== B. minimum lot 0.01 BTC / lot step 0.01 at 1 % risk (VAL, protocol rules, exness_base)")
    rows = []
    for mode in (1, 2, 3, 4, 5):
        t = run(mode, val, both)
        qty10k = (t["qty"] / t["equity_before"] * 10_000.0).to_numpy()       # size per 10,000 USD of equity
        for cap in (100.0, 500.0, 1_000.0, 2_000.0, 5_000.0, 10_000.0):
            q = qty10k * cap / 10_000.0
            floored = np.floor(q / 0.01 + 1e-9) * 0.01
            ok = floored >= 0.01
            risk = np.where(ok, floored / q, np.nan)                         # actual risk as a share of the intended 1 %
            rows.append({"mode": mode, "equity USD": cap, "trades": len(t), "refused (below 0.01) %": (~ok).mean() * 100,
                         "median risk of placed (% of equity)": np.nanmedian(risk) if ok.any() else np.nan,
                         "min risk of placed": np.nanmin(risk) if ok.any() else np.nan})
        if mode == 5:
            sd = t["stop_dist"].to_numpy()
            print(f"mode 5: stop distance USD min/median/max {sd.min():.0f}/{np.median(sd):.0f}/{sd.max():.0f}; "
                  f"equity needed so that 0.01 BTC risks <= 1 %: median trade {np.median(sd):.0f} USD, every trade {sd.max():.0f} USD")
    print(pd.DataFrame(rows).pivot(index="equity USD", columns="mode", values="refused (below 0.01) %").round(1).to_string())
    print("median actual risk of the placed trades, as a multiple of the intended 1 % (lot step 0.01):")
    print(pd.DataFrame(rows).pivot(index="equity USD", columns="mode", values="median risk of placed (% of equity)").round(3).to_string())


if __name__ == "__main__":
    main()
