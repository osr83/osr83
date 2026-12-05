"""مراجعة مستقلة: مقارنة تفاضلية عشوائية بين المحرك والمحاكي المستقل على بيانات اصطناعية قاسية.

Differential fuzz: btcpro.quant.engine.run_backtest vs indep_sim.simulate on SYNTHETIC bars built to
hit the paths the real forensic runs rarely or never hit: opening gaps through the stop/target,
stop and target inside one bar, the leverage cap binding, lot step / min lot refusals,
compounding off, end-of-data closes, every cost component at once.
No market data is read here (nothing from data/market, nothing from the HOLDOUT split).

Usage: python research/review/accounting/02_fuzz_differential.py [--cases 400]
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import indep_sim as ind  # noqa: E402
from btcpro.quant import engine  # noqa: E402


def synth(rng: np.random.Generator, n: int, gap_prob: float = 0.08):
    """Random-walk hourly bars with frequent opening gaps and fat intrabar ranges."""
    close = np.empty(n)
    open_ = np.empty(n)
    high = np.empty(n)
    low = np.empty(n)
    prev = 30_000.0 * np.exp(rng.normal(0, 0.3))
    for i in range(n):
        gap = rng.normal(0, 0.012) if rng.random() < gap_prob else 0.0
        o = prev * np.exp(gap)
        c = o * np.exp(rng.normal(0, 0.006))
        h = max(o, c) * np.exp(abs(rng.normal(0, 0.004)))
        l = min(o, c) * np.exp(-abs(rng.normal(0, 0.004)))
        open_[i], close[i], high[i], low[i] = o, c, h, l
        prev = c
    idx = pd.date_range("2021-03-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def one_case(rng: np.random.Generator, combo: dict, n: int = 600) -> dict:
    df = synth(rng, n)
    c = df["close"].to_numpy()
    long = rng.random(n) < 0.06
    short = (rng.random(n) < 0.06) & ~long
    # stop distances from 0.05% (cap binds hard) to 2% of price; a few NaN
    sd = c * np.exp(rng.uniform(np.log(0.0005), np.log(0.02), size=n))
    sd[rng.random(n) < 0.02] = np.nan
    td = sd * rng.choice([0.5, 1.0, 2.0, 3.0], size=n)
    sig = engine.make_signals(df, long=long, short=short, stop_dist=sd, tp_dist=td)

    costs = engine.CostModel(name="fuzz", commission_pct=combo["commission_pct"], spread_usd=combo["spread_usd"],
                             spread_bps=combo["spread_bps"], slippage_bps=combo["slippage_bps"])
    cfg = engine.BTConfig(
        initial_capital=combo["capital"], costs=costs, fill="next_open", sizing="risk", risk_pct=combo["risk_pct"],
        compounding=combo["compounding"], max_leverage=combo["max_lev"],
        on_leverage_cap="cap" if combo["lev_mode"] == "cap" else "reject",
        leverage_price="signal_close" if combo["lev_mode"] == "cap" else "fill",
        min_lot=combo["min_lot"], lot_step=combo["lot_step"], anchor=combo["anchor"], intrabar=combo["intrabar"],
        exit_active_from=combo["bracket_from"], time_stop_bars=combo["time_stop"], time_stop_fill="next_open",
        close_at_end=combo["close_at_end"])
    res = engine.run_backtest(df, sig, cfg)
    rules = ind.Rules(capital=combo["capital"], risk_pct=combo["risk_pct"], max_lev=combo["max_lev"],
                      lev_mode=combo["lev_mode"], anchor=combo["anchor"], bracket_from=combo["bracket_from"],
                      intrabar=combo["intrabar"], time_stop=combo["time_stop"], close_at_end=combo["close_at_end"],
                      spread_usd=combo["spread_usd"], spread_bps=combo["spread_bps"], slippage_bps=combo["slippage_bps"],
                      commission_pct=combo["commission_pct"], min_lot=combo["min_lot"], lot_step=combo["lot_step"],
                      compounding=combo["compounding"])
    o, h, l, cc = (df[k].to_numpy().tolist() for k in ("open", "high", "low", "close"))
    trades, rejected, eq, open_at_end = ind.simulate(o, h, l, cc, long.tolist(), short.tolist(), sd.tolist(), sd.tolist(),
                                                     td.tolist(), td.tolist(), rules)
    et, it = res.trades, pd.DataFrame(trades)
    out = {"n_engine": len(et), "n_indep": len(it), "rej_engine": len(res.rejected), "rej_indep": len(rejected),
           "reasons": dict(et["exit_reason"].value_counts()) if len(et) else {}, "gaps": int(et["gap"].sum()) if len(et) else 0,
           "amb": int(et["ambiguous"].sum()) if len(et) else 0,
           "rej_reasons": dict(res.rejected["reason"].value_counts()) if len(res.rejected) else {}}
    if len(et) != len(it) or len(res.rejected) != len(rejected):
        out["problem"] = "count"
        return out
    if len(et):
        dp = np.abs(et["pnl"].to_numpy() - it["pnl"].to_numpy()).max()
        dq = np.abs(et["qty"].to_numpy() - it["qty"].to_numpy()).max()
        dx = np.abs(et["exit_idx"].to_numpy() - it["exit_idx"].to_numpy()).max()
        de = np.nanmax(np.abs(res.equity.to_numpy() - np.asarray(eq)))
        out.update(dpnl=float(dp), dqty=float(dq), dexit=int(dx), deq=float(de))
        scale = max(1.0, combo["capital"] / 10_000.0)
        if dp > 1e-6 * scale or dq > 1e-9 or dx != 0 or de > 1e-6 * scale:
            out["problem"] = "values"
        # engine internal identities
        d = np.where(et["side"] == "long", 1.0, -1.0)
        ident = et["qty"] * d * (et["exit_price"] - et["entry_price"]) - et["cost_spread"] - et["cost_slippage"] \
            - et["commission"] - et["funding"] - et["pnl"]
        if np.abs(ident).max() > 1e-6 * scale:
            out["problem"] = "identity"
        if combo["close_at_end"] or not res.meta["open_trade_at_end"]:
            if abs(res.equity.iloc[-1] - combo["capital"] - et["pnl"].sum()) > 1e-6 * scale:
                out["problem"] = "final_equity"
        if combo["lot_step"] > 0:
            steps = et["qty"].to_numpy() / combo["lot_step"]
            if np.abs(steps - np.round(steps)).max() > 1e-6:
                out["problem"] = "lot_step"
        if combo["min_lot"] > 0 and (et["qty"] < combo["min_lot"] - 1e-12).any():
            out["problem"] = "min_lot"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    grid = {
        "anchor": ["fill", "signal_close"], "bracket_from": ["entry_bar", "next_bar"], "intrabar": ["worst", "tv"],
        "lev_mode": ["cap", "reject"], "compounding": [True, False], "close_at_end": [True, False],
    }
    keys = list(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
    problems = []
    tot = {"trades": 0, "rejects": 0, "gaps": 0, "amb": 0, "cases": 0}
    reasons: dict = {}
    rej_reasons: dict = {}
    for k in range(args.cases):
        combo = dict(combos[k % len(combos)])
        combo.update(
            capital=float(rng.choice([300.0, 2_000.0, 10_000.0, 250_000.0])),
            risk_pct=float(rng.choice([0.5, 1.0, 2.0])), max_lev=float(rng.choice([1.0, 5.0, 20.0])),
            time_stop=int(rng.choice([3, 12, 48])),
            commission_pct=float(rng.choice([0.0, 0.03])), spread_usd=float(rng.choice([0.0, 6.4])),
            spread_bps=float(rng.choice([0.0, 1.5])), slippage_bps=float(rng.choice([0.0, 1.0])))
        lots = rng.choice(3)
        combo["min_lot"], combo["lot_step"] = [(0.0, 0.0), (0.01, 0.01), (0.01, 0.0)][lots]
        if combo["lev_mode"] == "reject" and combo["lot_step"] > 0:
            combo["lot_step"] = 0.0          # the two sims order "floor" and "reject at fill" differently by design
        r = one_case(rng, combo)
        tot["cases"] += 1
        tot["trades"] += r["n_engine"]
        tot["rejects"] += r["rej_engine"]
        tot["gaps"] += r["gaps"]
        tot["amb"] += r["amb"]
        for a, b in r["reasons"].items():
            reasons[a] = reasons.get(a, 0) + int(b)
        for a, b in r["rej_reasons"].items():
            rej_reasons[a] = rej_reasons.get(a, 0) + int(b)
        if "problem" in r:
            problems.append((k, combo, r))
    print("cases", tot["cases"], "| trades compared", tot["trades"], "| rejects", tot["rejects"], "| gap exits", tot["gaps"],
          "| ambiguous bars", tot["amb"])
    print("exit reasons:", reasons)
    print("reject reasons:", rej_reasons)
    print("problems:", len(problems))
    for k, combo, r in problems[:12]:
        print("  case", k, {a: b for a, b in r.items() if a not in ("reasons", "rej_reasons")})
        print("       ", combo)


if __name__ == "__main__":
    main()
