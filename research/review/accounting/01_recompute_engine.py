"""مراجعة مستقلة: إعادة حساب صفقات المحرك من الشموع الخام ومقارنتها إلى السنت.

Independent audit of btcpro/quant/engine.py + metrics.py on REAL forensic runs (DEV and VAL only;
the HOLDOUT split is never loaded). Nothing is appended to research/trials.jsonl: these are
reproductions of variants the forensic lead already logged.

For each (mode, split, preset):
  * 1h bars are rebuilt here from the raw 5m bars with a plain groupby (not the loader's resampler);
  * entry signals and per-bar stop/target distances come from pine_port.signal_frame (signal logic
    is another reviewer's lens);
  * indep_sim.simulate replays the bars with its own state machine and its own cost arithmetic;
  * every trade is compared with the engine's trade list, then equity, drawdown, profit factor,
    Sharpe and Sortino are recomputed with independent code.

Usage:  python research/review/accounting/01_recompute_engine.py [--sample 30] [--seed 7]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import indep_sim as ind  # noqa: E402
from btcpro.quant import data, engine  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402

OUT = Path(__file__).resolve().parent / "scratch_out"
OUT.mkdir(exist_ok=True)

PRESETS = {
    # name: (engine config factory, indep rules)
    "research/exness_base": (
        lambda p: pp.engine_config("research", p, costs="exness_base"),
        ind.Rules(spread_usd=6.4, spread_bps=1.5, slippage_bps=1.0)),
    "research/stress2x": (
        lambda p: pp.engine_config("research", p, costs="stress2x"),
        ind.Rules(spread_usd=12.8, spread_bps=3.0, slippage_bps=2.0)),
    "research/tv_phase2": (
        lambda p: pp.engine_config("research", p, costs="tv_phase2"),
        ind.Rules(commission_pct=0.03)),
    "tv_intended/tv_phase2": (
        lambda p: pp.engine_config("tv_intended", p),
        ind.Rules(commission_pct=0.03, anchor="signal_close", bracket_from="next_bar", intrabar="tv",
                  close_at_end=False)),
    "tv_as_run/tv_phase2": (
        lambda p: pp.engine_config("tv_as_run", p),
        ind.Rules(commission_pct=0.03, anchor="signal_close", bracket_from="next_bar", intrabar="tv",
                  close_at_end=False, max_lev=1.0, lev_mode="reject")),
}


def hourly_from_5m(m5: pd.DataFrame) -> pd.DataFrame:
    """Plain groupby on the hour each 5m bar opens in (independent of data.resample_ohlcv)."""
    key = m5.index.floor("h")
    g = m5.groupby(key)
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum()})
    out.index.name = "open_time"
    return out


def load_split(split: str):
    """-> (bars of the split built here from 5m, superset used to warm indicators up)."""
    m5 = data.load_klines("5m", split)
    mine = hourly_from_5m(m5)
    loader = data.load_klines("1h", split)
    same = mine.index.equals(loader.index) and np.array_equal(
        mine[["open", "high", "low", "close"]].to_numpy(), loader[["open", "high", "low", "close"]].to_numpy())
    if split == "val":
        dev = hourly_from_5m(data.load_klines("5m", "dev"))
        src = pd.concat([dev, mine])
    else:
        src = mine
    return mine, src, bool(same)


def signals_for(src: pd.DataFrame, part: pd.DataFrame, p: pp.PineParams) -> pd.DataFrame:
    return pp.signal_frame(src, p).loc[part.index]


def wilder_atr(bars: pd.DataFrame, n: int = 14) -> pd.Series:
    """ATR written here as a plain loop (true range, simple mean of the first n, then Wilder smoothing)."""
    hi, lo, cl = bars["high"].to_numpy(), bars["low"].to_numpy(), bars["close"].to_numpy()
    out = np.full(len(bars), np.nan)
    first: list[float] = []
    prev = math.nan
    for i in range(len(bars)):
        tr = hi[i] - lo[i] if i == 0 else max(hi[i] - lo[i], abs(hi[i] - cl[i - 1]), abs(lo[i] - cl[i - 1]))
        if i < n:
            first.append(tr)
            if i == n - 1:
                prev = sum(first) / n
                out[i] = prev
        else:
            prev = (prev * (n - 1) + tr) / n
            out[i] = prev
    return pd.Series(out, index=bars.index)


def check_levels_from_raw_bars(bars: pd.DataFrame, src: pd.DataFrame) -> None:
    """Modes 1, 2, 5: stop = entry -/+ 1.5*ATR14(signal bar), target = entry +/- 3*ATR14, ATR recomputed here."""
    atr = wilder_atr(src)
    for mode in (1, 2, 5):
        p = pp.PineParams(mode=mode)
        f = signals_for(src, bars, p)
        sig = engine.make_signals(bars, long=f["long"], short=f["short"], stop_dist_long=f["stop_dist_long"],
                                  stop_dist_short=f["stop_dist_short"], tp_dist_long=f["tp_dist_long"],
                                  tp_dist_short=f["tp_dist_short"])
        t = engine.run_backtest(bars, sig, pp.engine_config("research", p, costs="exness_base")).trades
        a = atr.loc[t["signal_time"]].to_numpy()
        d = np.where(t["side"] == "long", 1.0, -1.0)
        e = t["entry_price"].to_numpy()
        print(f"mode {mode} VAL: {len(t)} trades, max |stop - (entry -/+ 1.5*ATR)| = "
              f"{np.abs(e - d * 1.5 * a - t['stop_init'].to_numpy()).max():.1e}, max |target - (entry +/- 3*ATR)| = "
              f"{np.abs(e + d * 3.0 * a - t['target_init'].to_numpy()).max():.1e}")


def compare(mode: int, split: str, preset: str, bars: pd.DataFrame, src: pd.DataFrame, sample: int, seed: int,
            tv_period: bool = False) -> dict:
    p = pp.PineParams(mode=mode)
    make_cfg, rules = PRESETS[preset]
    cfg = make_cfg(p)
    f = signals_for(src, bars, p)
    sig = engine.make_signals(bars, long=f["long"], short=f["short"],
                              stop_dist_long=f["stop_dist_long"], stop_dist_short=f["stop_dist_short"],
                              tp_dist_long=f["tp_dist_long"], tp_dist_short=f["tp_dist_short"])
    res = engine.run_backtest(bars, sig, cfg)
    et = res.trades

    o, h, l, c = (bars[k].to_numpy(dtype="float64").tolist() for k in ("open", "high", "low", "close"))
    trades, rejected, eq, open_at_end = ind.simulate(
        o, h, l, c, f["long"].to_numpy().tolist(), f["short"].to_numpy().tolist(),
        f["stop_dist_long"].to_numpy().tolist(), f["stop_dist_short"].to_numpy().tolist(),
        f["tp_dist_long"].to_numpy().tolist(), f["tp_dist_short"].to_numpy().tolist(), rules)
    it = pd.DataFrame(trades)

    out: dict = {"mode": mode, "split": split, "preset": preset, "bars": len(bars),
                 "engine_trades": int(len(et)), "indep_trades": int(len(it)),
                 "engine_rejected": int(len(res.rejected)), "indep_rejected": len(rejected),
                 "engine_net": float(et["pnl"].sum()), "indep_net": float(it["pnl"].sum()) if len(it) else 0.0}
    if len(et) != len(it):
        out["status"] = "TRADE COUNT DIFFERS"
        return out
    pairs = [("signal_idx", "signal_idx"), ("entry_idx", "entry_idx"), ("exit_idx", "exit_idx"),
             ("entry_price", "entry_price"), ("entry_fill", "entry_fill"), ("exit_price", "exit_price"),
             ("exit_fill", "exit_fill"), ("qty", "qty"), ("cost_spread", "spread_cost"),
             ("cost_slippage", "slippage_cost"), ("commission", "commission"), ("pnl", "pnl"),
             ("equity_before", "equity_before"), ("equity_after", "equity_after"), ("risk_usd", "risk_usd"),
             ("bars_held", "bars_held")]
    worst = {}
    for a, b in pairs:
        worst[a] = float(np.max(np.abs(et[a].to_numpy(dtype="float64") - it[b].to_numpy(dtype="float64"))))
    out["max_abs_diff"] = worst
    reason_map = {"stop": "stop", "target": "target", "time": "time", "end": "end"}
    out["exit_reason_mismatch"] = int((et["exit_reason"].map(reason_map).to_numpy() != it["reason"].to_numpy()).sum())
    out["side_mismatch"] = int((et["side"].to_numpy() != it["side"].to_numpy()).sum())
    out["trades_pnl_off_by_more_than_1_cent"] = int((np.abs(et["pnl"].to_numpy() - it["pnl"].to_numpy()) > 0.01).sum())

    # ---- identity checks on the ENGINE's own rows, with arithmetic written here
    d = np.where(et["side"] == "long", 1.0, -1.0)
    gross = et["qty"] * d * (et["exit_price"] - et["entry_price"])
    ident = gross - et["cost_spread"] - et["cost_slippage"] - et["commission"] - et["funding"] - et["pnl"]
    out["engine_identity_pnl_max_abs"] = float(np.abs(ident).max())
    out["engine_final_equity_minus_capital_minus_sum_pnl"] = float(res.equity.iloc[-1] - cfg.initial_capital - et["pnl"].sum())
    out["engine_equity_chain_breaks"] = int((np.abs(et["equity_before"].to_numpy()[1:] - et["equity_after"].to_numpy()[:-1]) > 1e-9).sum())
    lev = et["qty"] * et["entry_price"] / et["equity_before"]
    lev_sig = et["qty"] * bars["close"].to_numpy()[et["signal_idx"].to_numpy()] / et["equity_before"]
    out["leverage_at_fill_max"] = float(lev.max())
    out["leverage_at_signal_close_max"] = float(lev_sig.max())
    out["trades_at_cap"] = int((lev_sig > rules.max_lev - 1e-9).sum())
    out["risk_pct_min_max"] = [float((et["risk_usd"] / et["equity_before"] * 100).min()),
                               float((et["risk_usd"] / et["equity_before"] * 100).max())]
    out["exit_reason_counts"] = {str(k): int(v) for k, v in et["exit_reason"].value_counts().items()}
    out["gap_exits"] = int(et["gap"].sum())

    # ---- equity curve, drawdown, PF, Sharpe / Sortino
    eq_e = res.equity.to_numpy()
    eq_i = np.asarray(eq, dtype="float64")
    out["equity_curve_max_abs_diff"] = float(np.nanmax(np.abs(eq_e - eq_i)))
    dd_usd, dd_pct = ind.max_drawdown(eq, rules.capital)
    sh, so, ndays = ind.daily_sharpe_sortino(list(bars.index), eq, rules.capital)
    m = res.metrics
    out["metrics"] = {
        "profit_factor": [m["profit_factor"], ind.profit_factor(it["pnl"].tolist())],
        "max_drawdown_usd": [m["max_drawdown_usd"], dd_usd],
        "max_drawdown_pct": [m["max_drawdown_pct"], dd_pct],
        "sharpe": [m["sharpe"], sh], "sortino": [m["sortino"], so], "n_days": [m["n_days"], ndays],
        "win_rate": [m["win_rate"], float((it["pnl"] > 0).mean() * 100.0)],
        "expectancy_usd": [m["expectancy_usd"], float(it["pnl"].mean())],
        "expectancy_r": [m["expectancy_r"], float((it["pnl"] / it["risk_usd"]).mean())],
        "total_costs": [m["total_costs"], float((it["spread_cost"] + it["slippage_cost"] + it["commission"]).sum())],
        "net_profit": [m["net_profit"], float(it["pnl"].sum())],
    }
    out["metrics_max_rel_diff"] = float(max(
        abs(a - b) / max(1e-12, abs(b)) for a, b in out["metrics"].values() if not (math.isnan(a) and math.isnan(b))))
    out["open_at_end"] = [bool(res.meta["open_trade_at_end"]), bool(open_at_end and not rules.close_at_end)]

    # ---- a random sample of trades, printed side by side (engine | independent)
    rng = np.random.default_rng(seed + mode)
    k = min(sample, len(et))
    idx = np.sort(rng.choice(len(et), size=k, replace=False))
    rows = []
    for i in idx:
        e, t = et.iloc[i], it.iloc[i]
        rows.append({"trade": int(i), "side": e["side"], "entry_time": str(e["entry_time"]), "exit_time": str(e["exit_time"]),
                     "reason": e["exit_reason"], "entry_raw": e["entry_price"], "exit_raw": e["exit_price"],
                     "qty_engine": e["qty"], "qty_indep": t["qty"],
                     "costs_engine": e["cost_spread"] + e["cost_slippage"] + e["commission"],
                     "costs_indep": t["spread_cost"] + t["slippage_cost"] + t["commission"],
                     "pnl_engine": e["pnl"], "pnl_indep": t["pnl"], "pnl_diff": e["pnl"] - t["pnl"],
                     "equity_after_engine": e["equity_after"], "equity_after_indep": t["equity_after"]})
    out["sample"] = rows
    out["sample_max_abs_pnl_diff"] = float(max(abs(r["pnl_diff"]) for r in rows)) if rows else 0.0
    out["status"] = "ok"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=30)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--quick", action="store_true", help="VAL research/exness_base only")
    args = ap.parse_args()

    results = []
    frames = {}
    for split in ("val", "dev"):
        bars, src, same = load_split(split)
        frames[split] = (bars, src)
        print(f"[{split}] 1h bars rebuilt from 5m: {len(bars)} bars, identical to the loader's 1h: {same}")
    tv_bars = pp.tv_phase2_bars(frames["val"][0])           # 2024-01-01 00:00 .. 2025-06-30 00:00, no warm-up
    print("stop / target levels from an ATR recomputed here on the bars rebuilt here:")
    check_levels_from_raw_bars(*frames["val"])
    plan = []
    for mode in (1, 2, 3, 4, 5):
        plan.append((mode, "val", "research/exness_base", *frames["val"]))
        if args.quick:
            continue
        plan.append((mode, "dev", "research/exness_base", *frames["dev"]))
        plan.append((mode, "val", "research/stress2x", *frames["val"]))
        plan.append((mode, "val", "research/tv_phase2", *frames["val"]))
        plan.append((mode, "tvperiod", "tv_intended/tv_phase2", tv_bars, tv_bars))
        plan.append((mode, "tvperiod", "tv_as_run/tv_phase2", tv_bars, tv_bars))
    for mode, split, preset, bars, src in plan:
        r = compare(mode, split, preset, bars, src, args.sample, args.seed)
        results.append(r)
        if r["status"] != "ok":
            print(f"mode {mode} {split:8s} {preset:24s} {r['status']}: engine {r['engine_trades']} vs indep {r['indep_trades']}")
            continue
        w = r["max_abs_diff"]
        print(f"mode {mode} {split:8s} {preset:24s} trades {r['engine_trades']:5d} rej {r['engine_rejected']:4d}/{r['indep_rejected']:4d} "
              f"net {r['engine_net']:12.4f} | {r['indep_net']:12.4f}  max|dpnl| {w['pnl']:.2e}  max|dqty| {w['qty']:.2e} "
              f"max|deq| {r['equity_curve_max_abs_diff']:.2e}  reason-mismatch {r['exit_reason_mismatch']} "
              f">1c {r['trades_pnl_off_by_more_than_1_cent']}  metrics rel {r['metrics_max_rel_diff']:.1e}")
    (OUT / "recompute_engine.json").write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")

    # print the 30-trade sample of the headline run (mode 5, VAL, protocol rules, exness_base)
    head = next(r for r in results if r["mode"] == 5 and r["split"] == "val" and r["preset"] == "research/exness_base")
    print("\nSample of the mode-5 VAL research/exness_base run (engine vs independent):")
    print(pd.DataFrame(head["sample"])[["trade", "side", "entry_time", "reason", "entry_raw", "exit_raw", "qty_engine",
                                        "costs_engine", "costs_indep", "pnl_engine", "pnl_indep", "pnl_diff"]].to_string(index=False))
    print("\nmetrics (engine, independent):")
    for k, v in head["metrics"].items():
        print(f"  {k:18s} {v[0]!r:>24} {v[1]!r:>24}")
    for k in ("engine_identity_pnl_max_abs", "engine_final_equity_minus_capital_minus_sum_pnl", "engine_equity_chain_breaks",
              "leverage_at_fill_max", "leverage_at_signal_close_max", "trades_at_cap", "risk_pct_min_max",
              "exit_reason_counts", "gap_exits"):
        print(f"  {k}: {head[k]}")


if __name__ == "__main__":
    main()
