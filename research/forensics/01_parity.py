"""البند 3 (وأساس البندين 1 و2): مطابقة المنفذ المحلي مع TradingView صفقة بصفقة.

1. emulate_tv (محاكي مستقل لوسيط TradingView) مقابل أرقام المرحلة الثانية للأنماط الخمسة.
2. مطابقة صفقة بصفقة مع الردود الخام المحفوظة (النمطان 1 و4 كما نُفِّذا، والنمط 5 بهامش 20%).
3. دقة البيانات: سعر كل دخول في TradingView = افتتاح شمعة Binance المحلية في الساعة نفسها.
4. المحرك العام (btcpro.quant.engine, tv_as_run) مقابل المحاكي بلا نداءات هامش.

Output: results/parity.json, results/parity.md
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import common as fx
from common import pp


def trade_level(local: pd.DataFrame, tv_path) -> dict:
    tv, perf = pp.load_tv_trades(tv_path)
    # TradingView returns the LATEST closed lots (its list is ordered by exit time)
    tail = local.sort_values(["exit_idx", "entry_idx"]).tail(len(tv))
    merged, s = pp.reconcile(tail, tv)
    s["tv_total_trades"] = perf["total_trades"]
    s["tv_net"], s["tv_pf"], s["tv_commission"] = perf["net_profit"], perf["profit_factor"], perf["commission_paid"]
    s["tv_margin_calls"] = perf["margin_calls"]
    s["tv_wins"], s["tv_losses"] = perf["winning_trades"], perf["losing_trades"]
    s["tv_gross_profit"], s["tv_gross_loss"] = perf["gross_profit"], perf["gross_loss"]
    # arithmetic of TradingView's own rows: profit = side*(exit-entry)*qty - commission
    sign = np.where(tv["side"] == "long", 1.0, -1.0)
    recomputed = sign * (tv["exit_price"] - tv["entry_price"]) * tv["qty"] - tv["commission"]
    s["tv_row_arithmetic_max_abs_err"] = float((recomputed - tv["profit"]).abs().max())
    comm = 0.0003 * (tv["entry_price"] + tv["exit_price"]) * tv["qty"]
    s["tv_commission_formula_max_abs_err"] = float((comm - tv["commission"]).abs().max())
    return s


def data_check(tv_path, bars: pd.DataFrame) -> dict:
    """Every TradingView market fill (entry, time-stop exit) happens at a bar open: compare with
    the local Binance bar; every bracket exit must lie inside the local bar's range."""
    tv, _ = pp.load_tv_trades(tv_path)
    o = bars["open"].reindex(tv["entry_time"]).to_numpy()
    d_entry = np.abs(o - tv["entry_price"].to_numpy())
    hi = bars["high"].reindex(tv["exit_time"]).to_numpy()
    lo = bars["low"].reindex(tv["exit_time"]).to_numpy()
    px = tv["exit_price"].to_numpy()
    inside = (px <= hi + 1e-9) & (px >= lo - 1e-9)
    ts = (tv["comment"] == "time-stop").to_numpy()
    ox = bars["open"].reindex(tv["exit_time"]).to_numpy()
    return {"tv_trades": int(len(tv)), "entry_equals_local_open": int((d_entry < 0.005).sum()),
            "max_abs_entry_minus_local_open": float(np.nanmax(d_entry)),
            "exit_inside_local_bar": int(inside.sum()),
            "time_stop_exits": int(ts.sum()),
            "time_stop_exit_equals_local_open": int((np.abs(ox - px)[ts] < 0.005).sum())}


def main() -> None:
    bars = fx.tv_bars()
    out: dict = {"bars": {"n": len(bars), "first": bars.index[0], "last": bars.index[-1]}, "modes": {}}
    rows = []
    for mode in fx.MODES:
        p = pp.PineParams(mode=mode)
        emu = pp.emulate_tv(bars, p)
        fx.log_emulator(p, emu.summary, variant="tv_as_run_emulator(margin100)",
                        notes="Phase-2 as executed by TradingView: 100% margin default, margin calls.")
        rep = pp.TV_PHASE2["reported"][mode]
        s = emu.summary
        out["modes"][mode] = {"emulator": s, "tv_reported": rep}
        rows.append([f"{mode} {pp.MODE_NAMES[mode]}", rep["trades"], s["trades"], rep["win_rate"], s["win_rate"],
                     rep["pf"], s["pf"], rep["net"], s["net"], s["net"] - rep["net"], s["margin_calls"],
                     s["n_entry_orders"], s["n_rejected_margin"], s["commission_paid"]])
        # engine cross-check: the generic engine has no margin calls / qty step / tick rounding
        emu_nomc = pp.emulate_tv(bars, p, margin_calls=False)
        res = fx.run(bars, p, pp.engine_config("tv_as_run", p), split="val:2024-01-01..2025-06-30T00",
                     tf="1h", variant="tv_as_run_engine",
                     notes="generic engine with the as-run TradingView settings (no margin-call lots).")
        out["modes"][mode]["emulator_no_margin_calls"] = emu_nomc.summary
        out["modes"][mode]["engine_tv_as_run"] = fx.brief(res)
        out["modes"][mode]["engine_vs_emulator_nomc"] = {
            "trades": [int(res.metrics["n_trades"]), emu_nomc.summary["trades"]],
            "net": [res.metrics["net_profit"], emu_nomc.summary["net"]],
            "net_diff": res.metrics["net_profit"] - emu_nomc.summary["net"]}

    md = ["## emulate_tv vs TradingView (Phase 2 as run), BINANCE:BTCUSDT 1h, bars 2024-01-01 00:00 .. 2025-06-30 00:00", "",
          fx.md_table(["mode", "TV trades", "py trades", "TV win%", "py win%", "TV PF", "py PF", "TV net", "py net",
                       "net diff", "margin-call lots", "entry orders", "rejected (margin)", "py commission"],
                      rows, nd=4), ""]

    # ---- trade-level reconciliation with the saved raw responses
    tl = {}
    for key, path in fx.TV_FILES.items():
        if key == "5_margin20":
            p = pp.PineParams(mode=5)
            emu = pp.emulate_tv(bars, p, margin_long=20.0, margin_short=20.0)
            fx.log_emulator(p, emu.summary, variant="tv_intended_emulator(margin20)",
                            notes="margin 20% = the 5x cap the script intended; prediction written before "
                                  "the TradingView call (results/prediction_margin20.json).")
        else:
            emu = pp.emulate_tv(bars, pp.PineParams(mode=int(key)))
        s = trade_level(emu.trades, path)
        s["py_total_trades"], s["py_net"], s["py_pf"] = emu.summary["trades"], emu.summary["net"], emu.summary["pf"]
        s["py_commission"], s["py_margin_calls"] = emu.summary["commission_paid"], emu.summary["margin_calls"]
        s["py_wins"], s["py_losses"] = emu.summary["wins"], emu.summary["losses"]
        s["py_gross_profit"], s["py_gross_loss"] = emu.summary["gross_profit"], emu.summary["gross_loss"]
        s["data"] = data_check(path, bars)
        tl[str(key)] = s
    out["trade_level"] = tl
    pred = json.loads((fx.RESULTS / "prediction_margin20.json").read_text(encoding="utf-8"))
    out["prediction_margin20_written_before_call"] = pred

    rows = []
    for key, s in tl.items():
        rows.append([key, s["tv_total_trades"], s["py_total_trades"], s["tv_net"], s["py_net"], s["tv_pf"], s["py_pf"],
                     s["tv_commission"], s["py_commission"], s["tv_margin_calls"], s["py_margin_calls"],
                     s["tv_trades"], s["matched"], s["differs"], s["tv_only"], s["py_only"],
                     s["max_abs_entry_diff"], s["max_abs_exit_diff"], s["max_abs_profit_diff"]])
    md += ["## Trade-level reconciliation with the raw TradingView responses", "",
           fx.md_table(["run", "TV trades", "py trades", "TV net", "py net", "TV PF", "py PF", "TV comm", "py comm",
                        "TV MC", "py MC", "TV rows", "matched", "differs", "tv_only", "py_only",
                        "max entry diff", "max exit diff", "max profit diff"], rows, nd=6), ""]
    rows = [[k, s["data"]["tv_trades"], s["data"]["entry_equals_local_open"], s["data"]["max_abs_entry_minus_local_open"],
             s["data"]["exit_inside_local_bar"], s["data"]["time_stop_exits"], s["data"]["time_stop_exit_equals_local_open"],
             s["tv_row_arithmetic_max_abs_err"], s["tv_commission_formula_max_abs_err"]] for k, s in tl.items()]
    md += ["## Data and arithmetic checks on TradingView's own rows", "",
           fx.md_table(["run", "TV rows", "entry == local Binance open", "max |entry - open|", "exit inside local bar",
                        "time-stop exits", "time-stop exit == local open", "max |profit - recomputed|",
                        "max |commission - 0.03% formula|"], rows, nd=6), ""]
    rows = []
    for mode in fx.MODES:
        m = out["modes"][mode]
        rows.append([mode, m["engine_tv_as_run"]["n_trades"], m["emulator_no_margin_calls"]["trades"],
                     m["engine_tv_as_run"]["net_profit"], m["emulator_no_margin_calls"]["net"],
                     m["engine_vs_emulator_nomc"]["net_diff"], m["emulator"]["trades"], m["emulator"]["net"]])
    md += ["## Generic engine (tv_as_run) vs emulator without margin calls vs full emulator", "",
           fx.md_table(["mode", "engine trades", "emulator(no MC) trades", "engine net", "emulator(no MC) net",
                        "diff", "emulator(full) trades", "emulator(full) net"], rows, nd=2), ""]
    fx.save_json("parity.json", out)
    fx.save_md("parity.md", "\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
