"""مراجعة مستقلة: صفوف TradingView الخام، إجماليات المحاكي، وحساب "حصص الخسارة".

1. Raw TradingView rows (research/forensics/tv_raw/*.json), arithmetic written here:
     commission = 0.0003 * (entry + exit) * qty ;  profit = side * (exit - entry) * qty - commission ;
     cum_profit is the running sum of profit.
2. Emulator totals for the five modes as run (100 % margin) and with margin 20 % (reproductions of
   variants the forensic lead already logged; nothing is appended to research/trials.jsonl).
3. The loss attribution of docs/FORENSICS.md section 11 (44 % commission / 37 % margin flaw /
   19 % no edge) recomputed, next to the measured effect of fixing the margin per mode.

VAL period only. The HOLDOUT split is never loaded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from btcpro.quant import data  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402

TV_RAW = ROOT / "research" / "forensics" / "tv_raw"


def tv_rows() -> None:
    print("== 1. raw TradingView rows")
    for path in sorted(TV_RAW.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        rows = raw["report"]["trades"]
        worst_c = worst_p = worst_cum = 0.0
        order = sorted(rows, key=lambda t: (t["exit"]["t"], t["entry"]["t"]))
        cums = [t["cum_profit"] for t in order]
        profits = [t["profit"] for t in order]
        for t in rows:
            side = 1.0 if t["entry"]["type"] == "le" else -1.0
            e, x, q = float(t["entry"]["price"]), float(t["exit"]["price"]), float(t["qty"])
            comm = 0.0003 * (e + x) * q
            profit = side * (x - e) * q - comm
            worst_c = max(worst_c, abs(comm - float(t["commission"])))
            worst_p = max(worst_p, abs(profit - float(t["profit"])))
        for a, b, p in zip(cums[:-1], cums[1:], profits[1:]):
            worst_cum = max(worst_cum, abs(b - a - p))
        perf = raw["report"]["performance"]["all"]
        print(f"  {path.name}: rows {len(rows)}  max|commission diff| {worst_c:.2e}  max|profit diff| {worst_p:.2e}  "
              f"max|cum_profit step - profit| {worst_cum:.2e}")
        print("     performance keys:", {k: perf[k] for k in list(perf)[:12]})


def emulator_totals() -> dict:
    print("\n== 2. emulator totals (reproduction)")
    bars = pp.tv_phase2_bars(data.load_klines("1h", "val"))
    print("  bars:", len(bars), bars.index[0], bars.index[-1])
    out = {}
    for mode in (1, 2, 3, 4, 5):
        a = pp.emulate_tv(bars, mode).summary
        b = pp.emulate_tv(bars, mode, margin_long=20.0, margin_short=20.0).summary
        out[mode] = (a, b)
        rep = pp.TV_PHASE2["reported"][mode]
        print(f"  mode {mode}: as run trades {a['trades']} (TV {rep['trades']}) net {a['net']:.4f} (TV {rep['net']}) "
              f"pf {a['pf']:.4f} (TV {rep['pf']}) win {a['win_rate']:.2f} commission {a['commission_paid']:.4f} "
              f"gross {a['gross_before_commission']:.4f} rejected {a['n_rejected_margin']}/{a['n_entry_orders']}")
        print(f"          margin20 trades {b['trades']} net {b['net']:.4f} pf {b['pf']:.4f} commission {b['commission_paid']:.4f} "
              f"gross {b['gross_before_commission']:.4f} margin calls {b['margin_calls']}")
    return out


def attribution(tot: dict) -> None:
    print("\n== 3. attribution of the as-run loss")
    a_net = {m: tot[m][0]["net"] for m in tot}
    a_comm = {m: tot[m][0]["commission_paid"] for m in tot}
    a_gross = {m: tot[m][0]["gross_before_commission"] for m in tot}
    b_net = {m: tot[m][1]["net"] for m in tot}
    b_comm = {m: tot[m][1]["commission_paid"] for m in tot}
    b_gross = {m: tot[m][1]["gross_before_commission"] for m in tot}
    loss = -sum(a_net.values())
    comm = sum(a_comm.values())
    flaw_label = -(a_gross[2] + a_gross[5])
    noedge_label = -(a_gross[1] + a_gross[3] + a_gross[4])
    print(f"  as-run loss {loss:.2f}; document's partition: commission {comm:.2f} ({comm / loss:.1%}), "
          f"'margin flaw' = as-run gross of modes 2+5 {flaw_label:.2f} ({flaw_label / loss:.1%}), "
          f"'no edge' = as-run gross of modes 1+3+4 {noedge_label:.2f} ({noedge_label / loss:.1%})")
    rows = []
    for m in tot:
        rows.append({"mode": m, "A net": a_net[m], "B net (margin fixed)": b_net[m], "B - A net": b_net[m] - a_net[m],
                     "A gross": a_gross[m], "B gross": b_gross[m], "B - A gross": b_gross[m] - a_gross[m],
                     "A commission": a_comm[m], "B commission": b_comm[m]})
    t = pd.DataFrame(rows).set_index("mode")
    t.loc["sum"] = t.sum()
    print(t.round(2).to_string())
    d_net = t.loc["sum", "B - A net"]
    print(f"  measured effect of the margin rule on the basket's NET: {d_net:.2f} USD = {d_net / loss:.1%} of the as-run loss")
    helped = sum(b_net[m] - a_net[m] for m in tot if b_net[m] > a_net[m])
    hurt = sum(b_net[m] - a_net[m] for m in tot if b_net[m] < a_net[m])
    print(f"  modes that look better once fixed: {helped:+.2f} USD; modes that look worse once fixed: {hurt:+.2f} USD")
    print(f"  commission in the fixed test: {sum(b_comm.values()):.2f} USD vs {comm:.2f} as run; "
          f"gross of the fixed basket {sum(b_gross.values()):+.2f}, net {sum(b_net.values()):+.2f}")


if __name__ == "__main__":
    tv_rows()
    attribution(emulator_totals())
