"""Reviewer check 04: the row-level claims of docs/FORENSICS.md section 3, recomputed straight
from the raw TradingView JSON (no pine_port.load_tv_trades / reconcile / emulate_tv).

Claims tested
  * "284 of 284 entries = open of the local Binance bar, max diff 0.00"
  * "exit inside the local bar: 284 of 284", "time-stop exit = local open: 24 of 24"
  * "stop and target levels match to the cent in 284 rows"
      -> how many of the 284 rows actually EXPOSE a level (a bracket exit that is not a gap fill)?
  * "24 time-stop rows, all 48.0 hours"
  * commission = 0.0003 * (entry + exit) * qty
Levels are rebuilt here from ta.atr on the 13,105 Phase-2 bars (ta.atr was checked against a
literal Pine transcription in 03_ta_pine_parity.py).

VAL only. Output: scratch_04_tv_rows.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from btcpro.quant import data, ta  # noqa: E402

TV_RAW = ROOT / "research" / "forensics" / "tv_raw"
FILES = {"1": ("tv_mode1_1h_2024-01-01_2025-06-30.json", 1),
         "4": ("tv_mode4_1h_2024-01-01_2025-06-30.json", 4),
         "5_margin20": ("tv_mode5_margin20_1h_2024-01-01_2025-06-30.json", 5)}


def main() -> None:
    val = data.load_klines("1h", "val")
    bars = val[(val.index >= pd.Timestamp("2024-01-01", tz="UTC")) & (val.index <= pd.Timestamp("2025-06-30", tz="UTC"))]
    atr = ta.atr(bars, 14)
    pos = {t: i for i, t in enumerate(bars.index)}
    O, H, L, C = (bars[k].to_numpy() for k in ("open", "high", "low", "close"))
    A = atr.to_numpy()
    out = {}
    tot = {"rows": 0, "entry_eq_open": 0, "exit_inside": 0, "time_stop": 0, "time_stop_48h": 0, "time_stop_eq_open": 0,
           "margin_call": 0, "bracket": 0, "bracket_gap_at_open": 0, "bracket_at_level": 0, "level_rows_match_cent": 0,
           "rows_exposing_a_level": 0}
    for key, (fn, mode) in FILES.items():
        raw = json.loads((TV_RAW / fn).read_text(encoding="utf-8"))
        s = dict.fromkeys(tot, 0)
        max_entry_diff = max_comm_err = 0.0
        comments = {}
        for t in raw["report"]["trades"]:
            s["rows"] += 1
            d = 1.0 if t["entry"]["type"] == "le" else -1.0
            te = pd.Timestamp(t["entry"]["t"], unit="s", tz="UTC")
            tx = pd.Timestamp(t["exit"]["t"], unit="s", tz="UTC")
            pe, px, q = float(t["entry"]["price"]), float(t["exit"]["price"]), float(t["qty"])
            ie, ix = pos[te], pos[tx]
            max_entry_diff = max(max_entry_diff, abs(O[ie] - pe))
            s["entry_eq_open"] += int(abs(O[ie] - pe) < 0.005)
            s["exit_inside"] += int(L[ix] - 1e-9 <= px <= H[ix] + 1e-9)
            max_comm_err = max(max_comm_err, abs(0.0003 * (pe + px) * q - float(t["commission"])))
            com = t["exit"]["comment"]
            comments[com] = comments.get(com, 0) + 1
            if com == "time-stop":
                s["time_stop"] += 1
                s["time_stop_48h"] += int((tx - te) == pd.Timedelta(hours=48))
                s["time_stop_eq_open"] += int(abs(O[ix] - px) < 0.005)
                continue
            if com == "Margin call":
                s["margin_call"] += 1
                continue
            s["bracket"] += 1
            sig = ie - 1                                   # the script ran on the close before the fill
            a, c = A[sig], C[sig]
            if mode in (1, 5):
                sd = 1.5 * a
            else:
                sd = (max(c - L[sig], 0.5 * a) if d > 0 else max(H[sig] - c, 0.5 * a)) + 0.3 * a
            stop, limit = c - d * sd, c + d * 2.0 * sd
            if abs(px - O[ix]) < 0.005 and not (abs(px - stop) <= 0.0101 or abs(px - limit) <= 0.0101):
                s["bracket_gap_at_open"] += 1              # filled at the open beyond a level: level not exposed
                continue
            s["bracket_at_level"] += 1
            s["rows_exposing_a_level"] += 1
            s["level_rows_match_cent"] += int(min(abs(px - stop), abs(px - limit)) <= 0.0101)
        s["max_entry_minus_open"] = max_entry_diff
        s["max_commission_formula_err"] = max_comm_err
        s["exit_comments"] = comments
        out[key] = s
        for k in tot:
            tot[k] += s[k]
    out["total"] = tot
    (HERE / "scratch_04_tv_rows.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
