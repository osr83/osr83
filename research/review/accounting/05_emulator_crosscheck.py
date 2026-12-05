"""مراجعة مستقلة: سلسلة الحجم والتركيب في محاكي TradingView (emulate_tv) بكود مستقل.

research/forensics/06_integrity.py re-walks the price path of the as-run trades but takes the
QUANTITY (and for modes 3/4 the stop/target levels) from the emulator itself. This script closes
that gap: indep_sim recomputes size, compounding, margin refusal and P&L from the bars and the
signal frame alone (qty floored to 0.00001, order refused when qty*open > equity, commission
0.03 %/side), and compares with emulate_tv(margin_calls=False) trade by trade.
Expected residual: emulate_tv rounds stop/limit to the cent away from the market (indep_sim does
not), so exit prices may differ by < 0.01 USD.

Reproduction of logged variants only (VAL period); nothing is appended to research/trials.jsonl.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import indep_sim as ind  # noqa: E402
from btcpro.quant import data  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402


def main() -> None:
    bars = pp.tv_phase2_bars(data.load_klines("1h", "val"))
    o, h, l, c = (bars[k].to_numpy().tolist() for k in ("open", "high", "low", "close"))
    for margin, max_lev in ((100.0, 1.0), (20.0, 5.0)):
        for mode in (1, 2, 3, 4, 5):
            f = pp.signal_frame(bars, mode)
            emu = pp.emulate_tv(bars, mode, margin_long=margin, margin_short=margin, margin_calls=False)
            rules = ind.Rules(commission_pct=0.03, anchor="signal_close", bracket_from="next_bar", intrabar="tv",
                              close_at_end=False, max_lev=max_lev, lev_mode="reject", lot_step=1e-5)
            # the Pine script itself caps the quantity at 5 * equity / close before the broker sees the order
            sd_l, sd_s = f["stop_dist_long"].to_numpy(), f["stop_dist_short"].to_numpy()
            trades, rejected, eq, open_end = ind.simulate(
                o, h, l, c, f["long"].to_numpy().tolist(), f["short"].to_numpy().tolist(), sd_l.tolist(), sd_s.tolist(),
                f["tp_dist_long"].to_numpy().tolist(), f["tp_dist_short"].to_numpy().tolist(), rules)
            it, et = pd.DataFrame(trades), emu.trades
            line = (f"margin {margin:5.1f}% mode {mode}: emulator trades {len(et)} rejected {len(emu.rejected)} net {et['profit'].sum():.4f} | "
                    f"independent trades {len(it)} rejected {len(rejected)} net {it['pnl'].sum():.4f}")
            if len(it) == len(et):
                line += (f" | max|d qty| {np.abs(it['qty'].to_numpy() - et['qty'].to_numpy()).max():.1e}"
                         f" max|d exit px| {np.abs(it['exit_price'].to_numpy() - et['exit_price'].to_numpy()).max():.4f}"
                         f" max|d profit| {np.abs(it['pnl'].to_numpy() - et['profit'].to_numpy()).max():.4f}"
                         f" exit-bar mismatches {(it['exit_idx'].to_numpy() != et['exit_idx'].to_numpy()).sum()}")
            print(line)


if __name__ == "__main__":
    main()
