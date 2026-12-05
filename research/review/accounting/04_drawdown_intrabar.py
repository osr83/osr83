"""مراجعة مستقلة: أقصى تراجع عند الإغلاقات (المحرك) مقابل أقصى تراجع داخل الشمعة (TradingView).

The engine measures max drawdown on bar CLOSES. TradingView measures it on intrabar equity
extremes (peak from the best intrabar equity, trough from the worst). This script rebuilds both
from the engine's own trade list + raw bars and compares with the three TradingView responses
kept in research/forensics/tv_raw (max_drawdown fields).

Reproductions of logged variants only; nothing is appended to research/trials.jsonl.
VAL / DEV only. The HOLDOUT split is never loaded.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from btcpro.quant import data, engine  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402

TV_RAW = ROOT / "research" / "forensics" / "tv_raw"


def intrabar_curves(bars: pd.DataFrame, res: engine.BacktestResult, capital: float):
    """Worst and best equity inside every bar, rebuilt from the trade list (independent of engine.equity)."""
    n = len(bars)
    h, l, c = (bars[k].to_numpy() for k in ("high", "low", "close"))
    lo = np.full(n, np.nan)
    hi = np.full(n, np.nan)
    close_eq = np.full(n, np.nan)
    bal = capital
    prev_end = 0
    for t in res.trades.itertuples(index=False):
        d = 1.0 if t.side == "long" else -1.0
        e, x = int(t.entry_idx), int(t.exit_idx)
        lo[prev_end:e] = hi[prev_end:e] = close_eq[prev_end:e] = bal
        fee_in = t.commission * t.entry_fill / (t.entry_fill + t.exit_fill) if t.commission else 0.0
        seg = slice(e, x)
        adverse = l[seg] if d > 0 else h[seg]
        favour = h[seg] if d > 0 else l[seg]
        lo[seg] = bal + t.qty * d * (adverse - t.entry_fill) - fee_in
        hi[seg] = bal + t.qty * d * (favour - t.entry_fill) - fee_in
        close_eq[seg] = bal + t.qty * d * (c[seg] - t.entry_fill) - fee_in
        bal = bal + t.pnl
        # exit bar: the position ends at the exit price; before it the bar may have gone further
        # in favour (a target) or against (a stop): only the realised value is certain.
        lo[x] = min(bal, lo[x]) if not np.isnan(lo[x]) else bal
        hi[x] = max(bal, hi[x]) if not np.isnan(hi[x]) else bal
        close_eq[x] = bal
        prev_end = x + 1
    lo[prev_end:] = hi[prev_end:] = close_eq[prev_end:] = bal
    return lo, hi, close_eq


def dd(peaks: np.ndarray, troughs: np.ndarray, capital: float):
    peak = capital
    worst_usd = worst_pct = 0.0
    for p, t in zip(peaks, troughs):
        d = peak - t                       # trough of this bar against the peak BEFORE this bar's high
        if d > worst_usd:
            worst_usd = d
        if d / peak * 100.0 > worst_pct:
            worst_pct = d / peak * 100.0
        if p > peak:
            peak = p
    return worst_usd, worst_pct


def report(label: str, bars: pd.DataFrame, res: engine.BacktestResult, tv: dict | None = None) -> None:
    cap = res.cfg.initial_capital
    lo, hi, close_eq = intrabar_curves(bars, res, cap)
    same = float(np.nanmax(np.abs(close_eq - res.equity.to_numpy())))
    m = res.metrics
    c_usd, c_pct = dd(close_eq, close_eq, cap)
    i_usd, i_pct = dd(close_eq, lo, cap)             # peaks at closes, troughs intrabar
    t_usd, t_pct = dd(hi, lo, cap)                   # peaks and troughs intrabar (TradingView style)
    line = (f"{label:42s} engine close DD {m['max_drawdown_usd']:9.2f} ({m['max_drawdown_pct']:5.2f}%) | rebuilt close "
            f"{c_usd:9.2f} ({c_pct:5.2f}%) [curve diff {same:.1e}] | intrabar trough {i_usd:9.2f} ({i_pct:5.2f}%) | "
            f"intrabar peak+trough {t_usd:9.2f} ({t_pct:5.2f}%)")
    if tv:
        line += f" | TradingView {tv['max_drawdown']:9.2f} ({tv['max_drawdown_percent'] * 100:5.2f}%)"
    print(line)


def main() -> None:
    val = data.load_klines("1h", "val")
    dev = data.load_klines("1h", "dev")
    both = pd.concat([dev, val])
    tvb = pp.tv_phase2_bars(val)
    tv = {}
    for key, name in ((1, "tv_mode1_1h_2024-01-01_2025-06-30.json"), (4, "tv_mode4_1h_2024-01-01_2025-06-30.json"),
                      (5, "tv_mode5_margin20_1h_2024-01-01_2025-06-30.json")):
        tv[key] = json.loads((TV_RAW / name).read_text(encoding="utf-8"))["report"]["performance"]["all"]
    print("-- TradingView period, TradingView rules (engine presets; the engine has no margin calls / qty step)")
    for mode, variant in ((1, "tv_as_run"), (4, "tv_as_run"), (5, "tv_intended")):
        p = pp.PineParams(mode=mode)
        res = engine.run_backtest(tvb, pp.signals(tvb, p), pp.engine_config(variant, p))
        report(f"mode {mode} {variant}", tvb, res, tv[mode])
    print("-- protocol rules, exness_base (the runs behind the drawdown column of docs/FORENSICS.md)")
    for split, df, src in (("dev", dev, dev), ("val", val, both)):
        for mode in (1, 2, 3, 4, 5):
            p = pp.PineParams(mode=mode)
            f = pp.signal_frame(src, p).loc[df.index]
            sig = engine.make_signals(df, long=f["long"], short=f["short"], stop_dist_long=f["stop_dist_long"],
                                      stop_dist_short=f["stop_dist_short"], tp_dist_long=f["tp_dist_long"],
                                      tp_dist_short=f["tp_dist_short"])
            res = engine.run_backtest(df, sig, pp.engine_config("research", p, costs="exness_base"))
            report(f"mode {mode} research/exness_base {split}", df, res)


if __name__ == "__main__":
    main()
