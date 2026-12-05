from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def draw(df, rec, path: str, bars: int = 80) -> str:
    d = df.tail(bars); n = len(d)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=120)
    for i, (_, r) in enumerate(d.iterrows()):
        col = "#26a69a" if r.close >= r.open else "#ef5350"
        ax.plot([i, i], [r.low, r.high], color=col, lw=1)
        ax.add_patch(Rectangle((i - .3, min(r.open, r.close)), .6, max(abs(r.close - r.open), 1), color=col))
    if rec.decision != "WAIT":
        ax.add_patch(Rectangle((n - 1, rec.entry_lo), 12, rec.entry_hi - rec.entry_lo, color="#90caf9", alpha=.5))
        ax.axhline(rec.sl, color="#c62828", ls="--", lw=1); ax.text(0, rec.sl, "SL", color="#c62828", fontsize=8, va="bottom")
        for i, tp in enumerate(rec.tps, 1):
            ax.axhline(tp, color="#2e7d32", ls="--", lw=.9); ax.text(0, tp, f"TP{i}", color="#2e7d32", fontsize=8, va="bottom")
    ax.set_xlim(-1, n + 14); ax.set_xticks([]); ax.grid(alpha=.15)
    ax.set_title(f"{rec.symbol} {rec.decision}  |  {rec.price:,.0f}")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path
