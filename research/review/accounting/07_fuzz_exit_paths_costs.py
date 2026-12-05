"""مراجعة مستقلة: التكاليف على كل مسار خروج (بما فيها المسارات التي لا يغطيها المحاكي المستقل).

Invariant fuzz of btcpro.quant.engine on SYNTHETIC bars with the features indep_sim does not
implement: fill at the close, exit signals, opposite-signal close / reverse, breakeven, trailing,
carry at 8h boundaries, a funding-rate series, fraction / fixed sizing. For every trade row the
costs are recomputed here from the raw prices, the exit reason and the bar timestamps:

  spread      half of max(spread_usd, price*bps) at the entry price + half at the exit price
  slippage    bps of the raw price on entry and on every exit except a target fill
  commission  pct of (entry_fill + exit_fill) * qty
  carry       sum over the 8h boundaries crossed while the position was open (charged at that bar's open)
  funding     sum of rate * open of the first bar at/after each settlement while open (long pays)
  pnl         qty*side*(exit - entry) - all of the above ; equity chain ; final equity ; equity curve

No market data is read. Nothing is appended to research/trials.jsonl.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from btcpro.quant import engine  # noqa: E402

COUNT: dict = {"trades": 0, "reasons": {}}


def synth(rng, n):
    prev = 40_000.0 * np.exp(rng.normal(0, 0.3))
    rows = []
    for _ in range(n):
        o = prev * np.exp(rng.normal(0, 0.01) if rng.random() < 0.07 else 0.0)
        c = o * np.exp(rng.normal(0, 0.006))
        rows.append((o, max(o, c) * np.exp(abs(rng.normal(0, 0.004))), min(o, c) * np.exp(-abs(rng.normal(0, 0.004))), c))
        prev = c
    start = pd.Timestamp("2022-05-01", tz="UTC") + pd.Timedelta(hours=int(rng.integers(0, 8)))
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.date_range(start, periods=n, freq="1h"))


def check(rng, k: int) -> list[str]:
    n = 500
    df = synth(rng, n)
    c = df["close"].to_numpy()
    long = rng.random(n) < 0.05
    short = (rng.random(n) < 0.05) & ~long
    sd = c * np.exp(rng.uniform(np.log(0.002), np.log(0.02), size=n))
    td = sd * rng.choice([1.0, 2.0, 3.0], size=n)
    kw = {}
    if rng.random() < 0.5:
        kw["exit_long"] = rng.random(n) < 0.03
        kw["exit_short"] = rng.random(n) < 0.03
    sig = engine.make_signals(df, long=long, short=short, stop_dist=sd, tp_dist=td, **kw)
    cm = engine.CostModel(name="fz", commission_pct=float(rng.choice([0.0, 0.03])), spread_usd=float(rng.choice([0.0, 6.4])),
                          spread_bps=float(rng.choice([0.0, 1.5])), slippage_bps=float(rng.choice([0.0, 1.0])),
                          slippage_on_limit=bool(rng.random() < 0.2),
                          spread_split=str(rng.choice(["half_half", "entry"])), spread_combine=str(rng.choice(["max", "sum"])),
                          carry_long_bps_8h=float(rng.choice([0.0, 2.0])), carry_short_bps_8h=float(rng.choice([0.0, -1.0, 3.0])))
    funding = None
    if rng.random() < 0.5:
        ft = pd.date_range(df.index[0].floor("8h"), df.index[-1], freq="8h")
        funding = pd.Series(rng.normal(1e-4, 3e-4, size=len(ft)), index=ft)
    sizing = str(rng.choice(["risk", "fraction", "fixed"]))
    cfg = engine.BTConfig(
        initial_capital=10_000.0, costs=cm, fill=str(rng.choice(["next_open", "close"])),
        on_opposite=str(rng.choice(["ignore", "close", "reverse"])), sizing=sizing, risk_pct=1.0, fraction=0.7, fixed_qty=0.05,
        max_leverage=float(rng.choice([2.0, 5.0])), anchor=str(rng.choice(["fill", "signal_close"])),
        intrabar=str(rng.choice(["worst", "tv", "best"])), exit_active_from=str(rng.choice(["entry_bar", "next_bar"])),
        time_stop_bars=int(rng.choice([6, 30])), time_stop_fill=str(rng.choice(["next_open", "close"])),
        breakeven_at_r=float(rng.choice([1.0])) if rng.random() < 0.4 else None,
        trail_r=float(rng.choice([1.0, 2.0])) if rng.random() < 0.4 else None, close_at_end=True)
    res = engine.run_backtest(df, sig, cfg, funding=funding)
    t = res.trades
    errs: list[str] = []
    if not len(t):
        return errs
    o = df["open"].to_numpy()
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    idx = df.index
    idx_ns = idx.as_unit("ns").asi8                      # pandas 3 keeps date_range in a coarser unit
    bal = cfg.initial_capital
    half = (0.5, 0.5) if cm.spread_split == "half_half" else (1.0, 0.0)
    for i, r in enumerate(t.itertuples(index=False)):
        d = 1.0 if r.side == "long" else -1.0
        e, x = int(r.entry_idx), int(r.exit_idx)

        def spr(p):
            rel = p * cm.spread_bps / 1e4
            return max(cm.spread_usd, rel) if cm.spread_combine == "max" else cm.spread_usd + rel
        sp = spr(r.entry_price) * half[0] + spr(r.exit_price) * half[1]
        sl = r.entry_price * cm.slippage_bps / 1e4
        if r.exit_reason != "target" or cm.slippage_on_limit:
            sl += r.exit_price * cm.slippage_bps / 1e4
        entry_fill = r.entry_price + d * (spr(r.entry_price) * half[0] + r.entry_price * cm.slippage_bps / 1e4)
        exit_fill = r.exit_price - d * (sp + sl - (entry_fill - r.entry_price) * d)
        comm = cm.commission_pct / 100.0 * (entry_fill + exit_fill)
        # carry + funding: boundaries / settlements strictly after the entry instant, up to the exit bar's open
        carry = 0.0
        rate8 = cm.carry_long_bps_8h if d > 0 else cm.carry_short_bps_8h
        for j in range(e + 1, x + 1):
            if idx[j].floor("8h") != idx[j - 1].floor("8h"):
                carry += o[j] * rate8 / 1e4
        fund = 0.0
        if funding is not None:
            for ts, rate in funding.items():
                j = int(np.searchsorted(idx_ns, ts.as_unit("ns").value, side="left"))
                if e < j <= x:
                    fund += d * rate * o[j]
        pnl = r.qty * (d * (r.exit_price - r.entry_price) - sp - sl - comm - carry - fund)
        if abs(pnl - r.pnl) > 1e-6:
            errs.append(f"case {k} trade {i} ({r.exit_reason}): pnl {r.pnl:.6f} vs recomputed {pnl:.6f}")
        if abs(r.qty * sp - r.cost_spread) > 1e-7 or abs(r.qty * sl - r.cost_slippage) > 1e-7 \
                or abs(r.qty * comm - r.commission) > 1e-7 or abs(r.qty * (carry + fund) - r.funding) > 1e-7:
            errs.append(f"case {k} trade {i} ({r.exit_reason}): a cost column differs")
        if abs(r.equity_before - bal) > 1e-6:
            errs.append(f"case {k} trade {i}: equity chain broken")
        if not (l[x] - 1e-9 <= r.exit_price <= h[x] + 1e-9):
            errs.append(f"case {k} trade {i}: exit price outside the exit bar")
        want_entry = o[e] if cfg.fill == "next_open" else c[e]
        if abs(r.entry_price - want_entry) > 1e-9:
            errs.append(f"case {k} trade {i}: entry price is not the {'open' if cfg.fill == 'next_open' else 'close'} of the entry bar")
        if i and int(t["entry_idx"].iloc[i]) < int(t["exit_idx"].iloc[i - 1]):
            errs.append(f"case {k} trade {i}: overlaps the previous trade")
        # leverage cap respected at the signal close against the equity used for sizing
        s = int(r.signal_idx)
        if r.qty * c[s] > cfg.max_leverage * max(bal, 1e-9) * (1 + 1e-9) and cfg.on_opposite != "reverse":
            errs.append(f"case {k} trade {i}: notional {r.qty * c[s]:.2f} above {cfg.max_leverage}x equity {bal:.2f}")
        bal += r.pnl
        COUNT["trades"] += 1
        COUNT["reasons"][r.exit_reason] = COUNT["reasons"].get(r.exit_reason, 0) + 1
    if abs(res.equity.iloc[-1] - cfg.initial_capital - t["pnl"].sum()) > 1e-6:
        errs.append(f"case {k}: final equity != capital + sum(pnl)")
    return errs


def main() -> None:
    rng = np.random.default_rng(424242)
    all_errs: list[str] = []
    for k in range(600):
        all_errs += check(rng, k)
    print("cases 600; trades checked:", COUNT["trades"], "| by exit reason:", COUNT["reasons"], "| violations:", len(all_errs))
    for e in all_errs[:15]:
        print("  ", e)


if __name__ == "__main__":
    main()
