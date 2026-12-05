"""مراجعة مستقلة (عدسة: حساب المال). محاكٍ مستقل يُكتب من نص القواعد لا من كود المحرك.

Independent re-implementation used ONLY to audit btcpro/quant/engine.py and metrics.py.
Analysis only: it replays historical bars, there is no order-execution path here.

It is written from the WRITTEN rules (docs/RESEARCH_PROTOCOL.md section 2/3 and the module
docstring of btcpro/quant/engine.py), as a plain bar-by-bar state machine. It deliberately does
not import the engine, metrics or ta modules, and it organises the arithmetic differently:

  * a long BUYS at  raw_open + half_spread + slippage   and SELLS at  raw - half_spread - slippage
  * a short SELLS at raw_open - half_spread - slippage  and BUYS back at raw + half_spread + slippage
  * cash P&L = qty * (sell_fill - buy_fill) - commission(buy) - commission(sell)
  * equity at a bar close = cash balance + qty * side * (close - entry_fill) - entry commission

Rules implemented (each is a parameter so the same code audits several engine presets):
  entry          market at the next bar's open after the signal close, only when flat
  anchor         "fill": stop/target distances measured from the raw entry price
                 "signal_close": from the signal bar's close
  bracket_from   "entry_bar" | "next_bar"
  intrabar       "worst" (stop first) | "tv" (open nearer to high -> high first, else low first)
  gap            open beyond the stop -> stop fills at the open; open beyond target -> fills at open
  time stop      after N bar closes in the position -> market exit at the next open
  sizing         qty = balance * risk% / stop_dist, then leverage cap:
                 cap mode   : qty <= max_lev * balance / signal close
                 reject mode: order refused when qty * fill_open > max_lev * balance
                 lot_step floor, refusal below min_lot (never rounded up)
  costs          spread = max(spread_usd, price * spread_bps/1e4) for the round trip, half per side
                 slippage_bps per side on market and stop fills, none on a target fill
                 commission_pct of the filled notional per side
  end of data    a still-open position is closed at the last close ("end") or dropped
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class Rules:
    capital: float = 10_000.0
    risk_pct: float = 1.0
    max_lev: float = 5.0
    lev_mode: str = "cap"            # "cap" (at the signal close) | "reject" (at the fill open)
    anchor: str = "fill"             # "fill" | "signal_close"
    bracket_from: str = "entry_bar"  # "entry_bar" | "next_bar"
    intrabar: str = "worst"          # "worst" | "tv"
    time_stop: int = 48
    close_at_end: bool = True
    spread_usd: float = 0.0
    spread_bps: float = 0.0
    slippage_bps: float = 0.0
    commission_pct: float = 0.0
    min_lot: float = 0.0
    lot_step: float = 0.0
    compounding: bool = True


def half_spread(rules: Rules, price: float) -> float:
    return max(rules.spread_usd, price * rules.spread_bps / 10_000.0) / 2.0


def simulate(o, h, l, c, long_sig, short_sig, sd_long, sd_short, td_long, td_short, rules: Rules):
    """-> (trades: list[dict], rejected: list[dict], equity_close: list[float])"""
    n = len(o)
    balance = rules.capital
    equity = [math.nan] * n
    trades, rejected = [], []
    pos = None                 # dict while a position is open
    pending_entry = None       # (side, qty, signal_idx, sd, td, balance_at_signal)
    pending_exit = None        # reason text of a market exit to fill at the next open

    def close_position(i, raw_px, reason, gap=False, ambiguous=False):
        nonlocal balance, pos
        side, qty = pos["side"], pos["qty"]
        hs = half_spread(rules, raw_px)
        slip = 0.0 if reason == "target" else raw_px * rules.slippage_bps / 10_000.0
        if side > 0:                       # long sells to close
            sell_fill, buy_fill = raw_px - hs - slip, pos["entry_fill"]
            exit_fill = sell_fill
        else:                              # short buys back
            buy_fill, sell_fill = raw_px + hs + slip, pos["entry_fill"]
            exit_fill = buy_fill
        fee_exit = exit_fill * qty * rules.commission_pct / 100.0
        cash = qty * (sell_fill - buy_fill) - pos["fee_entry"] - fee_exit
        before = balance
        balance = balance + cash
        trades.append({
            "side": "long" if side > 0 else "short", "signal_idx": pos["signal_idx"], "entry_idx": pos["entry_idx"],
            "exit_idx": i, "entry_price": pos["entry_raw"], "entry_fill": pos["entry_fill"],
            "exit_price": raw_px, "exit_fill": exit_fill, "qty": qty,
            "stop": pos["stop"], "target": pos["target"], "stop_dist": pos["sd"],
            "spread_cost": qty * (pos["hs_entry"] + hs), "slippage_cost": qty * (pos["slip_entry"] + slip),
            "commission": pos["fee_entry"] + fee_exit, "pnl": cash, "reason": reason, "gap": gap,
            "ambiguous": ambiguous, "bars_held": pos["bars"], "equity_before": before, "equity_after": balance,
            "risk_usd": qty * pos["sd"],
        })
        pos = None

    for i in range(n):
        oi, hi, li, ci = o[i], h[i], l[i], c[i]
        # ---- the open: market exit first, then market entry
        if pending_exit is not None and pos is not None:
            close_position(i, oi, pending_exit)
        pending_exit = None
        if pending_entry is not None:
            side, qty, s, sd, td, bal_sig = pending_entry
            pending_entry = None
            if rules.lev_mode == "reject" and qty * oi > rules.max_lev * bal_sig:
                rejected.append({"signal_idx": s, "side": "long" if side > 0 else "short", "reason": "leverage_cap"})
            else:
                hs = half_spread(rules, oi)
                slip = oi * rules.slippage_bps / 10_000.0
                entry_fill = oi + side * (hs + slip)
                ref = oi if rules.anchor == "fill" else c[s]
                pos = {"side": side, "qty": qty, "signal_idx": s, "entry_idx": i, "entry_raw": oi,
                       "entry_fill": entry_fill, "hs_entry": hs, "slip_entry": slip,
                       "fee_entry": entry_fill * qty * rules.commission_pct / 100.0,
                       "stop": ref - side * sd, "target": ref + side * td, "sd": sd, "bars": 0,
                       "active_from": i if rules.bracket_from == "entry_bar" else i + 1}
        # ---- inside the bar
        if pos is not None and i >= pos["active_from"]:
            side, stop, target = pos["side"], pos["stop"], pos["target"]
            if side > 0:
                gap_stop, gap_target = oi <= stop, oi >= target
                touch_stop, touch_target = li <= stop, hi >= target
            else:
                gap_stop, gap_target = oi >= stop, oi <= target
                touch_stop, touch_target = hi >= stop, li <= target
            if gap_stop:
                close_position(i, oi, "stop", gap=True)
            elif gap_target:
                close_position(i, oi, "target", gap=True)
            elif touch_stop and touch_target:
                if rules.intrabar == "worst":
                    stop_first = True
                else:                                  # TradingView path assumption
                    high_first = (hi - oi) < (oi - li)
                    stop_first = (not high_first) if side > 0 else high_first
                close_position(i, stop if stop_first else target, "stop" if stop_first else "target", ambiguous=True)
            elif touch_stop:
                close_position(i, stop, "stop")
            elif touch_target:
                close_position(i, target, "target")
        # ---- the close
        if pos is not None:
            pos["bars"] += 1
            equity[i] = balance + pos["qty"] * pos["side"] * (ci - pos["entry_fill"]) - pos["fee_entry"]
            if rules.time_stop and pos["bars"] >= rules.time_stop:
                pending_exit = "time"
        else:
            equity[i] = balance
            side = 1 if long_sig[i] else (-1 if short_sig[i] else 0)
            if side and i < n - 1:
                sd = sd_long[i] if side > 0 else sd_short[i]
                td = td_long[i] if side > 0 else td_short[i]
                base = balance if rules.compounding else rules.capital
                if not (sd == sd and sd > 0):
                    rejected.append({"signal_idx": i, "side": "long" if side > 0 else "short", "reason": "no_stop"})
                    continue
                qty = base * rules.risk_pct / 100.0 / sd
                if rules.lev_mode == "cap":
                    qty = min(qty, rules.max_lev * base / ci)
                if rules.lot_step > 0:
                    qty = math.floor(qty / rules.lot_step + 1e-9) * rules.lot_step
                if rules.min_lot > 0 and qty < rules.min_lot - 1e-12:
                    rejected.append({"signal_idx": i, "side": "long" if side > 0 else "short", "reason": "below_min_lot"})
                    continue
                if qty <= 0:
                    rejected.append({"signal_idx": i, "side": "long" if side > 0 else "short", "reason": "zero_qty"})
                    continue
                pending_entry = (side, qty, i, sd, td, base)

    open_at_end = pos is not None
    if pos is not None and rules.close_at_end:
        # closed at the last close: a market exit (half spread + slippage + commission)
        equity_before_close = equity[n - 1]
        close_position(n - 1, c[n - 1], "end")
        equity[n - 1] = balance
        del equity_before_close
    return trades, rejected, equity, open_at_end


# --------------------------------------------------------------------------- metrics, written independently

def profit_factor(pnls):
    gp = sum(x for x in pnls if x > 0)
    gl = -sum(x for x in pnls if x < 0)
    return gp / gl if gl > 0 else math.nan


def max_drawdown(equity, capital):
    peak = capital
    worst_usd = worst_pct = 0.0
    for v in equity:
        if v > peak:
            peak = v
        dd = peak - v
        if dd > worst_usd:
            worst_usd = dd
        if peak > 0 and dd / peak * 100.0 > worst_pct:
            worst_pct = dd / peak * 100.0
    return worst_usd, worst_pct


def daily_sharpe_sortino(times, equity, capital, days_per_year=365):
    """Last equity of each UTC calendar day (days without a bar carry the previous value);
    first day's return measured from the capital; mean/std(ddof=1)*sqrt(365); Sortino uses
    sqrt(mean(min(r,0)^2)) over ALL days."""
    import datetime as dt
    last_of_day = {}
    for t, v in zip(times, equity):
        last_of_day[t.date()] = v                      # times ascending: the last write wins
    days = sorted(last_of_day)
    values = []
    d = days[0]
    prev = None
    while d <= days[-1]:
        if d in last_of_day:
            prev = last_of_day[d]
        values.append(prev)
        d = d + dt.timedelta(days=1)
    rets = []
    base = capital
    for v in values:
        rets.append(v / base - 1.0)
        base = v
    n = len(rets)
    mean = sum(rets) / n
    var = sum((r - mean) ** 2 for r in rets) / (n - 1)
    sd = math.sqrt(var)
    downside = math.sqrt(sum(min(r, 0.0) ** 2 for r in rets) / n)
    ann = math.sqrt(days_per_year)
    return (mean / sd * ann if sd > 0 else math.nan), (mean / downside * ann if downside > 0 else math.nan), n
