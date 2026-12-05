"""مقاييس الأداء للاختبار الخلفي (تحليل فقط).

Performance metrics computed from a trade list and a mark-to-market equity curve.

Definitions (fixed, so numbers are comparable between runs)
-----------------------------------------------------------
* net_profit        sum of net trade P&L (after all costs), USD.
* return_pct        net_profit / initial_capital * 100.
* profit_factor     gross profit / gross loss of NET trade P&L. inf if there is no losing
                    trade, NaN if there is no trade.
* win_rate          share of trades with pnl > 0 (a zero trade is neither a win nor a loss).
* expectancy_usd    mean net P&L per trade.   expectancy_r: mean R multiple per trade, where
                    R = pnl / (qty * initial stop distance). NaN R (no stop) is ignored.
* payoff_ratio      avg_win / |avg_loss|.
* max_drawdown      largest peak-to-trough fall of the equity curve at bar CLOSES, the initial
                    capital being the first peak. USD and percent are maximised separately
                    (they can come from different episodes).
* sharpe / sortino  from DAILY equity returns (last equity of each UTC day, days without a bar
                    carry the previous value), mean / std (ddof=1) * sqrt(365); Sortino divides
                    by the downside deviation sqrt(mean(min(r, 0)^2)). NaN when undefined.
* exposure_pct      bar closes spent in a position / number of bars * 100.
* avg_bars_held     mean number of bar closes inside a trade (an exit on the entry bar is 0).
* mae_r / mfe_r     worst adverse / best favourable excursion of the raw price from the raw
                    entry price in R. On the exit bar only its open and the exit price count.

A positive number here is a measurement of one simulation, never a proof of profitability.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = ["compute_metrics", "trade_stats", "drawdown", "daily_returns", "sharpe_sortino",
           "headline", "format_summary", "HEADLINE_KEYS"]

ANNUAL_DAYS = 365

HEADLINE_KEYS = [
    "n_trades", "net_profit", "return_pct", "profit_factor", "win_rate", "expectancy_usd",
    "expectancy_r", "avg_win", "avg_loss", "payoff_ratio", "max_drawdown_usd", "max_drawdown_pct",
    "sharpe", "sortino", "exposure_pct", "avg_bars_held", "net_r", "gross_profit", "gross_loss",
    "total_costs", "n_rejected",
]


def _nan_mean(a: np.ndarray) -> float:
    a = a[~np.isnan(a)]
    return float(a.mean()) if a.size else math.nan


def trade_stats(pnl, r=None) -> dict:
    """Core statistics of a set of trades from net P&L (USD) and optional R multiples."""
    pnl = np.asarray(pnl, dtype="float64")
    n = int(pnl.size)
    wins, losses = pnl[pnl > 0], pnl[pnl < 0]
    gp, gl = float(wins.sum()), float(-losses.sum())
    if n == 0:
        pf = math.nan
    elif gl > 0:
        pf = gp / gl
    else:
        pf = math.inf if gp > 0 else math.nan
    avg_win = float(wins.mean()) if wins.size else math.nan
    avg_loss = float(losses.mean()) if losses.size else math.nan
    out = {
        "n_trades": n,
        "net_profit": float(pnl.sum()),
        "gross_profit": gp,
        "gross_loss": gl,
        "profit_factor": pf,
        "win_rate": float(wins.size / n * 100.0) if n else math.nan,
        "expectancy_usd": float(pnl.mean()) if n else math.nan,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "payoff_ratio": avg_win / abs(avg_loss) if wins.size and losses.size else math.nan,
    }
    if r is not None:
        r = np.asarray(r, dtype="float64")
        ok = r[~np.isnan(r)]
        out["expectancy_r"] = float(ok.mean()) if ok.size else math.nan
        out["net_r"] = float(ok.sum()) if ok.size else 0.0
    return out


def drawdown(equity, initial_capital: float | None = None) -> tuple[float, float]:
    """(max drawdown USD, max drawdown %) of an equity curve. Both are >= 0."""
    eq = np.asarray(equity, dtype="float64")
    if eq.size == 0:
        return 0.0, 0.0
    if initial_capital is not None:
        eq = np.concatenate(([float(initial_capital)], eq))
    peak = np.maximum.accumulate(eq)
    dd = peak - eq
    with np.errstate(divide="ignore", invalid="ignore"):
        pct = np.where(peak > 0, dd / peak * 100.0, 0.0)
    return float(dd.max()), float(pct.max())


def daily_returns(equity: pd.Series, initial_capital: float | None = None) -> pd.Series:
    """Simple daily returns of the last equity value of each UTC day.

    With ``initial_capital`` the first day's return is measured from it; otherwise the first
    day only serves as the base.
    """
    if len(equity) == 0:
        return pd.Series(dtype="float64")
    if not isinstance(equity.index, pd.DatetimeIndex):
        raise TypeError("daily_returns needs a DatetimeIndex")
    daily = equity.resample("1D").last().ffill()
    values = daily.to_numpy(dtype="float64")
    if initial_capital is not None:
        prev = np.concatenate(([float(initial_capital)], values[:-1]))
        with np.errstate(divide="ignore", invalid="ignore"):
            return pd.Series(values / prev - 1.0, index=daily.index, name="ret")
    with np.errstate(divide="ignore", invalid="ignore"):
        return pd.Series(values[1:] / values[:-1] - 1.0, index=daily.index[1:], name="ret")


def sharpe_sortino(returns, periods_per_year: int = ANNUAL_DAYS) -> tuple[float, float]:
    """Annualised Sharpe and Sortino (risk-free rate 0) of periodic simple returns."""
    r = np.asarray(returns, dtype="float64")
    r = r[np.isfinite(r)]
    if r.size < 2:
        return math.nan, math.nan
    mean = r.mean()
    sd = r.std(ddof=1)
    downside = math.sqrt(float(np.mean(np.minimum(r, 0.0) ** 2)))
    ann = math.sqrt(periods_per_year)
    sharpe = float(mean / sd * ann) if sd > 0 else math.nan
    sortino = float(mean / downside * ann) if downside > 0 else math.nan
    return sharpe, sortino


def _period_table(trades: pd.DataFrame, fmt: str) -> dict:
    if len(trades) == 0 or not pd.api.types.is_datetime64_any_dtype(trades["exit_time"]):
        return {}                                        # bars without timestamps: no calendar tables
    t = pd.DatetimeIndex(trades["exit_time"])
    if t.tz is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    key = t.strftime(fmt)
    g = pd.DataFrame({"key": key, "pnl": trades["pnl"].to_numpy(), "r": trades["r_multiple"].to_numpy()})
    out = {}
    for name, part in g.groupby("key", sort=True):
        out[str(name)] = {"net": float(part["pnl"].sum()), "trades": int(len(part)),
                          "net_r": float(np.nansum(part["r"].to_numpy()))}
    return out


def compute_metrics(trades: pd.DataFrame, equity: pd.Series, initial_capital: float, *,
                    rejected: pd.DataFrame | None = None) -> dict:
    """All metrics of one backtest.

    trades   frame with at least: side, exit_time, pnl, r_multiple, bars_held, exit_reason
             (and, if present, mae_r, mfe_r, cost_spread, cost_slippage, commission, funding).
    equity   mark-to-market equity at bar closes, DatetimeIndex (UTC).

    Returns a dict: the scalar keys listed in ``HEADLINE_KEYS`` plus
    ``long`` / ``short`` (trade_stats per side), ``exit_reasons`` {reason: {trades, net, net_r,
    win_rate}}, ``per_year`` / ``per_month`` {period: {net, trades, net_r}} keyed by the UTC
    exit time, ``costs`` {spread, slippage, commission, funding}, MAE/MFE averages,
    ``largest_year_profit_share`` (protocol gate 2) and ``rejected_reasons``.
    """
    initial_capital = float(initial_capital)
    n = len(trades)
    pnl = trades["pnl"].to_numpy(dtype="float64") if n else np.array([], dtype="float64")
    r = trades["r_multiple"].to_numpy(dtype="float64") if n else np.array([], dtype="float64")
    m = trade_stats(pnl, r)
    m["return_pct"] = m["net_profit"] / initial_capital * 100.0
    m["final_equity"] = float(equity.iloc[-1]) if len(equity) else initial_capital

    dd_usd, dd_pct = drawdown(equity, initial_capital)
    m["max_drawdown_usd"], m["max_drawdown_pct"] = dd_usd, dd_pct
    if len(equity) and isinstance(equity.index, pd.DatetimeIndex):
        rets = daily_returns(equity, initial_capital)
        m["sharpe"], m["sortino"] = sharpe_sortino(rets)
        m["n_days"] = int(len(rets))
    else:
        m["sharpe"], m["sortino"], m["n_days"] = math.nan, math.nan, 0

    bars = trades["bars_held"].to_numpy(dtype="float64") if n else np.array([], dtype="float64")
    m["avg_bars_held"] = float(bars.mean()) if n else math.nan
    m["exposure_pct"] = float(bars.sum() / len(equity) * 100.0) if len(equity) else math.nan

    for side in ("long", "short"):
        part = trades[trades["side"] == side] if n else trades
        m[side] = trade_stats(part["pnl"].to_numpy(dtype="float64") if len(part) else [],
                              part["r_multiple"].to_numpy(dtype="float64") if len(part) else [])

    reasons: dict[str, dict] = {}
    if n:
        for name, part in trades.groupby("exit_reason", sort=True):
            p = part["pnl"].to_numpy(dtype="float64")
            reasons[str(name)] = {"trades": int(len(part)), "net": float(p.sum()),
                                  "net_r": float(np.nansum(part["r_multiple"].to_numpy(dtype="float64"))),
                                  "win_rate": float((p > 0).mean() * 100.0)}
    m["exit_reasons"] = reasons
    m["per_year"] = _period_table(trades, "%Y")
    m["per_month"] = _period_table(trades, "%Y-%m")
    # share of the total positive yearly profit earned in the best year (gate: must be <= 60%)
    year_net = [v["net"] for v in m["per_year"].values()]
    positive = sum(v for v in year_net if v > 0)
    m["largest_year_profit_share"] = max(year_net) / positive * 100.0 if positive > 0 else math.nan

    costs = {}
    for key, col in (("spread", "cost_spread"), ("slippage", "cost_slippage"),
                     ("commission", "commission"), ("funding", "funding")):
        costs[key] = float(trades[col].sum()) if n and col in trades.columns else 0.0
    m["costs"] = costs
    m["total_costs"] = float(sum(costs.values()))

    for key in ("mae_r", "mfe_r"):
        if n and key in trades.columns:
            v = trades[key].to_numpy(dtype="float64")
            m[f"avg_{key}"] = _nan_mean(v)
            m[f"avg_{key}_winners"] = _nan_mean(v[pnl > 0])
            m[f"avg_{key}_losers"] = _nan_mean(v[pnl < 0])
        else:
            m[f"avg_{key}"] = m[f"avg_{key}_winners"] = m[f"avg_{key}_losers"] = math.nan

    m["n_ambiguous"] = int(trades["ambiguous"].sum()) if n and "ambiguous" in trades.columns else 0
    m["n_gap_exits"] = int(trades["gap"].sum()) if n and "gap" in trades.columns else 0
    if rejected is not None and len(rejected):
        m["n_rejected"] = int(len(rejected))
        m["rejected_reasons"] = {str(k): int(v) for k, v in rejected["reason"].value_counts().items()}
    else:
        m["n_rejected"], m["rejected_reasons"] = 0, {}
    return m


def headline(metrics: dict) -> dict:
    """Flat scalar subset (``HEADLINE_KEYS``) for logs and the trial registry."""
    return {k: metrics.get(k) for k in HEADLINE_KEYS if k in metrics}


def _num(v, fmt: str = ",.2f") -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "غير متاح"
    if isinstance(v, float) and math.isinf(v):
        return "∞"
    return format(v, fmt)


def format_summary(metrics: dict) -> str:
    """ملخص عربي قصير لنتيجة اختبار واحد. قياس لمحاكاة واحدة، وليس دليل ربحية."""
    m = metrics
    lines = [
        f"عدد الصفقات: {m.get('n_trades', 0)} (مرفوضة بسبب الحجم: {m.get('n_rejected', 0)})",
        f"صافي الربح: {_num(m.get('net_profit'))}$ ({_num(m.get('return_pct'))}%)",
        f"Profit Factor: {_num(m.get('profit_factor'))} | نسبة الربح: {_num(m.get('win_rate'), '.1f')}%",
        f"التوقع: {_num(m.get('expectancy_usd'))}$ للصفقة ({_num(m.get('expectancy_r'), '.3f')}R)",
        f"متوسط الربح/الخسارة: {_num(m.get('avg_win'))}$ / {_num(m.get('avg_loss'))}$ "
        f"(النسبة {_num(m.get('payoff_ratio'))})",
        f"أقصى تراجع: {_num(m.get('max_drawdown_usd'))}$ ({_num(m.get('max_drawdown_pct'))}%)",
        f"Sharpe: {_num(m.get('sharpe'))} | Sortino: {_num(m.get('sortino'))} (عوائد يومية، 365 يومًا)",
        f"التعرض: {_num(m.get('exposure_pct'), '.1f')}% | متوسط مدة الصفقة: {_num(m.get('avg_bars_held'), '.1f')} شمعة",
        f"مجموع التكاليف: {_num(m.get('total_costs'))}$",
        "تنبيه: هذه أرقام محاكاة واحدة على بيانات تاريخية وليست دليل ربحية.",
    ]
    return "\n".join(lines)
