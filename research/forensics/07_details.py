"""أرقام مساندة للبنود 1 و2 و4: آليات السكربت كما نُفِّذ، دقة البيانات، مدة الاحتفاظ.

- شمعة الدخول غير المحمية: كم صفقة أُغلقت بفجوة عند افتتاح الشمعة التالية وكم كلّفت فوق 1R.
- ربط المستويات بإغلاق شمعة الإشارة: الخسارة/الربح الفعليان بنسبة من رأس المال عند الوقف/الهدف.
- الهامش 100%: الأوامر المرفوضة، عتبة الوقف، نداءات الهامش وأثرها.
- الوقف الزمني في صفوف TradingView: المدة بين الدخول والخروج.
- سقف 5x: الرافعة التي كان التصميم المقصود سيستعملها. تُقاس لكل **أمر** لا لكل جزء مغلق: نداء
  الهامش يقسم الأمر إلى أجزاء، وقياس الرافعة على الجزء أخفى في النسخة السابقة أمرًا واحدًا في النمط 4
  بلغ السقف فعلًا (مراجعة 2026-12).
- انقطاعات المنصة في DEV: الصفقات التي تمتد فوق شموع غائبة (العمود missing_bars في المحرك) وأثرها.
- البيانات: ملف 1h الأصلي من Binance مقابل 1h المجمَّعة من 5m.
- مدة الاحتفاظ (لتقدير حساسية الـswap المجهول).

لا تشغيلات جديدة تُسجَّل: كل المتغيرات هنا مسجَّلة في السكربتات 01 و02.
Output: results/details.json, results/details.md
"""
from __future__ import annotations

import numpy as np

import common as fx
from common import data, engine, pp


def order_leverage(trades):
    """Leverage of each ENTRY ORDER (notional / equity at the fill). A margin call closes part of
    an order as a separate row; rows that share an entry bar are one order."""
    g = trades.groupby("entry_idx", sort=True)
    return (g["qty"].sum() * g["entry_price"].first() / g["equity_before"].first()).rename("leverage")


def outage_exposure(tf: str = "1h") -> dict:
    """Protocol-rule runs (already registered; not logged again): trades whose life spans absent bars."""
    out = {}
    frames = fx.split_frames(tf)
    for split, (df, src) in frames.items():
        step = df.index.to_series().diff().dropna()
        holes = step[step > step.min()]
        out[split] = {"bars": int(len(df)), "holes": int(len(holes)),
                      "missing_bars_total": int((holes / step.min() - 1).sum()) if len(holes) else 0,
                      "longest_hole_hours": float(holes.max() / np.timedelta64(1, "h")) if len(holes) else 0.0, "modes": {}}
        for mode in fx.MODES:
            p = pp.PineParams(mode=mode)
            res = engine.run_backtest(df, fx.warm_signals(src, df, p), pp.engine_config("research", p, costs="exness_base"))
            t = res.trades
            hit = t[t["missing_bars"] > 0]
            hours = (hit["exit_time"] - hit["signal_time"]).dt.total_seconds() / 3600.0
            out[split]["modes"][mode] = {
                "trades": int(len(t)), "trades_across_missing_bars": int(len(hit)),
                "net_r_all": float(t["r_multiple"].sum()), "net_r_of_those": float(hit["r_multiple"].sum()),
                "net_r_without_them": float(t["r_multiple"].sum() - hit["r_multiple"].sum()),
                "longest_signal_to_exit_hours": float(hours.max()) if len(hit) else 0.0,
                "time_stop_bars": int(p.max_bars)}
    return out


def main() -> None:
    bars = fx.tv_bars()
    out: dict = {"as_run": {}, "intended": {}, "tv_time_stop_hours": {}, "holding": {}}
    rows_a, rows_b = [], []
    for mode in fx.MODES:
        p = pp.PineParams(mode=mode)
        e = pp.emulate_tv(bars, p)
        t = e.trades
        br = t[t["comment"].isin(["xL", "xS"])]
        d = np.where(br["side"] == "long", 1.0, -1.0)
        is_stop = (d * (br["exit_price"] - br["entry_price"]) < 0) | (np.abs(br["exit_price"] - br["stop"]) < np.abs(br["exit_price"] - br["limit"]))
        stops, targets = br[is_stop], br[~is_stop]
        gap_stops = stops[stops["gap"]]
        d_gs = np.where(gap_stops["side"] == "long", 1.0, -1.0)
        # extra loss of gap stops beyond the stop level, in R (R = qty * stop distance from the signal close)
        extra_r = (d_gs * (gap_stops["stop"] - gap_stops["exit_price"]) * gap_stops["qty"] / gap_stops["risk_usd"])
        first_bar_gap = gap_stops[gap_stops["exit_idx"] == gap_stops["entry_idx"] + 1]
        loss_pct = -stops["profit"] / stops["equity_before"] * 100.0
        win_pct = targets["profit"] / targets["equity_before"] * 100.0
        rej = e.rejected
        mc = t[t["comment"] == "Margin call"]
        lev = order_leverage(t)
        s = {
            "trades": int(len(t)), "stop_exits": int(len(stops)), "target_exits": int(len(targets)),
            "time_stops": int((t["comment"] == "time-stop").sum()), "margin_call_lots": int(len(mc)),
            "margin_call_net": float(mc["profit"].sum()),
            "gap_stops": int(len(gap_stops)), "gap_stops_on_first_protected_bar": int(len(first_bar_gap)),
            "gap_stop_extra_loss_r_sum": float(extra_r.sum()), "gap_stop_extra_loss_r_max": float(extra_r.max()) if len(extra_r) else 0.0,
            "worst_trade_r": float(t["r_multiple"].min()),
            "stop_loss_pct_equity_median": float(loss_pct.median()), "stop_loss_pct_equity_max": float(loss_pct.max()),
            "target_win_pct_equity_median": float(win_pct.median()),
            "entry_orders": int(e.summary["n_entry_orders"]), "rejected": int(len(rej)),
            "rejected_pct": float(len(rej) / e.summary["n_entry_orders"] * 100.0),
            "rejected_stop_pct_max": float(rej["stop_dist_pct"].max()), "rejected_stop_pct_median": float(rej["stop_dist_pct"].median()),
            "filled_stop_pct_min": float((t["stop_dist"] / t["entry_price"] * 100).min()),
            "filled_stop_pct_median": float((t["stop_dist"] / t["entry_price"] * 100).median()),
            "max_leverage_used": float(lev.max()),
            "first_trade_entry": t["entry_time"].min(), "last_trade_exit": t["exit_time"].max(),
            "open_trade_at_end": e.open_trade is not None,
        }
        out["as_run"][mode] = s
        rows_a.append([mode, s["entry_orders"], s["rejected"], s["rejected_pct"], s["rejected_stop_pct_median"],
                       s["filled_stop_pct_median"], s["max_leverage_used"], s["margin_call_lots"], s["margin_call_net"],
                       s["gap_stops"], s["gap_stop_extra_loss_r_sum"], s["worst_trade_r"],
                       s["stop_loss_pct_equity_median"], s["stop_loss_pct_equity_max"], s["target_win_pct_equity_median"]])
        # intended design (margin 20%): leverage actually used
        b = pp.emulate_tv(bars, p, margin_long=20.0, margin_short=20.0)
        tb = b.trades
        levb = order_leverage(tb)                              # per order, not per closed lot
        at_cap = levb[levb > 4.99]
        hold_h = (tb["exit_time"] - tb["entry_time"]).dt.total_seconds() / 3600.0
        si = {"trades": int(len(tb)), "orders": int(len(levb)), "rejected": int(len(b.rejected)),
              "margin_call_lots": int(b.summary["margin_calls"]),
              "leverage_median": float(levb.median()), "leverage_p95": float(levb.quantile(0.95)), "leverage_max": float(levb.max()),
              "share_leverage_gt_1_pct": float((levb > 1.0).mean() * 100), "share_at_5x_cap_pct": float((levb > 4.99).mean() * 100),
              "orders_at_5x_cap": int(len(at_cap)),
              "orders_at_5x_cap_signal_times": [tb.loc[tb["entry_idx"] == i, "signal_time"].iloc[0] for i in at_cap.index],
              "holding_hours_mean": float(hold_h.mean()), "holding_hours_median": float(hold_h.median()),
              "notional_per_1r_median": float((tb["qty"] * tb["entry_price"] / tb["risk_usd"]).median())}
        out["intended"][mode] = si
        rows_b.append([mode, si["trades"], si["orders"], si["rejected"], si["margin_call_lots"], si["leverage_median"],
                       si["leverage_p95"], si["leverage_max"], si["share_leverage_gt_1_pct"], si["orders_at_5x_cap"],
                       si["holding_hours_mean"], si["notional_per_1r_median"],
                       # cost in R per trade of a swap of 0.01% of notional per day (hypothetical unit, rate unknown)
                       0.0001 * si["notional_per_1r_median"] * si["holding_hours_mean"] / 24.0])
        si["swap_r_per_trade_per_0.01pct_per_day"] = rows_b[-1][-1]

    # TradingView's own time-stop rows: hours between entry and exit
    for key, path in fx.TV_FILES.items():
        tv, _ = pp.load_tv_trades(path)
        ts = tv[tv["comment"] == "time-stop"]
        hrs = ((ts["exit_time"] - ts["entry_time"]).dt.total_seconds() / 3600.0)
        out["tv_time_stop_hours"][str(key)] = {"rows": int(len(ts)), "min": float(hrs.min()), "max": float(hrs.max())}

    # data: Binance native 1h file vs 1h aggregated from 5m (VAL)
    agg = fx.load("1h", "val")
    try:
        nat = data.load_native_klines("1h", "val")
        common_idx = agg.index.intersection(nat.index)
        a, n = agg.loc[common_idx, ["open", "high", "low", "close"]], nat.loc[common_idx, ["open", "high", "low", "close"]]
        diff = (a - n).abs().max(axis=1)
        out["native_vs_aggregated_1h_val"] = {"bars_aggregated": int(len(agg)), "bars_native": int(len(nat)),
                                              "common": int(len(common_idx)), "bars_with_any_ohlc_diff": int((diff > 1e-9).sum()),
                                              "max_abs_diff": float(diff.max()),
                                              "volume_max_rel_diff": float(((agg.loc[common_idx, "volume"] - nat.loc[common_idx, "volume"]).abs()
                                                                            / nat.loc[common_idx, "volume"].replace(0, np.nan)).max())}
    except Exception as exc:                                   # report, do not hide
        out["native_vs_aggregated_1h_val"] = {"error": repr(exc)}

    out["outages_1h"] = outage_exposure("1h")
    rows_o = [[split, o["holes"], o["missing_bars_total"], o["longest_hole_hours"], mode, m["trades"],
               m["trades_across_missing_bars"], m["net_r_all"], m["net_r_of_those"], m["net_r_without_them"],
               m["time_stop_bars"], m["longest_signal_to_exit_hours"]]
              for split, o in out["outages_1h"].items() for mode, m in o["modes"].items()]

    md = ["### Phase 2 as run: mechanics per mode (TradingView emulator, exact parity)", "",
          fx.md_table(["mode", "entry orders", "rejected by 100% margin", "rejected %", "median stop % of rejected",
                       "median stop % of filled", "max leverage used", "margin-call lots", "margin-call lots net USD",
                       "stops filled at a gap open", "extra loss of gap stops (R, sum)", "worst trade (R)",
                       "median loss at stop (% equity)", "max loss at stop (% equity)", "median win at target (% equity)"],
                      rows_a, nd=3), "",
          "### The intended design (margin 20% = 5x cap): leverage and holding time", "",
          "Leverage is measured per entry ORDER (lots closed by a margin call are added back to their order).", "",
          fx.md_table(["mode", "closed lots", "orders", "rejected", "margin-call lots", "median leverage", "p95 leverage",
                       "max leverage", "% orders with leverage > 1", "orders at the 5x cap", "mean holding (hours)",
                       "median notional per 1R", "swap cost in R/trade per 0.01%/day (hypothetical unit)"], rows_b, nd=3), "",
          "### TradingView time-stop rows: hours from entry fill to exit fill", "",
          fx.md_table(["run", "rows", "min hours", "max hours"],
                      [[k, v["rows"], v["min"], v["max"]] for k, v in out["tv_time_stop_hours"].items()], nd=1), "",
          "### Binance native 1h file vs 1h aggregated from 5m (VAL)", "", "```", str(out["native_vs_aggregated_1h_val"]), "```", "",
          "### Venue outages (absent 1h bars) and the trades that span them (protocol rules, exness_base)", "",
          "The engine counts EXISTING bars: a trade open across a hole is held longer in clock time than its time stop says.", "",
          fx.md_table(["split", "holes", "missing 1h bars", "longest hole (hours)", "mode", "trades", "trades across missing bars",
                       "net R (all)", "net R of those trades", "net R without them", "time stop (bars)",
                       "longest signal-to-exit (hours)"], rows_o, nd=2), ""]
    fx.save_json("details.json", out)
    fx.save_md("details.md", "\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
