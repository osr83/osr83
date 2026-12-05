"""البندان 6 و7: الإطار الزمني وظروف السوق.

A. الأطر الزمنية 15m و1h و4h بمعاملات المرحلة الثانية نفسها (قواعد البروتوكول، zero و exness_base).
B. أنظمة السوق بقاعدة مُعلنة قبل رؤية النتائج (مكتوبة هنا وفي docs/FORENSICS.md):
   - الاتجاه: من آخر شمعة يومية مغلقة قبل الإشارة:
       ADX(14) اليومي < 25                    -> "عرضي" (range)
       ADX >= 25 و الإغلاق > SMA200 اليومي    -> "صاعد" (up)
       ADX >= 25 و الإغلاق < SMA200 اليومي    -> "هابط" (down)
     وتقسيم أبسط: فوق/تحت SMA200.
   - التقلب: ATR(14)/الإغلاق اليومي، مقسَّم إلى ثلاث شرائح بحدود تُحسب من DEV فقط وتُطبَّق على VAL.
C. حسب السنة، وحسب الجهة (شراء/بيع).

لا تشغيل جديد في B و C: تُعاد قراءة صفقات التشغيل الأساسي (1h، exness_base) المسجَّل سابقًا.
Output: results/conditions.json, results/conditions.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as fx
from common import pp
from btcpro.quant import ta

ADX_TREND = 25.0
SMA_LEN = 200


def daily_features() -> pd.DataFrame:
    d = pd.concat([fx.load("1D", "dev"), fx.load("1D", "val")])
    f = pd.DataFrame(index=d.index)
    f["close"] = d["close"]
    f["sma200"] = ta.sma(d["close"], SMA_LEN)
    f["adx"] = ta.dmi(d, 14, 14)[2]
    f["atr_pct"] = ta.atr(d, 14) / d["close"] * 100.0
    f["known_at"] = f.index + pd.Timedelta(days=1)          # a daily bar is known only after it closes
    f = f.reset_index(drop=True)
    dev_end = pd.Timestamp("2024-01-01", tz="UTC")
    q1, q2 = f.loc[f["known_at"] <= dev_end, "atr_pct"].dropna().quantile([1 / 3, 2 / 3])
    f.attrs["vol_terciles_dev"] = (float(q1), float(q2))
    return f


def label(trades: pd.DataFrame, feats: pd.DataFrame, bar: pd.Timedelta) -> pd.DataFrame:
    t = trades.copy()
    t["decision_time"] = t["signal_time"] + bar            # the signal bar's close
    m = pd.merge_asof(t.sort_values("decision_time"), feats.sort_values("known_at"),
                      left_on="decision_time", right_on="known_at", direction="backward")
    q1, q2 = feats.attrs["vol_terciles_dev"]
    trend = np.where(m["sma200"].isna() | m["adx"].isna(), "unknown",
                     np.where(m["adx"] < ADX_TREND, "range", np.where(m["close"] > m["sma200"], "up", "down")))
    m["trend"] = trend
    m["bull_bear"] = np.where(m["sma200"].isna(), "unknown", np.where(m["close"] > m["sma200"], "above_sma200", "below_sma200"))
    m["vol"] = np.where(m["atr_pct"].isna(), "unknown", np.where(m["atr_pct"] <= q1, "low", np.where(m["atr_pct"] <= q2, "mid", "high")))
    m["year"] = pd.DatetimeIndex(m["exit_time"]).year
    return m


def group(m: pd.DataFrame, col: str) -> dict:
    out = {}
    for k, part in m.groupby(col, sort=True):
        s = fx.stats_of(part)
        s["gross_r_per_trade"] = float(part["r_gross"].mean())
        out[str(k)] = s
    return out


def main() -> None:
    out: dict = {"timeframes": {}, "regimes": {}, "rule": {
        "trend": f"daily ADX14 < {ADX_TREND}: range; else close > SMA{SMA_LEN}: up, else down (last CLOSED daily bar)",
        "volatility": "daily ATR14/close terciles, thresholds from DEV only"}}
    md: list[str] = []

    # ---- A. timeframes
    rows = []
    for tf in ("15m", "1h", "4h"):
        frames = fx.split_frames(tf)
        for mode in fx.MODES:
            p = pp.PineParams(mode=mode)
            for split, (df, src) in frames.items():
                sig = fx.warm_signals(src, df, p)
                cell = {}
                for cost in ("zero", "exness_base"):
                    res = fx.run(df, p, pp.engine_config("research", p, costs=cost), split=split, tf=tf,
                                 variant="research", signals=sig, log=(tf != "1h"),   # 1h logged by 02_decomposition
                                 notes=f"timeframe diagnosis {tf}, cost preset {cost}")
                    s = fx.stats_of(res.trades)
                    s["max_dd_pct"] = res.metrics["max_drawdown_pct"]
                    s["cost_r_per_trade"] = float((res.trades["r_gross"] - res.trades["r_multiple"]).mean()) if len(res.trades) else None
                    s["median_stop_pct"] = float((res.trades["stop_dist"] / res.trades["entry_price"] * 100).median()) if len(res.trades) else None
                    cell[cost] = s
                out["timeframes"][f"{tf}/{mode}/{split}"] = cell
                z, e = cell["zero"], cell["exness_base"]
                rows.append([tf, mode, split, e["n"], z["exp_r"], e["cost_r_per_trade"], e["exp_r"], e["pf"], e["net_r"],
                             e["max_dd_pct"], e["median_stop_pct"]])
    md += ["### Timeframes (same Phase-2 parameters; protocol rules; risk 1%)", "",
           fx.md_table(["tf", "mode", "split", "trades", "gross R/trade (zero cost)", "cost R/trade (exness_base)",
                        "net R/trade", "PF net", "net R", "max DD %", "median stop %"], rows, nd=3), ""]

    # ---- B, C. regimes / years / sides on the 1h base runs
    feats = daily_features()
    out["vol_terciles_dev_atr_pct"] = feats.attrs["vol_terciles_dev"]
    frames = fx.split_frames("1h")
    labelled = {}
    for mode in fx.MODES:
        p = pp.PineParams(mode=mode)
        parts = []
        for split, (df, src) in frames.items():
            res = fx.run(df, p, pp.engine_config("research", p, costs="exness_base"), split=split, tf="1h",
                         variant="research", signals=fx.warm_signals(src, df, p), log=False)
            m = label(res.trades, feats, pd.Timedelta(hours=1))
            m["split"] = split
            parts.append(m)
        m = pd.concat(parts, ignore_index=True)
        labelled[mode] = m
        out["regimes"][mode] = {
            "trend": {sp: group(m[m["split"] == sp], "trend") for sp in ("dev", "val")},
            "bull_bear": {sp: group(m[m["split"] == sp], "bull_bear") for sp in ("dev", "val")},
            "vol": {sp: group(m[m["split"] == sp], "vol") for sp in ("dev", "val")},
            "side": {sp: group(m[m["split"] == sp], "side") for sp in ("dev", "val")},
            "side_x_bull_bear": {sp: group(m[m["split"] == sp].assign(k=lambda x: x["side"] + "/" + x["bull_bear"]), "k")
                                 for sp in ("dev", "val")},
            "year": group(m, "year"),
        }

    def table(key: str, cats: list[str], title: str) -> None:
        rows = []
        for mode in fx.MODES:
            for sp in ("dev", "val"):
                g = out["regimes"][mode][key][sp]
                r = [mode, sp]
                for c in cats:
                    s = g.get(c)
                    r.append("-" if s is None else f"{s['n']} / {s['exp_r']:+.3f} / {s['gross_r_per_trade']:+.3f}")
                rows.append(r)
        md.extend([f"### {title} (cells: trades / net R per trade / gross R per trade; 1h, exness_base)", "",
                   fx.md_table(["mode", "split"] + cats, rows), ""])

    table("trend", ["up", "down", "range", "unknown"], "Trend regime (daily ADX14 >= 25 and side of SMA200; else range)")
    table("bull_bear", ["above_sma200", "below_sma200", "unknown"], "Above / below the daily SMA200")
    table("vol", ["low", "mid", "high", "unknown"],
          f"Volatility terciles of daily ATR14/close (DEV thresholds {feats.attrs['vol_terciles_dev'][0]:.2f}% / {feats.attrs['vol_terciles_dev'][1]:.2f}%)")
    table("side", ["long", "short"], "Long vs short")
    table("side_x_bull_bear", ["long/above_sma200", "long/below_sma200", "short/above_sma200", "short/below_sma200"],
          "Side x position relative to the daily SMA200")
    years = sorted({y for mode in fx.MODES for y in out["regimes"][mode]["year"]})
    rows = []
    for mode in fx.MODES:
        g = out["regimes"][mode]["year"]
        rows.append([mode] + [("-" if y not in g else f"{g[y]['n']} / {g[y]['net_r']:+.1f} / {g[y]['exp_r']:+.3f}") for y in years])
    md += ["### By exit year (cells: trades / net R / net R per trade; 1h, exness_base; 2019-2023 = DEV, 2024-2025H1 = VAL)", "",
           fx.md_table(["mode"] + years, rows), ""]
    fx.save_json("conditions.json", out)
    fx.save_md("conditions.md", "\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
