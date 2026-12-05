"""البند 5: هل المشكلة في الوقف/الهدف؟ تحليل MAE/MFE وشبكة حساسية (تشخيص، ليست تحسينًا).

A. MAE/MFE لصفقات كل نمط (قواعد البروتوكول، 1h، exness_base) على DEV و VAL.
B. "نسبة الأفضلية" (e-ratio): متوسط أقصى حركة مواتية / متوسط أقصى حركة معاكسة بعد الدخول خلال
   H شمعة، بوحدة ATR، مقارنة بكل الشموع (خط الأساس). لا علاقة لها بالوقف ولا بالهدف ولا بالتكاليف.
C. شبكة الحساسية: وقف 1.0/1.5/2.0/3.0 ATR x هدف 1/1.5/2/3 R x وقف زمني 24/48/96 شمعة،
   على DEV و VAL منفصلين. كل تشغيل يُسجَّل في research/trials.jsonl. لا يُختار فائز:
   الغرض معرفة هل النتيجة حساسة لمعاملات الخروج أم أن الخسارة عامة.

Output: results/exits.json, results/exits.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as fx
from common import pp

STOPS = (1.0, 1.5, 2.0, 3.0)
RRS = (1.0, 1.5, 2.0, 3.0)
TSTOPS = (24, 48, 96)
HORIZONS = (6, 12, 24, 48)


def mae_mfe(t: pd.DataFrame) -> dict:
    if len(t) == 0:
        return {}
    win, lose = t[t["pnl"] > 0], t[t["pnl"] <= 0]
    stopped = t[t["exit_reason"] == "stop"]
    out = {
        "n": int(len(t)),
        "exit_reasons": {k: int(v) for k, v in t["exit_reason"].value_counts().items()},
        "avg_mfe_r": float(t["mfe_r"].mean()), "avg_mae_r": float(t["mae_r"].mean()),
        "median_mfe_r": float(t["mfe_r"].median()), "median_mae_r": float(t["mae_r"].median()),
        "winners_median_mae_r": float(win["mae_r"].median()) if len(win) else None,
        "winners_share_mae_gt_0.5r": float((win["mae_r"] > 0.5).mean() * 100) if len(win) else None,
        "losers_median_mfe_r": float(lose["mfe_r"].median()) if len(lose) else None,
        "losers_share_mfe_ge_0.5r": float((lose["mfe_r"] >= 0.5).mean() * 100) if len(lose) else None,
        "losers_share_mfe_ge_1r": float((lose["mfe_r"] >= 1.0).mean() * 100) if len(lose) else None,
        "losers_share_mfe_ge_1.5r": float((lose["mfe_r"] >= 1.5).mean() * 100) if len(lose) else None,
        "all_share_mfe_ge_1r": float((t["mfe_r"] >= 1.0).mean() * 100),
        "all_share_mfe_ge_2r": float((t["mfe_r"] >= 2.0).mean() * 100),
        "stopped_n": int(len(stopped)),
        "stopped_on_entry_bar_pct": float((stopped["bars_held"] <= 1).mean() * 100) if len(stopped) else None,
    }
    return out


def stop_then_target(t: pd.DataFrame, df: pd.DataFrame, max_bars: int) -> dict:
    """Of the trades closed by the stop: how many would have reached the ORIGINAL target inside the
    original time window had there been no stop? (A high share means the stop is inside the noise.)"""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    st = t[t["exit_reason"] == "stop"]
    if len(st) == 0:
        return {"stopped": 0, "target_later_pct": None}
    hit = 0
    for side, e, x, target in zip(st["side"], st["entry_idx"], st["exit_idx"], st["target_init"]):
        end = min(e + max_bars, len(df))
        if x + 1 >= end:
            continue
        if side == "long":
            hit += bool((h[x + 1:end] >= target).any())
        else:
            hit += bool((l[x + 1:end] <= target).any())
    return {"stopped": int(len(st)), "target_later_pct": hit / len(st) * 100.0}


def e_ratio(t: pd.DataFrame, df: pd.DataFrame, atr: np.ndarray) -> dict:
    """Edge ratio at several horizons for the executed entries, and the same for ALL bars with the
    same long/short mix (the no-skill baseline, which carries the market's drift)."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    n = len(df)
    out = {}
    side = np.where(t["side"].to_numpy() == "long", 1, -1)
    e = t["entry_idx"].to_numpy()
    s = t["signal_idx"].to_numpy()
    w_long = float((side > 0).mean()) if len(t) else 0.5
    for H in HORIZONS:
        # rolling extremes over the next H bars starting at the entry bar
        hi = pd.Series(h[::-1]).rolling(H, min_periods=H).max().to_numpy()[::-1]
        lo = pd.Series(l[::-1]).rolling(H, min_periods=H).min().to_numpy()[::-1]
        ok = (e + H <= n)
        ee, ss, dd = e[ok], s[ok], side[ok]
        a = atr[ss]
        entry = o[ee]
        up, down = (hi[ee] - entry) / a, (entry - lo[ee]) / a
        mfe = np.where(dd > 0, up, down)
        mae = np.where(dd > 0, down, up)
        fwd = dd * (c[ee + H - 1] - entry) / a
        # baseline: every bar as a signal bar (entry at the next open)
        sb = np.arange(250, n - H - 1)
        eb = sb + 1
        ab = atr[sb]
        okb = np.isfinite(ab) & (ab > 0)
        sb, eb, ab = sb[okb], eb[okb], ab[okb]
        upb, downb = (hi[eb] - o[eb]) / ab, (o[eb] - lo[eb]) / ab
        base_mfe = w_long * upb.mean() + (1 - w_long) * downb.mean()
        base_mae = w_long * downb.mean() + (1 - w_long) * upb.mean()
        fwd_b = (c[eb + H - 1] - o[eb]) / ab
        base_fwd = (2 * w_long - 1) * fwd_b.mean()
        k = int(ok.sum())
        out[str(H)] = {
            "n": k,
            "e_ratio": float(mfe.mean() / mae.mean()) if k else None,
            "baseline_e_ratio": float(base_mfe / base_mae),
            "fwd_atr_mean": float(fwd.mean()) if k else None,
            "fwd_atr_se": float(fwd.std(ddof=1) / np.sqrt(k)) if k > 1 else None,
            "baseline_fwd_atr_mean": float(base_fwd),
        }
    return out


def main() -> None:
    frames = fx.split_frames("1h")
    out: dict = {"mae_mfe": {}, "e_ratio": {}, "grid": {}}
    md: list[str] = []

    # ---- A + B at the Phase-2 parameters
    rows_a, rows_b = [], []
    for mode in fx.MODES:
        p = pp.PineParams(mode=mode)
        for split, (df, src) in frames.items():
            sig = fx.warm_signals(src, df, p)
            res = fx.run(df, p, pp.engine_config("research", p, costs="exness_base"), split=split, tf="1h",
                         variant="research", signals=sig, log=False)      # logged by 02_decomposition.py
            t = res.trades
            m = mae_mfe(t)
            m.update(stop_then_target(t, df, p.max_bars))
            out["mae_mfe"][f"{mode}/{split}"] = m
            rows_a.append([mode, split, m["n"], m["exit_reasons"].get("stop", 0), m["exit_reasons"].get("target", 0),
                           m["exit_reasons"].get("time", 0), m["median_mfe_r"], m["median_mae_r"],
                           m["all_share_mfe_ge_1r"], m["all_share_mfe_ge_2r"], m["losers_share_mfe_ge_1r"],
                           m["losers_share_mfe_ge_1.5r"], m["winners_median_mae_r"], m["target_later_pct"]])
            atr = pp.indicators(src, p)["atr"].loc[df.index].to_numpy()
            er = e_ratio(t, df, atr)
            out["e_ratio"][f"{mode}/{split}"] = er
            rows_b.append([mode, split] + [x for H in HORIZONS for x in (er[str(H)]["e_ratio"], er[str(H)]["baseline_e_ratio"])]
                          + [er["24"]["fwd_atr_mean"], er["24"]["fwd_atr_se"], er["24"]["baseline_fwd_atr_mean"]])
    md += ["### MAE / MFE at the Phase-2 parameters (protocol rules, 1h, exness_base)", "",
           fx.md_table(["mode", "split", "trades", "stop exits", "target exits", "time exits", "median MFE R",
                        "median MAE R", "% trades MFE>=1R", "% trades MFE>=2R", "% losers MFE>=1R", "% losers MFE>=1.5R",
                        "winners median MAE R", "% stopped that reach target later"], rows_a, nd=2), ""]
    md += ["### Edge ratio (mean MFE / mean MAE in ATR, H bars after entry) vs all-bars baseline", "",
           fx.md_table(["mode", "split"] + [f"{lab} H={H}" for H in HORIZONS for lab in ("e", "base")]
                       + ["fwd move H=24 (ATR)", "s.e.", "baseline fwd"], rows_b, nd=3), ""]

    # ---- C sensitivity grid
    summary_rows = []
    for mode in fx.MODES:
        stops = (1.5,) if mode == 4 else STOPS          # mode 4 builds its own stop: stopAtr unused
        rrs = (2.0,) if mode == 3 else RRS              # mode 3 targets the BB mid: rr unused
        cells = {}
        for split, (df, src) in frames.items():
            for ts in TSTOPS:
                for sa in stops:
                    for rr in rrs:
                        p = pp.PineParams(mode=mode, stop_atr=sa, rr=rr, max_bars=ts)
                        base = (sa == 1.5 and rr == 2.0 and ts == 48)
                        res = fx.run(df, p, pp.engine_config("research", p, costs="exness_base"), split=split,
                                     tf="1h", variant="research_grid", signals=fx.warm_signals(src, df, p),
                                     notes="exit sensitivity grid (diagnosis, no winner is picked)", log=not base)
                        s = fx.stats_of(res.trades)
                        s["max_dd_pct"] = res.metrics["max_drawdown_pct"]
                        cells[f"{split}/{ts}/{sa}/{rr}"] = s
        out["grid"][mode] = cells
        for ts in TSTOPS:
            md += [f"### Mode {mode} ({pp.MODE_NAMES[mode]}), time stop {ts} bars: net R per trade, DEV / VAL "
                   f"(rows: stop in ATR, columns: target in R; exness_base)", ""]
            rows = []
            for sa in stops:
                r = [f"stop {sa}" if mode != 4 else "own stop"]
                for rr in rrs:
                    d, v = cells[f"dev/{ts}/{sa}/{rr}"], cells[f"val/{ts}/{sa}/{rr}"]
                    r.append(f"{d['exp_r']:+.3f} / {v['exp_r']:+.3f}")
                rows.append(r)
            md += [fx.md_table([""] + ([f"target {rr}R" for rr in rrs] if mode != 3 else ["BB-mid target"]), rows), ""]
        n_cells = len(stops) * len(rrs) * len(TSTOPS)
        dev_pos = sum(cells[f"dev/{ts}/{sa}/{rr}"]["exp_r"] > 0 for ts in TSTOPS for sa in stops for rr in rrs)
        val_pos = sum(cells[f"val/{ts}/{sa}/{rr}"]["exp_r"] > 0 for ts in TSTOPS for sa in stops for rr in rrs)
        both_pos = sum(cells[f"dev/{ts}/{sa}/{rr}"]["exp_r"] > 0 and cells[f"val/{ts}/{sa}/{rr}"]["exp_r"] > 0
                       for ts in TSTOPS for sa in stops for rr in rrs)
        pf_gate = sum((cells[f"dev/{ts}/{sa}/{rr}"]["pf"] or 0) >= 1.15 and (cells[f"val/{ts}/{sa}/{rr}"]["pf"] or 0) >= 1.10
                      for ts in TSTOPS for sa in stops for rr in rrs)
        dev_r = [cells[f"dev/{ts}/{sa}/{rr}"]["exp_r"] for ts in TSTOPS for sa in stops for rr in rrs]
        val_r = [cells[f"val/{ts}/{sa}/{rr}"]["exp_r"] for ts in TSTOPS for sa in stops for rr in rrs]
        dev_pf = [cells[f"dev/{ts}/{sa}/{rr}"]["pf"] for ts in TSTOPS for sa in stops for rr in rrs]
        val_pf = [cells[f"val/{ts}/{sa}/{rr}"]["pf"] for ts in TSTOPS for sa in stops for rr in rrs]
        summ = {"cells": n_cells, "dev_positive": dev_pos, "val_positive": val_pos, "both_positive": both_pos,
                "pf_gates_dev1.15_val1.10": pf_gate,
                "dev_exp_r_min": min(dev_r), "dev_exp_r_median": float(np.median(dev_r)), "dev_exp_r_max": max(dev_r),
                "val_exp_r_min": min(val_r), "val_exp_r_median": float(np.median(val_r)), "val_exp_r_max": max(val_r),
                "dev_pf_max": max(dev_pf), "val_pf_max": max(val_pf)}
        out["grid"][mode]["summary"] = summ
        summary_rows.append([mode, n_cells, dev_pos, val_pos, both_pos, pf_gate, summ["dev_exp_r_min"],
                             summ["dev_exp_r_median"], summ["dev_exp_r_max"], summ["val_exp_r_min"],
                             summ["val_exp_r_median"], summ["val_exp_r_max"], summ["dev_pf_max"], summ["val_pf_max"]])
    md += ["### Grid summary (net R per trade after exness_base costs)", "",
           fx.md_table(["mode", "cells", "DEV > 0", "VAL > 0", "both > 0", "cells with PF DEV>=1.15 and VAL>=1.10",
                        "DEV min", "DEV median", "DEV max", "VAL min", "VAL median", "VAL max", "DEV best PF",
                        "VAL best PF"], summary_rows, nd=3), ""]
    fx.save_json("exits.json", out)
    fx.save_md("exits.md", "\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
