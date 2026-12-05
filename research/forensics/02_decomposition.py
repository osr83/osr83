"""البندان 1 و4: تفكيك الخسارة إلى (عيوب تصميم الاختبار) + (التكاليف) + (غياب الأفضلية).

A. شلال (waterfall) لكل نمط على فترة TradingView نفسها وبعمولة 0.03% للجانب:
   كما نُفِّذ -> إصلاح الهامش (سقف 5x المقصود) -> حماية شمعة الدخول -> ربط المستويات بسعر التنفيذ
   -> أسوأ ترتيب داخل الشمعة -> قواعد البروتوكول على كامل VAL مع إحماء المؤشرات.
B. التكاليف: إعادة تشغيل قواعد البروتوكول بأربعة سيناريوهات (zero, tv_phase2, exness_base, stress2x)
   على DEV و VAL، وتكلفة الصفقة الواحدة بوحدة R.
C. ماذا أسقط الهامش 100%؟ أداء الصفقات التي كانت ستُرفض (رافعة > 1) مقابل التي نُفِّذت.

أضيف بعد المراجعة المستقلة (2026-12)، وكله حساب على صفقات مسجَّلة سابقًا (لا متغيرات جديدة):
  * اختبار الفرق بين المجموعتين في (C): Welch t واختبار تبديل، لأن "المحذوفة كانت الأفضل" ادعاء
    إحصائي لا يكفيه فرق متوسطين.
  * الأثر المقيس لعيب الهامش = الخطوة A -> B لكل نمط وللسلة، بجانب التقسيم بالتسمية الذي كان
    يُعرض على أنه "حصة العيب".
  * أرضية السبريد 6.4$ في exness_base: حصتها من تكلفة كل نمط، والنتيجة لو كان السبريد 1.5 نقطة
    أساس من السعر فقط (إعادة تسعير الصفقات نفسها بوحدة R).

Output: results/decomposition.json, results/decomposition.md
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

import common as fx
from common import pp


def difference_test(dropped: np.ndarray, kept: np.ndarray, n_perm: int = 20_000, seed: int = 0) -> dict:
    """Is mean R of the rejected trades different from the kept ones? Welch t and a two-sided
    permutation test of the difference in means (labels shuffled, group sizes kept)."""
    if dropped.size < 2 or kept.size < 2:
        return {"dropped_minus_kept_r": None, "welch_t": None, "perm_p_two_sided": None, "n_perm": n_perm}
    diff = float(dropped.mean() - kept.mean())
    t = diff / float(np.sqrt(dropped.var(ddof=1) / dropped.size + kept.var(ddof=1) / kept.size))
    rng = np.random.default_rng(seed)
    pool = np.concatenate([dropped, kept])
    hits = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        hits += abs(pool[:dropped.size].mean() - pool[dropped.size:].mean()) >= abs(diff)
    return {"dropped_minus_kept_r": diff, "welch_t": t, "perm_p_two_sided": (1.0 + hits) / (n_perm + 1.0), "n_perm": n_perm}


def spread_floor(t) -> dict:
    """exness_base trades re-costed per trade in R: spread max(6.4 USD, 1.5 bps) as run, against
    1.5 bps of price only. Same trades, no new variant (R does not depend on position size)."""
    e, x, sd = t["entry_price"].to_numpy(), t["exit_price"].to_numpy(), t["stop_dist"].to_numpy()
    slip = e * 1e-4 + np.where(t["exit_reason"] == "target", 0.0, x * 1e-4)
    with_floor = ((np.maximum(6.4, e * 1.5e-4) + np.maximum(6.4, x * 1.5e-4)) / 2.0 + slip) / sd
    relative = ((e + x) * 1.5e-4 / 2.0 + slip) / sd
    gross = t["r_gross"].to_numpy()
    return {"check_max_abs_diff_vs_engine_cost_r": float(np.abs(with_floor - (gross - t["r_multiple"].to_numpy())).max()),
            "cost_r_per_trade_with_floor": float(with_floor.mean()), "cost_r_per_trade_relative_only": float(relative.mean()),
            "share_of_cost_due_to_floor_pct": float((with_floor.sum() - relative.sum()) / with_floor.sum() * 100.0),
            "share_of_fills_on_the_floor_pct": float(((e * 1.5e-4 < 6.4).mean() + (x * 1.5e-4 < 6.4).mean()) / 2.0 * 100.0),
            "net_r_per_trade_base": float((gross - with_floor).mean()),
            "net_r_per_trade_base_relative_only": float((gross - relative).mean()),
            "net_r_per_trade_stress2x": float((gross - 2.0 * with_floor).mean()),
            "net_r_per_trade_stress2x_relative_only": float((gross - 2.0 * relative).mean())}

COSTS = ("zero", "tv_phase2", "exness_base", "stress2x")
TV_SPLIT = "val:2024-01-01..2025-06-30T00"


def row(label: str, s: dict) -> list:
    return [label, s["n"], s["win_rate"], s["pf"], s["net"], s["net_r"], s["exp_r"]]


def main() -> None:
    bars = fx.tv_bars()
    frames = fx.split_frames("1h")
    out: dict = {"waterfall": {}, "costs": {}, "margin_selection": {}, "spread_floor": {}}
    md: list[str] = []

    for mode in fx.MODES:
        p = pp.PineParams(mode=mode)
        steps: list[tuple[str, dict]] = []
        # A. as run (TradingView emulator, 100% margin)
        a = pp.emulate_tv(bars, p)                                   # logged by 01_parity.py
        sa = fx.stats_of(a.trades, pnl="profit")
        sa["commission"] = a.summary["commission_paid"]
        sa["gross_before_costs"] = a.summary["gross_before_commission"]
        steps.append(("A as run in TradingView (100% margin, emulator)", sa))
        # B. margin 20% = the intended 5x cap, still TradingView mechanics
        b = pp.emulate_tv(bars, p, margin_long=20.0, margin_short=20.0)
        if mode != 5:                                                # mode 5 is logged by 01_parity.py
            fx.log_emulator(p, b.summary, variant="tv_intended_emulator(margin20)",
                            notes="margin 20% = the 5x cap the script intended.")
        sb = fx.stats_of(b.trades, pnl="profit")
        sb["commission"] = b.summary["commission_paid"]
        sb["gross_before_costs"] = b.summary["gross_before_commission"]
        sb["margin_calls"] = b.summary["margin_calls"]
        steps.append(("B margin fixed: 5x cap as intended (emulator, margin 20%)", sb))
        # C..F generic engine, one change at a time, same bars, same 0.03% commission
        cfg_c = pp.engine_config("tv_intended", p)
        cfg_d = replace(cfg_c, exit_active_from="entry_bar")
        cfg_e = replace(cfg_d, anchor="fill")
        cfg_f = replace(cfg_e, intrabar="worst")
        for label, variant, cfg in (
                ("C same as B in the generic engine (no qty step / tick / margin calls)", "wf_C_tv_intended", cfg_c),
                ("D + bracket active on the entry bar", "wf_D_entry_bar_protected", cfg_d),
                ("E + stop/target measured from the fill price", "wf_E_anchor_fill", cfg_e),
                ("F + worst-case order inside a bar", "wf_F_worst_intrabar", cfg_f)):
            res = fx.run(bars, p, cfg, split=TV_SPLIT, tf="1h", variant=variant, notes=label)
            s = fx.stats_of(res.trades)
            s["commission"] = res.metrics["total_costs"]
            s["gross_before_costs"] = s["net"] + s["commission"]
            s["ambiguous_bars"] = res.meta["n_ambiguous"]
            steps.append((label, s))
        # G. protocol rules on the whole VAL split, indicators warmed up on DEV, same commission
        val, src = frames["val"]
        res = fx.run(val, p, pp.engine_config("research", p, costs="tv_phase2"), split="val", tf="1h",
                     variant="research", signals=fx.warm_signals(src, val, p),
                     notes="protocol rules, full VAL, warm-up on DEV, tv_phase2 costs")
        s = fx.stats_of(res.trades)
        s["commission"] = res.metrics["total_costs"]
        s["gross_before_costs"] = s["net"] + s["commission"]
        steps.append(("G protocol rules, full VAL to 2025-06-30 23:00, indicators warmed up", s))
        out["waterfall"][mode] = {k: v for k, v in steps}
        md += [f"### Mode {mode} ({pp.MODE_NAMES[mode]}): waterfall on the Phase-2 period, commission 0.03%/side", "",
               fx.md_table(["step", "trades", "win%", "PF", "net USD", "net R", "R/trade", "costs USD", "gross USD"],
                           [row(k, v) + [v["commission"], v["gross_before_costs"]] for k, v in steps], nd=3), ""]

        # ---- C. what did the 100% margin rule remove?
        res_c = fx.run(bars, p, cfg_c, split=TV_SPLIT, tf="1h", variant="wf_C_tv_intended", log=False)
        t = res_c.trades
        lev = t["qty"] * t["entry_price"] / t["equity_before"]
        kept, dropped = t[lev <= 1.0], t[lev > 1.0]
        out["margin_selection"][mode] = {
            "would_fill_at_100pct_margin": fx.stats_of(kept), "would_be_rejected": fx.stats_of(dropped),
            "median_stop_pct_kept": float((kept["stop_dist"] / kept["entry_price"] * 100).median()) if len(kept) else None,
            "median_stop_pct_dropped": float((dropped["stop_dist"] / dropped["entry_price"] * 100).median()) if len(dropped) else None,
            "difference_test": difference_test(dropped["r_multiple"].to_numpy(), kept["r_multiple"].to_numpy())}

        # ---- B. cost presets, protocol rules, DEV and VAL
        out["costs"][mode] = {}
        for split, (df, src) in frames.items():
            sig = fx.warm_signals(src, df, p)
            for cost in COSTS:
                if split == "val" and cost == "tv_phase2":
                    r = fx.run(df, p, pp.engine_config("research", p, costs=cost), split=split, tf="1h",
                               variant="research", signals=sig, log=False)          # already logged as step G
                else:
                    r = fx.run(df, p, pp.engine_config("research", p, costs=cost), split=split, tf="1h",
                               variant="research", signals=sig, notes=f"cost preset {cost}")
                t = r.trades
                s = fx.stats_of(t)
                s["costs_usd"] = r.metrics["total_costs"]
                s["cost_r_per_trade"] = float((t["r_gross"] - t["r_multiple"]).mean()) if len(t) else None
                s["gross_r_per_trade"] = float(t["r_gross"].mean()) if len(t) else None
                s["max_dd_pct"] = r.metrics["max_drawdown_pct"]
                s["median_stop_pct"] = float((t["stop_dist"] / t["entry_price"] * 100).median()) if len(t) else None
                out["costs"][mode][f"{split}/{cost}"] = s
                if cost == "exness_base" and len(t):
                    out["spread_floor"].setdefault(mode, {})[split] = spread_floor(t)

    md.append("### What the 100% margin rule removed (engine step C trades, split by leverage needed)\n")
    rows = []
    for mode in fx.MODES:
        ms = out["margin_selection"][mode]
        k, d = ms["would_fill_at_100pct_margin"], ms["would_be_rejected"]
        dt = ms["difference_test"]
        rows.append([mode, k["n"], k["net_r"], k["exp_r"], ms["median_stop_pct_kept"],
                     d["n"], d["net_r"], d["exp_r"], ms["median_stop_pct_dropped"],
                     dt["dropped_minus_kept_r"], dt["welch_t"], dt["perm_p_two_sided"]])
    md += [fx.md_table(["mode", "lev<=1 trades", "net R", "R/trade", "median stop %",
                        "lev>1 trades (rejected as run)", "net R", "R/trade", "median stop %",
                        "rejected minus kept (R/trade)", "Welch t", "permutation p (two-sided, 20,000)"], rows, nd=3), ""]

    # ---- the measured effect of the margin flaw (A -> B) against the partition by label
    wf = out["waterfall"]
    a = {m: next(v for k, v in wf[m].items() if k.startswith("A ")) for m in fx.MODES}
    b = {m: next(v for k, v in wf[m].items() if k.startswith("B ")) for m in fx.MODES}
    loss = -sum(a[m]["net"] for m in fx.MODES)
    effect = {m: b[m]["net"] - a[m]["net"] for m in fx.MODES}
    commission = sum(a[m]["commission"] for m in fx.MODES)
    out["margin_effect"] = {
        "as_run_loss": loss, "effect_per_mode_usd": effect, "effect_basket_usd": sum(effect.values()),
        "effect_basket_pct_of_as_run_loss": sum(effect.values()) / loss * 100.0,
        "effect_modes_2_5_usd": effect[2] + effect[5], "effect_modes_3_4_usd": effect[3] + effect[4],
        "net_after_fix_usd": sum(b[m]["net"] for m in fx.MODES),
        "modes_still_losing_after_fix": [m for m in fx.MODES if b[m]["net"] < 0],
        "commission_as_run": commission, "commission_after_fix": sum(b[m]["commission"] for m in fx.MODES),
        "label_partition": {
            "commission_usd": commission, "commission_pct": commission / loss * 100.0,
            "gross_loss_modes_2_5_usd": -(a[2]["gross_before_costs"] + a[5]["gross_before_costs"]),
            "gross_loss_modes_2_5_pct": -(a[2]["gross_before_costs"] + a[5]["gross_before_costs"]) / loss * 100.0,
            "gross_loss_modes_1_3_4_usd": -sum(a[m]["gross_before_costs"] for m in (1, 3, 4)),
            "gross_loss_modes_1_3_4_pct": -sum(a[m]["gross_before_costs"] for m in (1, 3, 4)) / loss * 100.0}}
    me = out["margin_effect"]
    md += ["### Measured effect of the 100% margin rule: step A -> step B (same emulator, margin 20%)", "",
           fx.md_table(["mode", "net as run (A)", "net with the margin fixed (B)", "effect of the fix (B - A)",
                        "gross before commission A", "gross before commission B", "commission A", "commission B"],
                       [[m, a[m]["net"], b[m]["net"], effect[m], a[m]["gross_before_costs"], b[m]["gross_before_costs"],
                         a[m]["commission"], b[m]["commission"]] for m in fx.MODES]
                       + [["all", -loss, me["net_after_fix_usd"], me["effect_basket_usd"], None, None,
                           me["commission_as_run"], me["commission_after_fix"]]], nd=2), "",
           f"Basket effect of the fix: {me['effect_basket_usd']:+,.2f} USD = {me['effect_basket_pct_of_as_run_loss']:.1f}% of the as-run loss "
           f"({loss:,.2f}). Modes 2 and 5: {me['effect_modes_2_5_usd']:+,.2f}; modes 3 and 4: {me['effect_modes_3_4_usd']:+,.2f}.", ""]

    md.append("### The 6.4 USD spread floor of exness_base (same trades re-costed per trade in R)\n")
    rows = []
    for mode in fx.MODES:
        for split in ("dev", "val"):
            sf = out["spread_floor"].get(mode, {}).get(split)
            if sf:
                rows.append([mode, split, sf["share_of_fills_on_the_floor_pct"], sf["cost_r_per_trade_with_floor"],
                             sf["cost_r_per_trade_relative_only"], sf["share_of_cost_due_to_floor_pct"],
                             sf["net_r_per_trade_base"], sf["net_r_per_trade_base_relative_only"],
                             sf["net_r_per_trade_stress2x"], sf["net_r_per_trade_stress2x_relative_only"]])
    md += [fx.md_table(["mode", "split", "% of fills where the floor binds", "cost R/trade (max(6.4 USD, 1.5 bps))",
                        "cost R/trade (1.5 bps only)", "% of the cost due to the floor", "net R/trade base",
                        "net R/trade base, 1.5 bps only", "net R/trade stress2x", "net R/trade stress2x, 1.5 bps only"],
                       rows, nd=3), ""]

    md.append("### Cost presets under protocol rules (1h, risk 1%, compounding)\n")
    for split in ("dev", "val"):
        rows = []
        for mode in fx.MODES:
            for cost in COSTS:
                s = out["costs"][mode][f"{split}/{cost}"]
                rows.append([mode, cost, s["n"], s["win_rate"], s["pf"], s["net"], s["net_r"], s["gross_r_per_trade"],
                             s["cost_r_per_trade"], s["exp_r"], s["max_dd_pct"], s["median_stop_pct"]])
        md += [f"**{split.upper()}**", "",
               fx.md_table(["mode", "costs", "trades", "win%", "PF", "net USD", "net R", "gross R/trade",
                            "cost R/trade", "net R/trade", "max DD %", "median stop %"], rows, nd=3), ""]

    # cost per round trip in bps at representative prices
    from common import engine
    rows = []
    for name in COSTS:
        c = engine.CostModel.preset(name)
        r = []
        for price in (20_000.0, 43_500.0, 100_000.0):
            bps = 2 * c.commission_pct * 100.0 + c.spread_at(price) / price * 1e4 + 2 * c.slippage_bps
            r.append(bps)
        rows.append([name] + r)
    out["round_trip_bps"] = {r[0]: {"20000": r[1], "43500": r[2], "100000": r[3]} for r in rows}
    md += ["### Round-trip cost of each preset in basis points of price", "",
           fx.md_table(["preset", "at 20,000", "at 43,500", "at 100,000"], rows, nd=2), ""]
    fx.save_json("decomposition.json", out)
    fx.save_md("decomposition.md", "\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
