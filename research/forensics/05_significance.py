"""البند 8: هل توقيت الدخول أفضل من الصدفة؟ معيار الدخول العشوائي بالخروج نفسه + Bootstrap.

لكل نمط: تُقارن نتيجة الاستراتيجية (مجموع R بعد التكاليف) بتوزيع تواريخ عشوائية لها العدد نفسه
من صفقات الشراء والبيع والخروج نفسه (وقف/هدف/وقف زمني) والتكاليف نفسها. p من جهة واحدة.
ثلاث مجموعات:
  as_run    إعدادات TradingView كما نُفِّذت (هامش 100%) على فترة المرحلة الثانية. الدخول العشوائي
            مقيَّد بالشموع التي كان الأمر سيُقبل فيها: وقف الجهة نفسها >= 1% من السعر (لكل جهة قناعها).
  research  قواعد البروتوكول، 1h، exness_base، على DEV و VAL.
  research_4h  مثلها على 4h (استكشاف لما ظهر في البند 6، ليس ترشيحًا).
تصحيح تعدد الاختبارات: Holm على عائلة الاختبارات هنا، وHolm بمقام عدد التجارب المسجلة كلها.
المعيار العشوائي نفسه ليس "متغير استراتيجية" فلا يُسجَّل؛ تشغيلات الاستراتيجية المقابلة مسجلة سابقًا.

ما تغيّر بعد المراجعة المستقلة (2026-12)، وكل رقم في المخرجات أُعيد توليده بعدها:
  1. دقة مونت كارلو. p لا تنزل تحت 1/(N+1). بـ 2,000 تاريخ كان أصغر رقم ممكن بعد Holm بمقام
     السجل 486/2001 = 0.243، فعبارة "لا يجتاز شيء" كانت صحيحة بالبناء لا بالقياس. الآن 40,000 تاريخ
     لكل اختبار (أرضية Holm بمقام السجل 0.012)، وكل اختبار يبلغه أقل من 20 تاريخًا عشوائيًا يُعاد
     بـ 400,000 تاريخ مستقل (بذرة أخرى) ويُعتمد التشغيل الثاني وحده. السكربت يرفض العمل إذا عادت
     الأرضية فوق 0.05 (كبر السجل مثلًا).
  2. قناع الأهلية في as_run لكل جهة على حدة. كان يشترط وقفي الشراء والبيع معًا، فحُرم العشوائي
     من نصف صفقات النمط 4 (131 من 241). الحصة null_trades_share تُكتب لكل اختبار.
  3. النمط 3: هدفه على شموع إشارته نحو ضعفي الوقف، وعلى الشمعة العادية ثلث الوقف (أرضية
     0.5 ATR). "الخروج نفسه" حرفيًا يعطي العشوائي عائدًا مختلف الشكل. يُكتب بجانبه معيار
     مماثل (like-for-like): الشموع غير الإشارية تأخذ هدفًا = k × الوقف، k = وسيط النسبة على شموع
     إشارة DEV للإطار نفسه (لا يُنظر إلى VAL لتحديده). عائلة Holm تبقى على الاختبارات الحرفية.

Output: results/significance.json, results/significance.md
"""
from __future__ import annotations

import time

import numpy as np

import common as fx
from common import pp, registry
from btcpro.quant import stats

N_RUNS = 40_000            # random histories per test (first stage)
N_RUNS_DEEP = 400_000      # independent second stage for tests the first stage cannot resolve
MIN_EXCEED = 20            # fewer random histories than this at or above the strategy -> second stage
ALPHA = 0.05


def frame_signals(df, f) -> fx.engine.Signals:
    return fx.engine.make_signals(df, long=f["long"], short=f["short"],
                                  stop_dist_long=f["stop_dist_long"], stop_dist_short=f["stop_dist_short"],
                                  tp_dist_long=f["tp_dist_long"], tp_dist_short=f["tp_dist_short"])


def payoff_ratio(f) -> dict:
    """Median target/stop on the strategy's signal bars and on all bars (the bars a random entry
    lands on). When the two differ, "same exits" gives the random histories another payoff."""
    rl = (f["tp_dist_long"] / f["stop_dist_long"]).to_numpy()
    rs = (f["tp_dist_short"] / f["stop_dist_short"]).to_numpy()
    is_l, is_s = f["long"].to_numpy(), f["short"].to_numpy()
    on_sig = np.concatenate([rl[is_l], rs[is_s]])
    on_all = np.concatenate([rl[np.isfinite(rl)], rs[np.isfinite(rs)]])
    return {"tp_over_stop_median_signal_bars": float(np.median(on_sig)) if on_sig.size else float("nan"),
            "tp_over_stop_median_all_bars": float(np.median(on_all)) if on_all.size else float("nan")}


def like_for_like_frame(f, k: float):
    """Mode 3: ordinary bars get target = k x stop; the strategy's own signal bars are untouched."""
    g = f.copy()
    g["tp_dist_long"] = np.where(f["long"].to_numpy(), f["tp_dist_long"], k * f["stop_dist_long"])
    g["tp_dist_short"] = np.where(f["short"].to_numpy(), f["tp_dist_short"], k * f["stop_dist_short"])
    return g


def monte_carlo(df, sig, cfg, res, seed: int, **kw) -> tuple[dict, dict]:
    """Two-stage random-entry benchmark. Returns (summary of the stage that is reported, resolution).
    The second stage is independent of the first (other seed) and is reported ALONE when it runs,
    so the choice to run it does not bias its p-value."""
    rb = stats.random_entry_benchmark(df, sig, cfg, n_runs=N_RUNS, seed=seed, result=res, **kw)
    first = {"n_runs": rb.n_runs, "n_exceed": rb.n_exceed, "p_value": rb.p_value}
    stage = 1
    if rb.n_exceed < MIN_EXCEED:
        rb = stats.random_entry_benchmark(df, sig, cfg, n_runs=N_RUNS_DEEP, seed=seed + 1, result=res, **kw)
        stage = 2
    s = rb.summary()
    p = s["p_value"]
    s["p_mc_se"] = float(np.sqrt(max(p * (1.0 - p), 0.0) / (rb.n_runs + 1.0)))     # Monte Carlo standard error of p
    return s, {"stage": stage, "first_stage": first}


def bench(df, f, cfg, *, seed: int = 0, per_side_eligible=None, like_k: float | None = None) -> dict:
    sig = frame_signals(df, f)
    res = fx.engine.run_backtest(df, sig, cfg)
    kw = {}
    if per_side_eligible is not None:
        kw = {"eligible_long": per_side_eligible[0], "eligible_short": per_side_eligible[1]}
    s, resolution = monte_carlo(df, sig, cfg, res, seed, **kw)
    r = res.trades["r_multiple"].to_numpy()
    ci = stats.bootstrap_expectancy_ci(r, n_boot=10_000, seed=seed)
    s.update({"exp_r_ci_low": ci["ci_low"], "exp_r_ci_high": ci["ci_high"], "p_boot_mean_le_zero": ci["p_mean_le_zero"],
              "pf": res.metrics["profit_factor"], "excess_r_per_trade_vs_random": s["observed_mean_r"] - s["null_mean_r_mean"],
              "resolution": resolution})
    s.update(payoff_ratio(f))
    if like_k is not None:
        l, lres = monte_carlo(df, sig, cfg, res, seed, null_signals=frame_signals(df, like_for_like_frame(f, like_k)), **kw)
        s["like_for_like"] = {"k_target_over_stop": like_k, "p_value": l["p_value"], "n_runs": l["n_runs"],
                              "n_exceed": l["n_exceed"], "null_mean_r_mean": l["null_mean_r_mean"],
                              "null_net_r_p05": l["null_net_r_p05"], "null_net_r_p95": l["null_net_r_p95"],
                              "null_trades_share": l["null_trades_share"],
                              "excess_r_per_trade_vs_random": s["observed_mean_r"] - l["null_mean_r_mean"],
                              "share_of_random_histories_worse_pct": 100.0 * (1.0 - l["n_exceed"] / l["n_runs"]),
                              "resolution": lres}
    return s


def main() -> None:
    t0 = time.perf_counter()
    n_registry = registry.count_trials()
    floor_registry = n_registry / (N_RUNS + 1.0)
    if floor_registry >= ALPHA:
        raise SystemExit(f"{N_RUNS} runs cannot resolve Holm over {n_registry} registered trials "
                         f"(smallest possible adjusted p = {floor_registry:.3f}); raise N_RUNS")
    out: dict = {"n_runs": N_RUNS, "n_runs_deep": N_RUNS_DEEP, "min_exceed_for_one_stage": MIN_EXCEED, "tests": {}}
    tests: list[tuple[str, dict]] = []

    # k of the like-for-like null of mode 3: DEV signal bars only, per timeframe (VAL is not consulted)
    p3 = pp.PineParams(mode=3)
    frames = {tf: fx.split_frames(tf) for tf in ("1h", "4h")}
    like_k = {}
    for tf in ("1h", "4h"):
        dev_df, dev_src = frames[tf]["dev"]
        like_k[tf] = payoff_ratio(pp.signal_frame(dev_src, p3).loc[dev_df.index])["tp_over_stop_median_signal_bars"]
    out["mode3_like_for_like_k"] = like_k

    bars = fx.tv_bars()
    for mode in fx.MODES:
        p = pp.PineParams(mode=mode)
        f = pp.signal_frame(bars, p)
        close = bars["close"].to_numpy()
        el = (f["stop_dist_long"].to_numpy() / close >= 0.01)
        es = (f["stop_dist_short"].to_numpy() / close >= 0.01)
        s = bench(bars, f, pp.engine_config("tv_as_run", p), per_side_eligible=(el, es),
                  like_k=like_k["1h"] if mode == 3 else None)
        s["eligible_share_long_pct"], s["eligible_share_short_pct"] = float(el.mean() * 100), float(es.mean() * 100)
        s["eligible_share_both_sides_pct"] = float((el & es).mean() * 100)      # the mask used before the review
        tests.append((f"as_run/1h/val_tv/{mode}", s))
        print(f"as_run/1h/val_tv/{mode} done {time.perf_counter() - t0:.0f}s", flush=True)

    for tf, group in (("1h", "research"), ("4h", "research_4h")):
        for mode in fx.MODES:
            p = pp.PineParams(mode=mode)
            for split, (df, src) in frames[tf].items():
                f = pp.signal_frame(src, p).loc[df.index]
                s = bench(df, f, pp.engine_config("research", p, costs="exness_base"),
                          like_k=like_k[tf] if mode == 3 else None)
                tests.append((f"{group}/{tf}/{split}/{mode}", s))
                print(f"{group}/{tf}/{split}/{mode} done {time.perf_counter() - t0:.0f}s", flush=True)

    pv = np.array([s["p_value"] for _, s in tests])
    fam = stats.holm_bonferroni(pv)
    full = stats.holm_bonferroni(pv, n_tests=max(n_registry, len(pv)))
    rows, rows3 = [], []
    for (name, s), a, b in zip(tests, fam["adjusted"], full["adjusted"]):
        s["p_holm_family"], s["p_holm_registry"] = float(a), float(b)
        out["tests"][name] = s
        g, tf, split, mode = name.split("/")
        rows.append([g, tf, split, int(mode), s["n_trades"], s["pf"], s["observed_net_r"], s["observed_mean_r"],
                     s["exp_r_ci_low"], s["exp_r_ci_high"], s["null_mean_r_mean"], s["excess_r_per_trade_vs_random"],
                     s["null_net_r_p05"], s["null_net_r_p95"], s["null_trades_share"], s["n_runs"], s["n_exceed"],
                     f"{s['p_value']:.2g}", f"{s['p_holm_family']:.2g}", f"{s['p_holm_registry']:.2g}"])
        if "like_for_like" in s:
            l = s["like_for_like"]
            rows3.append([g, tf, split, s["n_trades"], s["observed_mean_r"], s["tp_over_stop_median_signal_bars"],
                          s["tp_over_stop_median_all_bars"], s["null_mean_r_mean"], f"{s['p_value']:.4f}",
                          l["k_target_over_stop"], l["null_mean_r_mean"], l["excess_r_per_trade_vs_random"],
                          f"{l['p_value']:.4f}", l["share_of_random_histories_worse_pct"]])
    out["holm"] = {"family_size": len(tests), "registry_trials": n_registry, "alpha": ALPHA,
                   "smallest_adjusted_p_possible_family": len(tests) / (N_RUNS + 1.0),
                   "smallest_adjusted_p_possible_registry": floor_registry,
                   "pass_family": [n for n, s in tests if s["p_holm_family"] <= ALPHA],
                   "pass_registry": [n for n, s in tests if s["p_holm_registry"] <= ALPHA]}
    md = [f"### Random-entry benchmark ({N_RUNS:,} random histories per test, same exits and costs; tests with fewer than "
          f"{MIN_EXCEED} random histories at or above the strategy were re-run with {N_RUNS_DEEP:,} independent histories) "
          "and bootstrap CI of R per trade", "",
          f"Holm family = {len(tests)} tests in this table; registry denominator = {n_registry} logged trials. Smallest "
          f"adjusted p a first-stage test could reach: {len(tests) / (N_RUNS + 1.0):.4f} (family), {floor_registry:.4f} (registry).", "",
          fx.md_table(["set", "tf", "split", "mode", "trades", "PF", "net R", "R/trade", "CI95 low", "CI95 high",
                       "random R/trade", "excess vs random", "random net R p05", "random net R p95", "random trades / strategy trades",
                       "runs", "runs >= strategy", "p (one-sided)", "p Holm (family)", "p Holm (registry)"], rows, nd=3), "",
          "### Mode 3: literal null (random bars keep their own target, a third of the stop) vs like-for-like null "
          "(random bars get target = k x stop, k = DEV median on signal bars)", "",
          fx.md_table(["set", "tf", "split", "trades", "R/trade", "target/stop on signal bars (median)",
                       "target/stop on all bars (median)", "literal: random R/trade", "literal: p", "k",
                       "like-for-like: random R/trade", "like-for-like: excess", "like-for-like: p",
                       "like-for-like: % of random histories worse"], rows3, nd=3), ""]
    out["seconds"] = time.perf_counter() - t0
    fx.save_json("significance.json", out)
    fx.save_md("significance.md", "\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
