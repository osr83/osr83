"""البندان 9 و10: سلامة حساب الربح/الخسارة، وأخطاء المحاكاة وتسرب المستقبل.

A. إعادة حساب مستقلة من شموع 5m الخام (لا تستعمل المحرك ولا المحاكي ولا ta.py):
   - شموع 1h تُبنى هنا بـ pandas مباشرة، وATR(14) يُحسب بحلقة بايثون بسيطة.
   - لكل صفقة من صفقات "كما نُفِّذ" (المحاكي بلا نداءات هامش): سعر الدخول = افتتاح الساعة، مستويا
     الوقف والهدف يُعاد حسابهما (الأنماط 1 و2 و5: ATR فقط)، ثم يُمشى على شموع 5m من الساعة التالية
     للدخول حتى أول لمس للوقف أو الهدف أو حتى الوقف الزمني، ويُحسب الربح = الجهة*(خروج-دخول)*كمية - عمولة.
   - المقارنة مع المحاكي: ساعة الخروج ونوعه وسعره وربحه. الاختلاف هنا يعني أن افتراض TradingView
     لمسار السعر داخل شمعة الساعة خالف المسار الحقيقي على 5m.
B. صفقات المحرك (قواعد البروتوكول، VAL، exness_base): إعادة حساب الربح بمعادلة تكلفة مكتوبة هنا.
C. تسرب المستقبل: اختبار القطع (verify_no_lookahead) للمحرك، اختبار القطع للمحاكي، واختبار
   "تشويه المستقبل" (تغيير كل الشموع بعد نقطة يجب ألا يغيّر أي إشارة قبلها)، وفحص أن كل دخول
   عند افتتاح الشمعة التالية لشمعة الإشارة.
   بعد المراجعة المستقلة (2026-12): بوابة القطع القديمة (4-5 نقاط قطع) كانت تمرّر تسريبًا بشمعة
   واحدة بنسبة 68-75% من مجموعات القطع. البوابة الآن تقطع بعد عيّنة من شموع الإشارة ومئات النقاط
   العشوائية (إشارات فقط) ثم تعيد التشغيل الكامل على 5 نقاط. يُشغَّل هنا أيضًا "اختبار للاختبار":
   أربع استراتيجيات مسرِّبة عمدًا يجب أن ترفضها البوابة واستراتيجية سببية يجب أن تقبلها. قطع
   المحاكي: بعد كل شمعة خروج + 100 نقطة عشوائية. تشويه المستقبل: 40 نقطة لا نقطة واحدة.

Output: results/integrity.json, results/integrity.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common as fx
from common import engine, pp

COMM = 0.0003


def hourly_from_5m(m5: pd.DataFrame) -> pd.DataFrame:
    g = m5.resample("1h", label="left", closed="left")
    h = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                      "close": g["close"].last(), "n": g["open"].count()})
    return h[h["n"] > 0]


def wilder_atr(h: pd.DataFrame, n: int = 14) -> np.ndarray:
    hi, lo, cl = h["high"].to_numpy(), h["low"].to_numpy(), h["close"].to_numpy()
    out = np.full(len(h), np.nan)
    tr = []
    prev = None
    for i in range(len(h)):
        v = hi[i] - lo[i] if i == 0 else max(hi[i] - lo[i], abs(hi[i] - cl[i - 1]), abs(lo[i] - cl[i - 1]))
        tr.append(v)
        if i == n - 1:
            prev = sum(tr) / n
            out[i] = prev
        elif i >= n:
            prev = (prev * (n - 1) + v) / n
            out[i] = prev
    return out


def recompute_as_run(mode: int, bars: pd.DataFrame, m5: pd.DataFrame, h_ind: pd.DataFrame, atr: np.ndarray) -> dict:
    p = pp.PineParams(mode=mode)
    emu = pp.emulate_tv(bars, p, margin_calls=False)
    t = emu.trades
    hour = pd.Timedelta(hours=1)
    o5, h5, l5 = m5["open"], m5["high"], m5["low"]
    pos_of = {ts: i for i, ts in enumerate(h_ind.index)}
    n_ok = n_kind = n_time = n_px = n_lvl = lvl_checked = amb5 = 0
    pnl_sum = 0.0
    worst_pnl = 0.0
    diffs = []
    for r in t.itertuples(index=False):
        d = 1.0 if r.side == "long" else -1.0
        entry = float(o5.loc[r.entry_time])                        # raw 5m bar that opens the hour
        stop, limit = r.stop, r.limit
        if mode in (1, 2, 5):                                      # levels from an independent ATR
            a = atr[pos_of[r.signal_time]]
            c = float(h_ind["close"].iloc[pos_of[r.signal_time]])
            s_i, l_i = c - d * p.stop_atr * a, c + d * p.rr * p.stop_atr * a
            lvl_checked += 1
            n_lvl += int(abs(s_i - stop) <= 0.0101 and abs(l_i - limit) <= 0.0101)
        t_end = r.entry_time + p.max_bars * hour                   # time stop fills at this hour's open
        seg = slice(r.entry_time + hour, t_end - pd.Timedelta(minutes=5))
        hh, ll, oo = h5.loc[seg], l5.loc[seg], o5.loc[seg]
        if d > 0:
            hit_s, hit_l = (ll <= stop).to_numpy(), (hh >= limit).to_numpy()
        else:
            hit_s, hit_l = (hh >= stop).to_numpy(), (ll <= limit).to_numpy()
        any_hit = hit_s | hit_l
        if any_hit.any():
            k = int(np.argmax(any_hit))
            ts = hh.index[k]
            op = float(oo.iloc[k])
            both = bool(hit_s[k] and hit_l[k])
            amb5 += int(both)
            kind = "stop" if hit_s[k] else "target"                # both in one 5m bar: assume the stop
            level = stop if kind == "stop" else limit
            # a level already passed at the open of the HOUR fills at that open (TradingView 1h logic)
            gap = (ts.minute == 0) and ((op <= stop or op >= limit) if d > 0 else (op >= stop or op <= limit))
            px = op if gap else level
            exit_hour = ts.floor("1h")
        else:
            if t_end not in o5.index:                              # data ended before the time stop
                continue
            kind, px, exit_hour = "time", float(o5.loc[t_end]), t_end
        pnl = d * (px - entry) * r.qty - COMM * (entry + px) * r.qty
        pnl_sum += pnl
        emu_kind = "time" if r.comment == "time-stop" else ("stop" if r.profit < 0 and abs(r.exit_price - r.stop) < abs(r.exit_price - r.limit) else "target")
        same_time = exit_hour == r.exit_time
        same_kind = kind == emu_kind
        same_px = abs(px - r.exit_price) <= 0.0101
        n_time += int(same_time)
        n_kind += int(same_kind)
        n_px += int(same_px)
        ok = same_time and same_kind and abs(pnl - r.profit) <= 0.02
        n_ok += int(ok)
        if not ok:
            diffs.append({"entry_time": r.entry_time, "side": r.side, "emu_exit": r.exit_time, "emu_kind": emu_kind,
                          "emu_profit": r.profit, "m5_exit": exit_hour, "m5_kind": kind, "m5_profit": pnl})
            worst_pnl = max(worst_pnl, abs(pnl - r.profit))
    return {"trades": int(len(t)), "identical_exit_and_pnl": n_ok, "same_exit_hour": n_time, "same_exit_kind": n_kind,
            "same_exit_price": n_px, "levels_checked": lvl_checked, "levels_match_independent_atr": n_lvl,
            "ambiguous_even_on_5m": amb5, "emulator_net": float(t["profit"].sum()), "recomputed_net": pnl_sum,
            "net_diff": pnl_sum - float(t["profit"].sum()), "max_abs_trade_diff": worst_pnl, "differences": diffs[:10],
            "n_differences": len(diffs)}


def recompute_engine(mode: int, df: pd.DataFrame, src: pd.DataFrame) -> dict:
    """Engine trades (protocol rules, exness_base): P&L from the documented cost definition."""
    p = pp.PineParams(mode=mode)
    res = engine.run_backtest(df, fx.warm_signals(src, df, p), pp.engine_config("research", p, costs="exness_base"))
    t = res.trades
    d = np.where(t["side"] == "long", 1.0, -1.0)
    pe, px, q = t["entry_price"].to_numpy(), t["exit_price"].to_numpy(), t["qty"].to_numpy()
    spread_e = np.maximum(6.4, pe * 1.5e-4) / 2.0                  # half the round-trip spread per side
    spread_x = np.maximum(6.4, px * 1.5e-4) / 2.0
    slip_e = pe * 1e-4
    slip_x = np.where(t["exit_reason"] == "target", 0.0, px * 1e-4)  # no slippage on a limit fill
    pnl = q * (d * (px - pe) - spread_e - spread_x - slip_e - slip_x)
    diff = np.abs(pnl - t["pnl"].to_numpy())
    # structural checks
    o = df["open"].to_numpy()
    entry_next_open = bool(((t["entry_idx"] == t["signal_idx"] + 1) & (np.abs(o[t["entry_idx"].to_numpy()] - pe) < 1e-9)).all())
    inside = bool(((px <= df["high"].to_numpy()[t["exit_idx"].to_numpy()] + 1e-9)
                   & (px >= df["low"].to_numpy()[t["exit_idx"].to_numpy()] - 1e-9)).all())
    eq_chain = bool(np.allclose(t["equity_before"].to_numpy()[1:], t["equity_after"].to_numpy()[:-1]))
    risk = np.abs(q * t["stop_dist"].to_numpy() / t["equity_before"].to_numpy() * 100.0)
    lev = q * pe / t["equity_before"].to_numpy()
    return {"trades": int(len(t)), "max_abs_pnl_diff": float(diff.max()), "sum_engine": float(t["pnl"].sum()),
            "sum_recomputed": float(pnl.sum()), "entry_is_next_open": entry_next_open, "exit_inside_bar": inside,
            "equity_chain_consistent": eq_chain, "final_equity_minus_initial_minus_sum_pnl": float(
                t["equity_after"].iloc[-1] - 10_000.0 - t["pnl"].sum()),
            "risk_pct_max": float(risk.max()), "risk_pct_median": float(np.median(risk)),
            "share_capped_by_5x_pct": float((lev > 4.999).mean() * 100.0), "ambiguous_bars": int(res.meta["n_ambiguous"])}


def gate_self_test(df: pd.DataFrame) -> dict:
    """A test of the test: the gate must reject deliberately leaking strategies and accept a causal one."""
    from btcpro.quant import ta

    def peek_next_close(d):                                        # creates signals from the next close
        atr = ta.atr(d, 14)
        return engine.make_signals(d, long=d["close"].shift(-1) > d["close"] * 1.006, stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    def htf_open_time_ffill(d):                                    # 4h close joined by OPEN time
        atr = ta.atr(d, 14)
        h4 = d["close"].resample("4h", label="left", closed="left").last()
        return engine.make_signals(d, long=h4.reindex(d.index, method="ffill") > d["close"] * 1.008,
                                   stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    def suppress_on_next_bar(d):                                   # only removes causal signals
        atr = ta.atr(d, 14)
        go = ta.crossover(d["close"], ta.ema(d["close"], 20)) & ~(d["close"].shift(-1) < d["close"])
        return engine.make_signals(d, long=go, stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    def stop_from_the_next_bar(d):                                 # causal entries, leaked distance
        atr = ta.atr(d, 14)
        return engine.make_signals(d, long=ta.crossover(d["close"], ta.ema(d["close"], 20)),
                                   stop_dist=1.5 * atr.shift(-1), tp_dist=3.0 * atr)

    def causal_control(d):
        atr = ta.atr(d, 14)
        e = ta.ema(d["close"], 20)
        return engine.make_signals(d, long=ta.crossover(d["close"], e), short=ta.crossunder(d["close"], e),
                                   stop_dist=1.5 * atr, tp_dist=3.0 * atr)

    cfg = engine.BTConfig.research("exness_base", time_stop_bars=48)
    out = {}
    for strat in (peek_next_close, htf_open_time_ffill, suppress_on_next_bar, stop_from_the_next_bar, causal_control):
        m = engine.run_backtest(df, strat, cfg).metrics
        row = {"trades": m["n_trades"], "profit_factor": m["profit_factor"], "return_pct": m["return_pct"]}
        try:                                                       # the gate before the review: 5 cuts only
            engine.verify_no_lookahead(df, strat, cfg, n_cuts=5, n_signal_cuts=0, n_random_cuts=0)
            row["old_gate_5_cuts"] = "passes"
        except AssertionError:
            row["old_gate_5_cuts"] = "rejects"
        flagged = 0
        for seed in range(10):
            try:
                engine.verify_no_lookahead(df, strat, cfg, n_cuts=5, seed=seed)
            except AssertionError:
                flagged += 1
        row["new_gate_rejects_of_10_seeds"] = flagged
        out[strat.__name__] = row
    return out


def emulator_truncation(mode: int, bars: pd.DataFrame, cuts: list[int]) -> dict:
    full = pp.emulate_tv(bars, mode).trades
    compared = 0
    for k in cuts:
        part = pp.emulate_tv(bars.iloc[:k], mode).trades
        ref = full[full["exit_idx"] < k].reset_index(drop=True)
        if len(part) != len(ref):
            return {"ok": False, "cut": k, "reason": f"{len(part)} trades vs {len(ref)}"}
        for col in ("entry_idx", "exit_idx", "entry_price", "exit_price", "qty", "profit"):
            if not np.allclose(part[col].to_numpy(dtype="float64"), ref[col].to_numpy(dtype="float64"), rtol=0, atol=1e-9):
                return {"ok": False, "cut": k, "reason": f"column {col} differs"}
        compared += len(part)
    return {"ok": True, "n_cuts": len(cuts), "trades_compared": compared}


def emulator_cuts(mode: int, bars: pd.DataFrame, seed: int = 0) -> list[int]:
    """Evenly spaced cuts, the cut right after every exit bar of the full run, and 100 random cuts."""
    n = len(bars)
    exits = pp.emulate_tv(bars, mode).trades["exit_idx"].to_numpy()
    after_exit = {int(x) + 1 for x in exits if x + 1 < n}
    rng = np.random.default_rng(seed)
    return sorted({n // 5, 2 * n // 5, 3 * n // 5, 4 * n // 5} | after_exit
                  | {int(x) for x in rng.integers(max(2, n // 20), n, size=100)})


def future_perturbations(mode: int, df: pd.DataFrame, n_points: int = 40, seed: int = 0) -> dict:
    """``future_perturbation`` at the middle of the sample and at random points."""
    n = len(df)
    rng = np.random.default_rng(seed)
    ks = sorted({n // 2} | {int(x) for x in rng.integers(max(300, n // 20), n - 50, size=n_points - 1)})
    runs = [future_perturbation(mode, df, k, seed=seed + i) for i, k in enumerate(ks)]
    return {"points": len(runs), "signals_before_k_identical": all(r["signals_before_k_identical"] for r in runs),
            "points_where_the_future_did_change": sum(r["long_signals_changed_after_k"] > 0 for r in runs),
            "k_middle": next(r for r in runs if r["k"] == n // 2)}


def future_perturbation(mode: int, df: pd.DataFrame, k: int, seed: int = 0) -> dict:
    """Replace every bar from index k on with noise-scaled prices: signals before k must not move."""
    rng = np.random.default_rng(seed)
    alt = df.copy()
    f = np.exp(rng.normal(0.0, 0.05, size=len(df) - k)).cumprod()
    for col in ("open", "high", "low", "close"):
        alt.iloc[k:, alt.columns.get_loc(col)] = df[col].to_numpy()[k:] * f
    alt.iloc[k:, alt.columns.get_loc("volume")] = df["volume"].to_numpy()[k:] * rng.uniform(0.1, 10.0, size=len(df) - k)
    a, b = pp.signal_frame(df, mode).iloc[:k], pp.signal_frame(alt, mode).iloc[:k]
    same = True
    for col in a.columns:
        x, y = a[col].to_numpy(), b[col].to_numpy()
        same &= bool(np.array_equal(x, y, equal_nan=True) if x.dtype != bool else np.array_equal(x, y))
    changed_after = int((pp.signal_frame(df, mode).iloc[k:]["long"].to_numpy() != pp.signal_frame(alt, mode).iloc[k:]["long"].to_numpy()).sum())
    return {"k": k, "signals_before_k_identical": same, "long_signals_changed_after_k": changed_after}


def main() -> None:
    bars = fx.tv_bars()
    m5 = fx.load("5m", "val")
    h_ind = hourly_from_5m(m5)
    h_ind = h_ind[(h_ind.index >= bars.index[0]) & (h_ind.index <= bars.index[-1])]
    atr = wilder_atr(h_ind, 14)
    same_bars = bool(len(h_ind) == len(bars) and np.allclose(h_ind[["open", "high", "low", "close"]].to_numpy(),
                                                             bars[["open", "high", "low", "close"]].to_numpy()))
    out: dict = {"independent_1h_equals_loader_1h": same_bars, "as_run": {}, "engine": {}, "lookahead": {}}
    md: list[str] = [f"Independent 1h bars (pandas resample of raw 5m) identical to the loader's 1h bars: {same_bars}", ""]

    rows = []
    for mode in fx.MODES:
        s = recompute_as_run(mode, bars, m5, h_ind, atr)
        out["as_run"][mode] = s
        rows.append([mode, s["trades"], s["identical_exit_and_pnl"], s["same_exit_hour"], s["same_exit_kind"],
                     s["levels_checked"], s["levels_match_independent_atr"], s["ambiguous_even_on_5m"],
                     s["emulator_net"], s["recomputed_net"], s["net_diff"]])
    md += ["### A. As-run trades recomputed from raw 5m bars (independent ATR, independent path walk)", "",
           fx.md_table(["mode", "trades", "identical exit + P&L", "same exit hour", "same exit kind", "levels checked",
                        "levels equal (independent ATR)", "stop and target in one 5m bar", "emulator net",
                        "recomputed net (5m path)", "diff"], rows, nd=2), ""]

    frames = fx.split_frames("1h")
    rows = []
    for mode in fx.MODES:
        s = recompute_engine(mode, *frames["val"])
        out["engine"][mode] = s
        rows.append([mode, s["trades"], s["max_abs_pnl_diff"], s["sum_engine"], s["sum_recomputed"], s["entry_is_next_open"],
                     s["exit_inside_bar"], s["equity_chain_consistent"], s["risk_pct_median"], s["risk_pct_max"],
                     s["share_capped_by_5x_pct"], s["ambiguous_bars"]])
    md += ["### B. Engine trades (protocol rules, VAL, exness_base): P&L from the written cost definition", "",
           fx.md_table(["mode", "trades", "max |pnl diff| USD", "engine net", "recomputed net", "entry = next open",
                        "exit inside bar", "equity chain ok", "median risk %", "max risk %", "% trades at the 5x cap",
                        "bars with stop+target"], rows, nd=4), ""]

    rows = []
    for mode in fx.MODES:
        p = pp.PineParams(mode=mode)
        res = {}
        for split, (df, _) in frames.items():
            try:
                rep = engine.verify_no_lookahead(df, pp.strategy(p), pp.engine_config("research", p, costs="exness_base"), n_cuts=5)
                res[f"engine_{split}"] = {"ok": True, **rep}
            except AssertionError as exc:                     # a failure is a finding: report it
                res[f"engine_{split}"] = {"ok": False, "error": str(exc)}
        res["emulator"] = emulator_truncation(mode, bars, emulator_cuts(mode, bars))
        res["perturbation"] = future_perturbations(mode, bars)
        out["lookahead"][mode] = res
        d, v = res["engine_dev"], res["engine_val"]
        rows.append([mode, d["ok"], d.get("event_bars"), d.get("signal_checks"), d.get("trades_compared"),
                     v["ok"], v.get("event_bars"), v.get("signal_checks"), v.get("trades_compared"),
                     res["emulator"]["ok"], res["emulator"].get("n_cuts"), res["emulator"].get("trades_compared"),
                     res["perturbation"]["signals_before_k_identical"], res["perturbation"]["points"],
                     res["perturbation"]["points_where_the_future_did_change"]])
    md += ["### C. Future-leak checks", "",
           "Engine cut test = engine.verify_no_lookahead after the 2026-12 review: signals-only cuts right after a sample "
           "of 200 signal bars and at random bars (max(300, 3 / signal rate)), then 5 full re-runs (signals and closed trades).", "",
           fx.md_table(["mode", "engine cut test DEV", "signal bars", "signals-only cuts", "trades compared (5 full re-runs)",
                        "engine cut test VAL", "signal bars", "signals-only cuts", "trades compared (5 full re-runs)",
                        "emulator cut test", "cuts", "trades compared",
                        "signals before k unchanged when the future is replaced", "points k",
                        "points where the future did change (sanity: must be > 0)"], rows), ""]
    gate = gate_self_test(frames["val"][0])
    out["gate_self_test_val_1h"] = gate
    md += ["### C2. A test of the test: deliberately leaking strategies on VAL 1h (never candidates, not logged)", "",
           fx.md_table(["strategy", "trades", "PF", "return %", "gate before the review (5 cuts)", "gate now: rejected in N of 10 seeds"],
                       [[k, g["trades"], g["profit_factor"], g["return_pct"], g["old_gate_5_cuts"], g["new_gate_rejects_of_10_seeds"]]
                        for k, g in gate.items()]), ""]
    fx.save_json("integrity.json", out)
    fx.save_md("integrity.md", "\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
