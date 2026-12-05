"""مراجعة مستقلة: آلة حالات مرجعية شمعةً بشمعة تُقارَن بالمحرك على إعدادات عشوائية.

Independent adversarial review. Analysis only. Synthetic bars + (part B) real VAL bars.

A. ``ref_sim`` below is a per-BAR state machine written only from the "Timeline of one bar"
   contract in the engine docstring (the engine itself is a per-TRADE loop, so the two share no
   structure). It covers: fill next_open/close, exit_active_from, anchor, intrabar worst/tv/best,
   time stop (both fill modes), breakeven, trailing (extreme/close, activation), custom exit
   signals, on_opposite ignore/close/reverse, risk sizing with the leverage cap, compounding.
   Costs are zero so that P&L depends on timing and prices only. Random configurations and
   random signals on gappy random walks: every trade must agree (signal bar, entry bar, exit bar,
   prices, quantity, P&L).
B. Magnifier on real data: VAL 1h bars with deliberately tight brackets (many bars touch both
   levels) and the real 1m bars as ``ltf``; a minute-by-minute replay written here is the truth.

Run:  python research/review/lookahead/07_reference_state_machine_fuzz.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from btcpro.quant import data, engine, ta  # noqa: E402

OUT = Path(__file__).resolve().parent / "scratch_07_reference.json"
INF = float("inf")


def random_bars(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ret = rng.standard_t(3, size=n) * 0.005
    gap = rng.standard_t(2, size=n) * 0.01 * (rng.random(n) < 0.2)
    o = np.empty(n)
    c = np.empty(n)
    prev = 20_000.0
    for i in range(n):
        o[i] = max(prev * (1 + gap[i]), 100.0)
        c[i] = max(o[i] * (1 + ret[i]), 100.0)
        prev = c[i]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.003, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.003, n)))
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1.0}, index=idx)


def ref_sim(df: pd.DataFrame, sig: engine.Signals, cfg: engine.BTConfig) -> pd.DataFrame:
    O, H, L, C = (df[k].to_numpy().tolist() for k in ("open", "high", "low", "close"))
    n = len(df)
    sig_long = sig.long & cfg.allow_long          # a dropped side does not exist (neither entry nor "opposite")
    sig_short = sig.short & cfg.allow_short
    nxt = cfg.fill == "next_open"
    time_close = (cfg.time_stop_fill or cfg.fill) == "close"
    bal = cfg.initial_capital
    rows = []
    pos = None                 # dict while in a position
    pending_exit = None        # reason string
    pending_entry = None       # (d, qty, s)
    reverse_after = None       # (d_new, qty_new, s)

    def size(equity, s, d):
        sd = (sig.stop_dist_long if d > 0 else sig.stop_dist_short)[s]
        if not (equity > 0) or not (sd == sd and sd > 0):
            return None
        q = equity * cfg.risk_pct / 100.0 / sd
        if cfg.max_leverage is not None:
            q = min(q, cfg.max_leverage * equity / C[s])
        return q if q > 0 else None

    def open_pos(d, qty, s, e, price, first_exit):
        sd = (sig.stop_dist_long if d > 0 else sig.stop_dist_short)[s]
        td = (sig.tp_dist_long if d > 0 else sig.tp_dist_short)[s]
        anchor = C[s] if cfg.anchor == "signal_close" else price
        return {"d": d, "qty": qty, "s": s, "e": e, "entry": price, "sd": sd,
                "stop": anchor - d * sd if (sd == sd and 0 < sd < INF) else -d * INF,
                "target": anchor + d * td if (td == td and 0 < td < INF) else d * INF,
                "first_exit": first_exit, "bars": 0, "hi": price, "lo": price}

    def close_pos(x, price, reason):
        nonlocal bal, pos
        pnl = pos["qty"] * pos["d"] * (price - pos["entry"])
        bal += pnl
        rows.append((pos["s"], pos["e"], x, pos["entry"], price, pos["qty"], pnl, reason, pos["d"]))
        pos = None

    for j in range(n):
        o, h, l, c = O[j], H[j], L[j], C[j]
        closed_at_this_close = False
        # ---- 1. open
        if pos is not None and pending_exit is not None:
            close_pos(j, o, pending_exit)
            pending_exit = None
            if reverse_after is not None:
                d2, q2, s2 = reverse_after
                reverse_after = None
                pos = open_pos(d2, q2, s2, j, o, j if cfg.exit_active_from == "entry_bar" else j + 1)
        if pending_entry is not None:
            d, q, s = pending_entry
            pending_entry = None
            pos = open_pos(d, q, s, j, o, j if cfg.exit_active_from == "entry_bar" else j + 1)
        # ---- 2. inside the bar
        if pos is not None and j >= pos["first_exit"]:
            d, stop, target = pos["d"], pos["stop"], pos["target"]
            if d > 0:
                gap_s, gap_t, hit_s, hit_t = o <= stop, o >= target, l <= stop, h >= target
            else:
                gap_s, gap_t, hit_s, hit_t = o >= stop, o <= target, h >= stop, l <= target
            if gap_s:
                close_pos(j, o, "stop")
            elif gap_t:
                close_pos(j, o, "target")
            elif hit_s and hit_t:
                if cfg.intrabar == "worst":
                    stop_first = True
                elif cfg.intrabar == "best":
                    stop_first = False
                else:
                    high_first = (h - o) < (o - l)
                    stop_first = (not high_first) if d > 0 else high_first
                close_pos(j, stop if stop_first else target, "stop" if stop_first else "target")
            elif hit_s:
                close_pos(j, stop, "stop")
            elif hit_t:
                close_pos(j, target, "target")
        # ---- 3. close
        if pos is not None and not (cfg.fill == "close" and pos["e"] == j and pos["bars"] == 0 and pos.get("just_opened")):
            d = pos["d"]
            pos["bars"] += 1
            pos["hi"], pos["lo"] = max(pos["hi"], h), min(pos["lo"], l)
            sd = pos["sd"]
            has_sd = sd == sd and 0 < sd < INF
            fav = (pos["hi"] - pos["entry"]) if d > 0 else (pos["entry"] - pos["lo"])
            if cfg.breakeven_at_r is not None and has_sd and fav >= cfg.breakeven_at_r * sd:
                new = pos["entry"] + d * cfg.breakeven_offset_r * sd
                if d * (new - pos["stop"]) > 0:
                    pos["stop"] = new
            if cfg.trail_r is not None and has_sd and (cfg.trail_activate_r is None or fav >= cfg.trail_activate_r * sd):
                ref = (pos["hi"] if d > 0 else pos["lo"]) if cfg.trail_ref == "extreme" else c
                new = ref - d * cfg.trail_r * sd
                if d * (new - pos["stop"]) > 0:
                    pos["stop"] = new
            custom = (sig.exit_long if d > 0 else sig.exit_short)
            reason = None
            if custom is not None and custom[j]:
                reason = "signal"
            elif cfg.on_opposite != "ignore" and ((sig_short[j] and not sig_long[j]) if d > 0 else sig_long[j]):
                reason = "opposite"
            elif cfg.time_stop_bars and pos["bars"] >= cfg.time_stop_bars:
                reason = "time"
            if reason is not None and j < n - 1 or (reason is not None and (reason == "time" and time_close or reason != "time" and not nxt)):
                at_close = time_close if reason == "time" else (not nxt)
                rev = None
                if reason == "opposite" and cfg.on_opposite == "reverse" and j < n - 1:
                    mtm = bal + pos["qty"] * d * (c - pos["entry"])
                    rev_equity = (bal + pos["qty"] * d * (c - pos["entry"])) if at_close else mtm
                    q2 = size(rev_equity, j, -d)
                    if q2 is not None:
                        rev = (-d, q2, j)
                if at_close:
                    close_pos(j, c, reason)
                    closed_at_this_close = True
                    if rev is not None:
                        pos = open_pos(rev[0], rev[1], rev[2], j, c, j + 1 if cfg.exit_active_from == "entry_bar" else j + 2)
                else:
                    pending_exit = reason
                    reverse_after = rev
        if pos is None and not closed_at_this_close and pending_entry is None and j < n - 1:
            d = 1 if sig_long[j] else (-1 if sig_short[j] else 0)
            if d:
                q = size(bal, j, d)
                if q is not None:
                    if nxt:
                        pending_entry = (d, q, j)
                    else:
                        pos = open_pos(d, q, j, j, c, j + 1 if cfg.exit_active_from == "entry_bar" else j + 2)
    if pos is not None and cfg.close_at_end:
        close_pos(n - 1, C[n - 1], "end")
    return pd.DataFrame(rows, columns=["signal_idx", "entry_idx", "exit_idx", "entry_price", "exit_price", "qty", "pnl", "reason", "d"])


def random_case(seed: int):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(300, 1200))
    df = random_bars(n, seed)
    atr = np.asarray(ta.atr(df, 14))
    p_sig = rng.choice([0.03, 0.1, 0.3])
    long = rng.random(n) < p_sig
    short = rng.random(n) < p_sig
    k_stop = rng.choice([0.4, 1.0, 2.5])
    sd = k_stop * atr * rng.uniform(0.7, 1.3, n)
    sd[rng.random(n) < 0.03] = np.nan
    td = sd * rng.choice([0.5, 1.5, 3.0])
    if rng.random() < 0.3:
        td = np.full(n, np.nan)
    kw = {}
    if rng.random() < 0.4:
        kw["exit_long"] = rng.random(n) < 0.05
        kw["exit_short"] = rng.random(n) < 0.05
    sig = engine.make_signals(df, long=long, short=short, stop_dist=sd, tp_dist=td, **kw)
    cfg = engine.BTConfig(
        costs="zero", fill=str(rng.choice(["next_open", "close"])),
        on_opposite=str(rng.choice(["ignore", "close", "reverse"])),
        anchor=str(rng.choice(["signal_close", "fill"])), intrabar=str(rng.choice(["worst", "tv", "best"])),
        exit_active_from=str(rng.choice(["entry_bar", "next_bar"])),
        time_stop_bars=[None, 1, 5, 20][int(rng.integers(0, 4))],
        time_stop_fill=[None, "next_open", "close"][int(rng.integers(0, 3))],
        breakeven_at_r=[None, 0.5, 1.0][int(rng.integers(0, 3))], breakeven_offset_r=float(rng.choice([0.0, 0.2])),
        trail_r=[None, 1.0, 2.0][int(rng.integers(0, 3))], trail_ref=str(rng.choice(["extreme", "close"])),
        trail_activate_r=[None, 1.0][int(rng.integers(0, 2))],
        allow_long=bool(rng.random() < 0.9), allow_short=bool(rng.random() < 0.9))
    return df, sig, cfg


def compare(a: pd.DataFrame, b: pd.DataFrame) -> int | None:
    """Index of the first differing trade, or None when identical."""
    m = min(len(a), len(b))
    for k in range(m):
        x, y = a.iloc[k], b.iloc[k]
        coarse = "stop" if y["exit_reason"] in ("stop", "breakeven", "trail") else y["exit_reason"]
        if (x["signal_idx"] != y["signal_idx"] or x["entry_idx"] != y["entry_idx"] or x["exit_idx"] != y["exit_idx"]
                or abs(x["entry_price"] - y["entry_price"]) > 1e-9 or abs(x["exit_price"] - y["exit_price"]) > 1e-6
                or not math.isclose(x["qty"], y["qty"], rel_tol=1e-9) or abs(x["pnl"] - y["pnl"]) > 1e-6 * max(1.0, abs(y["pnl"]))
                or x["reason"] != coarse):
            return k
    return None if len(a) == len(b) else m


def fuzz(n_cases: int) -> dict:
    bad, total = [], 0
    by_feature: dict[str, int] = {}
    for seed in range(n_cases):
        df, sig, cfg = random_case(seed)
        eng = engine.run_backtest(df, sig, cfg).trades
        ref = ref_sim(df, sig, cfg)
        total += len(eng)
        k = compare(ref, eng)
        if k is not None:
            feat = f"fill={cfg.fill},opp={cfg.on_opposite},tsf={cfg.time_stop_fill},exit_sig={sig.exit_long is not None}"
            by_feature[feat] = by_feature.get(feat, 0) + 1
            if len(bad) < 6:
                rec = {"seed": seed, "first_diff": k, "n_ref": len(ref), "n_eng": len(eng),
                       "cfg": {f: getattr(cfg, f) for f in ("fill", "on_opposite", "anchor", "intrabar", "exit_active_from",
                                                            "time_stop_bars", "time_stop_fill", "breakeven_at_r", "trail_r",
                                                            "trail_ref", "trail_activate_r")}}
                if k < len(ref):
                    rec["ref"] = {c: (v.item() if hasattr(v, "item") else v) for c, v in ref.iloc[k].items()}
                if k < len(eng):
                    rec["eng"] = {c: (v.item() if hasattr(v, "item") else v) for c, v in
                                  eng.iloc[k][["side", "signal_idx", "entry_idx", "exit_idx", "entry_price", "exit_price", "qty", "pnl", "exit_reason"]].items()}
                bad.append(rec)
    return {"cases": n_cases, "engine_trades": int(total), "cases_with_difference": sum(by_feature.values()),
            "by_feature": by_feature, "examples": bad}


def magnifier_real() -> dict:
    h1 = data.load_klines("1h", "val")
    m1 = data.load_klines("1m", "val")
    atr = ta.atr(h1, 14)
    n = len(h1)
    long = np.zeros(n, dtype=bool)
    long[np.arange(20, n - 2, 3)] = True
    out = {}
    t_ns = m1.index.asi8
    h1m, l1m, o1m = m1["high"].to_numpy(), m1["low"].to_numpy(), m1["open"].to_numpy()
    for side in ("long", "short"):
        kw = {"long": long} if side == "long" else {"short": long}
        sig = engine.make_signals(h1, stop_dist=0.25 * atr, tp_dist=0.25 * atr, **kw)
        cfg = engine.BTConfig(costs="zero", fill="next_open", anchor="fill", intrabar="worst", exit_active_from="entry_bar",
                              sizing="fixed", fixed_qty=0.001, max_leverage=None, time_stop_bars=3)
        res = engine.run_backtest(h1, sig, cfg, ltf=m1)
        t = res.trades[res.trades["exit_reason"] != "end"]
        d = 1.0 if side == "long" else -1.0
        agree = disagree = amb_1m = 0
        wrong_optimistic = 0
        for r in t.itertuples(index=False):
            if r.exit_reason == "time":
                a = int(np.searchsorted(t_ns, r.entry_time.value))
                b = int(np.searchsorted(t_ns, r.exit_time.value))
            else:
                a = int(np.searchsorted(t_ns, r.entry_time.value))
                b = int(np.searchsorted(t_ns, (r.exit_time + pd.Timedelta(hours=1)).value))
            hh, ll = h1m[a:b], l1m[a:b]
            hs = (ll <= r.stop_init) if d > 0 else (hh >= r.stop_init)
            ht = (hh >= r.target_init) if d > 0 else (ll <= r.target_init)
            anyhit = hs | ht
            if not anyhit.any():
                truth = "time"
            else:
                k = int(np.argmax(anyhit))
                if hs[k] and ht[k]:
                    amb_1m += 1
                    truth = "stop"                    # same convention as the engine's worst case on the sub-bar
                else:
                    truth = "stop" if hs[k] else "target"
            if truth == r.exit_reason:
                agree += 1
            else:
                disagree += 1
                wrong_optimistic += int(r.exit_reason == "target" and truth == "stop")
        out[side] = {"trades": int(len(t)), "ambiguous_1h_bars": int(t["ambiguous"].sum()),
                     "resolved_by_magnifier": int((t["resolved_by"] == "magnifier").sum()),
                     "agree_with_minute_replay": agree, "disagree": disagree, "disagree_optimistic": wrong_optimistic,
                     "both_levels_inside_one_1m_bar": amb_1m}
    return out


def main() -> None:
    out = {"A_fuzz": fuzz(600)}
    print(json.dumps(out["A_fuzz"], indent=1, default=str), flush=True)
    out["B_magnifier_real"] = magnifier_real()
    print(json.dumps(out["B_magnifier_real"], indent=1), flush=True)
    OUT.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
