"""مراجعة مستقلة: هل ينفّذ المحرك بأسعار كانت متاحة فعلًا وفي الوقت الصحيح؟

Independent adversarial review (timing / tradable fills). Analysis only. VAL only (1m bars exist
from 2024-01-01), HOLDOUT never loaded.

A. Canaries on real VAL 1h bars (zero costs). If the engine entered one bar too early, a "bullish
   bar" signal would show a large positive expectancy. Expected for a clean engine: about zero,
   and equal to an independent vectorised calculation from the raw opens.
B. Shifted-signal test on the five Pine modes (protocol rules, zero costs): signals delayed by one
   bar (+1), as they are (0) and advanced by one bar (-1 = what a one-bar leak would look like).
C. Minute-by-minute replay of every engine trade (protocol rules, exness_base, VAL) written here
   from scratch: entry = first 1m open of the entry hour; walk 1m bars; a 1m bar that OPENS
   beyond the stop fills at that open; otherwise the level; time stop at the open 48 h after
   the entry. Compare exit hour / reason / price with the engine, and measure how far 1m opens
   jump past the stop (a fill the hourly engine prices exactly at the stop).

Run:  python research/review/lookahead/03_engine_canaries_and_minute_replay.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from btcpro.quant import data, engine  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402

OUT = Path(__file__).resolve().parent / "scratch_03_engine.json"


# --------------------------------------------------------------------------- A. canaries

def canary(df: pd.DataFrame) -> dict:
    o, c = df["open"].to_numpy(), df["close"].to_numpy()
    bull = c > o
    cfg = engine.BTConfig(costs="zero", fill="next_open", sizing="fixed", fixed_qty=0.001, max_leverage=None,
                          time_stop_bars=1, time_stop_fill="next_open", close_at_end=False)
    out = {}
    for name, sig in (("bull_bar_as_is", bull), ("bull_bar_delayed_1", np.r_[False, bull[:-1]]),
                      ("bull_bar_PEEK_1(leak reference)", np.r_[bull[1:], False])):
        res = engine.run_backtest(df, engine.make_signals(df, long=sig), cfg)
        t = res.trades
        ret = (t["exit_price"] / t["entry_price"] - 1.0).to_numpy()
        # independent: accepted signals are every signal bar s with no trade open; entry open[s+1], exit open[s+2]
        s_idx, free = [], 0
        for s in np.flatnonzero(sig):
            if s >= free and s + 2 < len(df):
                s_idx.append(s)
                free = s + 2
        s_idx = np.array(s_idx)
        ind = o[s_idx + 2] / o[s_idx + 1] - 1.0
        out[name] = {"trades": int(len(t)), "mean_ret_bps": float(ret.mean() * 1e4),
                     "t_stat": float(ret.mean() / ret.std(ddof=1) * np.sqrt(len(ret))),
                     "independent_trades": int(len(ind)), "independent_mean_ret_bps": float(ind.mean() * 1e4),
                     "max_abs_diff_vs_independent": float(np.abs(ret - ind).max()) if len(ret) == len(ind) else None,
                     "all_entries_are_open_of_signal_plus_1": bool((t["entry_idx"] == t["signal_idx"] + 1).all()
                                                                   and np.allclose(t["entry_price"], o[t["entry_idx"]]))}
    return out


# --------------------------------------------------------------------------- B. shifted signals

def shifted(df: pd.DataFrame, src: pd.DataFrame) -> dict:
    out = {}
    for mode in (1, 2, 3, 4, 5):
        p = pp.PineParams(mode=mode)
        f = pp.signal_frame(src, p).loc[df.index]
        cfg = pp.engine_config("research", p, costs="zero")
        row = {}
        for k in (+1, 0, -1):
            g = f.shift(k)
            g["long"] = g["long"].fillna(False).astype(bool)
            g["short"] = g["short"].fillna(False).astype(bool)
            res = engine.run_backtest(df, engine.make_signals(df, **{c: g[c] for c in g.columns}), cfg)
            row[f"shift_{k:+d}"] = {"trades": res.metrics["n_trades"], "gross_r_per_trade": res.metrics["expectancy_r"],
                                    "pf": res.metrics["profit_factor"]}
        out[mode] = row
    return out


# --------------------------------------------------------------------------- C. minute replay

def minute_replay(df: pd.DataFrame, src: pd.DataFrame, m1: pd.DataFrame) -> dict:
    hour = pd.Timedelta(hours=1)
    t_ns = m1.index.asi8
    o1, h1, l1 = m1["open"].to_numpy(), m1["high"].to_numpy(), m1["low"].to_numpy()
    out = {}
    for mode in (1, 2, 3, 4, 5):
        p = pp.PineParams(mode=mode)
        f = pp.signal_frame(src, p).loc[df.index]
        sig = engine.make_signals(df, **{c: f[c] for c in f.columns})
        res = engine.run_backtest(df, sig, pp.engine_config("research", p, costs="exness_base"))
        t = res.trades[res.trades["exit_reason"] != "end"]
        n_same = n_kind = n_hour = n_px = 0
        n_engine_stop_but_target_first = n_engine_target_but_stop_first = 0
        jump_bps, n_stop = [], 0
        entry_diff = 0.0
        examples = []
        for r in t.itertuples(index=False):
            d = 1.0 if r.side == "long" else -1.0
            a = int(np.searchsorted(t_ns, r.entry_time.value))
            end_time = r.entry_time + p.max_bars * hour
            b = int(np.searchsorted(t_ns, end_time.value))
            entry_diff = max(entry_diff, abs(o1[a] - r.entry_price))
            stop, target = r.stop_init, r.target_init
            hh, ll, oo = h1[a:b], l1[a:b], o1[a:b]
            if d > 0:
                hs, ht = ll <= stop, hh >= target
            else:
                hs, ht = hh >= stop, ll <= target
            anyhit = hs | ht
            if anyhit.any():
                k = int(np.argmax(anyhit))
                is_stop = bool(hs[k])                          # both in one minute: stop first (worst case)
                op = oo[k]
                if is_stop:
                    beyond = (op <= stop) if d > 0 else (op >= stop)
                    px = op if beyond else stop
                    n_stop += 1
                    jump_bps.append(abs(op - stop) / stop * 1e4 if beyond else 0.0)
                    kind = "stop"
                else:
                    beyond = (op >= target) if d > 0 else (op <= target)
                    px = op if beyond else target
                    kind = "target"
                xh = m1.index[a + k].floor("1h")
            else:
                if b >= len(o1):
                    continue
                kind, px, xh = "time", o1[b], end_time
            same_kind = kind == r.exit_reason
            same_hour = xh == r.exit_time
            same_px = abs(px - r.exit_price) <= 1e-6
            n_kind += same_kind
            n_hour += same_hour
            n_px += same_px
            n_same += (same_kind and same_hour and same_px)
            if not same_kind:
                if r.exit_reason == "stop" and kind == "target":
                    n_engine_stop_but_target_first += 1
                if r.exit_reason == "target" and kind == "stop":
                    n_engine_target_but_stop_first += 1
                if len(examples) < 3:
                    examples.append({"entry": str(r.entry_time), "engine": [r.exit_reason, str(r.exit_time), r.exit_price],
                                     "replay": [kind, str(xh), float(px)], "ambiguous": bool(r.ambiguous)})
        jb = np.array(jump_bps) if jump_bps else np.array([0.0])
        out[mode] = {
            "trades": int(len(t)), "identical": int(n_same), "same_kind": int(n_kind), "same_hour": int(n_hour),
            "same_price": int(n_px), "max_abs_entry_minus_first_1m_open": float(entry_diff),
            "engine_stop_but_1m_says_target_first(conservative)": n_engine_stop_but_target_first,
            "engine_target_but_1m_says_stop_first(OPTIMISTIC)": n_engine_target_but_stop_first,
            "engine_ambiguous_bars": int(t["ambiguous"].sum()),
            "stop_exits_in_replay": int(n_stop),
            "stop_exits_where_a_1m_open_jumped_past_the_stop": int((jb > 0).sum()),
            "mean_jump_bps_over_all_stop_exits": float(jb.mean()), "max_jump_bps": float(jb.max()),
            "examples": examples,
        }
        print("replay", mode, json.dumps(out[mode]), flush=True)
    return out


def main() -> None:
    val = data.load_klines("1h", "val")
    dev = data.load_klines("1h", "dev")
    both = pd.concat([dev, val])
    m1 = data.load_klines("1m", "val")
    out = {"A_canary": canary(val)}
    print(json.dumps(out["A_canary"], indent=1), flush=True)
    out["B_shifted"] = shifted(val, both)
    print(json.dumps(out["B_shifted"], indent=1), flush=True)
    out["C_minute_replay"] = minute_replay(val, both, m1)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
