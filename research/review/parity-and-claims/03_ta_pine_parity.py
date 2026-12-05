"""Reviewer check 03: btcpro/quant/ta.py against the Pine v6 reference definitions.

A. My own literal, loop-based transcriptions of the Pine v6 reference-manual pseudo-code
   (ta.sma, ta.ema [built-in behaviour: na for n-1 bars, SMA seed], ta.rma, ta.tr, ta.atr, ta.rsi,
   ta.dmi, ta.stdev, ta.bb, ta.highest/lowest with [1], ta.crossover/crossunder) compared with
   ta.py on REAL 1h bars (DEV 2019, which contains exchange outages, and the Phase-2 VAL bars).
B. Does TradingView's own output discriminate between seeding conventions?  The emulator is
   re-run with (i) ta.ema seeded with the first value (the manual's pseudo-code) and (ii) ta.rma
   seeded with the first value; trade counts / net are compared with TradingView's reported totals
   for the five modes. If the totals move away from TradingView, the SMA-seed claim in ta.py's
   docstring is supported by evidence; if they do not move, it is not.
C. Edge cases: flat bars (TR = 0), constant series (RSI), +DI = -DI = 0 (ADX denominator).

DEV / VAL only. No registry writes.  Output: scratch_03_ta.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from btcpro.quant import data, ta  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402

NA = float("nan")


def isna(x):
    return x != x


# ---------------------------------------------------------------- literal Pine transcriptions
def ref_sma(x, n):
    out = [NA] * len(x)
    for i in range(len(x)):
        if i >= n - 1:
            w = x[i - n + 1:i + 1]
            out[i] = NA if any(isna(v) for v in w) else sum(w) / n
    return out


def ref_rma(x, n):
    """pine_rma: sum := na(sum[1]) ? ta.sma(src, length) : alpha*src + (1-alpha)*nz(sum[1])"""
    alpha = 1.0 / n
    s = ref_sma(x, n)
    out = [NA] * len(x)
    prev = NA
    for i in range(len(x)):
        cur = s[i] if isna(prev) else alpha * x[i] + (1 - alpha) * prev
        out[i] = cur
        prev = cur
    return out


def ref_ema_builtin(x, n):
    """Observed built-in: na for n-1 bars, first value = SMA of the first n, then the recursion."""
    alpha = 2.0 / (n + 1.0)
    s = ref_sma(x, n)
    out = [NA] * len(x)
    prev = NA
    for i in range(len(x)):
        cur = s[i] if isna(prev) else alpha * x[i] + (1 - alpha) * prev
        out[i] = cur
        prev = cur
    return out


def ref_tr(h, l, c, handle_na):
    out = [NA] * len(h)
    for i in range(len(h)):
        if i == 0:
            out[i] = h[i] - l[i] if handle_na else NA
        else:
            out[i] = max(h[i] - l[i], abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
    return out


def ref_rsi(x, n):
    u, d = [NA] * len(x), [NA] * len(x)
    for i in range(1, len(x)):
        u[i] = max(x[i] - x[i - 1], 0.0)
        d[i] = max(x[i - 1] - x[i], 0.0)

    def rma_skip(v):                      # rma that starts at the first non-na value
        f = next((i for i, a in enumerate(v) if not isna(a)), len(v))
        return [NA] * f + ref_rma(v[f:], n)
    up, dn = rma_skip(u), rma_skip(d)
    out = [NA] * len(x)
    for i in range(len(x)):
        if isna(up[i]) or isna(dn[i]):
            continue
        out[i] = 100.0 if dn[i] == 0 else (0.0 if up[i] == 0 else 100.0 - 100.0 / (1.0 + up[i] / dn[i]))
    return out


def ref_dmi(h, l, c, di_len, adx_len):
    n = len(h)
    pdm, mdm = [NA] * n, [NA] * n
    for i in range(1, n):
        up, down = h[i] - h[i - 1], -(l[i] - l[i - 1])
        pdm[i] = up if (up > down and up > 0) else 0.0
        mdm[i] = down if (down > up and down > 0) else 0.0
    tr_ = ref_tr(h, l, c, False)

    def rma_skip(v, k):
        f = next((i for i, a in enumerate(v) if not isna(a)), len(v))
        return [NA] * f + ref_rma(v[f:], k)
    trur, sp, sm = rma_skip(tr_, di_len), rma_skip(pdm, di_len), rma_skip(mdm, di_len)
    plus, minus = [NA] * n, [NA] * n
    lp = lm = NA
    for i in range(n):                    # fixnan(100 * rma(dm) / trur)
        with np.errstate(all="ignore"):
            a = 100.0 * sp[i] / trur[i] if not (isna(sp[i]) or isna(trur[i]) or trur[i] == 0) else NA
            b = 100.0 * sm[i] / trur[i] if not (isna(sm[i]) or isna(trur[i]) or trur[i] == 0) else NA
        lp = lp if isna(a) else a
        lm = lm if isna(b) else b
        plus[i], minus[i] = lp, lm
    dx = [NA] * n
    for i in range(n):
        if isna(plus[i]) or isna(minus[i]):
            continue
        s = plus[i] + minus[i]
        dx[i] = abs(plus[i] - minus[i]) / (1.0 if s == 0 else s)
    adx = [v * 100.0 if not isna(v) else NA for v in rma_skip(dx, adx_len)]
    return plus, minus, adx


def ref_stdev(x, n):
    out = [NA] * len(x)
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        m = sum(w) / n
        out[i] = math.sqrt(sum((v - m) ** 2 for v in w) / n)
    return out


def ref_highest_prev(x, n):               # ta.highest(x, n)[1]
    out = [NA] * len(x)
    for i in range(n, len(x)):
        out[i] = max(x[i - n:i])
    return out


def ref_lowest_prev(x, n):
    out = [NA] * len(x)
    for i in range(n, len(x)):
        out[i] = min(x[i - n:i])
    return out


def maxdiff(a, b):
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    nan_mismatch = int((np.isnan(a) != np.isnan(b)).sum())
    ok = ~(np.isnan(a) | np.isnan(b))
    rel = np.abs(a[ok] - b[ok]) / np.maximum(1.0, np.abs(b[ok]))
    return {"nan_mismatch": nan_mismatch, "max_rel_diff": float(rel.max()) if ok.any() else None,
            "first_valid_ta": int(np.flatnonzero(~np.isnan(a))[0]) if (~np.isnan(a)).any() else None,
            "first_valid_ref": int(np.flatnonzero(~np.isnan(b))[0]) if (~np.isnan(b)).any() else None}


def compare(df: pd.DataFrame) -> dict:
    o, h, l, c, v = (df[k].to_numpy(dtype="float64").tolist() for k in ("open", "high", "low", "close", "volume"))
    out = {}
    for n in (20, 50, 200):
        out[f"ema{n}"] = maxdiff(ta.ema(df["close"], n), ref_ema_builtin(c, n))
    out["sma20_volume"] = maxdiff(ta.sma(df["volume"], 20), ref_sma(v, 20))
    out["atr14"] = maxdiff(ta.atr(df, 14), ref_rma(ref_tr(h, l, c, True), 14))
    out["rsi14"] = maxdiff(ta.rsi(df["close"], 14), ref_rsi(c, 14))
    p_, m_, a_ = ta.dmi(df, 14, 14)
    rp, rm, ra = ref_dmi(h, l, c, 14, 14)
    out["plus_di"], out["minus_di"], out["adx"] = maxdiff(p_, rp), maxdiff(m_, rm), maxdiff(a_, ra)
    mid, up, lo = ta.bb(df["close"], 20, 2.0)
    rs, rd = ref_sma(c, 20), ref_stdev(c, 20)
    out["bb_mid"] = maxdiff(mid, rs)
    out["bb_up"] = maxdiff(up, [a + 2 * b for a, b in zip(rs, rd)])
    out["bb_lo"] = maxdiff(lo, [a - 2 * b for a, b in zip(rs, rd)])
    out["hh20_prev"] = maxdiff(ta.shift(ta.highest(df["high"], 20), 1), ref_highest_prev(h, 20))
    out["ll20_prev"] = maxdiff(ta.shift(ta.lowest(df["low"], 20), 1), ref_lowest_prev(l, 20))
    out["hi10_prev"] = maxdiff(ta.shift(ta.highest(df["close"], 10), 1), ref_highest_prev(c, 10))
    e20 = ref_ema_builtin(c, 20)
    xu = [False] + [(c[i] > e20[i]) and (c[i - 1] <= e20[i - 1]) for i in range(1, len(c))]
    xd = [False] + [(c[i] < e20[i]) and (c[i - 1] >= e20[i - 1]) for i in range(1, len(c))]
    tu = np.asarray(ta.crossover(df["close"], ta.ema(df["close"], 20)))
    td = np.asarray(ta.crossunder(df["close"], ta.ema(df["close"], 20)))
    out["crossover_mismatch_bars"] = int((tu != np.array(xu)).sum())
    out["crossunder_mismatch_bars"] = int((td != np.array(xd)).sum())
    out["n_bars"] = len(df)
    out["flat_bars_tr0"] = int(((df["high"] - df["low"]) == 0).sum())
    return out


def seed_sensitivity(bars: pd.DataFrame) -> dict:
    """Re-run the emulator with other seeding conventions and compare with TradingView's totals."""
    rep = pp.TV_PHASE2["reported"]
    orig_ema, orig_rma, orig_rec = ta.ema, ta.rma, ta._recursive
    res = {}

    def run(label):
        r = {}
        for mode in (1, 2, 3, 4, 5):
            s = pp.emulate_tv(bars, mode).summary
            r[mode] = {"trades": s["trades"], "net": round(s["net"], 4), "tv_trades": rep[mode]["trades"], "tv_net": rep[mode]["net"],
                       "matches_tv": bool(s["trades"] == rep[mode]["trades"] and abs(s["net"] - rep[mode]["net"]) < 0.006)}
        res[label] = r

    run("as_shipped(sma seeds)")
    try:
        ta.ema = lambda src, n, seed="sma": orig_ema(src, n, seed="first")
        run("ema seeded with first value (manual pseudo-code)")
    finally:
        ta.ema = orig_ema
    try:
        def rec(a, n, alpha, seed):          # every Wilder smoothing (atr, rsi, dmi) seeded with the first value
            return orig_rec(a, n, alpha, "first" if abs(alpha - 1.0 / n) < 1e-15 else seed)
        ta._recursive = rec
        run("rma (atr/rsi/dmi) seeded with first value")
    finally:
        ta._recursive = orig_rec
    return res


def edge_cases() -> dict:
    out = {}
    idx = pd.date_range("2024-01-01", periods=60, freq="1h", tz="UTC")
    flat = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 0.0}, index=idx)
    out["flat_series_rsi_last"] = float(ta.rsi(flat["close"], 14).iloc[-1])           # Pine: down == 0 -> 100
    p_, m_, a_ = ta.dmi(flat, 14, 14)
    out["flat_series_plus_di_last"] = None if np.isnan(p_.iloc[-1]) else float(p_.iloc[-1])
    out["flat_series_adx_last"] = None if np.isnan(a_.iloc[-1]) else float(a_.iloc[-1])
    out["flat_series_atr_last"] = float(ta.atr(flat, 14).iloc[-1])
    lo, up = ta.bb(flat["close"], 20, 2.0)[2], ta.bb(flat["close"], 20, 2.0)[1]
    out["flat_series_bb_width_last"] = float(up.iloc[-1] - lo.iloc[-1])
    # strictly rising closes: avg loss == 0 -> RSI 100
    rising = pd.Series(np.arange(1.0, 61.0), index=idx)
    out["rising_rsi_last"] = float(ta.rsi(rising, 14).iloc[-1])
    falling = pd.Series(np.arange(60.0, 0.0, -1.0), index=idx)
    out["falling_rsi_last"] = float(ta.rsi(falling, 14).iloc[-1])
    return out


def main() -> None:
    dev19 = data.load_klines("1h", "dev", start="2019-01-01", end="2020-01-01")
    val = data.load_klines("1h", "val")
    bars = pp.tv_phase2_bars(val)
    out = {"dev_2019": compare(dev19), "val_phase2": compare(bars), "seed_sensitivity": seed_sensitivity(bars),
           "edge_cases": edge_cases()}
    (HERE / "scratch_03_ta.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
