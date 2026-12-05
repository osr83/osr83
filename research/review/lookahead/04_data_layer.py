"""مراجعة مستقلة: طبقة البيانات (الشموع الناقصة، الفجوات، حدود الأقسام، ربط الأطر الأعلى).

Independent adversarial review of btcpro/quant/data.py and ta.htf_asof. Analysis only.
DEV and VAL only; nothing here loads the HOLDOUT split.

A. resample_ohlcv called on 1m bars with its default src_minutes=5: is a partial last bar emitted?
B. Outages in DEV: how many engine trades (protocol rules, exness_base) are entered at a "next
   open" that comes after a hole in the data, or live through an hourly bar that is incomplete
   (n_live < 12), and what do those trades contribute?
C. htf_asof on real bars against a brute-force definition built from raw 5m bars.
D. Timestamps of the futures metrics / funding / macro files: on the grid, available_at rule.

Run:  python research/review/lookahead/04_data_layer.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from btcpro.quant import data, engine, ta  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402

OUT = Path(__file__).resolve().parent / "scratch_04_data.json"


def partial_bar_with_wrong_src_minutes() -> dict:
    m1 = data.load_klines("1m", "val", start="2024-03-05", end="2024-03-06")
    cut = m1[m1.index <= pd.Timestamp("2024-03-05 10:56", tz="UTC")]            # data "ends" at 10:56 (closes 10:57)
    good = data.resample_ohlcv(cut, "1h", src_minutes=1)
    bad = data.resample_ohlcv(cut, "1h")                                         # default src_minutes=5
    full = data.resample_ohlcv(m1, "1h", src_minutes=1)
    last = bad.index[-1]
    return {
        "source_last_open": str(cut.index[-1]),
        "last_bar_with_src_minutes_1": str(good.index[-1]),
        "last_bar_with_default_src_minutes": str(last),
        "partial_bar_emitted": bool(last == pd.Timestamp("2024-03-05 10:00", tz="UTC")),
        "partial_close": float(bad["close"].iloc[-1]), "true_close_of_that_hour": float(full.loc[last, "close"]),
        "partial_high": float(bad["high"].iloc[-1]), "true_high": float(full.loc[last, "high"]),
        "partial_volume_share": float(bad["volume"].iloc[-1] / full.loc[last, "volume"]),
    }


def outages_in_dev() -> dict:
    dev = data.load_klines("1h", "dev", with_counts=True)
    bars = dev[["open", "high", "low", "close", "volume"]]
    hour_ns = 3600 * 10**9
    t = dev.index.asi8
    gap_after = np.r_[np.diff(t) > hour_ns, False]            # the bar after this one is missing
    incomplete = (dev["n_live"] < 12).to_numpy()
    out = {"dev_1h_bars": int(len(dev)), "bars_followed_by_a_hole": int(gap_after.sum()),
           "incomplete_bars_n_live_lt_12": int(incomplete.sum()), "modes": {}}
    inc_cum = np.r_[0, np.cumsum(incomplete | gap_after)]
    for mode in (1, 2, 3, 4, 5):
        p = pp.PineParams(mode=mode)
        res = engine.run_backtest(bars, pp.signals(bars, p), pp.engine_config("research", p, costs="exness_base"))
        tr = res.trades
        s, e, x = tr["signal_idx"].to_numpy(), tr["entry_idx"].to_numpy(), tr["exit_idx"].to_numpy()
        entry_delay_h = (t[e] - t[s]) / hour_ns
        late = entry_delay_h > 1.0
        touched = (inc_cum[x + 1] - inc_cum[s]) > 0            # any incomplete bar or hole from signal to exit
        hold_h = (t[x] - t[e]) / hour_ns
        out["modes"][mode] = {
            "trades": int(len(tr)), "net_r": float(tr["r_multiple"].sum()),
            "entries_filled_after_a_hole": int(late.sum()),
            "max_entry_delay_hours": float(entry_delay_h.max()),
            "net_r_of_those": float(tr["r_multiple"][late].sum()),
            "trades_touching_a_hole_or_incomplete_bar": int(touched.sum()),
            "net_r_of_touching": float(tr["r_multiple"][touched].sum()),
            "net_r_without_touching": float(tr["r_multiple"][~touched].sum()),
            "max_hours_in_trade_with_48_bar_time_stop": float(hold_h.max()),
        }
    return out


def htf_asof_bruteforce() -> dict:
    """For 1h bars: the 4h close given by htf_asof must equal the close of the last 5m bar of the
    most recent 4h bucket that ENDED at or before the 1h bar's close. Built from raw 5m only."""
    res = {}
    for split in ("val", "dev"):
        m5 = data.load_klines("5m", split)
        h1 = data.load_klines("1h", split)
        h4 = data.load_klines("4h", split)
        got = ta.htf_asof(h4["close"], h1.index, 240, 60).to_numpy()
        # brute force: last 5m close with open time < bucket end, where bucket end <= decision time
        decide = h1.index + pd.Timedelta(hours=1)
        bucket_end = decide.floor("4h")                                   # last 4h boundary <= decision time
        t5 = m5.index.asi8
        c5 = m5["close"].to_numpy()
        pos = np.searchsorted(t5, bucket_end.asi8, side="left") - 1      # last 5m bar opening before the boundary
        ok = pos >= 0
        # that 5m bar must belong to the bucket [end-4h, end); otherwise the 4h bar is absent (outage)
        start = (bucket_end - pd.Timedelta(hours=4)).asi8
        inside = ok & (t5[np.clip(pos, 0, None)] >= start)
        expect = np.where(inside, c5[np.clip(pos, 0, None)], np.nan)
        cmp_mask = inside & ~np.isnan(got)
        diff = np.abs(got[cmp_mask] - expect[cmp_mask])
        # rows where the brute force says "no closed bucket" but htf_asof returns a (stale) value
        stale = int((~inside & ~np.isnan(got)).sum())
        # the leak test: htf_asof must never equal the close of a bucket that ends AFTER the decision
        nxt_end = bucket_end + pd.Timedelta(hours=4)
        pos2 = np.searchsorted(t5, nxt_end.asi8, side="left") - 1
        future_close = c5[np.clip(pos2, 0, len(c5) - 1)]
        mid_bucket = (decide != bucket_end)                               # 1h bars that are not the last of a 4h bar
        leak_hits = int((np.isclose(got, future_close) & mid_bucket & ~np.isclose(got, expect, equal_nan=False)).sum())
        res[split] = {"h1_bars": int(len(h1)), "compared": int(cmp_mask.sum()),
                      "max_abs_diff": float(diff.max()) if diff.size else None,
                      "rows_with_stale_value_because_4h_bar_absent": stale,
                      "rows_equal_to_a_future_4h_close": leak_hits,
                      "nan_rows": int(np.isnan(got).sum())}
    return res


def timestamps() -> dict:
    out = {}
    for split in ("dev", "val"):
        m = data.load_metrics(split)
        f = data.load_funding(split)
        out[f"metrics_{split}"] = {"rows": int(len(m)), "off_5m_grid": int((m.index.asi8 % (300 * 10**9) != 0).sum()),
                                   "first": str(m.index[0]), "last": str(m.index[-1])}
        out[f"funding_{split}"] = {"rows": int(len(f)), "off_8h_grid": int((f.index.asi8 % (8 * 3600 * 10**9) != 0).sum()),
                                   "last": str(f.index[-1])}
        for name in ("dxy", "ndx"):
            x = data.load_macro(name, split)
            lag = (x["available_at"] - x.index)
            out[f"macro_{name}_{split}"] = {"rows": int(len(x)), "min_lag_hours": float(lag.min() / pd.Timedelta(hours=1)),
                                            "max_lag_hours": float(lag.max() / pd.Timedelta(hours=1)),
                                            "last_date": str(x.index[-1]), "last_available_at": str(x["available_at"].iloc[-1])}
    return out


def main() -> None:
    out = {"A_partial_bar": partial_bar_with_wrong_src_minutes()}
    print(json.dumps(out["A_partial_bar"], indent=1), flush=True)
    out["C_htf_asof"] = htf_asof_bruteforce()
    print(json.dumps(out["C_htf_asof"], indent=1), flush=True)
    out["D_timestamps"] = timestamps()
    print(json.dumps(out["D_timestamps"], indent=1), flush=True)
    out["B_outages"] = outages_in_dev()
    print(json.dumps(out["B_outages"], indent=1), flush=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
