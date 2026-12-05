"""مراجعة مستقلة: توقيت صفوف مقاييس العقود (taker_ls_vol و oi) عبر عدة سنوات.

Independent adversarial review. Analysis only. DEV/VAL months only.

data.load_metrics() states that the row stamped T describes [T-5m, T) and is known at T, and
align_to_bar_open=True moves it onto the 5m bar that opens at T-5m. docs/DATA_QUALITY.md checked
that on ONE month (2023-06) and for taker_ls_vol only; the timing of the open-interest snapshot
was assumed. If in another year the stamp were the START of the interval, align_to_bar_open
would leak 5 to 10 minutes of the future into every bar.

This script repeats the check on 8 months between 2020-10 and 2025-05 using USD-M futures 5m
klines downloaded from data.binance.vision into scratch_futures/ (git-ignored):
  * taker_ls_vol(T) against taker_buy/(volume - taker_buy) of the futures bar opening at T+k*5m;
  * |oi(T) - oi(T-5m)| against the futures volume of the bar opening at T+k*5m (open interest can
    only change through trading, so the correlation peaks at the bar the snapshot follows).

Run:  python -I research/review/lookahead/05_metrics_timing.py
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from btcpro.quant import data  # noqa: E402

HERE = Path(__file__).resolve().parent
RAW = HERE / "scratch_futures"
OUT = HERE / "scratch_05_metrics_timing.json"
MONTHS = ["2020-10", "2021-06", "2022-07", "2023-01", "2023-06", "2024-03", "2024-11", "2025-05"]
LAGS = (-3, -2, -1, 0, 1, 2)


def futures_klines(month: str) -> pd.DataFrame:
    with zipfile.ZipFile(RAW / f"BTCUSDT-5m-{month}.zip") as z:
        raw = z.read(z.namelist()[0])
    k = data.parse_kline_csv(raw)
    k.index = pd.to_datetime(k["open_time"], unit="ms", utc=True)
    return k[["volume", "taker_buy_base"]]


def main() -> None:
    met = pd.concat([data.load_metrics("dev", clean=True), data.load_metrics("val", clean=True)])
    out = {}
    for month in MONTHS:
        k = futures_klines(month)
        lo = pd.Timestamp(month + "-01", tz="UTC")
        hi = lo + pd.offsets.MonthBegin(1)
        m = met[(met.index >= lo + pd.Timedelta(minutes=30)) & (met.index < hi - pd.Timedelta(minutes=30))]
        sell = k["volume"] - k["taker_buy_base"]
        ratio = (k["taker_buy_base"] / sell.where(sell > 0))
        d_oi = m["oi"].diff().abs()
        row = {"metric_rows": int(len(m)), "taker": {}, "oi": {}}
        for lag in LAGS:
            idx = m.index + pd.Timedelta(minutes=5 * lag)             # futures bar OPENING at T + lag*5m
            r = ratio.reindex(idx).to_numpy()
            x = m["taker_ls_vol"].to_numpy()
            ok = np.isfinite(r) & np.isfinite(x)
            if ok.sum() > 100:
                row["taker"][str(lag)] = {"corr": float(np.corrcoef(r[ok], x[ok])[0, 1]),
                                          "match_pct": float((np.abs(r[ok] - x[ok]) < 1e-3).mean() * 100), "n": int(ok.sum())}
            v = k["volume"].reindex(idx).to_numpy()
            y = d_oi.to_numpy()
            ok = np.isfinite(v) & np.isfinite(y)
            if ok.sum() > 100:
                # rank correlation: both are heavy-tailed
                row["oi"][str(lag)] = float(pd.Series(v[ok]).rank().corr(pd.Series(y[ok]).rank()))
        best_t = max(row["taker"], key=lambda s: row["taker"][s]["corr"]) if row["taker"] else None
        best_o = max(row["oi"], key=lambda s: row["oi"][s]) if row["oi"] else None
        row["taker_best_lag_bars"] = best_t
        row["oi_best_lag_bars"] = best_o
        out[month] = row
        print(month, "taker best lag", best_t, {s: (round(v["corr"], 4), round(v["match_pct"], 1)) for s, v in row["taker"].items()},
              "| oi best lag", best_o, {s: round(v, 3) for s, v in row["oi"].items()}, flush=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
