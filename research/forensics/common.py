"""أدوات مشتركة لسكربتات التحقيق الجنائي (research/forensics). تحليل فقط، لا تنفيذ أوامر.

Shared helpers for the forensics scripts. Every backtest variant that goes through ``run`` or
``log_emulator`` is appended to research/trials.jsonl (the multiple-testing denominator).
DEV and VAL only: nothing here can open the sealed HOLDOUT split.

Run a script from the repository root, e.g.  python research/forensics/01_parity.py
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btcpro.quant import data, engine, registry  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
TV_RAW = HERE / "tv_raw"
RESULTS.mkdir(parents=True, exist_ok=True)
MODES = (1, 2, 3, 4, 5)
ALLOWED_SPLITS = ("dev", "val", "dev+val")
# FORENSICS_LOG=0 re-runs a script without appending to research/trials.jsonl again (the runs of
# the original session are already there; logging a reproduction twice would inflate the count).
LOG_TRIALS = os.environ.get("FORENSICS_LOG", "1") != "0"
TV_FILES = {
    1: TV_RAW / "tv_mode1_1h_2024-01-01_2025-06-30.json",
    4: TV_RAW / "tv_mode4_1h_2024-01-01_2025-06-30.json",
    "5_margin20": TV_RAW / "tv_mode5_margin20_1h_2024-01-01_2025-06-30.json",
}


def load(tf: str, split: str) -> pd.DataFrame:
    if split not in ALLOWED_SPLITS:
        raise ValueError("forensics uses DEV and VAL only (the HOLDOUT split is sealed)")
    return data.load_klines(tf, split)


def tv_bars() -> pd.DataFrame:
    """The 13,105 1h bars TradingView processed in Phase 2 (no indicator warm-up before them)."""
    return pp.tv_phase2_bars(load("1h", "val"))


def warm_signals(full: pd.DataFrame, part: pd.DataFrame, p: pp.PineParams) -> engine.Signals:
    """Signals for ``part`` with indicators warmed up on ``full`` (a superset that starts earlier)."""
    f = pp.signal_frame(full, p).loc[part.index]
    return engine.make_signals(part, long=f["long"], short=f["short"],
                               stop_dist_long=f["stop_dist_long"], stop_dist_short=f["stop_dist_short"],
                               tp_dist_long=f["tp_dist_long"], tp_dist_short=f["tp_dist_short"])


def split_frames(tf: str) -> dict:
    """{"dev": (df, signals_source), "val": ...}: VAL signals are warmed up on DEV+VAL."""
    dev, val = load(tf, "dev"), load(tf, "val")
    both = pd.concat([dev, val])
    return {"dev": (dev, dev), "val": (val, both)}


def stats_of(trades: pd.DataFrame, pnl: str = "pnl", r: str = "r_multiple") -> dict:
    n = len(trades)
    if n == 0:
        return {"n": 0, "win_rate": None, "pf": None, "net": 0.0, "net_r": 0.0, "exp_r": None}
    x = trades[pnl].to_numpy(dtype="float64")
    rr = trades[r].to_numpy(dtype="float64")
    gp, gl = float(x[x > 0].sum()), float(-x[x < 0].sum())
    return {"n": int(n), "win_rate": float((x > 0).mean() * 100.0), "pf": gp / gl if gl > 0 else None,
            "net": float(x.sum()), "net_r": float(np.nansum(rr)), "exp_r": float(np.nanmean(rr))}


def brief(res: engine.BacktestResult) -> dict:
    m = res.metrics
    out = {k: m.get(k) for k in ("n_trades", "net_profit", "return_pct", "profit_factor", "win_rate",
                                 "expectancy_r", "net_r", "max_drawdown_pct", "total_costs", "n_rejected")}
    out["gross_before_costs"] = (m.get("net_profit") or 0.0) + (m.get("total_costs") or 0.0)
    return out


def run(df: pd.DataFrame, p: pp.PineParams, cfg: engine.BTConfig, *, split: str, tf: str, variant: str,
        signals=None, notes: str = "", extra: dict | None = None, log: bool = True) -> engine.BacktestResult:
    """One engine backtest of a Pine mode, logged in the trial registry."""
    if split not in ALLOWED_SPLITS and not split.startswith("val:"):
        raise ValueError("DEV / VAL only")
    res = engine.run_backtest(df, signals if signals is not None else pp.signals(df, p), cfg)
    if log and LOG_TRIALS:
        params = {**p.inputs(), "tf": tf, "variant": variant}
        registry.log_backtest(f"forensics_{p.name}", params, split, res,
                              notes=("forensics diagnosis, not a candidate. " + notes).strip(), extra=extra)
    return res


def log_emulator(p: pp.PineParams, summary: dict, *, variant: str, notes: str = "", extra: dict | None = None) -> None:
    if not LOG_TRIALS:
        return
    params = {**p.inputs(), "tf": "1h", "variant": variant}
    registry.log_trial(f"forensics_{p.name}", params, "val:2024-01-01..2025-06-30T00", "tv_phase2", summary,
                       notes=("forensics diagnosis (TradingView emulator), not a candidate. " + notes).strip(),
                       extra=extra)


# --------------------------------------------------------------------------- output helpers

def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, Path):
        return str(o)
    return o


def save_json(name: str, obj) -> Path:
    path = RESULTS / name
    path.write_text(json.dumps(_clean(obj), ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def fmt(v, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):,.{nd}f}"
    return str(v)


def md_table(headers: list[str], rows: list[list], nd: int = 2) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(fmt(v, nd) for v in r) + " |")
    return "\n".join(out)


def save_md(name: str, text: str) -> Path:
    path = RESULTS / name
    path.write_text(text.rstrip() + "\n", encoding="utf-8")
    return path
