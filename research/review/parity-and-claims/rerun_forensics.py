"""Reviewer scratch: re-run ONE forensics script without touching the files under review.

- FORENSICS_LOG=0  -> nothing is appended to research/trials.jsonl (and the registry writers are
  replaced by a function that raises, as a second safety net).
- common.RESULTS is redirected to research/review/parity-and-claims/rerun_results/, so the
  lead's research/forensics/results/ files are NOT overwritten.
- DEV / VAL only (the forensics loader refuses anything else).

usage: python research/review/parity-and-claims/rerun_forensics.py 01_parity.py
"""
from __future__ import annotations

import os
import runpy
import shutil
import sys
from pathlib import Path

os.environ["FORENSICS_LOG"] = "0"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FORENSICS = ROOT / "research" / "forensics"
OUT = HERE / "rerun_results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(FORENSICS))
sys.path.insert(0, str(ROOT))

import common as fx  # noqa: E402
from btcpro.quant import registry  # noqa: E402


def _boom(*a, **k):
    raise RuntimeError("reviewer re-run must not write to the trial registry")


registry.log_trial = _boom
registry.log_backtest = _boom
assert fx.LOG_TRIALS is False
fx.RESULTS = OUT
src = FORENSICS / "results" / "prediction_margin20.json"
if src.exists():
    shutil.copyfile(src, OUT / "prediction_margin20.json")

script = sys.argv[1]
runpy.run_path(str(FORENSICS / script), run_name="__main__")
