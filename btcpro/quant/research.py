"""أداة التقييم الموحّدة لجولات البحث: تفرض التسجيل المسبق وترتيب البوابات (تحليل فقط).

The uniform, gate-enforcing evaluation harness of the research rounds
(docs/RESEARCH_PROTOCOL.md, sections 2-4 and amendment 1). Every hypothesis of a round goes
through the SAME code path, so nobody grades their own homework differently. Nothing here
places an order anywhere: it replays historical bars.

What it enforces (in code, not by convention)
---------------------------------------------
* Pre-registration (amendment 1, item 1). ``research/prereg/roundN.json`` is frozen by its
  SHA-256 in ``roundN.lock.json``. Every ``evaluate_*`` call refuses to run when the lock is
  missing, when the file's hash differs from the lock, or when the trial id is not in the file.
  A re-freeze is refused as well: once the trial registry holds a line of the round under one
  hash, neither ``freeze_prereg`` nor any stage accepts another hash for that round (deleting
  the lock and freezing an edited file does not work). Additions go into a NEW file.
* Stage order (item 9). DEV -> VAL -> walk-forward -> robustness -> HOLDOUT. A later stage
  runs only when the earlier result (a) is sealed and belongs to this trial, stage and
  pre-registration hash, (b) agrees with its own line in the append-only registry, which
  carries the gate verdict and every criterion value, (c) has a verdict that follows from its
  stored criteria (gate 1 is derived again from the stored metrics), and (d) passed. A verdict
  flipped by hand and re-hashed therefore opens nothing.
* Single shot (item 9), decided from the REGISTRY, not from files: VAL and HOLDOUT refuse when
  the registry already holds a "primary" line of the trial for that split and no sealed result
  matches it (or a ``.started`` marker / a HOLDOUT access-log entry exists). DEV is closed as
  soon as the registry holds any VAL / walk-forward / robustness / HOLDOUT line of the trial.
  Deleting a result file does not buy a second look.
* Nothing changes after the DEV gate: (1) the code fingerprint covers the trial's module AND
  every project module it imports, transitively (research.*, helpers beside it; not btcpro.*,
  whose files are hashed for information only); (2) the DEV result stores a replay signature
  (signal arrays and trade list) and every later stage first replays the frozen rule on DEV
  and refuses when the signature differs, which also catches a changed library function;
  (3) the engine configuration of DEV is stored and must be identical in every later stage.
* The same execution rules for everyone: entry at the next open, worst-case intrabar order,
  bracket active from the fill, distances from the fill price, 1 % risk, 5x cap, and the cost
  presets zero / exness_base / stress2x / stress3x / bps_only (``research_config``). A trial
  can only add exit management from a whitelist (time stop, trailing, break-even, opposite
  signal, position hook). The frozen ``engine`` block wins: "engine" extras returned by the
  function may only fill keys the trial does not define, and a disagreement is an error.
* The same null model for everyone (items 3-4): >= max(40,000, 20 x family / 0.05) random
  histories, a second independent stage of 400,000 when fewer than 20 of them reach the
  strategy, per-side eligibility, the same exits; a holding-duration-preserving null when the
  strategy leaves on a signal; a matched-exposure buy-and-hold comparison. The decision p is
  the LARGER of two p-values: the literal one on net R and a cost-matched one in which a
  random trade pays the strategy's own cost per unit of risk (``stats.NullPlan``), because a
  rule that only trades wide-stop bars would otherwise beat random bars by its cost alone.
  ``eligible*`` / ``null_signals`` handed over by the function are part of the TEST: they must
  be declared in the frozen trial, agree with the rule's own distances on its own signal bars
  and keep the stop size of the null within bounds, otherwise the evaluation is refused.
* Look-ahead: ``engine.verify_no_lookahead`` runs before any number is produced (cuts start at
  the judged window: bars before ``effective_dev_start`` are warm-up and never traded). The
  context given to the strategy is truncated together with the bars, and so is the provider
  behind it (``ctx.provider`` is a view that serves only what the context itself shows). A
  position hook is rebuilt from every truncated call and its decisions are compared bar by
  bar with the full run. A function that raises on a truncated history is not verified: the
  trial is rejected and the report says "crashed", not "leak".
* Every backtest is appended to the trial registry with ``kind`` = "primary" | "plateau" |
  "stress" (item 2), always to research/trials.jsonl for a real round ($BTCPRO_TRIALS_PATH is
  ignored there), and each stage writes ``research/roundN/results/<trial>.<stage>.json`` plus
  a short Arabic ``.md``. ``run_dev_machinery`` has no silent default: the caller must pass a
  logger (or an explicit ``logger=None``, which the output records).
* The summary reads result files through the same checks and shows a broken or edited file as
  broken, never as a verdict.

What it cannot enforce (stated, not hidden)
-------------------------------------------
* It is Python: a caller who reads parquet files directly, edits a result file AND the
  registry line that witnesses it, rewrites the registry, reaches for a private attribute
  (``ctx._provider``, ``_GRANT``) or builds a non-DEV context by hand bypasses it. The seals
  are procedure, as for the HOLDOUT seal of ``btcpro.quant.data``; the content hash of a
  result file is not keyed (there is no secret to key it with), the registry is the witness.
* The look-ahead gates sample cuts (see ``engine.verify_no_lookahead``): a pass is strong
  evidence, not proof.
* A passed gate is a measurement on historical Binance spot bars with ASSUMED Exness costs.
  It is not a proof of profitability, and nothing is "approved" before the paper-trading gate.

Readings the harness had to choose (open points for the protocol owner, not tuned to results)
---------------------------------------------------------------------------------------------
* Year concentration (gate 2): best calendar year / sum of the POSITIVE yearly net R of
  DEV + VAL together. Stricter readings exist (share of the net total; VAL alone).
* Gate 6 asks for net PF >= 1.0 and a positive net under exness_base; stress2x is reported on
  HOLDOUT but is not part of the verdict (the protocol text names one scenario).
* Gate 5 "catastrophic regime" = a bucket with >= 30 trades and PF of net R below 0.80.
* Gate 4 for a "forensics_486" trial: Holm over the forensic grid + the confirmatory family;
  the Deflated Sharpe counts the grid as well and is REPORTED only, it is not a second route
  for these trials (amendment 1, item 2 words the strict exception for the family, and the
  round-1 pre-registration asks for exactly this).
* An empty ``plateau`` list makes the plateau criterion "not applicable" (it then cannot
  fail): a confirmatory trial without neighbours should be questioned at pre-registration.
* DEV may be re-run before VAL (every run is logged and counted in ``dev_attempts``); the
  re-runs are not charged to the multiple-testing family.
* A "duration" block that would run past the last bar leaves at the last close (it is held
  for fewer bars); ``session_flags`` puts the "first bar" flag on the first EXISTING bar of a
  session; NYSE early closes (13:00) are not modelled (``btcpro.quant.features``).

Contracts for the family testers
--------------------------------
Strategy trial (kind "strategy"):  ``fn(df, ctx, **params)`` in ``trial.module`` returns what
``engine.run_backtest`` accepts (``Signals`` / dict / DataFrame of ``make_signals`` columns).
``df`` = closed bars of the trial timeframe, ``ctx`` = ``ResearchContext`` over the same span.
The dict form may carry extra keys the harness consumes: ``engine`` (whitelisted BTConfig
keys the frozen trial does not set), ``eligible`` / ``eligible_long`` / ``eligible_short``
(bool arrays: bars where a random entry of the null is allowed, e.g. the session filter of the
rule) and ``null_signals`` (like-for-like exit distances for the null; see
``stats.random_entry_benchmark``). The last four must be DECLARED in the frozen trial: either
``"null_inputs": ["eligible", "null_signals"]`` or the key name in single quotes inside the
``null_model`` text ("the function returns 'eligible' = ..."). Stop distances must exist on
every bar where a random entry is allowed (e.g. ATR based). The function is called on many
truncated histories: features of ``btcpro.quant.features`` return NaN while their source has
no row yet, and the function must treat NaN as "not known" (never raise, never signal).
A position hook must read the bar through ``view.time`` (the judged window may start after
the first bar of the frame the function saw) and is rebuilt on every call.

Diagnostic / stratified trial:  ``fn(ctx, **params)`` returns ``{"events": DataFrame, ...}``;
see ``evaluate_diagnostic``.

CLI:  python -m btcpro.quant.research {status|dev|val|wf|robust|diag|summary} [trial_id] [--round N] [--write]
      python -m btcpro.quant.research selfcheck [--no-log]  (machinery check on the Phase-2 port;
                                                             logged as kind=diagnostic unless --no-log)
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.util
import inspect
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from . import data as _data
from . import engine as _engine
from . import features as _features
from . import metrics as _metrics
from . import registry as _registry
from . import stats as _stats
from . import ta as _ta

__all__ = [
    "HARNESS_VERSION", "HarnessError", "PreregError", "StageError", "RefreezeError",
    "COST_PRESETS", "ADOPTION_PRESETS", "GATES", "DEFAULT_RULES", "ENGINE_WHITELIST", "NULL_STOP_RATIO_BOUNDS",
    "prereg_file", "lock_file", "validate_prereg", "load_prereg", "prereg_sha256", "freeze_prereg",
    "verify_lock", "get_trial", "family_sizes", "required_mc_runs",
    "RealData", "SyntheticData", "ResearchContext", "BoundStrategy", "research_config",
    "trial_fingerprint", "min_balance_analysis", "run_dev_machinery",
    "evaluate_dev", "evaluate_val", "walk_forward", "robustness", "evaluate_holdout",
    "event_study", "matched_placebo", "placebo_test", "parent_trade_events", "evaluate_diagnostic",
    "stage_reached", "summary_table", "summary_markdown", "SELFCHECK_REFERENCE", "selfcheck", "main",
]

HARNESS_VERSION = "1.1"
ROOT = Path(__file__).resolve().parents[2]
ID_RE = re.compile(r"^[A-Za-z0-9_]+$")

COST_PRESETS = ("zero", "exness_base", "stress2x", "stress3x", "bps_only")
ADOPTION_PRESETS = ("exness_base", "stress2x")       # net must be positive in BOTH (protocol section 3)

# Protocol thresholds. They are constants of the harness: a prereg file cannot relax them.
GATES = {
    1: {"min_trades": 200, "min_trades_htf": 100, "htf_minutes": 240, "min_trades_slow": 40,
        "pf_min": 1.15, "max_drawdown_pct": 20.0},
    2: {"pf_min": 1.10, "max_year_share_pct": 60.0},
    3: {"min_positive_share": 0.60},
    4: {"alpha": 0.05, "dsr_min": 0.95},
    # The protocol does not quantify "catastrophic loss in a regime". Harness definition: a
    # regime bucket with at least min_trades trades whose profit factor (of net R) is below
    # pf_floor. Reported as an open point; it must not be tuned after a result is seen.
    5: {"min_trades": 30, "pf_floor": 0.80},
    6: {"pf_min": 1.0},
}

# Values a prereg "rules" block may set. Monte Carlo sizes can only be RAISED above the floors.
DEFAULT_RULES = {
    "initial_capital": 10_000.0, "risk_pct": 1.0, "max_leverage": 5.0,
    "mc_runs": 40_000, "mc_runs_deep": 400_000, "mc_min_exceed": 20,
    "bootstrap_runs": 10_000, "forensics_denominator": 486,
    "min_lot": 0.01, "contract_size": 1.0, "balances": [100, 500, 1000, 2000, 5000, 10000],
    "wf_train_days": 365, "wf_test_days": 180,
    # A "spent" trial has no VAL stage, so the protocol's year-concentration check (gate 2) has
    # no stage for it. True = apply it to DEV inside gate 3; False = report it there only.
    "spent_year_share_binding": False,
    "lookahead_signal_cuts": 200, "lookahead_random_cuts": None,
    # cuts of the position-hook check (half after bars where the hook acted, half after other hook bars)
    "lookahead_hook_cuts": 60,
    "diag_event_cuts": 30, "diag_random_cuts": 10,
    "seed": 20261206,
}
MC_FLOOR, MC_DEEP_FLOOR, MC_MIN_EXCEED = 40_000, 400_000, 20

# BTConfig fields a trial may set (exit management only). Fill, sizing, costs, intrabar order,
# anchor and bracket activation are protocol rules and are NOT overridable.
ENGINE_WHITELIST = ("time_stop_bars", "time_stop_fill", "on_opposite", "breakeven_at_r", "breakeven_offset_r",
                    "trail_r", "trail_ref", "trail_activate_r", "position_hook")
_EXTRA_KEYS = ("engine", "eligible", "eligible_long", "eligible_short", "null_signals")
_NULL_KEYS = ("eligible", "eligible_long", "eligible_short", "null_signals")   # part of the TEST: must be declared
# median stop distance of the null's eligible bars / median stop distance of the strategy's trades:
# enforced when the function supplies "null_signals" (a trial may freeze its own bounds)
NULL_STOP_RATIO_BOUNDS = (0.5, 2.0)
_STAGES = ("dev", "val", "wf", "robust", "holdout")
_GATE_KEYS = {"dev": ("gate1",), "val": ("gate2",), "wf": ("gate3",), "robust": ("gate4", "gate5"),
              "holdout": ("gate6",), "diag": ("verdict",)}
_GRANT = object()                 # non-DEV contexts are created by the stage functions only


class HarnessError(RuntimeError):
    """Base class of the harness refusals."""


class PreregError(HarnessError):
    """Missing / invalid pre-registration, missing lock, hash mismatch, unknown trial id."""


class StageError(HarnessError):
    """A stage was asked for out of order, twice with other code, or on the wrong split."""


class RefreezeError(PreregError, StageError):
    """The registry holds lines of the round under another pre-registration hash: the file was
    edited and frozen again after results existed. Both a pre-registration and a stage refusal."""


# =========================================================================== small utilities

def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canon(obj) -> bytes:
    return json.dumps(_registry._clean(obj), ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _same(a, b, rel: float = 1e-9) -> bool:
    """Equality of two JSON-cleaned values, numbers compared with a relative tolerance."""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=1e-12)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y, rel) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_same(a[k], b[k], rel) for k in a)
    return a == b


def _canonical_registry() -> Path:
    """THE registry of a real round. Passed explicitly everywhere, so that $BTCPRO_TRIALS_PATH
    (which ``registry.trials_path(None)`` obeys) cannot divert the lines of a real evaluation."""
    return ROOT / "research" / "trials.jsonl"


def _seal(doc: dict) -> dict:
    """Add ``content_sha256`` (hash of everything else) to a result document. The hash is not
    keyed: it catches accidents. What stops an edited verdict is the registry line (``_witness``)."""
    doc = {k: v for k, v in _registry._clean(doc).items() if k != "content_sha256"}
    doc["content_sha256"] = _sha(_canon(doc))
    return doc


def _sealed_ok(doc: dict) -> bool:
    body = {k: v for k, v in doc.items() if k != "content_sha256"}
    return doc.get("content_sha256") == _sha(_canon(body))


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_json(path: Path, doc: dict) -> None:
    _write_text(path, json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False) + "\n")


def _f(v, nd: int = 2) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "غير متاح"
    if isinstance(v, bool):
        return "نعم" if v else "لا"
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.{nd}f}"
    return str(v)


# =========================================================================== pre-registration

def prereg_file(round_no: int = 1, path=None) -> Path:
    """Path of the pre-registration file: research/prereg/round<N>.json, or the test override."""
    return Path(path) if path is not None else ROOT / "research" / "prereg" / f"round{int(round_no)}.json"


def lock_file(round_no: int = 1, path=None) -> Path:
    """Path of its lock: the same name with ``.lock.json`` instead of ``.json``."""
    p = prereg_file(round_no, path)
    return p.with_name(p.name[:-5] + ".lock.json" if p.name.endswith(".json") else p.name + ".lock.json")


def validate_prereg(doc) -> list[str]:
    """Every problem of a pre-registration document, as text (an empty list = valid)."""
    bad: list[str] = []
    if not isinstance(doc, dict):
        return ["the file is not a JSON object"]
    if not isinstance(doc.get("round"), int):
        bad.append("'round' must be an integer")
    trials = doc.get("trials")
    if not isinstance(trials, list) or not trials:
        return bad + ["'trials' must be a non-empty list"]
    rules = doc.get("rules", {})
    if not isinstance(rules, dict):
        bad.append("'rules' must be an object")
        rules = {}
    if "risk_pct" in rules and float(rules["risk_pct"]) != 1.0:
        bad.append("rules.risk_pct must be 1.0 (protocol gate 1 is defined at 1% risk)")
    try:
        if "max_leverage" in rules and not 0.0 < float(rules["max_leverage"]) <= float(DEFAULT_RULES["max_leverage"]):
            bad.append(f"rules.max_leverage must be in (0, {DEFAULT_RULES['max_leverage']:g}] (the protocol cap can only be tightened)")
    except (TypeError, ValueError):
        bad.append("rules.max_leverage must be a number")
    for key, floor in (("mc_runs", MC_FLOOR), ("mc_runs_deep", MC_DEEP_FLOOR)):
        if key in rules and int(rules[key]) < floor:
            bad.append(f"rules.{key} is below the protocol floor {floor}")
    seen: set[str] = set()
    for i, t in enumerate(trials):
        tag = f"trials[{i}]"
        if not isinstance(t, dict):
            bad.append(f"{tag} is not an object")
            continue
        tid = t.get("id")
        if not isinstance(tid, str) or not ID_RE.match(tid):
            bad.append(f"{tag}.id must match [A-Za-z0-9_]+ (got {tid!r})")
        elif tid in seen:
            bad.append(f"duplicate trial id {tid!r}")
        else:
            seen.add(tid)
            tag = tid
        for key, allowed in (("tier", ("confirmatory", "exploratory")), ("kind", ("strategy", "diagnostic", "stratified")),
                             ("sides", ("long", "short", "long_short")), ("val_status", ("independent", "spent")),
                             ("denominator", ("confirmatory", "forensics_486"))):
            if t.get(key) not in allowed:
                bad.append(f"{tag}.{key} must be one of {allowed} (got {t.get(key)!r})")
        for key in ("family", "module", "function"):
            if not isinstance(t.get(key), str) or not t.get(key):
                bad.append(f"{tag}.{key} must be a non-empty string")
        try:
            _data.canon_tf(t.get("timeframe"))
        except (ValueError, TypeError, AttributeError):
            bad.append(f"{tag}.timeframe {t.get('timeframe')!r} is not a known timeframe")
        if not isinstance(t.get("params"), dict):
            bad.append(f"{tag}.params must be an object")
        if not isinstance(t.get("plateau", []), list) or any(not isinstance(p, dict) for p in t.get("plateau", [])):
            bad.append(f"{tag}.plateau must be a list of objects")
        if not isinstance(t.get("holdout_eligible"), bool):
            bad.append(f"{tag}.holdout_eligible must be true or false")
        if t.get("val_status") == "spent" and t.get("denominator") == "confirmatory" and t.get("tier") == "confirmatory":
            pass                                         # allowed: VAL seen, but not born from the forensic grid
        eng = t.get("engine", {})
        if not isinstance(eng, dict) or any(k not in ENGINE_WHITELIST or k == "position_hook" for k in eng):
            bad.append(f"{tag}.engine may only set {', '.join(k for k in ENGINE_WHITELIST if k != 'position_hook')}")
        ni = t.get("null_inputs", [])
        if not isinstance(ni, list) or any(k not in _NULL_KEYS for k in ni):
            bad.append(f"{tag}.null_inputs must be a list out of {', '.join(_NULL_KEYS)}")
        if "null_stop_ratio_bounds" in t:
            nb = t["null_stop_ratio_bounds"]
            ok = (isinstance(nb, list) and len(nb) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in nb)
                  and 0.0 < nb[0] < nb[1])
            if not ok:
                bad.append(f"{tag}.null_stop_ratio_bounds must be [low, high] with 0 < low < high")
        try:
            start = pd.Timestamp(t.get("effective_dev_start", _data.SPLITS["dev"][0]), tz="UTC")
            lo, hi = _data.split_bounds("dev")
            if not (lo <= start < hi):
                bad.append(f"{tag}.effective_dev_start must lie inside DEV")
        except (ValueError, TypeError):
            bad.append(f"{tag}.effective_dev_start is not a date")
    for i, a in enumerate(doc.get("analyses", []) or []):
        if not isinstance(a, dict) or not isinstance(a.get("id"), str) or not ID_RE.match(a.get("id", "")):
            bad.append(f"analyses[{i}].id must match [A-Za-z0-9_]+")
    return bad


def load_prereg(round_no: int = 1, path=None) -> dict:
    """Read and validate the pre-registration file. Raises ``PreregError`` listing every problem.
    This does NOT check the lock: use ``verify_lock`` / ``get_trial`` before evaluating."""
    p = prereg_file(round_no, path)
    if not p.exists():
        raise PreregError(f"no pre-registration file at {p}")
    try:
        doc = json.loads(p.read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreregError(f"{p} is not valid UTF-8 JSON: {exc}") from None
    bad = validate_prereg(doc)
    if bad:
        raise PreregError(f"{p} is not a valid pre-registration:\n  - " + "\n  - ".join(bad))
    return doc


def prereg_sha256(round_no: int = 1, path=None) -> str:
    """SHA-256 (hex) of the exact bytes of the pre-registration file."""
    p = prereg_file(round_no, path)
    if not p.exists():
        raise PreregError(f"no pre-registration file at {p}")
    return _sha(p.read_bytes())


def _counts(doc: dict) -> tuple[int, int]:
    tiers = [t.get("tier") for t in doc["trials"]]
    return tiers.count("confirmatory"), tiers.count("exploratory")


def _refuse_other_hash(registry_path, round_no: int, sha: str) -> None:
    """Refuse when the registry already holds lines of this round under ANOTHER pre-registration
    hash: the file was edited and frozen again after results existed."""
    other = sorted({str(r.get("prereg_sha256")) for r in _registry.load_trials(registry_path)
                    if r.get("round") == int(round_no) and r.get("prereg_sha256") not in (None, sha)})
    if other:
        raise RefreezeError(
            f"the trial registry already holds lines of round {int(round_no)} evaluated under another pre-registration hash "
            f"({other[0][:12]}...; the file is now {sha[:12]}...). A pre-registration is never replaced after "
            "results exist: additions go into a new, separately frozen file (protocol amendment 1, item 1).")


def freeze_prereg(round_no: int = 1, path=None, *, registry_path=None) -> dict:
    """Freeze the pre-registration: write ``<name>.lock.json`` with the file's SHA-256.

    Idempotent for an unchanged file (the existing lock is returned). REFUSES to overwrite a
    lock that holds another hash: a frozen file is never edited; additions go into a new,
    separately frozen addendum (protocol amendment 1, item 1). It also refuses when the trial
    registry already holds lines of this round under another hash (the lock was deleted to
    freeze an edited file): for the real file the registry is research/trials.jsonl; with a
    path override (tests) pass ``registry_path`` to get the same check (the stage functions
    make it in any case).
    """
    if path is None and registry_path is not None:
        raise PreregError("registry_path is test-only: it needs a pre-registration path override")
    doc = load_prereg(round_no, path)
    sha = prereg_sha256(round_no, path)
    lp = lock_file(round_no, path)
    if lp.exists():
        old = json.loads(lp.read_text(encoding="utf-8"))
        if old.get("sha256") == sha:
            return old
        raise PreregError(f"{lp} already freezes another hash ({str(old.get('sha256'))[:12]}..., file is now {sha[:12]}...). "
                          "A frozen pre-registration is never overwritten.")
    registry = _canonical_registry() if path is None else registry_path
    if registry is not None:
        _refuse_other_hash(registry, round_no, sha)
    n_conf, n_expl = _counts(doc)
    lock = {"round": int(doc["round"]), "sha256": sha, "frozen_utc": _now(),
            "n_confirmatory": n_conf, "n_exploratory": n_expl}
    _write_json(lp, lock)
    return lock


def verify_lock(round_no: int = 1, path=None) -> dict:
    """Return the lock when the pre-registration file matches it; ``PreregError`` otherwise
    (lock missing, unreadable, or hash different: the file was edited after freezing)."""
    lp = lock_file(round_no, path)
    sha = prereg_sha256(round_no, path)
    if not lp.exists():
        raise PreregError(f"the pre-registration is not frozen: {lp} is missing. Nothing may be evaluated before the freeze.")
    try:
        lock = json.loads(lp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PreregError(f"{lp} is unreadable: {exc}") from None
    if lock.get("sha256") != sha:
        raise PreregError(f"pre-registration hash mismatch: the file is {sha[:16]}..., the lock froze "
                          f"{str(lock.get('sha256'))[:16]}.... The file was changed after it was frozen.")
    return lock


def get_trial(trial_id: str, round_no: int = 1, path=None) -> dict:
    """The frozen trial entry. Verifies the lock first; unknown ids raise ``PreregError``."""
    verify_lock(round_no, path)
    doc = load_prereg(round_no, path)
    for t in doc["trials"]:
        if t["id"] == trial_id:
            return t
    raise PreregError(f"trial {trial_id!r} is not pre-registered in round {round_no}")


def family_sizes(round_no: int = 1, path=None) -> dict:
    """Denominators of the multiple-testing correction (amendment 1, item 2).

    confirmatory  confirmatory trials of every round up to this one, cumulatively (rounds
                  without a file are skipped; with a path override only that file counts).
    plateau       plateau neighbours of those trials (Deflated Sharpe uses confirmatory + plateau).
    forensics     confirmatory + the forensic grid a "spent" hypothesis was born from (486, or
                  the larger rules.forensics_denominator of the file).
    """
    docs = []
    if path is not None:
        docs.append(load_prereg(round_no, path))
    else:
        for r in range(1, int(round_no) + 1):
            if prereg_file(r).exists():
                docs.append(load_prereg(r))
    conf = [t for d in docs for t in d["trials"] if t["tier"] == "confirmatory"]
    n_conf = len(conf)
    n_plateau = sum(len(t.get("plateau", [])) for t in conf)
    grid = int((docs[-1].get("rules") or {}).get("forensics_denominator", DEFAULT_RULES["forensics_denominator"])) if docs else 486
    grid = max(grid, DEFAULT_RULES["forensics_denominator"])
    return {"confirmatory": n_conf, "plateau": n_plateau, "forensics": n_conf + grid, "forensics_grid": grid}


def required_mc_runs(family: int) -> int:
    """Random histories the first Monte Carlo stage needs: max(40,000, 20 x family / 0.05)."""
    return int(max(MC_FLOOR, math.ceil(20.0 * max(int(family), 1) / GATES[4]["alpha"])))


def _rules(doc: dict, synthetic: bool = False) -> dict:
    """Effective rules: the defaults, overridden by the prereg "rules" block, floors enforced.
    The look-ahead sampling can be thinned only for synthetic test data."""
    r = dict(DEFAULT_RULES)
    for k, v in (doc.get("rules") or {}).items():
        if k in r and v is not None:
            r[k] = v
    r["risk_pct"] = 1.0
    # the protocol's leverage cap can be tightened by a prereg, never loosened
    r["max_leverage"] = min(float(r["max_leverage"]), float(DEFAULT_RULES["max_leverage"]))
    if not synthetic:
        if r["lookahead_signal_cuts"] is not None:
            r["lookahead_signal_cuts"] = max(int(r["lookahead_signal_cuts"]), DEFAULT_RULES["lookahead_signal_cuts"])
        if r["lookahead_random_cuts"] is not None:
            r["lookahead_random_cuts"] = max(int(r["lookahead_random_cuts"]), 300)
        r["lookahead_hook_cuts"] = max(int(r["lookahead_hook_cuts"]), DEFAULT_RULES["lookahead_hook_cuts"])
        r["diag_event_cuts"] = max(int(r["diag_event_cuts"]), DEFAULT_RULES["diag_event_cuts"])
        r["diag_random_cuts"] = max(int(r["diag_random_cuts"]), DEFAULT_RULES["diag_random_cuts"])
    r["mc_runs"] = max(int(r["mc_runs"]), MC_FLOOR)
    r["mc_runs_deep"] = max(int(r["mc_runs_deep"]), MC_DEEP_FLOOR)
    r["mc_min_exceed"] = max(int(r["mc_min_exceed"]), MC_MIN_EXCEED)
    return r


# =========================================================================== data providers

class RealData:
    """Binance public data through ``btcpro.quant.data`` (the only way the harness reads it)."""
    is_synthetic = False
    name = "binance_public"

    def bounds(self, split: str):
        return _data.split_bounds(split)

    def klines(self, tf, split, *, purpose=None, with_counts=False):
        return _data.load_klines(tf, split, purpose=purpose, with_counts=with_counts)

    def funding(self, split, *, purpose=None):
        return _data.load_funding(split, purpose=purpose)

    def metrics(self, split, *, purpose=None, align_to_bar_open=True):
        return _data.load_metrics(split, purpose=purpose, align_to_bar_open=align_to_bar_open)

    def macro(self, name, split, *, purpose=None):
        return _data.load_macro(name, split, purpose=purpose)


class SyntheticData:
    """In-memory data for TESTS: the same interface as ``RealData`` over frames the test built.

    bars     closed bars of the base timeframe (UTC open-time index; columns as load_klines).
    splits   {"dev": (first day, last day), "val": (...), "holdout": (first day, None)} with
             the inclusive day convention of ``data.SPLITS`` (default: the protocol's dates).
    funding / metrics / macro   optional frames in the layout of the data loaders
             (metrics indexed by 5m bar OPEN time; macro = {"dxy": frame with available_at}).
    The HOLDOUT seal is reproduced: loading "holdout" needs a non-empty ``purpose`` and is
    recorded in ``holdout_log``.
    """
    is_synthetic = True
    name = "synthetic"

    def __init__(self, bars: pd.DataFrame, *, splits: dict | None = None, funding=None, metrics=None, macro=None):
        self.bars = bars.sort_index()
        self.base_minutes = _features.bar_minutes_of(self.bars)
        self.splits = dict(splits or _data.SPLITS)
        self._funding, self._metrics, self._macro = funding, metrics, dict(macro or {})
        self.holdout_log: list[tuple[str, str, str]] = []

    def bounds(self, split: str):
        first, last = {"dev+val": ("dev", "val")}.get(split, (split, split))
        if first not in self.splits or last not in self.splits:
            raise ValueError(f"unknown split {split!r}")
        lo = pd.Timestamp(self.splits[first][0], tz="UTC")
        end = self.splits[last][1]
        return lo, (None if end is None else pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1))

    def _gate(self, split, purpose, what):
        if split == "holdout":
            if not isinstance(purpose, str) or not purpose.strip():
                raise PermissionError("split='holdout' is sealed: pass a non-empty purpose")
            self.holdout_log.append((what, split, purpose))

    def _cut(self, frame, split, col=None):
        lo, hi = self.bounds(split)
        key = frame.index if col is None else pd.DatetimeIndex(frame[col])
        keep = key >= lo
        if hi is not None:
            keep &= key < hi
        return frame[np.asarray(keep)]

    def klines(self, tf, split, *, purpose=None, with_counts=False):
        self._gate(split, purpose, f"klines:{tf}")
        tf = _data.canon_tf(tf)
        part = self._cut(self.bars, split)
        if _data.TF_MINUTES[tf] == self.base_minutes:
            return part.copy()
        lo, hi = self.bounds(split)
        return _data.resample_ohlcv(part, tf, src_minutes=self.base_minutes, lo=lo.ceil(f"{_data.TF_MINUTES[tf]}min"),
                                    hi=hi, with_counts=with_counts)

    def funding(self, split, *, purpose=None):
        self._gate(split, purpose, "funding")
        if self._funding is None:
            raise FileNotFoundError("this synthetic provider has no funding series")
        return self._cut(self._funding, split)

    def metrics(self, split, *, purpose=None, align_to_bar_open=True):
        self._gate(split, purpose, "metrics")
        if self._metrics is None:
            raise FileNotFoundError("this synthetic provider has no metrics")
        if not align_to_bar_open:
            raise ValueError("synthetic metrics are stored aligned to the bar open")
        return self._cut(self._metrics, split)

    def macro(self, name, split, *, purpose=None):
        self._gate(split, purpose, f"macro:{name}")
        if name not in self._macro:
            raise FileNotFoundError(f"this synthetic provider has no macro series {name!r}")
        return self._cut(self._macro[name], split)


# =========================================================================== research context

_SPANS = {"dev": ("dev",), "val": ("dev+val",), "dev+val": ("dev+val",), "holdout": ("dev+val", "holdout")}


class _ProviderView:
    """What ``ctx.provider`` hands to a trial function: the provider's interface, served by the
    CONTEXT. Every loader returns what the context itself shows (its own span, cut at the same
    instant as the bars), so reading "the provider" cannot see past a truncation, another split
    or the HOLDOUT. Asking for a split other than the context's own raises ``StageError``."""

    def __init__(self, ctx: "ResearchContext"):
        self._ctx = ctx

    @property
    def name(self) -> str:
        return getattr(self._ctx._provider, "name", "provider")

    @property
    def is_synthetic(self) -> bool:
        return isinstance(self._ctx._provider, SyntheticData)

    def _own(self, split) -> None:
        if split is not None and split != self._ctx.split:
            raise StageError(f"this context serves its own split {self._ctx.split!r} only, not {split!r}: "
                             "a trial function reads data through the context it was given")

    def bounds(self, split=None):
        self._own(split)
        return self._ctx.eval_start, self._ctx.eval_end

    def klines(self, tf=None, split=None, *, purpose=None, with_counts=False):
        self._own(split)
        return self._ctx.klines(tf, with_counts=with_counts)

    def funding(self, split=None, *, purpose=None):
        self._own(split)
        return self._ctx.funding()

    def metrics(self, split=None, *, purpose=None, align_to_bar_open=True):
        self._own(split)
        if not align_to_bar_open:
            raise ValueError("the context serves metrics aligned to the 5m bar open only")
        return self._ctx.metrics()

    def macro(self, name, split=None, *, purpose=None):
        self._own(split)
        return self._ctx.macro(name)


class ResearchContext:
    """Causal access to the data of ONE split for one trial.

    ``ResearchContext("dev", "4h")`` is what a family tester may build by hand (DEV only; in the
    pre-registration phase for descriptive counts). Contexts over VAL or HOLDOUT are created by
    ``evaluate_val`` / ``walk_forward`` / ``robustness`` / ``evaluate_holdout`` only: building
    one directly raises ``StageError``. For "val" and "holdout" the loaded span starts at the
    beginning of DEV (indicator warm-up); ``eval_start`` / ``eval_end`` bound the judged window.

    Loaders (cached; each returns a frame cut to what was KNOWN at the context's cutoff):
      ``klines(tf=None)``     closed bars of any timeframe over the span (default: the trial's)
      ``klines_1m()``         1m bars; they exist from 2024-01-01 only, so DEV has none
      ``funding()``           settlements (index = settlement time)
      ``metrics()``           futures metrics aligned to the 5m bar open (a closed 5m bar)
      ``macro(name)``         daily "dxy" / "ndx" frame with ``available_at``
    Causal joins onto bars (the supported ways to combine them; never join on the raw index):
      ``htf(tf, func)``       func on a higher timeframe, joined with ``ta.htf_asof``
      ``ltf(tf, func)``       func on a lower timeframe, last closed value per bar (``features.asof_join``)
      ``funding_features()``  ``features.funding_asof``
      ``metrics_features()``  ``features.oi_features`` + ``features.metrics_asof``
      ``macro_asof(name)``    ``features.macro_asof`` (= ``data.macro_asof``, NaN rows while empty)
    ``features`` is the ``btcpro.quant.features`` module, ``ta`` the indicator module.
    While a source has no row yet (a history cut before the first funding settlement, metrics
    row or daily close) the joins return NaN rows with their normal columns.

    ``truncated(cutoff)`` gives the same context as it was at an earlier instant; the harness
    uses it so that the look-ahead gate also cuts everything taken from the context.
    ``provider`` is a view (``_ProviderView``) that serves the context's own, equally cut data:
    the object behind it is not part of the contract of a trial function.
    """
    features = _features
    ta = _ta

    def __init__(self, split: str = "dev", timeframe: str = "1h", trial: Mapping | None = None, *,
                 provider=None, purpose: str | None = None, _grant=None):
        if split not in _SPANS:
            raise ValueError(f"split must be one of {tuple(_SPANS)}")
        if split != "dev" and _grant is not _GRANT:
            raise StageError(f"a {split!r} context is created only by the harness stage functions "
                             "(evaluate_val / walk_forward / robustness / evaluate_holdout)")
        if split == "holdout" and (not isinstance(purpose, str) or not purpose.strip()):
            raise PermissionError("the HOLDOUT context needs a non-empty purpose")
        self.split = split
        self.timeframe = _data.canon_tf(timeframe)
        self.bar_minutes = _data.TF_MINUTES[self.timeframe]
        self.trial = dict(trial) if trial is not None else None
        self.params = dict((trial or {}).get("params", {}))
        self._provider = provider if provider is not None else RealData()
        self._purpose = purpose
        self._cache: dict = {}
        self._cutoff: pd.Timestamp | None = None
        lo, hi = self._provider.bounds(split)
        if split in ("dev", "dev+val") and trial is not None and trial.get("effective_dev_start"):
            lo = max(lo, _utc(trial["effective_dev_start"]))
        self.eval_start, self.eval_end = lo, hi

    @property
    def provider(self) -> _ProviderView:
        """A view of the data provider cut like this context (never the raw provider)."""
        return _ProviderView(self)

    # ---- loading
    def _span(self, loader: Callable[[str, str | None], pd.DataFrame], key) -> pd.DataFrame:
        if key not in self._cache:
            parts = [loader(s, self._purpose if s == "holdout" else None) for s in _SPANS[self.split]]
            self._cache[key] = parts[0] if len(parts) == 1 else pd.concat(parts)
        return self._cache[key]

    def _known(self, frame: pd.DataFrame, lag_minutes: float, col: str | None = None) -> pd.DataFrame:
        if self._cutoff is None:
            return frame.copy(deep=False)
        limit = self._cutoff - pd.Timedelta(minutes=lag_minutes)
        if col is not None:
            return frame[np.asarray(pd.DatetimeIndex(frame[col]) <= limit)]
        return frame.iloc[:int(frame.index.searchsorted(limit, side="right"))]

    def klines(self, tf: str | None = None, *, with_counts: bool = False) -> pd.DataFrame:
        tf = self.timeframe if tf is None else _data.canon_tf(tf)
        if tf == "1m":
            return self.klines_1m()
        frame = self._span(lambda s, p: self._provider.klines(tf, s, purpose=p, with_counts=with_counts),
                           ("klines", tf, with_counts))
        return self._known(frame, _data.TF_MINUTES[tf])

    def klines_1m(self) -> pd.DataFrame:
        if self.split == "dev":
            raise StageError("1m bars exist from 2024-01-01 only: there are none in DEV")
        def load(s, p):
            return self._provider.klines("1m", "val" if s == "dev+val" else s, purpose=p)
        return self._known(self._span(load, ("klines", "1m")), 1)

    def funding(self) -> pd.DataFrame:
        # a settlement stamped T is treated as known one minute later (features.funding_asof)
        return self._known(self._span(lambda s, p: self._provider.funding(s, purpose=p), ("funding",)), 1)

    def metrics(self) -> pd.DataFrame:
        frame = self._span(lambda s, p: self._provider.metrics(s, purpose=p, align_to_bar_open=True), ("metrics",))
        return self._known(frame, 5)

    def macro(self, name: str) -> pd.DataFrame:
        frame = self._span(lambda s, p: self._provider.macro(name, s, purpose=p), ("macro", name))
        return self._known(frame, 0, "available_at")

    # ---- causal joins
    def _target(self, index):
        return self.klines().index if index is None else index

    def htf(self, tf: str, func: Callable[[pd.DataFrame], Any], index=None):
        """``func(ctx.klines(tf))`` (Series or DataFrame on the higher timeframe) joined onto the
        trial's bars (or ``index``) with ``ta.htf_asof``."""
        tf = _data.canon_tf(tf)
        val = func(self.klines(tf))
        return _features.asof_join(val, _data.TF_MINUTES[tf], self._target(index), self.bar_minutes)

    def ltf(self, tf: str, func: Callable[[pd.DataFrame], Any], index=None, *, max_age_minutes=None):
        """``func(ctx.klines(tf))`` on a LOWER timeframe; each trial bar receives the last value
        known at its close (``features.asof_join``)."""
        tf = _data.canon_tf(tf)
        val = func(self.klines(tf))
        return _features.asof_join(val, _data.TF_MINUTES[tf], self._target(index), self.bar_minutes,
                                   max_age_minutes=max_age_minutes)

    def funding_features(self, index=None, **kwargs) -> pd.DataFrame:
        return _features.funding_asof(self.funding(), self._target(index), self.bar_minutes, **kwargs)

    def metrics_features(self, index=None, *, columns=None, max_age_minutes: float = 30.0, **kwargs) -> pd.DataFrame:
        feats = _features.oi_features(self.metrics(), **kwargs)
        return _features.metrics_asof(feats, self._target(index), self.bar_minutes, columns=columns,
                                      max_age_minutes=max_age_minutes)

    def macro_asof(self, name: str, index=None, columns=None) -> pd.DataFrame:
        return _features.macro_asof(self.macro(name), self._target(index), self.bar_minutes, columns=columns)

    # ---- time travel for the look-ahead gate
    @property
    def end(self) -> pd.Timestamp:
        """Close time of the last bar of the trial timeframe visible in this context."""
        idx = self.klines().index
        return idx[-1] + pd.Timedelta(minutes=self.bar_minutes)

    def truncated(self, cutoff) -> "ResearchContext":
        """The same context at an earlier instant: every loader returns only what was known at
        ``cutoff`` (bars closed by then, settlements at or before it, daily closes whose
        ``available_at`` has passed)."""
        child = object.__new__(ResearchContext)
        child.__dict__.update(self.__dict__)
        cut = _utc(cutoff)
        child._cutoff = cut if self._cutoff is None else min(cut, self._cutoff)
        return child


# =========================================================================== strategies

def research_config(costs: str | _engine.CostModel = "exness_base", *, sides: str = "long_short",
                    engine: Mapping | None = None, rules: Mapping | None = None) -> _engine.BTConfig:
    """THE engine configuration of the research rounds (protocol section 2).

    Entry at the next open, bracket active from the fill, stop / target distances measured from
    the fill price, worst-case order when stop and target share a bar, 1 % risk sizing capped at
    5x equity, compounding, market exits at the next open, a still-open trade closed at the last
    close, initial capital 10,000. ``sides`` drops one side. ``engine`` may add exit management
    from ``ENGINE_WHITELIST`` only; anything else raises ``HarnessError``.
    """
    r = {**DEFAULT_RULES, **(dict(rules) if rules else {})}
    engine = dict(engine or {})
    illegal = sorted(set(engine) - set(ENGINE_WHITELIST))
    if illegal:
        raise HarnessError(f"engine overrides {illegal} are not allowed; a trial may only set {ENGINE_WHITELIST}")
    if sides not in ("long", "short", "long_short"):
        raise HarnessError(f"sides must be long | short | long_short, got {sides!r}")
    base = dict(initial_capital=float(r["initial_capital"]), sizing="risk", risk_pct=1.0, anchor="fill",
                max_leverage=float(r["max_leverage"]), on_leverage_cap="cap", time_stop_fill="next_open",
                close_at_end=True, allow_long=sides != "short", allow_short=sides != "long")
    base.update(engine)
    return _engine.BTConfig.research(costs, **base)


def _split_output(out, df: pd.DataFrame) -> tuple[_engine.Signals, dict]:
    """Strategy output -> (Signals, harness extras)."""
    extras: dict = {}
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], Mapping):
        out, extras = out[0], dict(out[1])
    if isinstance(out, pd.DataFrame):
        cols = {c: out[c] for c in out.columns}
        if len(out) != len(df) or not out.index.equals(df.index):
            raise ValueError("signal frame must have exactly the index of the bars")
        out = cols
    if isinstance(out, Mapping) and not isinstance(out, _engine.Signals):
        out = dict(out)
        for k in _EXTRA_KEYS:
            if k in out:
                extras[k] = out.pop(k)
    unknown = sorted(set(extras) - set(_EXTRA_KEYS))
    if unknown:
        raise HarnessError(f"unknown harness keys {unknown} in the strategy output; valid: {_EXTRA_KEYS}")
    return _engine.as_signals(out, df), extras


class BoundStrategy:
    """``fn(df, ctx, **params)`` (or a plain ``fn(df)`` when ``ctx`` is None) as the callable
    ``strategy(df_part) -> Signals`` the engine works with.

    When it is called on a prefix of the bars (the look-ahead gate does that) the context is
    truncated to the close of the last bar of the prefix, so nothing taken from ``ctx`` can
    reach beyond it. ``extras`` holds the harness keys of the last full-length call;
    ``evaluate(df)`` returns ``(Signals, extras)`` of ONE call (the position-hook check uses it
    to get the hook that the truncated call itself built).
    """

    def __init__(self, fn: Callable, ctx: ResearchContext | None = None, params: Mapping | None = None,
                 name: str | None = None):
        self.fn, self.ctx, self.params = fn, ctx, dict(params or {})
        self.__name__ = self.__qualname__ = name or getattr(fn, "__name__", "strategy")
        self.extras: dict = {}
        self.calls = 0
        self._end = ctx.end if ctx is not None else None
        self._memo: tuple | None = None            # the last full-length call (it is asked for several times)

    def _is_full(self, df: pd.DataFrame) -> bool:
        if self.ctx is None:
            return True
        return df.index[-1] + pd.Timedelta(minutes=self.ctx.bar_minutes) >= self._end

    def evaluate(self, df: pd.DataFrame) -> tuple[_engine.Signals, dict]:
        """One call of the function on ``df``: (signals, harness extras). A prefix of the bars
        gets the context truncated to the close of its last bar. Nothing is cached."""
        self.calls += 1
        if self.ctx is None:
            return _split_output(self.fn(df, **self.params), df)
        ctx = self.ctx if self._is_full(df) else self.ctx.truncated(df.index[-1] + pd.Timedelta(minutes=self.ctx.bar_minutes))
        return _split_output(self.fn(df, ctx, **self.params), df)

    def __call__(self, df: pd.DataFrame) -> _engine.Signals:
        key = (len(df), df.index[0], df.index[-1], id(df))
        if self._memo is not None and self._memo[0] == key:
            return self._memo[1]
        sig, extras = self.evaluate(df)
        if self._is_full(df):
            self.extras, self._memo = extras, (key, sig)
        return sig


def _slice_signals(sig: _engine.Signals, a: int, b: int) -> _engine.Signals:
    return _engine.Signals(**{f.name: (None if getattr(sig, f.name) is None else getattr(sig, f.name)[a:b].copy())
                              for f in fields(_engine.Signals)})


def _utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _window(df: pd.DataFrame, start, end) -> tuple[int, int]:
    """Positions [a, b) of the bars that open in [start, end) (naive times are UTC)."""
    a = 0 if start is None else int(df.index.searchsorted(_utc(start), side="left"))
    b = len(df) if end is None else int(df.index.searchsorted(_utc(end), side="left"))
    return a, b


def _slice_extra(value, df: pd.DataFrame, a: int, b: int):
    if value is None:
        return None
    if isinstance(value, _engine.Signals):
        return _slice_signals(value, a, b)
    if isinstance(value, (pd.DataFrame, Mapping)):
        return _slice_signals(_engine.as_signals(value, df), a, b)
    return _engine._col(value, df, "bool")[a:b]


def _module_file(name: str) -> Path | None:
    """Source file of an importable module, or None (built-in, namespace package, not found)."""
    mod = sys.modules.get(name)
    origin = getattr(mod, "__file__", None) if mod is not None else None
    if origin is None:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, AttributeError, ValueError):
            return None
        origin = getattr(spec, "origin", None) if spec is not None else None
    if not origin or not str(origin).endswith(".py"):
        return None
    path = Path(origin)
    return path if path.exists() else None


def _imports_of(path: Path, module_name: str) -> set[str]:
    """Absolute names of everything a source file imports (``import a.b``, ``from a import b``,
    relative imports resolved against ``module_name``). Unreadable source gives an empty set."""
    try:
        tree = ast.parse(path.read_bytes())
    except (OSError, SyntaxError, ValueError):
        return set()
    package = module_name if path.name == "__init__.py" else module_name.rpartition(".")[0]
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".") if package else []
                parts = parts[:len(parts) - (node.level - 1)] if node.level > 1 else parts
                base = ".".join(parts + ([node.module] if node.module else []))
            if base:
                names.add(base)
                names.update(f"{base}.{a.name}" for a in node.names if a.name != "*")
    return names


def _code_closure(module_name: str, path: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    """(project modules, library modules) the trial module imports, transitively.

    Project = a source file inside the repository but outside ``btcpro`` (research.*, tests),
    or beside the trial module itself (a helper next to it). Library = ``btcpro.*``. Anything
    else (numpy, pandas, the standard library) is ignored. Only project modules are followed
    further; the library set is what they import directly."""
    home = path.resolve().parent
    root, lib = ROOT.resolve(), (ROOT / "btcpro").resolve()

    def kind(name: str, file: Path) -> str | None:
        f = file.resolve()
        if name == "btcpro" or name.startswith("btcpro.") or lib in f.parents:
            return "library"
        if "site-packages" in f.parts or "dist-packages" in f.parts:
            return None
        if root in f.parents or f.parent == home or home in f.parents:
            return "project"
        return None

    project: dict[str, Path] = {module_name: path}
    library: dict[str, Path] = {}
    todo = [(module_name, path)]
    while todo:
        name, file = todo.pop()
        for imp in sorted(_imports_of(file, name)):
            if imp in project or imp in library:
                continue
            f = _module_file(imp)
            if f is None:
                continue
            what = kind(imp, f)
            if what == "project":
                project[imp] = f
                todo.append((imp, f))
            elif what == "library":
                library[imp] = f
    return project, library


def trial_fingerprint(trial: Mapping, fn: Callable, prereg_sha: str = "") -> dict:
    """Code + parameters fingerprint of a trial.

    ``module_sha256``   SHA-256 of the source file of ``fn``'s module;
    ``modules``         {name: SHA-256} of that module and of every PROJECT module it imports,
                        transitively (research.*, helpers beside it; see ``_code_closure``);
    ``code_sha256``     hash of that table;
    ``params_sha256``   hash of the trial's defining fields (params, plateau, timeframe, sides,
                        engine, effective_dev_start);
    ``fingerprint``     hash of code + params + the pre-registration hash. Every later stage
                        refuses to run when it differs from the one stored by DEV;
    ``library``         {name: first 16 hex digits} of the ``btcpro.*`` modules imported
                        directly. Information only: a library change is caught by the DEV
                        replay (``_replay_check``), which compares behaviour, not bytes.
    """
    mod = inspect.getmodule(fn)
    name = getattr(mod, "__name__", None) or getattr(fn, "__module__", None) or "?"
    try:
        path = Path(inspect.getsourcefile(mod or fn))
        src = path.read_bytes()
    except (TypeError, OSError):
        path, src = None, repr(fn).encode()
    modules = {name: _sha(src)}
    library: dict[str, str] = {}
    if path is not None:
        try:
            project, lib = _code_closure(name, path)
        except (OSError, RecursionError, ValueError):
            project, lib = {name: path}, {}
        for n, f in project.items():
            if n != name:
                modules[n] = _sha(f.read_bytes())
        library = {n: _sha(f.read_bytes())[:16] for n, f in lib.items()}
    spec = {k: trial.get(k) for k in ("id", "module", "function", "params", "plateau", "timeframe", "sides",
                                      "engine", "effective_dev_start")}
    code_all = _sha(_canon(dict(sorted(modules.items()))))
    par = _sha(_canon(spec))
    return {"module_sha256": modules[name], "modules": dict(sorted(modules.items())), "code_sha256": code_all,
            "params_sha256": par, "fingerprint": _sha((code_all + par + prereg_sha).encode()),
            "library": dict(sorted(library.items()))}


# =========================================================================== analyses

def _run_summary(res: _engine.BacktestResult) -> dict:
    m = res.metrics
    out = _metrics.headline(m)
    for k in ("long", "short", "exit_reasons", "per_year", "costs", "largest_year_profit_share", "final_equity",
              "avg_mae_r", "avg_mfe_r", "n_ambiguous", "n_gap_exits", "rejected_reasons"):
        out[k] = m.get(k)
    tr = res.trades
    out["max_bars_held"] = int(tr["bars_held"].max()) if len(tr) else 0
    out["median_stop_pct"] = float((tr["stop_dist"] / tr["entry_price"]).median() * 100.0) if len(tr) else math.nan
    out["meta"] = {k: res.meta.get(k) for k in ("n_bars", "start", "end", "n_signals_long", "n_signals_short",
                                                "n_signals_skipped", "n_trades_across_gaps", "buy_hold_return_pct")}
    return out


def _year_share_r(*per_year_tables: Mapping) -> float:
    """Share (%) of the positive yearly net R earned in the best year, over several tables."""
    years: dict[str, float] = {}
    for table in per_year_tables:
        for y, v in (table or {}).items():
            years[y] = years.get(y, 0.0) + float(v.get("net_r") or 0.0)
    pos = sum(v for v in years.values() if v > 0)
    return max(years.values()) / pos * 100.0 if pos > 0 else math.nan


def min_balance_analysis(stop_dist_usd, *, risk_pct: float = 1.0, min_lot: float = 0.01, contract_size: float = 1.0,
                         balances=(100, 500, 1000, 2000, 5000, 10000), target_share: float = 0.90) -> dict:
    """Small-account realism (amendment 1, item 10).

    A trade with a stop ``d`` USD away (per BTC) risks at least ``min_lot * contract_size * d``
    USD, because the lot cannot go below ``min_lot`` and is never rounded up. It can be placed
    at ``risk_pct`` of a balance B only if B * risk_pct/100 >= that amount, i.e.
    B >= min_lot * contract_size * d * 100 / risk_pct (its "required balance").
    Returns the share of trades placeable at each balance and the smallest balance that places
    ``target_share`` of them (the ceil(target * n)-th smallest required balance), plus the
    balance for half and for all of them. Static: every trade is judged against the same
    balance (no compounding), and the leverage cap is ignored (the account's margin is not the
    binding constraint at 1:400).
    """
    d = np.asarray(stop_dist_usd, dtype="float64")
    d = d[np.isfinite(d) & (d > 0)]
    n = int(d.size)
    out = {"n_trades": n, "risk_pct": float(risk_pct), "min_lot": float(min_lot), "contract_size": float(contract_size),
           "target_share": float(target_share), "share_placeable": {}, "balance_for_target": math.nan,
           "balance_for_half": math.nan, "balance_for_all": math.nan, "median_risk_at_min_lot_usd": math.nan}
    if n == 0:
        out["share_placeable"] = {str(b): math.nan for b in balances}
        return out
    need = np.sort(min_lot * contract_size * d * 100.0 / risk_pct)
    for b in balances:
        out["share_placeable"][str(b)] = float(np.mean(need <= float(b) * (1 + 1e-12)))
    out["balance_for_target"] = float(need[max(math.ceil(target_share * n) - 1, 0)])
    out["balance_for_half"] = float(need[max(math.ceil(0.5 * n) - 1, 0)])
    out["balance_for_all"] = float(need[-1])
    out["median_risk_at_min_lot_usd"] = float(np.median(min_lot * contract_size * d))
    return out


def _null_model_for(sig: _engine.Signals, cfg: _engine.BTConfig) -> str:
    """"duration" when the strategy leaves on a signal (exit columns, an opposite-signal exit or
    a position hook), else "same_exits" (fixed stop / target / time stop / trailing)."""
    has_exit = any(x is not None and bool(np.any(x)) for x in (sig.exit_long, sig.exit_short))
    return "duration" if (has_exit or cfg.on_opposite != "ignore" or cfg.position_hook is not None) else "same_exits"


def _named_null_model(text) -> str | None:
    """The harness null model a trial's free-text ``null_model`` field names first, if any."""
    m = re.search(r"\b(duration|same_exits)\b", str(text or ""))
    return m.group(1) if m else None


def _null_inputs_check(bars: pd.DataFrame, sig: _engine.Signals, primary: _engine.BacktestResult, extras: Mapping, *,
                       ratio_bounds=NULL_STOP_RATIO_BOUNDS) -> dict:
    """Checks of what a trial function handed over for ITS OWN null (independent review, 2026-12:
    a zero-edge rule became "significant" by returning null_signals with a quarter of its stop).

    * ``eligible`` / ``eligible_<side>`` must contain every bar the strategy itself traded on:
      otherwise the rule trades where the null may not.
    * On the strategy's own signal bars ``null_signals`` must carry the strategy's own stop and
      target distances (they may differ only on bars where the rule did not trade).
    * The median stop distance of the null's eligible bars over the median stop distance of the
      strategy's trades is reported; when ``null_signals`` is supplied it must lie inside
      ``ratio_bounds``. Without ``null_signals`` the null uses the rule's own distance columns,
      so the ratio only describes where the rule trades (wide-stop or tight-stop bars) and is
      flagged, not refused: the cost-matched p-value is what answers that case.
    Raises ``HarnessError`` on a violation; returns the numbers for the report, with ``sha256``
    = a hash of exactly what was handed over (None when nothing was), stored in the DEV result.
    """
    tr = primary.trades
    n = len(bars)
    s_idx = tr["signal_idx"].to_numpy(dtype=np.int64)
    is_long = tr["side"].to_numpy() == "long"
    supplied = sorted(k for k in _NULL_KEYS if extras.get(k) is not None)

    def mask(name):
        v = extras.get(name)
        return None if v is None else np.asarray(v, dtype=bool)

    sides = [(side, sel) for side, sel in (("long", is_long), ("short", ~is_long)) if sel.any()]
    for side, sel in sides:
        for name in ("eligible", f"eligible_{side}"):
            m = mask(name)
            if m is not None and not m[s_idx[sel]].all():
                raise HarnessError(
                    f"the null is not like for like: {int((~m[s_idx[sel]]).sum())} of the strategy's own {side} signals "
                    f"sit on bars that '{name}' excludes. An eligibility mask must contain every bar the rule trades on.")
    ns = extras.get("null_signals")
    null_sig = sig if ns is None else ns
    if ns is not None:
        for side, sel in sides:
            at = s_idx[sel]
            for what, own, other in (("stop", getattr(sig, f"stop_dist_{side}"), getattr(ns, f"stop_dist_{side}")),
                                     ("target", getattr(sig, f"tp_dist_{side}"), getattr(ns, f"tp_dist_{side}"))):
                ok = np.isclose(np.asarray(own, dtype="float64")[at], np.asarray(other, dtype="float64")[at],
                                rtol=1e-9, atol=1e-9, equal_nan=True)
                if not ok.all():
                    raise HarnessError(
                        f"'null_signals' gives another {what} distance than the strategy itself on {int((~ok).sum())} of its own "
                        f"{side} signal bars. On the bars the rule trades, its null must use the rule's own distances.")
    pool = []
    for side, _ in sides:
        sd = np.asarray(getattr(null_sig, f"stop_dist_{side}"), dtype="float64")
        ok = np.isfinite(sd) & (sd > 0)
        for name in ("eligible", f"eligible_{side}"):
            m = mask(name)
            if m is not None:
                ok &= m
        ok[max(n - 1, 0):] = False
        pool.append(sd[ok])
    pool = np.concatenate(pool) if pool else np.array([])
    traded = tr["stop_dist"].to_numpy(dtype="float64")
    med_null = float(np.median(pool)) if pool.size else math.nan
    med_trade = float(np.median(traded)) if traded.size else math.nan
    ratio = med_null / med_trade if med_trade and med_trade == med_trade else math.nan
    lo, hi = (float(x) for x in ratio_bounds)
    outside = not (lo <= ratio <= hi)
    if ns is not None and outside:
        raise HarnessError(
            f"'null_signals' gives the null a median stop distance of {med_null:.6g} against {med_trade:.6g} for the strategy's "
            f"own trades (ratio {ratio:.3f}, allowed {lo:g}..{hi:g}). A null with another stop size is not the same test; "
            "pre-register 'null_stop_ratio_bounds' for the trial if the difference is intended.")
    digest = None
    if supplied:                                  # what exactly was handed over, for the record of the DEV result
        h = hashlib.sha256()
        for name in supplied:
            h.update(name.encode())
            if name == "null_signals":
                for f in fields(_engine.Signals):
                    x = getattr(ns, f.name)
                    h.update(f.name.encode())
                    h.update(b"-" if x is None else np.ascontiguousarray(np.asarray(x)).tobytes())
            else:
                h.update(np.packbits(mask(name)).tobytes())
        digest = h.hexdigest()
    return {"supplied": supplied, "sha256": digest, "null_stop_median": med_null, "traded_stop_median": med_trade,
            "null_stop_ratio": ratio, "null_stop_ratio_bounds": [lo, hi], "null_stop_ratio_outside_bounds": bool(outside),
            "null_stop_ratio_enforced": ns is not None}


def _null_analysis(df, sig, cfg, primary, *, family: int, rules: Mapping, extras: Mapping, seed: int,
                   model: str = "auto", stop_ratio_bounds=NULL_STOP_RATIO_BOUNDS) -> dict:
    """Random-entry benchmark with the two-stage Monte Carlo rule of amendment 1, item 3.

    ``p_value`` (the decision p) is the LARGER of ``p_value_net_r`` (the literal null: each random
    trade pays the cost of its own bar) and ``p_value_cost_matched`` (a random trade pays the
    strategy's own cost per unit of risk); both are reported. ``n_exceed`` is the larger count
    and drives the two-stage rule."""
    t0 = time.perf_counter()
    if len(primary.trades) == 0:
        return {"model": None, "skipped": "no trades"}
    model = _null_model_for(sig, cfg) if model == "auto" else model
    checks = _null_inputs_check(df, sig, primary, extras, ratio_bounds=stop_ratio_bounds)
    kw = {k: extras.get(k) for k in _NULL_KEYS if extras.get(k) is not None}
    plan = (_stats.plan_duration_null if model == "duration" else _stats.plan_random_entry)(df, sig, cfg, result=primary, **kw)
    out: dict = {"model": model, "family_size": int(family), "eligible_long_bars": plan.eligible_long,
                 "eligible_short_bars": plan.eligible_short, "n_bars": plan.n_bars, "inputs": checks}
    room = []
    for side, n_side, n_ok in (("long", plan.n_long, plan.eligible_long), ("short", plan.n_short, plan.eligible_short)):
        if n_side and n_ok < 2 * n_side:
            raise HarnessError(
                f"the null is degenerate: only {n_ok} bars can take a random {side} entry for {n_side} {side} trades. "
                "Stop distances must be defined on every bar where the rule could trade (e.g. ATR based), "
                "not only on its signal bars.")
        if n_side:
            room.append(n_ok / n_side)
    # fewer than 10 eligible bars per trade: the random histories are close to the strategy's own
    # entries, so the benchmark has little power to tell timing skill from chance. Flagged, not hidden.
    out["eligible_bars_per_trade"] = float(min(room)) if room else math.nan
    out["thin_null"] = bool(room and min(room) < 10.0)
    n1 = max(int(rules["mc_runs"]), required_mc_runs(family))
    first = plan.run(n1, seed)
    res, stage = first, 1
    if first.n_exceed < int(rules["mc_min_exceed"]):
        res, stage = plan.run(max(int(rules["mc_runs_deep"]), n1), seed + 1), 2      # independent; reported alone
    s = res.summary()
    p = s["p_value"]
    out.update({k: s[k] for k in ("observed_net_r", "observed_mean_r", "n_trades", "n_long", "n_short", "n_runs", "n_exceed",
                                  "p_value", "p_floor", "null_trades_share", "null_net_r_mean", "null_net_r_p05",
                                  "null_net_r_p50", "null_net_r_p95", "null_mean_r_mean",
                                  "p_value_net_r", "p_value_cost_matched", "n_exceed_net_r", "n_exceed_cost_matched",
                                  "strategy_cost_r_per_trade", "null_cost_r_per_trade", "null_cost_matched_r_mean")})
    out.update({
        "p_value_rule": "max(p_value_net_r, p_value_cost_matched)",
        "n_runs_required": n1, "stage": stage,
        "first_stage": {"n_runs": first.n_runs, "n_exceed": first.n_exceed, "p_value": first.p_value,
                        "p_value_net_r": first.p_value_net_r, "p_value_cost_matched": first.p_value_cost_matched},
        "at_floor": res.n_exceed == 0,
        # a p-value at the Monte Carlo floor is a bound, not a measurement: it is not published
        "p_value_published": None if res.n_exceed == 0 else p,
        "p_mc_se": float(math.sqrt(max(p * (1.0 - p), 0.0) / (res.n_runs + 1.0))),
        "excess_r_per_trade_vs_random": s["observed_mean_r"] - s["null_mean_r_mean"],
        "prepare_seconds": plan.prepare_seconds, "seconds": time.perf_counter() - t0,
    })
    return out


def _criterion(name: str, value, threshold, op: str, *, applies: bool = True, note: str = "") -> dict:
    ok = None
    if applies:
        v = value
        if v is None or (isinstance(v, float) and math.isnan(v)):
            ok = False
        elif op == ">=":
            ok = v >= threshold
        elif op == "<=":
            ok = v <= threshold
        elif op == ">":
            ok = v > threshold
        elif op == "<":
            ok = v < threshold
        elif op == "is":
            ok = bool(v) is bool(threshold)
        else:
            raise ValueError(op)
    return {"name": name, "value": value, "threshold": threshold, "op": op, "applies": bool(applies),
            "passed": None if ok is None else bool(ok), "note": note}


def _verdict(gate: int, criteria: list[dict], **extra) -> dict:
    judged = [c for c in criteria if c["applies"]]
    return {"gate": gate, "passed": bool(judged) and all(c["passed"] for c in judged), "criteria": criteria, **extra}


def _gate_record(body: Mapping, keys) -> dict:
    """The verdicts of a result as they are written into its registry line: for each gate the
    verdict and (name, value, passed) of every criterion. ``_witness`` compares them later."""
    out = {}
    for key in keys:
        v = body.get(key)
        if isinstance(v, Mapping) and isinstance(v.get("criteria"), list):
            out[key] = {"passed": bool(v.get("passed")),
                        "criteria": [[c.get("name"), c.get("value"), c.get("passed")] for c in v["criteria"]]}
    return _registry._clean(out)


def _accepts_extra(logger: Callable) -> bool:
    try:
        params = inspect.signature(logger).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(q.name == "extra" or q.kind is inspect.Parameter.VAR_KEYWORD for q in params)


def _replay_signature(sig_full: _engine.Signals, primary: _engine.BacktestResult) -> dict:
    """What the frozen rule DID on DEV, in a form that can be compared later: a hash of the
    entry / exit signal arrays over the whole DEV span and of the trade list (bars, sides, exit
    reasons) of the judged window, plus three float totals (compared with a tolerance). Every
    later stage replays the rule on DEV and requires the same signature (``_replay_check``)."""
    h = hashlib.sha256()
    for name in ("long", "short", "exit_long", "exit_short"):
        x = getattr(sig_full, name)
        h.update(name.encode())
        h.update(b"-" if x is None else np.packbits(np.asarray(x, dtype=bool)).tobytes())
    tr = primary.trades
    t = hashlib.sha256()
    for col in ("signal_idx", "entry_idx", "exit_idx"):
        t.update(tr[col].to_numpy(dtype=np.int64).tobytes())
    t.update("|".join(str(x) for x in tr["side"]).encode())
    t.update("|".join(str(x) for x in tr["exit_reason"]).encode())
    return {"n_bars": int(len(sig_full)), "signals_sha256": h.hexdigest(), "n_trades": int(len(tr)),
            "trades_sha256": t.hexdigest(), "net_r": float(tr["r_multiple"].sum()) if len(tr) else 0.0,
            "sum_exit_price": float(tr["exit_price"].sum()) if len(tr) else 0.0,
            "sum_stop_dist": float(tr["stop_dist"].sum()) if len(tr) else 0.0}


def _hook_lookahead(df: pd.DataFrame, strategy, cfg: _engine.BTConfig, *, first_cut: int, n_cuts: int, seed: int) -> dict:
    """Look-ahead gate of a position hook (independent review, 2026-12: a hook that read the next
    close from the frame it had captured passed the signal gate, which cannot see into it).

    The run is the judged one: the bars from ``first_cut`` on, signals computed on the whole
    frame. The hook of the full run is wrapped so that every decision is recorded: for (entry
    bar of the trade, bar i) the stop, the target and ``exit_now`` after the hook ran. Then,
    for a sample of bars i where the hook was called (up to half of ``n_cuts`` where it ACTED,
    the rest elsewhere), the history is cut right after bar i, the strategy is called on that
    prefix, the hook that THIS call returned is run by the engine on the prefix, and every one
    of its decisions must equal the full run's decision on the same bar of the same trade; the
    trades it closed for a real reason must be the full run's trades. A sampled check.
    """
    def fail(text: str, crashed: bool = False) -> dict:
        return {"passed": False, "crashed": crashed, "error": text}

    if not callable(getattr(strategy, "evaluate", None)):
        return fail("lookahead: a position hook can only be verified when the strategy rebuilds it on every call "
                    "(a BoundStrategy whose function returns it in the 'engine' extras); this one cannot be checked")

    def recording(hook, store):
        def wrapped(view):
            before = (view.stop, view.target)
            hook(view)
            after = (None if view.stop is None else float(view.stop), None if view.target is None else float(view.target))
            store[(int(view.entry_idx), int(view.i))] = (after[0], after[1], bool(view.exit_now),
                                                         bool(view.exit_now) or after != before)
        return wrapped

    a, n = int(first_cut), len(df)
    m = n - a                                     # bars of the judged window; hook indices are relative to it
    full_sig = _engine.as_signals(strategy, df)
    full_rec: dict = {}
    full = _engine.run_backtest(df.iloc[a:], _slice_signals(full_sig, a, n),
                                replace(cfg, position_hook=recording(cfg.position_hook, full_rec)))
    acted = sorted({i for (_, i), v in full_rec.items() if v[3] and i < m - 1})
    quiet = sorted({i for (_, i), v in full_rec.items() if i < m - 1} - set(acted))
    rng = np.random.default_rng(seed)

    def pick(pool: list, size: int) -> list:
        return pool if len(pool) <= size else sorted(int(x) for x in rng.choice(pool, size=size, replace=False))

    chosen = pick(acted, max(int(n_cuts) // 2, 1))
    chosen = sorted(set(chosen) | set(pick(quiet, max(int(n_cuts) - len(chosen), 1))))
    out = {"passed": True, "crashed": False, "hook_calls": len(full_rec), "bars_acted": len(acted), "cuts": len(chosen),
           "full_trades": int(len(full.trades))}
    for i in chosen:
        k = a + i + 1                             # the history ends with window bar i
        part = df.iloc[:k]
        try:
            sig_k, extras_k = strategy.evaluate(part)
            hook_k = (extras_k.get("engine") or {}).get("position_hook")
            if hook_k is None:
                return fail(f"lookahead: the function returns no position hook when the history is cut at bar {k}")
            rec_k: dict = {}
            res_k = _engine.run_backtest(part.iloc[a:], _slice_signals(sig_k, a, k),
                                         replace(cfg, position_hook=recording(hook_k, rec_k)))
        except HarnessError:
            raise
        except Exception as exc:                              # noqa: BLE001 - reported, not hidden
            return fail("lookahead check of the position hook could not be completed: the strategy or its hook raised on "
                        f"the history cut at bar {k} (a crash, not a detected leak): {type(exc).__name__}: {exc}", True)
        for key in sorted(rec_k):
            ref, val = full_rec.get(key), rec_k[key]
            if ref is None or not _same(list(ref[:3]), list(val[:3])):
                return fail(f"lookahead: the position hook decides differently at bar {a + key[1]} ({df.index[a + key[1]]}) for "
                            f"the trade entered at bar {a + key[0]} when the history is cut at bar {k}: {val[:3]} against "
                            f"{None if ref is None else ref[:3]} in the full run (stop, target, exit_now)")
        done = res_k.trades[res_k.trades["exit_reason"] != "end"]
        ref_t = full.trades.iloc[:len(done)]
        if len(ref_t) < len(done):
            return fail(f"lookahead: the history cut at bar {k} closed more trades than the full run (position hook)")
        for col in ("entry_idx", "exit_idx", "exit_reason", "exit_price"):
            x, y = done[col].to_numpy(), ref_t[col].to_numpy()
            same = (np.isclose(x.astype("float64"), y.astype("float64"), rtol=1e-9, atol=1e-9) if col == "exit_price"
                    else (x == y))
            if not np.all(same):
                bad = int(np.flatnonzero(~np.asarray(same))[0])
                return fail(f"lookahead: trade {bad} column {col!r} differs when the history is cut at bar {k} "
                            f"(position hook): {x[bad]!r} vs {y[bad]!r}")
    return out


def _lookahead_gate(df: pd.DataFrame, strategy, cfg: _engine.BTConfig, *, first_cut: int, rules: Mapping, seed: int) -> dict:
    """``engine.verify_no_lookahead`` (signals and trades, cuts from the judged window on) and,
    when the configuration carries a position hook, ``_hook_lookahead``. A strategy that RAISES
    on a truncated history is not verified: ``passed`` is False and ``crashed`` True, so that a
    crash is never mistaken for a detected leak (nor for a pass)."""
    keys = ("trades_compared", "full_trades", "event_bars", "signal_cuts", "random_cuts", "signal_checks",
            "min_share_detected_95")
    _engine.as_signals(strategy, df)              # the full-length call: an error HERE is a plain bug, not a truncation problem
    try:
        la = _engine.verify_no_lookahead(df, strategy, cfg, seed=seed, n_signal_cuts=rules["lookahead_signal_cuts"],
                                         n_random_cuts=rules["lookahead_random_cuts"], first_cut=int(first_cut))
    except AssertionError as exc:
        return {"passed": False, "crashed": False, "error": str(exc)}
    except HarnessError:
        raise
    except Exception as exc:                                  # noqa: BLE001 - reported, not hidden
        return {"passed": False, "crashed": True,
                "error": "lookahead check could not be completed: the strategy raised on a truncated history (a crash, not a "
                         f"detected leak; a rule must return NaN / no signal while its inputs do not exist yet): "
                         f"{type(exc).__name__}: {exc}"}
    out = {"passed": True, "crashed": False, "first_cut": int(first_cut), **{k: la[k] for k in keys}}
    if cfg.position_hook is not None:
        hook = _hook_lookahead(df, strategy, cfg, first_cut=int(first_cut), n_cuts=int(rules["lookahead_hook_cuts"]), seed=seed)
        if not hook["passed"]:
            return {"passed": False, "crashed": bool(hook.get("crashed")), "error": hook["error"], "hook": hook}
        out["hook"] = hook
    return out


def run_dev_machinery(df: pd.DataFrame, strategy: Callable[[pd.DataFrame], Any], cfg: _engine.BTConfig, *,
                      timeframe: str, logger: Callable[..., Any] | None,
                      eval_start=None, eval_end=None, plateau=(), family_size: int = 1,
                      rules: Mapping | None = None, null_model: str = "auto",
                      seed: int | None = None, keep: dict | None = None,
                      null_stop_ratio_bounds=NULL_STOP_RATIO_BOUNDS) -> dict:
    """The DEV analysis of ONE strategy, without any pre-registration bookkeeping.

    ``evaluate_dev`` is this function plus the lock / stage / fingerprint checks and the result
    files; diagnostics that validate the harness itself (e.g. the Phase-2 port) call it directly.

    df          closed bars (the whole span the strategy needs for warm-up).
    strategy    ``strategy(df_part) -> signals`` (a ``BoundStrategy`` or any engine strategy).
    cfg         ``research_config("exness_base", ...)``; the other presets are derived from it.
    logger      REQUIRED keyword (no default: a full gate-1 analysis must not run unlogged by
                accident). ``logger(kind, result, params, notes)`` writes the trial registry,
                kind in "primary" | "stress" | "plateau"; a logger that accepts ``extra=``
                also receives ``{"gate": verdict record}`` with the primary line. The lines are
                written after gate 1 is known (and also when a later step raises), in the
                order primary, stress x 4, plateau. An explicit ``logger=None`` runs without
                the registry; the output then says ``"logged": False``. The caller owns that
                decision: every backtest of a hypothesis belongs in the registry.
    eval_start / eval_end   judged window inside ``df`` (default: all of it). Signals are
                computed on the whole frame and cut to the window; the look-ahead cuts start
                at the window (earlier bars are warm-up and are never traded).
    plateau     sequence of ``(params, strategy)`` neighbours: run under exness_base only.
    family_size multiple-testing family of the trial: sets the Monte Carlo size.
    keep        optional dict that receives the primary ``BacktestResult`` and the signals.
    null_stop_ratio_bounds   see ``_null_inputs_check`` (enforced when the strategy supplies
                "null_signals").

    Returns a dict: logged, lookahead, data, engine, runs {preset: summary}, replay, plateau,
    null, buy_hold, bootstrap {mean_r, mean_daily_return}, sharpe_daily, min_balance, gate1,
    registry_primary, timings_s. When the look-ahead gate fails, nothing else is computed
    (gate1.passed is False) and nothing is logged here.
    """
    rules = {**DEFAULT_RULES, **(dict(rules) if rules else {})}
    seed = int(rules["seed"] if seed is None else seed)
    tf = _data.canon_tf(timeframe)
    tf_minutes = _data.TF_MINUTES[tf]
    timings: dict[str, float] = {}
    out: dict = {"timeframe": tf, "engine": cfg.to_dict(), "logged": logger is not None}
    a, b = _window(df, eval_start, eval_end)
    if b - a < 2:
        raise HarnessError("the evaluation window holds fewer than two bars")

    # ---- 1. look-ahead gate, before any number exists
    t0 = time.perf_counter()
    out["lookahead"] = _lookahead_gate(df, strategy, cfg, first_cut=a, rules=rules, seed=seed)
    timings["lookahead"] = time.perf_counter() - t0
    if not out["lookahead"]["passed"]:
        out["gate1"] = _verdict(1, [_criterion("no_lookahead", False, True, "is",
                                               note=out["lookahead"]["error"][:400])], track="rejected", small_sample=False)
        out["timings_s"] = timings
        return out

    # ---- 2. signals on the whole frame, judged window
    t0 = time.perf_counter()
    sig_full = _engine.as_signals(strategy, df)
    extras = dict(getattr(strategy, "extras", {}) or {})
    bars, sig = df.iloc[a:b], _slice_signals(sig_full, a, b)
    ex = {k: _slice_extra(extras.get(k), df, a, b) for k in _NULL_KEYS}
    out["data"] = {"n_bars": int(len(bars)), "start": bars.index[0], "end": bars.index[-1], "warmup_bars": int(a),
                   "signals_long": int(sig.long.sum()), "signals_short": int(sig.short.sum())}
    timings["signals"] = time.perf_counter() - t0

    pending: list[tuple] = []                     # registry lines, written once the verdict is known

    def flush(gate: dict | None) -> None:
        for kind, res, params, notes in pending:
            rid = None
            if logger is not None:
                if kind == "primary" and gate is not None and _accepts_extra(logger):
                    rid = logger(kind, res, params, notes, extra={"gate": gate})
                else:
                    rid = logger(kind, res, params, notes)
            if kind == "primary":
                out["registry_primary"] = rid
        pending.clear()

    try:
        # ---- 3. the five cost presets
        t0 = time.perf_counter()
        results: dict[str, _engine.BacktestResult] = {}
        for preset in COST_PRESETS:
            results[preset] = _engine.run_backtest(bars, sig, cfg.with_costs(preset))
        primary = results["exness_base"]
        out["runs"] = {k: _run_summary(v) for k, v in results.items()}
        out["replay"] = _replay_signature(sig_full, primary)
        pending.append(("primary", primary, None, ""))
        for preset in COST_PRESETS:
            if preset != "exness_base":
                pending.append(("stress", results[preset], None, f"cost preset {preset} of the same trial"))
        timings["backtests"] = time.perf_counter() - t0
        if keep is not None:
            keep.update({"primary": primary, "signals": sig, "bars": bars, "results": results})

        # ---- 4. plateau neighbours (never selectable as winners)
        t0 = time.perf_counter()
        out["plateau"] = []
        for params, neighbour in plateau:
            nsig = _slice_signals(_engine.as_signals(neighbour, df), a, b)
            nres = _engine.run_backtest(bars, nsig, cfg)
            m = nres.metrics
            out["plateau"].append({"params": params, **{k: m.get(k) for k in ("n_trades", "net_profit", "profit_factor",
                                                                               "expectancy_r", "net_r", "max_drawdown_pct")},
                                   "positive": bool((m.get("net_profit") or 0.0) > 0)})
            pending.append(("plateau", nres, params, "plateau neighbour: for the plateau check only, never a candidate"))
        timings["plateau"] = time.perf_counter() - t0

        # ---- 5. random-entry benchmark
        out["null"] = _null_analysis(bars, sig, cfg, primary, family=family_size, rules=rules, extras=ex, seed=seed,
                                     model=null_model, stop_ratio_bounds=null_stop_ratio_bounds)
        timings["null"] = out["null"].get("seconds", 0.0)

        # ---- 6. bootstrap, Sharpe moments, buy and hold, small-account realism
        t0 = time.perf_counter()
        n_boot = int(rules["bootstrap_runs"])
        r = primary.trades["r_multiple"].to_numpy(dtype="float64") if len(primary.trades) else np.array([])
        daily = _metrics.daily_returns(primary.equity, cfg.initial_capital).to_numpy(dtype="float64")
        boot: dict = {"mean_r": None, "mean_daily_return": None}
        if np.isfinite(r).sum() >= 2:
            boot["mean_r"] = _stats.bootstrap_expectancy_ci(r, n_boot=n_boot, seed=seed)
        if daily.size >= 2:
            boot["mean_daily_return"] = _stats.bootstrap_expectancy_ci(daily, n_boot=n_boot, seed=seed)
        out["bootstrap"] = boot
        try:
            out["sharpe_daily"] = _stats.sharpe_moments(daily)
        except ValueError:
            out["sharpe_daily"] = None
        out["buy_hold"] = _stats.matched_exposure_buy_hold(bars, primary, n_boot=n_boot, seed=seed)
        out["min_balance"] = min_balance_analysis(primary.trades["stop_dist"].to_numpy() if len(primary.trades) else [],
                                                  risk_pct=1.0, min_lot=float(rules["min_lot"]),
                                                  contract_size=float(rules["contract_size"]), balances=tuple(rules["balances"]))
        out["year_share_r_pct"] = _year_share_r(out["runs"]["exness_base"]["per_year"])
        timings["bootstrap_and_benchmarks"] = time.perf_counter() - t0

        out["gate1"] = _gate1(out, tf_minutes)
    except BaseException:
        flush(None)                               # the backtests ran: they are logged even when a later step fails
        raise
    flush(_gate_record(out, ("gate1",)))
    out["timings_s"] = timings
    return out


def _gate1(out: dict, tf_minutes: int) -> dict:
    g = GATES[1]
    base, s2 = out["runs"]["exness_base"], out["runs"]["stress2x"]
    n = int(base.get("n_trades") or 0)
    htf = tf_minutes >= g["htf_minutes"]
    need = g["min_trades_htf"] if htf else g["min_trades"]
    slow = htf and g["min_trades_slow"] <= n < need            # amendment 1, item 5
    ci = (out["bootstrap"].get("mean_daily_return") or {}).get("ci_low")
    bh = out["buy_hold"]
    plateau = out["plateau"]
    crit = [
        _criterion("no_lookahead", True, True, "is"),
        _criterion("n_trades", n, g["min_trades_slow"] if slow else need, ">=",
                   note="small-sample track (4h and above, 40..99 trades)" if slow else ""),
        _criterion("profit_factor_exness_base", base.get("profit_factor"), g["pf_min"], ">="),
        _criterion("max_drawdown_pct_exness_base", base.get("max_drawdown_pct"), g["max_drawdown_pct"], "<="),
        _criterion("net_profit_exness_base", base.get("net_profit"), 0.0, ">"),
        _criterion("net_profit_stress2x", s2.get("net_profit"), 0.0, ">"),
        _criterion("plateau_neighbours_positive", sum(p["positive"] for p in plateau), len(plateau), ">=",
                   applies=bool(plateau), note="" if plateau else "no neighbours pre-registered"),
        _criterion("slow_track_daily_ci_low", ci, 0.0, ">", applies=slow,
                   note="lower bound of the 95% stationary-bootstrap CI of the mean daily net return"),
        _criterion("slow_track_beats_matched_buy_hold", bh.get("outperforms"), True, "is", applies=slow),
    ]
    return _verdict(1, crit, track="slow_small_sample" if slow else "standard", small_sample=bool(slow))


# =========================================================================== workspace / stages

@dataclass(frozen=True)
class _Workspace:
    round_no: int
    prereg_path: Path | None       # None = the real file
    results: Path
    registry: Path                 # always explicit: research/trials.jsonl for a real round
    provider: Any
    sha: str
    doc: dict
    rules: dict

    @property
    def override(self) -> bool:
        return self.prereg_path is not None

    def file(self, trial_id: str, stage: str, ext: str = "json") -> Path:
        return self.results / f"{trial_id}.{stage}.{ext}"


def _workspace(round_no: int, prereg_path=None, data_provider=None, results_dir=None, registry_path=None) -> _Workspace:
    """Resolve where things live. The real pre-registration always goes with the real data, the
    real results directory and THE registry (research/trials.jsonl, passed explicitly so that
    $BTCPRO_TRIALS_PATH cannot divert it); a path override (tests) must bring an instance of
    ``SyntheticData``, its own results directory and its own registry file. The registry must
    not hold lines of this round under another pre-registration hash."""
    if prereg_path is None:
        if data_provider is not None or results_dir is not None or registry_path is not None:
            raise PreregError("data_provider / results_dir / registry_path are test-only: they need prereg_path "
                              "(a synthetic pre-registration). The real round uses the real data and paths.")
        provider, results, registry = RealData(), ROOT / "research" / f"round{int(round_no)}" / "results", _canonical_registry()
    else:
        real = prereg_file(round_no).resolve()
        if Path(prereg_path).resolve() == real:
            raise PreregError("pass the real pre-registration without a path override")
        if not isinstance(data_provider, SyntheticData):
            raise PreregError("a pre-registration path override is for tests only: it needs a synthetic data provider "
                              "(an instance of SyntheticData; an 'is_synthetic' flag on another object is not accepted)")
        if results_dir is None or registry_path is None:
            raise PreregError("a pre-registration path override needs its own results_dir and registry_path")
        provider, results, registry = data_provider, Path(results_dir), Path(registry_path)
        if registry.resolve() == _canonical_registry().resolve() or (ROOT / "research").resolve() in results.resolve().parents:
            raise PreregError("a pre-registration path override must not write into the real registry or results directory")
    lock = verify_lock(round_no, prereg_path)
    doc = load_prereg(round_no, prereg_path)
    _refuse_other_hash(registry, round_no, lock["sha256"])
    return _Workspace(int(round_no), None if prereg_path is None else Path(prereg_path), results, registry,
                      provider, lock["sha256"], doc, _rules(doc, isinstance(provider, SyntheticData)))


def _trial(ws: _Workspace, trial_id: str) -> dict:
    for t in ws.doc["trials"]:
        if t["id"] == trial_id:
            return t
    raise PreregError(f"trial {trial_id!r} is not pre-registered in round {ws.round_no}")


def _callable(ws: _Workspace, trial: Mapping) -> Callable:
    module = trial["module"]
    if not ws.override and not module.startswith(f"research.round{ws.round_no}."):
        raise PreregError(f"trial {trial['id']}: module {module!r} must live in research.round{ws.round_no}")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        fn = getattr(importlib.import_module(module), trial["function"])
    except (ImportError, AttributeError) as exc:
        raise HarnessError(f"trial {trial['id']}: cannot load {module}.{trial['function']}: {exc}") from None
    if not callable(fn):
        raise HarnessError(f"trial {trial['id']}: {module}.{trial['function']} is not callable")
    return fn


def _family(ws: _Workspace, trial: Mapping) -> dict:
    """Multiple-testing denominators of a trial. For a "forensics_486" trial the forensic grid is
    counted in the Holm family AND in the Deflated Sharpe trial count, and the Deflated Sharpe
    is reported only (``dsr_route``): Holm over the grid is its single route through gate 4."""
    fam = family_sizes(ws.round_no, ws.prereg_path)
    spent = trial.get("denominator") == "forensics_486"
    return {**fam, "holm": fam["forensics"] if spent else max(fam["confirmatory"], 1),
            "basis": "forensics_486 + confirmatory" if spent else "confirmatory (cumulative)",
            "dsr_trials": max(fam["confirmatory"] + fam["plateau"], 1) + (fam["forensics_grid"] if spent else 0),
            "dsr_route": "reported only" if spent else "open"}


def _line_extra(ws: _Workspace, trial: Mapping, kind: str, **more) -> dict:
    return {"kind": kind, "round": ws.round_no, "family": trial.get("family"), "tier": trial.get("tier"),
            "prereg_sha256": ws.sha, "harness": HARNESS_VERSION, **more}


def _logger(ws: _Workspace, trial: Mapping, split: str):
    """``log(kind, result, params, notes, extra=None)`` -> registry id. Always writes to the
    workspace's registry path; ``extra`` (e.g. the gate record) is merged into the line."""
    def log(kind: str, result: _engine.BacktestResult, params: dict | None, notes: str, extra: dict | None = None):
        rec = _registry.log_backtest(trial["id"], {**(params or trial["params"]), "tf": trial["timeframe"],
                                                   "sides": trial["sides"]},
                                     split, result, notes=notes, path=ws.registry,
                                     extra=_line_extra(ws, trial, kind, **(extra or {})))
        return rec["id"]
    return log


def _read(ws: _Workspace, trial_id: str, stage: str) -> dict | None:
    """The stored result of (trial, stage) when the FILE is sound: readable, sealed, of this
    trial and stage, computed under the frozen pre-registration. None when there is no file."""
    p = ws.file(trial_id, stage)
    if not p.exists():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StageError(f"{p} is unreadable: {exc}") from None
    if not isinstance(doc, dict) or not _sealed_ok(doc):
        raise StageError(f"{p} does not match its content hash: the result file was edited")
    if doc.get("trial_id") != trial_id or doc.get("stage") != stage:
        raise StageError(f"{p} holds the result of another trial or stage ({doc.get('trial_id')!r}, {doc.get('stage')!r})")
    if doc.get("prereg_sha256") != ws.sha:
        raise StageError(f"{p} was computed under another pre-registration hash")
    return doc


def _store(ws: _Workspace, trial: Mapping, stage: str, body: dict, fp: dict, markdown: str) -> dict:
    doc = _seal({"schema": 1, "harness": HARNESS_VERSION, "stage": stage, "trial_id": trial["id"],
                 "round": ws.round_no, "prereg_sha256": ws.sha, "fingerprint": fp, "created_utc": _now(),
                 "data_provider": ws.provider.name, "trial": dict(trial),
                 "registry_lines_total": _registry.count_trials(ws.registry), **body})
    _write_json(ws.file(trial["id"], stage), doc)
    _write_text(ws.file(trial["id"], stage, "md"), markdown.rstrip() + "\n")
    return doc


def _witness_problems(registry_path, doc: Mapping) -> list[str]:
    """Compare a stored result with ITS line in the append-only registry: the line must exist,
    name the same trial and pre-registration hash, carry the same headline metrics of the
    exness_base run (when the result has one) and the same gate record (verdict + name, value
    and outcome of every criterion). The registry is the witness: a result file edited and
    re-hashed does not agree with it any more."""
    stage, tid = doc.get("stage"), doc.get("trial_id")
    rid = doc.get("registry_id" if stage in ("wf", "robust") else "registry_primary")
    rec = next((r for r in _registry.load_trials(registry_path) if r.get("id") == rid), None) if rid else None
    if rec is None:
        return [f"trial {tid}: the {stage} result has no matching registry line ({rid})"]
    bad = []
    if rec.get("name") != tid:
        bad.append(f"the line belongs to {rec.get('name')!r}")
    if rec.get("prereg_sha256") != doc.get("prereg_sha256"):
        bad.append("another pre-registration hash")
    base = (doc.get("runs") or {}).get("exness_base")
    if isinstance(base, Mapping):
        for key, value in (rec.get("metrics") or {}).items():
            if not isinstance(value, (dict, list)) and key in base and not _same(value, base[key]):
                bad.append(f"metric {key}: file {base[key]!r}, registry {value!r}")
    if not _same(rec.get("gate"), _gate_record(doc, _GATE_KEYS.get(stage, ()))):
        bad.append("the gate verdict or a criterion differs")
    if bad:
        return [f"trial {tid}: the {stage} result file disagrees with its registry line {rid} ({'; '.join(bad[:3])})"]
    return []


def _witness(ws: _Workspace, doc: Mapping) -> None:
    bad = _witness_problems(ws.registry, doc)
    if bad:
        raise StageError(bad[0])


def _verdict_problems(doc: Mapping) -> list[str]:
    """Derive the verdicts of a stored result again: every criterion from its own value,
    threshold and operator, every gate from its criteria, and gate 1 from the stored metrics.
    (A criterion whose value is null cannot be derived: it was NaN or infinite; the registry
    line is its witness.)"""
    bad: list[str] = []
    stage = doc.get("stage")
    for key in _GATE_KEYS.get(stage, ()):
        v = doc.get(key)
        if not isinstance(v, Mapping) or not isinstance(v.get("criteria"), list):
            bad.append(f"{key} is missing")
            continue
        judged = []
        for c in v["criteria"]:
            try:
                applies, stored = bool(c["applies"]), c["passed"]
                again = stored if c["value"] is None and applies else \
                    _criterion(c["name"], c["value"], c["threshold"], c["op"], applies=applies)["passed"]
            except (KeyError, TypeError, ValueError):
                bad.append(f"{key}: a criterion is unreadable")
                continue
            if again is not stored:
                bad.append(f"{key}.{c['name']} is stored as {stored} but its value gives {again}")
            if applies:
                judged.append(bool(stored))
        derived = bool(judged) and all(judged)
        if v.get("passed") is not derived:
            bad.append(f"{key}.passed is stored as {v.get('passed')} but its criteria give {derived}")
    if stage == "dev" and isinstance(doc.get("runs"), Mapping) and isinstance(doc.get("gate1"), Mapping):
        try:
            again = _gate1(doc, _data.TF_MINUTES[_data.canon_tf(doc["timeframe"])])
            pairs = list(zip(doc["gate1"]["criteria"], again["criteria"], strict=True))
        except Exception:                                         # noqa: BLE001 - an unreadable result is a broken result
            bad.append("gate1 cannot be derived from the stored metrics")
        else:
            for stored, new in pairs:
                if stored.get("name") != new["name"] or stored.get("applies") is not new["applies"]:
                    bad.append(f"gate1 criterion {stored.get('name')!r} does not follow from the stored metrics")
                elif new["value"] is not None and new["applies"] and (
                        not _same(stored.get("value"), _registry._clean(new["value"])) or stored.get("passed") is not new["passed"]):
                    bad.append(f"gate1.{new['name']} does not follow from the stored metrics")
    return bad


def _checked(ws: _Workspace, trial_id: str, stage: str) -> dict | None:
    """``_read`` + the registry witness + the verdict derived again. None when there is no file."""
    doc = _read(ws, trial_id, stage)
    if doc is None:
        return None
    _witness(ws, doc)
    bad = _verdict_problems(doc)
    if bad:
        raise StageError(f"{ws.file(trial_id, stage)}: the stored verdict does not follow from the stored numbers "
                         f"({bad[0]}): the result file was edited")
    return doc


def _require(ws: _Workspace, trial: Mapping, stage: str, gate_key: str, fp: dict | None = None) -> dict:
    doc = _checked(ws, trial["id"], stage)
    if doc is None:
        raise StageError(f"trial {trial['id']}: stage {stage!r} has not been evaluated yet")
    if not (doc.get(gate_key) or {}).get("passed"):
        raise StageError(f"trial {trial['id']}: {gate_key} did not pass in stage {stage!r}; later stages are closed")
    if fp is not None and doc["fingerprint"]["fingerprint"] != fp["fingerprint"]:
        raise StageError(f"trial {trial['id']}: the strategy code or parameters changed since stage {stage!r} "
                         "(fingerprint mismatch). Nothing may change after the DEV gate.")
    return doc


def _strategy_trial(trial: Mapping) -> None:
    if trial["kind"] != "strategy":
        raise StageError(f"trial {trial['id']} is of kind {trial['kind']!r}: use evaluate_diagnostic")


def _bound(ws: _Workspace, trial: Mapping, fn: Callable, ctx: ResearchContext, params: Mapping | None = None):
    return BoundStrategy(fn, ctx, trial["params"] if params is None else params, name=trial["id"])


def _cfg_for(ws: _Workspace, trial: Mapping, strategy: BoundStrategy, df: pd.DataFrame) -> _engine.BTConfig:
    """The engine configuration of a trial. The frozen ``engine`` block wins: "engine" extras
    returned by the function may only fill keys the trial does not define; a key set by both
    with different values is an error (independent review, 2026-12: the extras used to override
    the frozen block silently)."""
    strategy(df)                                                    # one full call: collects the "engine" extras
    frozen = dict(trial.get("engine") or {})
    extra = dict(strategy.extras.get("engine") or {})
    clash = sorted(k for k in extra if k in frozen and extra[k] != frozen[k])
    if clash:
        raise HarnessError(f"trial {trial['id']}: the function's 'engine' extras set {clash} to "
                           f"{[extra[k] for k in clash]}, the frozen trial says {[frozen[k] for k in clash]}. The frozen "
                           "engine block wins; the function may only fill keys the trial does not define.")
    return research_config("exness_base", sides=trial["sides"], engine={**extra, **frozen}, rules=ws.rules)


def _engine_unchanged(trial: Mapping, dev: Mapping, cfg: _engine.BTConfig, where: str) -> None:
    """The engine configuration must be the one DEV stored (amendment 1, item 9: nothing changes
    after the DEV gate; "engine" extras that depend on the data span used to slip through)."""
    now, then = _registry._clean(cfg.to_dict()), dev.get("engine") or {}
    if not _same(now, then):
        keys = sorted(k for k in set(now) | set(then) if not _same(now.get(k), then.get(k)))
        raise StageError(f"trial {trial['id']}: the engine configuration in {where} differs from the one stored by DEV "
                         f"({', '.join(f'{k}: {then.get(k)!r} -> {now.get(k)!r}' for k in keys)}). "
                         "Nothing may change after the DEV gate.")


def _replay_check(ws: _Workspace, trial: Mapping, fn: Callable, dev: Mapping) -> None:
    """Replay the frozen rule on DEV and require the signature DEV stored (``_replay_signature``):
    the same signal arrays, the same trades, the same engine configuration. This is what
    notices a change the code fingerprint cannot see (a library function, a data file, an
    environment-dependent branch). It repeats a run that is already in the registry and adds
    no line; it never loads VAL or HOLDOUT."""
    want = dev.get("replay")
    if not isinstance(want, Mapping):
        raise StageError(f"trial {trial['id']}: the DEV result stores no replay signature; later stages need one")
    ctx = ResearchContext("dev", trial["timeframe"], trial, provider=ws.provider)
    df = ctx.klines()
    strategy = _bound(ws, trial, fn, ctx)
    cfg = _cfg_for(ws, trial, strategy, df)
    _engine_unchanged(trial, dev, cfg, "the DEV replay")
    sig_full = strategy(df)
    a, b = _window(df, ctx.eval_start, ctx.eval_end)
    res = _engine.run_backtest(df.iloc[a:b], _slice_signals(sig_full, a, b), cfg)
    got = _registry._clean(_replay_signature(sig_full, res))
    if not _same(got, dict(want), rel=1e-7):
        diff = sorted(k for k in set(got) | set(want) if not _same(got.get(k), want.get(k), rel=1e-7))
        raise StageError(f"trial {trial['id']}: the frozen rule no longer reproduces its own DEV run ({', '.join(diff)} differ "
                         "from the signature stored by DEV). Code it depends on, its data or its settings changed after "
                         "the DEV gate; nothing may change after it.")


def _dev_closed(ws: _Workspace, trial_id: str) -> str | None:
    """Why DEV may not be run (again) for a trial, or None. Decided from the result files AND
    from the append-only registry: a deleted VAL result does not reopen DEV."""
    for later in _STAGES[1:]:
        if ws.file(trial_id, later).exists() or ws.file(trial_id, later, "started").exists():
            return f"stage {later!r} already exists"
    for r in _registry.load_trials(ws.registry):
        if r.get("name") == trial_id and r.get("round") == ws.round_no:
            split = str(r.get("split"))
            if split in ("val", "holdout") or split.startswith(("wf:", "regime:")):
                return f"the trial registry already holds a {split!r} line of this trial"
    return None


def _holdout_tag(ws: _Workspace, trial_id: str) -> str:
    return f"gate 6, round {ws.round_no}, trial {trial_id}:"


def _holdout_seen(ws: _Workspace, trial_id: str) -> bool:
    """True when the HOLDOUT access log already shows a gate-6 load for this trial."""
    tag = _holdout_tag(ws, trial_id)
    log = getattr(ws.provider, "holdout_log", None)
    if isinstance(log, list):
        return any(tag in str(entry[-1]) for entry in log if entry)
    try:
        path = Path(_data.HOLDOUT_LOG)
        return path.exists() and tag in path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False


def _single_shot(ws: _Workspace, trial_id: str, stage: str) -> dict | None:
    """The stored result of a single-shot stage (VAL, HOLDOUT), or None when the stage may run.
    Refuses when an earlier attempt is on record without a result: a ``.started`` marker, a
    "primary" registry line of the trial for this split, or (HOLDOUT) an access-log entry.
    The registry is append-only, so deleting the result file does not buy a second look."""
    done = _checked(ws, trial_id, stage)
    if done is not None:
        return {**done, "stored": True}
    why = None
    marker = ws.file(trial_id, stage, "started")
    if marker.exists():
        why = f"a previous {stage.upper()} attempt started ({marker.read_text().strip()}) and left no result"
    elif any(r.get("name") == trial_id and r.get("split") == stage and r.get("kind") == "primary"
             and r.get("round") == ws.round_no for r in _registry.load_trials(ws.registry)):
        why = f"the trial registry already holds a {stage.upper()} evaluation of this trial and no result file matches it"
    elif stage == "holdout" and _holdout_seen(ws, trial_id):
        why = "the HOLDOUT access log already shows a gate-6 load for this trial"
    if why:
        raise StageError(f"trial {trial_id}: {why}. This stage is single-shot: report it, do not retry silently.")
    return None


def _undeclared_null_inputs(trial: Mapping, extras: Mapping) -> list[str]:
    """Null-model keys the function returned without the frozen trial declaring them: in
    ``null_inputs`` or by the key name in quotes inside the ``null_model`` text."""
    declared = set(trial.get("null_inputs") or [])
    text = str(trial.get("null_model") or "")
    declared |= {k for k in _NULL_KEYS if re.search(r"""['"]""" + k + r"""['"]""", text)}
    return sorted(k for k in _NULL_KEYS if extras.get(k) is not None and k not in declared)


# --------------------------------------------------------------------------- Arabic reports

_AR = {
    "no_lookahead": "لا تسرب من المستقبل", "n_trades": "عدد الصفقات",
    "profit_factor_exness_base": "Profit Factor الصافي (exness_base)",
    "max_drawdown_pct_exness_base": "أقصى تراجع % (exness_base)",
    "net_profit_exness_base": "الصافي في exness_base", "net_profit_stress2x": "الصافي في stress2x",
    "plateau_neighbours_positive": "جيران الهضبة الرابحون",
    "slow_track_daily_ci_low": "الحد الأدنى لفاصل الثقة للعائد اليومي",
    "slow_track_beats_matched_buy_hold": "التفوق على شراء واحتفاظ بالتعرض نفسه",
    "expectancy_r": "التوقع (R للصفقة)", "year_share_r_pct": "حصة أفضل سنة من الربح %",
    "positive_window_share": "حصة النوافذ الموجبة", "total_net_r": "مجموع R في النوافذ",
    "holm_adjusted_p": "p بعد تصحيح Holm", "deflated_sharpe": "Deflated Sharpe",
    "holm_or_dsr": "Holm أو Deflated Sharpe", "beats_matched_buy_hold": "التفوق على شراء واحتفاظ بالتعرض نفسه",
    "catastrophic_regimes": "أنظمة سوق بخسارة فادحة", "profit_factor": "Profit Factor الصافي",
    "net_profit": "الصافي",
}
_DISCLAIMER = ("> هذه نتيجة محاكاة على بيانات Binance التاريخية بتكاليف مفترضة لـExness. "
               "ليست دليل ربحية، ولا تُعدّ الاستراتيجية \"معتمدة\" قبل التداول الورقي.")


def _md_verdict(v: dict) -> str:
    rows = ["| المعيار | القيمة | الشرط | النتيجة |", "|---|---|---|---|"]
    for c in v["criteria"]:
        state = "لا ينطبق" if not c["applies"] else ("ناجح" if c["passed"] else "راسب")
        rows.append(f"| {_AR.get(c['name'], c['name'])} | {_f(c['value'], 3)} | {c['op']} {_f(c['threshold'], 3)} | {state} |")
    return "\n".join(rows)


def _md_head(trial: Mapping, stage_ar: str, v: dict) -> list[str]:
    return [f"# {trial['id']} — {stage_ar}", "", trial.get("title_ar", ""), "",
            f"**البوابة {v['gate']}: {'ناجحة' if v['passed'] else 'راسبة'}**", "", _DISCLAIMER, ""]


def _md_dev(trial: Mapping, body: dict) -> str:
    v = body["gate1"]
    lines = _md_head(trial, "تقييم DEV", v)
    if (body.get("dev_attempts") or 1) > 1:
        lines += [f"تنبيه: هذه المحاولة رقم {body['dev_attempts']} لتشغيل DEV لهذه التجربة (كل المحاولات في سجل التجارب).", ""]
    if v.get("small_sample"):
        lines += ["تنبيه: **عينة صغيرة** (مسار الاستراتيجيات البطيئة، أقل من 100 صفقة).", ""]
    lines += [_md_verdict(v), ""]
    if "runs" in body:
        lines += ["## النتيجة حسب سيناريو التكلفة", "", "| السيناريو | الصفقات | الصافي $ | PF | R للصفقة | أقصى تراجع % |",
                  "|---|---|---|---|---|---|"]
        for k, r in body["runs"].items():
            lines.append(f"| {k} | {_f(r.get('n_trades'))} | {_f(r.get('net_profit'))} | {_f(r.get('profit_factor'), 3)} | "
                         f"{_f(r.get('expectancy_r'), 3)} | {_f(r.get('max_drawdown_pct'), 1)} |")
        lines += ["", "`bps_only` للمعلومة فقط ولا يُعتمد عليه.", ""]
        nl = body.get("null") or {}
        if nl.get("model"):
            p = nl.get("p_value_published")
            ptxt = _f(p, 5) if p is not None else f"أقل من {_f(nl.get('p_floor'), 7)} (أرضية الدقة، لا تُنشر كقياس)"
            lines += ["## معيار الدخول العشوائي", "",
                      f"- النموذج: `{nl['model']}`، عدد التواريخ العشوائية: {_f(nl.get('n_runs'))} (المرحلة {nl.get('stage')}).",
                      f"- R للصفقة: الاستراتيجية {_f(nl.get('observed_mean_r'), 3)}، العشوائي {_f(nl.get('null_mean_r_mean'), 3)}.",
                      f"- تواريخ عشوائية بلغت الاستراتيجية: {_f(nl.get('n_exceed'))}. p الخام = {ptxt}."]
            if nl.get("at_floor"):
                lines += ["- حُسبت p بطريقتين، وكلتاهما عند أرضية الدقة."]
            else:
                def part(key_p: str, key_n: str) -> str:      # a component at the floor is a bound too: not printed as a number
                    return (f"أقل من {_f(nl.get('p_floor'), 7)}" if nl.get(key_n) == 0 else _f(nl.get(key_p), 5))
                lines += [f"- حُسبت p بطريقتين. الأولى: الدخول العشوائي يدفع تكلفة شمعته "
                          f"({part('p_value_net_r', 'n_exceed_net_r')}). الثانية: يدفع تكلفة الاستراتيجية نفسها لكل وحدة "
                          f"مخاطرة ({part('p_value_cost_matched', 'n_exceed_cost_matched')})."]
            lines += ["- المعتمدة هي الأكبر من القيمتين، حتى لا تبدو الاستراتيجية أفضل لمجرد أن تكلفتها أقل.",
                      "- قيمة p هذه قبل تصحيح تعدد الاختبارات (البوابة 4).", ""]
            if nl.get("model_matches_prereg") is False:
                lines += [f"تنبيه: التسجيل المسبق يذكر النموذج `{nl.get('preregistered_model')}`، لكن إشارات الاستراتيجية "
                          f"اقتضت `{nl['model']}`. هذا انحراف يجب ذكره في التقرير.", ""]
            if nl.get("thin_null"):
                lines += ["تنبيه: الشموع المتاحة للدخول العشوائي أقل من 10 لكل صفقة، فقوة هذا الاختبار ضعيفة.", ""]
            inp = nl.get("inputs") or {}
            if inp.get("supplied"):
                lines += [f"الدالة سلّمت مدخلات لهذا الاختبار ({', '.join(inp['supplied'])}) وهي مذكورة في التسجيل المسبق. "
                          f"نسبة وقف الدخول العشوائي إلى وقف صفقات الاستراتيجية: {_f(inp.get('null_stop_ratio'), 2)}.", ""]
            elif inp.get("null_stop_ratio_outside_bounds"):
                lines += [f"تنبيه: وقف الشموع العشوائية يختلف كثيرًا عن وقف صفقات الاستراتيجية (النسبة "
                          f"{_f(inp.get('null_stop_ratio'), 2)}). لهذا تُعتمد p الأكبر من القيمتين.", ""]
        bh, mb = body.get("buy_hold") or {}, body.get("min_balance") or {}
        lines += ["## شراء واحتفاظ بالتعرض نفسه", "",
                  f"- متوسط التعرض: {_f(bh.get('avg_exposure'), 3)}. عائد الاستراتيجية {_f(bh.get('strategy_total_return_pct'), 1)}% "
                  f"مقابل {_f(bh.get('benchmark_total_return_pct'), 1)}% للمعيار.", "",
                  "## واقعية الحساب الصغير (لوت أدنى 0.01، مخاطرة 1%)", "",
                  "| الرصيد $ | نسبة الصفقات الممكن وضعها |", "|---|---|"]
        for b, s in (mb.get("share_placeable") or {}).items():
            lines.append(f"| {b} | {_f(None if s is None else s * 100, 1)}% |")
        lines += ["", f"أدنى رصيد يسمح بوضع 90% من الصفقات: {_f(mb.get('balance_for_target'), 0)}$.", ""]
    else:
        la = body["lookahead"]
        if la.get("crashed"):
            lines += ["تعذّر فحص التسرب: الدالة تعطّلت عند تشغيلها على بيانات مقطوعة. هذا عطل في الكود وليس تسربًا مثبتًا. "
                      "لا تُقيَّم التجربة قبل إصلاحه.", ""]
        lines += [f"رُفضت التجربة قبل أي حساب: {la.get('error', '')[:300]}", ""]
    return "\n".join(lines)


def _md_simple(trial: Mapping, stage_ar: str, v: dict, extra: list[str] | None = None) -> str:
    return "\n".join(_md_head(trial, stage_ar, v) + [_md_verdict(v), ""] + (extra or []))


# --------------------------------------------------------------------------- DEV

def evaluate_dev(trial_id: str, round_no: int = 1, *, prereg_path=None, data_provider=None, results_dir=None,
                 registry_path=None) -> dict:
    """Gate 1 for a pre-registered strategy trial, on DEV (from ``effective_dev_start``).

    Refuses without a matching lock or for an unknown id. Runs the look-ahead gate, the five
    cost presets, the plateau neighbours, the random-entry benchmark, the bootstrap intervals,
    the matched buy-and-hold comparison and the minimum-balance analysis
    (``run_dev_machinery``), logs every backtest to the registry (the primary line carries the
    gate-1 verdict and criteria) and writes ``<trial>.dev.json`` / ``.dev.md``. DEV may be
    re-run (each run is logged, the result carries ``dev_attempts`` and
    ``code_changed_since_previous_dev``) until a later stage is on record for the trial, in a
    file OR in the registry. Refused before anything is computed: "engine" extras that
    contradict the frozen engine block, and null-model inputs (``eligible*`` /
    ``null_signals``) that the frozen trial does not declare. Returns the stored document.
    ``prereg_path`` + ``data_provider`` + ``results_dir`` + ``registry_path`` are for tests.
    """
    ws = _workspace(round_no, prereg_path, data_provider, results_dir, registry_path)
    trial = _trial(ws, trial_id)
    _strategy_trial(trial)
    closed = _dev_closed(ws, trial_id)
    if closed:
        raise StageError(f"trial {trial_id}: DEV is closed because {closed}")
    fn = _callable(ws, trial)
    fp = trial_fingerprint(trial, fn, ws.sha)
    try:
        previous = _read(ws, trial_id, "dev")
    except StageError:
        previous = None                           # an unreadable earlier result is simply replaced
    ctx = ResearchContext("dev", trial["timeframe"], trial, provider=ws.provider)
    df = ctx.klines()                             # the whole DEV span: bars before eval_start are warm-up
    strategy = _bound(ws, trial, fn, ctx)
    cfg = _cfg_for(ws, trial, strategy, df)
    undeclared = _undeclared_null_inputs(trial, strategy.extras)
    if undeclared:
        raise HarnessError(f"trial {trial_id}: the function returns {undeclared} for its own null model, but the frozen trial "
                           "does not declare them (\"null_inputs\": [...], or the key name in quotes inside the null_model "
                           "text). They are part of the test, not of the rule, and must be pre-registered.")
    plateau = [({**trial["params"], **p}, _bound(ws, trial, fn, ctx, {**trial["params"], **p}))
               for p in trial.get("plateau", [])]
    fam = _family(ws, trial)
    t0 = time.perf_counter()
    body = run_dev_machinery(df, strategy, cfg, timeframe=trial["timeframe"], logger=_logger(ws, trial, "dev"),
                             eval_start=ctx.eval_start, eval_end=ctx.eval_end, plateau=plateau, family_size=fam["holm"],
                             rules=ws.rules,
                             null_stop_ratio_bounds=tuple(trial.get("null_stop_ratio_bounds") or NULL_STOP_RATIO_BOUNDS))
    body["family"] = fam
    body["timings_s"]["total"] = time.perf_counter() - t0
    if (body.get("null") or {}).get("model"):
        # the model is chosen from the signals (run_dev_machinery); the trial text is checked against it
        named = _named_null_model(trial.get("null_model"))
        body["null"]["preregistered_model"] = named
        body["null"]["model_matches_prereg"] = None if named is None else bool(named == body["null"]["model"])
    if not body["lookahead"]["passed"]:
        crashed = bool(body["lookahead"].get("crashed"))
        rec = _registry.log_trial(trial_id, {**trial["params"], "tf": trial["timeframe"]}, "dev", "none", {},
                                  notes="REJECTED by the look-ahead gate before any backtest"
                                        + (": the function raised on a truncated history (a crash, not a detected leak)"
                                           if crashed else ""),
                                  path=ws.registry,
                                  extra=_line_extra(ws, trial, "primary", gate=_gate_record(body, ("gate1",))))
        body["registry_primary"] = rec["id"]
    # every DEV run of the trial is in the registry: a result reached after several attempts says so
    body["dev_attempts"] = sum(1 for r in _registry.load_trials(ws.registry)
                               if r.get("name") == trial_id and r.get("split") == "dev" and r.get("kind") == "primary")
    body["code_changed_since_previous_dev"] = (None if previous is None else
                                               previous["fingerprint"]["fingerprint"] != fp["fingerprint"])
    return _store(ws, trial, "dev", body, fp, _md_dev(trial, body))


# --------------------------------------------------------------------------- VAL

def _windowed_runs(ws, trial, fn, split: str, purpose: str | None = None, dev: Mapping | None = None):
    """Signals on the warm-up span, backtests on the judged window of ``split`` (all presets).
    With ``dev`` the engine configuration must equal the one DEV stored, before any backtest."""
    ctx = ResearchContext(split, trial["timeframe"], trial, provider=ws.provider, purpose=purpose, _grant=_GRANT)
    df = ctx.klines()
    strategy = _bound(ws, trial, fn, ctx)
    cfg = _cfg_for(ws, trial, strategy, df)
    if dev is not None:
        _engine_unchanged(trial, dev, cfg, f"stage {split!r}")
    sig_full = strategy(df)
    a, b = _window(df, ctx.eval_start, ctx.eval_end)
    bars, sig = df.iloc[a:b], _slice_signals(sig_full, a, b)
    results = {p: _engine.run_backtest(bars, sig, cfg.with_costs(p)) for p in COST_PRESETS}
    return ctx, cfg, bars, sig, results


def _log_single_shot(ws: _Workspace, trial: Mapping, split: str, results: Mapping, gate: dict, note: str) -> str:
    """Registry lines of a single-shot stage: the primary line (with the gate record), then the
    four other cost presets. Returns the id of the primary line."""
    log = _logger(ws, trial, split)
    rid = log("primary", results["exness_base"], None, note, extra={"gate": gate})
    for p in COST_PRESETS:
        if p != "exness_base":
            log("stress", results[p], None, f"cost preset {p} of the same trial")
    return rid


def evaluate_val(trial_id: str, round_no: int = 1, *, prereg_path=None, data_provider=None, results_dir=None,
                 registry_path=None) -> dict:
    """Gate 2, single shot. Refuses unless the checked DEV result says gate 1 passed,
    ``val_status`` is "independent", the code + params fingerprint equals the one stored by
    DEV, the rule still reproduces its DEV run (``_replay_check``) and its engine configuration
    on VAL is the one of DEV. A second call returns the stored result with ``"stored": True``
    and computes nothing; when the result file is gone but the registry (or a ``.started``
    marker) shows an earlier VAL evaluation, the call is refused.

    Criteria: net PF >= 1.10 and positive expectancy on VAL (exness_base), positive net in
    stress2x, and no single calendar year above 60 % of the positive yearly net R of DEV + VAL
    together (VAL alone has only 1.5 years; the VAL-only share is reported as well).
    """
    ws = _workspace(round_no, prereg_path, data_provider, results_dir, registry_path)
    trial = _trial(ws, trial_id)
    _strategy_trial(trial)
    done = _single_shot(ws, trial_id, "val")
    if done is not None:
        fn = _callable(ws, trial)
        done["fingerprint_matches_current_code"] = (
            done["fingerprint"]["fingerprint"] == trial_fingerprint(trial, fn, ws.sha)["fingerprint"])
        return done
    if trial["val_status"] != "independent":
        raise StageError(f"trial {trial_id}: VAL is spent for this hypothesis (it was explored in the forensics). "
                         "Its evidence is DEV + walk-forward on DEV, then HOLDOUT once.")
    fn = _callable(ws, trial)
    fp = trial_fingerprint(trial, fn, ws.sha)
    dev = _require(ws, trial, "dev", "gate1", fp)
    _replay_check(ws, trial, fn, dev)
    _write_text(ws.file(trial_id, "val", "started"), _now())
    _, cfg, bars, _, results = _windowed_runs(ws, trial, fn, "val", dev=dev)
    runs = {k: _run_summary(v) for k, v in results.items()}
    base = runs["exness_base"]
    share = _year_share_r(dev["runs"]["exness_base"]["per_year"], base["per_year"])
    g = GATES[2]
    verdict = _verdict(2, [
        _criterion("profit_factor_exness_base", base.get("profit_factor"), g["pf_min"], ">="),
        _criterion("expectancy_r", base.get("expectancy_r"), 0.0, ">"),
        _criterion("net_profit_exness_base", base.get("net_profit"), 0.0, ">"),
        _criterion("net_profit_stress2x", runs["stress2x"].get("net_profit"), 0.0, ">"),
        _criterion("year_share_r_pct", share, g["max_year_share_pct"], "<=",
                   note="best calendar year / positive yearly net R, DEV + VAL together"),
    ])
    rid = _log_single_shot(ws, trial, "val", results, _gate_record({"gate2": verdict}, ("gate2",)),
                           "single-shot VAL evaluation")
    body = {"runs": runs, "gate2": verdict, "registry_primary": rid, "engine": cfg.to_dict(),
            "year_share_r_pct": share, "year_share_r_pct_val_only": _year_share_r(base["per_year"]),
            "data": {"n_bars": int(len(bars)), "start": bars.index[0], "end": bars.index[-1]}}
    doc = _store(ws, trial, "val", body, fp, _md_simple(trial, "تقييم VAL (مرة واحدة)", verdict))
    ws.file(trial_id, "val", "started").unlink(missing_ok=True)
    return doc


# --------------------------------------------------------------------------- walk-forward

def walk_forward(trial_id: str, round_no: int = 1, *, prereg_path=None, data_provider=None, results_dir=None,
                 registry_path=None) -> dict:
    """Gate 3: the frozen rule on consecutive out-of-sample windows.

    Independent trials: on DEV+VAL, only after VAL passed. Spent trials: on DEV only, after
    gate 1. The first ``wf_train_days`` (365) are burn-in; then test windows of
    ``wf_test_days`` (180) follow each other. Between the burn-in and the first test window lies
    a purge of (longest holding time seen on DEV + 1 bar) and an embargo of the same horizon
    (amendment 1, item 6). Each window is an independent backtest (fresh capital, signals
    warmed up on everything before it, a trade still open at the window end closed there).
    Gate: at least 60 % of the windows with positive net R and a positive total (exness_base).
    The year concentration on DEV (best year / positive yearly net R, the gate-2 check) is
    always reported; it is BINDING here only for a spent trial (which has no VAL stage) and only
    when the pre-registration sets rules.spent_year_share_binding = true (default false: the
    protocol text ties that check to VAL).
    The rule is NOT re-fitted: a rule with fitted parts needs its own harness. The earlier
    results are checked like in every stage, the rule must still reproduce its DEV run and use
    the DEV engine configuration. Deterministic: a second call returns the stored result.
    """
    ws = _workspace(round_no, prereg_path, data_provider, results_dir, registry_path)
    trial = _trial(ws, trial_id)
    _strategy_trial(trial)
    done = _checked(ws, trial_id, "wf")
    if done is not None:
        return {**done, "stored": True}
    fn = _callable(ws, trial)
    fp = trial_fingerprint(trial, fn, ws.sha)
    dev = _require(ws, trial, "dev", "gate1", fp)
    independent = trial["val_status"] == "independent"
    if independent:
        _require(ws, trial, "val", "gate2", fp)
    _replay_check(ws, trial, fn, dev)
    split = "dev+val" if independent else "dev"
    ctx = ResearchContext(split, trial["timeframe"], trial, provider=ws.provider, _grant=None if split == "dev" else _GRANT)
    df = ctx.klines()
    strategy = _bound(ws, trial, fn, ctx)
    cfg = _cfg_for(ws, trial, strategy, df)
    _engine_unchanged(trial, dev, cfg, "the walk-forward")
    sig_full = strategy(df)
    a0, b0 = _window(df, ctx.eval_start, None)
    bar = pd.Timedelta(minutes=ctx.bar_minutes)
    horizon = int(dev["runs"]["exness_base"].get("max_bars_held") or 0)
    if cfg.time_stop_bars:
        horizon = max(horizon, int(cfg.time_stop_bars))
    purge, embargo = (horizon + 1) * bar, horizon * bar
    folds = _stats.walk_forward_splits(df.index[a0:b0], train=pd.Timedelta(days=int(ws.rules["wf_train_days"])),
                                       test=pd.Timedelta(days=int(ws.rules["wf_test_days"])), purge=purge,
                                       embargo=embargo, anchored=True)
    windows = []
    for f in folds:
        lo, hi = a0 + int(f.test[0]), a0 + int(f.test[-1]) + 1
        bars, sig = df.iloc[lo:hi], _slice_signals(sig_full, lo, hi)
        row = {"fold": f.fold, "test_start": bars.index[0], "test_end": bars.index[-1], "train_end": f.train_end}
        for preset in ADOPTION_PRESETS:
            m = _engine.run_backtest(bars, sig, cfg.with_costs(preset)).metrics
            row[preset] = {k: m.get(k) for k in ("n_trades", "net_r", "net_profit", "profit_factor")}
        windows.append(row)
    net = [float(w["exness_base"]["net_r"] or 0.0) for w in windows]
    share = float(np.mean([x > 0 for x in net])) if net else math.nan
    crit = [_criterion("positive_window_share", share, GATES[3]["min_positive_share"], ">=",
                       note=f"{sum(x > 0 for x in net)} of {len(net)} windows"),
            _criterion("total_net_r", float(sum(net)) if net else math.nan, 0.0, ">"),
            _criterion("year_share_r_pct", dev.get("year_share_r_pct"), GATES[2]["max_year_share_pct"], "<=",
                       applies=(not independent) and bool(ws.rules["spent_year_share_binding"]),
                       note="best DEV year / positive yearly net R (gate-2 check; binding here only for a spent "
                            "trial when rules.spent_year_share_binding is true)")]
    verdict = _verdict(3, crit)
    rec = _registry.log_trial(trial_id, {**trial["params"], "tf": trial["timeframe"]}, f"wf:{split}", "exness_base",
                              {"n_windows": len(net), "positive_share": share, "total_net_r": float(sum(net)) if net else None},
                              notes="walk-forward of the frozen rule (no re-fit)", path=ws.registry,
                              extra=_line_extra(ws, trial, "wf", gate=_gate_record({"gate3": verdict}, ("gate3",))))
    body = {"gate3": verdict, "split": split, "windows": windows, "registry_id": rec["id"],
            "purge_bars": horizon + 1, "embargo_bars": horizon, "train_days": int(ws.rules["wf_train_days"]),
            "test_days": int(ws.rules["wf_test_days"]), "engine": cfg.to_dict()}
    return _store(ws, trial, "wf", body, fp, _md_simple(trial, f"Walk-Forward على {split}", verdict))


# --------------------------------------------------------------------------- robustness (gates 4, 5)

def _known_pvalues(ws: _Workspace, trial: Mapping) -> list[float]:
    """Raw DEV p-values of the OTHER confirmatory trials of this file that share the trial's
    denominator and already have a sound DEV result (Holm treats the missing ones as larger)."""
    out = []
    for t in ws.doc["trials"]:
        if t["id"] == trial["id"] or t["tier"] != "confirmatory" or t.get("denominator") != trial.get("denominator"):
            continue
        try:
            d = _checked(ws, t["id"], "dev")
        except StageError:
            d = None
        p = ((d or {}).get("null") or {}).get("p_value")
        if p is not None:
            out.append(float(p))
    return out


def _regime_table(trades: pd.DataFrame, labels: pd.DataFrame) -> dict:
    out: dict = {}
    r = trades["r_multiple"].to_numpy(dtype="float64")
    for dim in ("trend", "vol"):
        for name in sorted(set(labels[dim])):
            x = r[(labels[dim] == name).to_numpy()]
            pos, neg = float(x[x > 0].sum()), float(-x[x < 0].sum())
            pf = pos / neg if neg > 0 else (math.inf if pos > 0 else math.nan)
            out[f"{dim}:{name}"] = {"n_trades": int(x.size), "net_r": float(x.sum()), "mean_r": float(x.mean()) if x.size else math.nan,
                                    "profit_factor_r": pf}
    return out


def robustness(trial_id: str, round_no: int = 1, *, prereg_path=None, data_provider=None, results_dir=None,
               registry_path=None) -> dict:
    """Gates 4 and 5, after walk-forward passed.

    Gate 4 (statistical robustness): the raw p-value is the DEV random-entry p-value stored by
    ``evaluate_dev`` (the larger of the net-R and the cost-matched p). It passes when the
    Holm-adjusted p is below 0.05, the family being the cumulative confirmatory count; OR when
    the Deflated Sharpe of the DEV daily returns exceeds 0.95 with trials = confirmatory +
    plateau. For a "forensics_486" trial the Holm family is that count plus the forensic grid,
    the Deflated Sharpe counts the grid as well and is REPORTED ONLY: Holm over the grid is the
    single route (the strict exception of amendment 1, item 2 would otherwise be optional).
    A net-long strategy must ALSO have beaten the matched-exposure buy and hold on DEV.
    Exploratory trials are computed and reported but can never pass gate 4 (only confirmatory
    trials lead to adoption). The registry-wide line count and the adjustment it would give are
    always printed next to the result.

    Gate 5 (market regimes): trades of DEV (plus VAL for independent trials) grouped by the
    ``features.basic_regime`` label of the last closed DAILY bar before the signal (volatility
    bounds fitted on DEV only). A bucket with >= 30 trades and a profit factor of net R below
    0.80 is a "catastrophic" regime (the harness's quantification; the protocol gives none).
    A trial may carry ``regime_restriction`` {"trend": [...], "vol": [...]} in its
    pre-registration: then only the listed buckets are judged.
    """
    ws = _workspace(round_no, prereg_path, data_provider, results_dir, registry_path)
    trial = _trial(ws, trial_id)
    _strategy_trial(trial)
    done = _checked(ws, trial_id, "robust")
    if done is not None:
        return {**done, "stored": True}
    fn = _callable(ws, trial)
    fp = trial_fingerprint(trial, fn, ws.sha)
    dev = _require(ws, trial, "dev", "gate1", fp)
    independent = trial["val_status"] == "independent"
    if independent:
        _require(ws, trial, "val", "gate2", fp)
    _require(ws, trial, "wf", "gate3", fp)
    _replay_check(ws, trial, fn, dev)
    fam = _family(ws, trial)
    alpha = GATES[4]["alpha"]

    # ---- gate 4
    nl = dev.get("null") or {}
    p_raw = nl.get("p_value")
    known = _known_pvalues(ws, trial) if trial.get("denominator") == "confirmatory" else []
    holm = float(_stats.holm_bonferroni([p_raw] + known, alpha=alpha, n_tests=max(fam["holm"], 1 + len(known)))["adjusted"][0]) \
        if p_raw is not None else math.nan
    n_reg = _registry.count_trials(ws.registry)
    sd = dev.get("sharpe_daily")
    dsr = None
    if sd:
        dsr = _stats.deflated_sharpe_ratio(n_trials=fam["dsr_trials"], sr=sd["sr"], n=sd["n"], skew=sd["skew"], kurt=sd["kurt"])
    bh = dev.get("buy_hold") or {}
    confirmatory = trial["tier"] == "confirmatory"
    dsr_open = fam["dsr_route"] == "open"
    holm_ok = bool(holm < alpha)
    dsr_ok = bool(dsr and dsr["dsr"] is not None and dsr["dsr"] > GATES[4]["dsr_min"])
    stat_ok = holm_ok or (dsr_open and dsr_ok)
    g4 = _verdict(4, [
        _criterion("confirmatory_tier", confirmatory, True, "is", note="only confirmatory trials can lead to adoption"),
        _criterion("holm_or_dsr", bool(stat_ok), True, "is",
                   note=f"Holm-adjusted p {holm:.6g} over {fam['holm']} tests ({fam['basis']}); "
                        f"DSR {('%.4f' % dsr['dsr']) if dsr else 'n/a'} over {fam['dsr_trials']} trials"
                        + ("" if dsr_open else " (reported only: for a forensics_486 trial Holm over the grid is the single route)")),
        _criterion("beats_matched_buy_hold", bh.get("outperforms"), True, "is", applies=bool(bh.get("applies")),
                   note="binding because the average exposure is net long"),
    ], holm_adjusted_p=holm, raw_p=p_raw, raw_p_at_floor=bool(nl.get("at_floor")), raw_p_net_r=nl.get("p_value_net_r"),
        raw_p_cost_matched=nl.get("p_value_cost_matched"), family=fam, other_p_values_used=len(known),
        deflated_sharpe=dsr, deflated_sharpe_route=fam["dsr_route"], registry_lines_total=n_reg,
        bonferroni_p_registry_wide=None if p_raw is None else min(1.0, p_raw * max(n_reg, 1)),
        null_model=nl.get("model"), mc_runs=nl.get("n_runs"))

    # ---- gate 5
    split = "dev+val" if independent else "dev"
    grant = None if split == "dev" else _GRANT
    ctx = ResearchContext(split, trial["timeframe"], trial, provider=ws.provider, _grant=grant)
    df = ctx.klines()
    strategy = _bound(ws, trial, fn, ctx)
    cfg = _cfg_for(ws, trial, strategy, df)
    _engine_unchanged(trial, dev, cfg, "the regime analysis")
    a, b = _window(df, ctx.eval_start, None)
    res = _engine.run_backtest(df.iloc[a:b], _slice_signals(strategy(df), a, b), cfg)
    daily = ctx.klines("1D")
    dev_end = ws.provider.bounds("dev")[1]
    bounds = _features.fit_vol_bounds(daily[daily.index < dev_end])
    lab = _features.basic_regime(daily, vol_bounds=bounds)
    trades = res.trades
    pos = _features.asof_positions(daily.index, 1440, pd.DatetimeIndex(trades["signal_time"]), ctx.bar_minutes) \
        if len(trades) else np.array([], dtype=int)
    take = np.clip(pos, 0, None)
    labels = pd.DataFrame({d: np.where(pos >= 0, lab[d].to_numpy(dtype=object)[take], "na") for d in ("trend", "vol")}) \
        if len(trades) else pd.DataFrame({"trend": [], "vol": []})
    table = _regime_table(trades, labels) if len(trades) else {}
    restrict = trial.get("regime_restriction") or {}
    g5c = GATES[5]
    bad = []
    for key, row in table.items():
        dim, name = key.split(":")
        row["judged"] = name != "na" and (not restrict or name in (restrict.get(dim) or []))
        row["catastrophic"] = bool(row["judged"] and row["n_trades"] >= g5c["min_trades"]
                                   and row["profit_factor_r"] == row["profit_factor_r"] and row["profit_factor_r"] < g5c["pf_floor"])
        if row["catastrophic"]:
            bad.append(key)
    g5 = _verdict(5, [_criterion("catastrophic_regimes", len(bad), 0, "<=", note=", ".join(bad))],
                  regimes=table, vol_bounds_dev=list(bounds), split=split, restriction=restrict or None,
                  definition=f"bucket with >= {g5c['min_trades']} trades and profit factor of net R < {g5c['pf_floor']}")
    rec = _registry.log_trial(trial_id, {**trial["params"], "tf": trial["timeframe"]}, f"regime:{split}", "exness_base",
                              {"n_trades": int(len(trades)), "catastrophic": bad}, notes="gate 4/5 robustness analysis",
                              path=ws.registry,
                              extra=_line_extra(ws, trial, "robust",
                                                gate=_gate_record({"gate4": g4, "gate5": g5}, ("gate4", "gate5"))))
    body = {"gate4": g4, "gate5": g5, "registry_id": rec["id"]}
    extra_md = [] if dsr_open else ["هذه فرضية وُلدت من شبكة التشخيص. طريقها الوحيد في البوابة 4 هو p بعد تصحيح Holm على الشبكة كلها. "
                                    "قيمة Deflated Sharpe معروضة للمعلومة فقط.", ""]
    md = "\n".join(_md_head(trial, "المتانة الإحصائية وظروف السوق", g4) + [_md_verdict(g4), "",
                   f"عدد سطور سجل التجارب الكلي: {n_reg}. عائلة Holm: {fam['holm']} ({fam['basis']}).", ""] + extra_md +
                   [f"**البوابة 5: {'ناجحة' if g5['passed'] else 'راسبة'}**", "", _md_verdict(g5), ""])
    return _store(ws, trial, "robust", body, fp, md)


# --------------------------------------------------------------------------- HOLDOUT

def evaluate_holdout(trial_id: str, purpose: str, round_no: int = 1, *, prereg_path=None, data_provider=None,
                     results_dir=None, registry_path=None) -> dict:
    """Gate 6: ONE evaluation on the sealed HOLDOUT, for the final judge only.

    Refuses unless the trial is ``holdout_eligible`` and confirmatory, gates 1-5 passed with the
    same code + params fingerprint (gate 2 is not required for a "spent" trial: its VAL does
    not exist as evidence), every earlier result agrees with its registry line, the rule still
    reproduces its DEV run, and ``purpose`` is a non-empty text. The bars are loaded through
    the provider with ``split="holdout", purpose=...`` (``data.load_klines`` logs it in
    research/holdout_access.log). A second call returns the stored result. When the result file
    is gone but the registry, a ``.started`` marker or the access log shows an earlier gate-6
    evaluation of the trial, the call is refused: the HOLDOUT is looked at once. There is
    deliberately no CLI command for this stage.
    Gate: net PF >= 1.0 and positive net profit under exness_base.
    """
    ws = _workspace(round_no, prereg_path, data_provider, results_dir, registry_path)
    trial = _trial(ws, trial_id)
    _strategy_trial(trial)
    if not isinstance(purpose, str) or not purpose.strip():
        raise PermissionError("evaluate_holdout needs a non-empty purpose (it is written to the access log)")
    done = _single_shot(ws, trial_id, "holdout")
    if done is not None:
        return done
    if not trial.get("holdout_eligible"):
        raise StageError(f"trial {trial_id} is not holdout_eligible in the pre-registration")
    fn = _callable(ws, trial)
    fp = trial_fingerprint(trial, fn, ws.sha)
    dev = _require(ws, trial, "dev", "gate1", fp)
    if trial["val_status"] == "independent":
        _require(ws, trial, "val", "gate2", fp)
    _require(ws, trial, "wf", "gate3", fp)
    rob = _require(ws, trial, "robust", "gate4", fp)
    if not (rob.get("gate5") or {}).get("passed"):
        raise StageError(f"trial {trial_id}: gate 5 did not pass; the HOLDOUT stays sealed")
    _replay_check(ws, trial, fn, dev)
    _write_text(ws.file(trial_id, "holdout", "started"), _now())
    _, cfg, bars, _, results = _windowed_runs(ws, trial, fn, "holdout", purpose=f"{_holdout_tag(ws, trial_id)} {purpose}",
                                              dev=dev)
    runs = {k: _run_summary(v) for k, v in results.items()}
    base = runs["exness_base"]
    verdict = _verdict(6, [_criterion("profit_factor", base.get("profit_factor"), GATES[6]["pf_min"], ">="),
                           _criterion("net_profit", base.get("net_profit"), 0.0, ">")])
    rid = _log_single_shot(ws, trial, "holdout", results, _gate_record({"gate6": verdict}, ("gate6",)),
                           f"single-shot HOLDOUT evaluation: {purpose}")
    body = {"runs": runs, "gate6": verdict, "registry_primary": rid, "purpose": purpose, "engine": cfg.to_dict(),
            "data": {"n_bars": int(len(bars)), "start": bars.index[0], "end": bars.index[-1]}}
    doc = _store(ws, trial, "holdout", body, fp, _md_simple(trial, "تقييم HOLDOUT (مرة واحدة)", verdict))
    ws.file(trial_id, "holdout", "started").unlink(missing_ok=True)
    return doc


# =========================================================================== diagnostics

def event_study(bars: pd.DataFrame, events, *, horizons=(4, 12, 24), cost_bps: float = 0.0) -> pd.DataFrame:
    """Forward returns after events, with the execution timing of the protocol.

    bars     closed bars (UTC open-time index).
    events   decision bars: a DatetimeIndex, or a frame indexed by (or with a column ``time``
             holding) the OPEN time of the bar whose close triggers the event, with an optional
             ``side`` column (+1 / -1 or "long" / "short"; default +1).
    For horizon h the position is opened at the OPEN of the next bar and closed at the open h
    bars later: ``fwd_<h>`` = side * (open[i+1+h] / open[i+1] - 1) - cost_bps / 1e4.
    NaN when the window runs past the data or crosses a hole in the bars (the h bars are not h
    bar lengths apart). Events on bars that do not exist are dropped (``attrs["dropped"]``).
    Returns a frame indexed by the event bar with ``side`` and the ``fwd_<h>`` columns.
    """
    if isinstance(events, pd.DatetimeIndex):
        ev = pd.DataFrame(index=events)
    else:
        ev = events.set_index("time") if "time" in getattr(events, "columns", []) else events.copy()
    side = ev["side"] if "side" in ev.columns else pd.Series(1.0, index=ev.index)
    side = side.replace({"long": 1.0, "short": -1.0}).astype("float64")
    pos = bars.index.get_indexer(pd.DatetimeIndex(ev.index))
    keep = pos >= 0
    pos, side_v = pos[keep], side.to_numpy()[keep]
    o = bars["open"].to_numpy(dtype="float64")
    t = bars.index.asi8
    n = len(bars)
    step = int(np.diff(t).min()) if n > 1 else 0
    out = pd.DataFrame({"side": side_v}, index=pd.DatetimeIndex(ev.index)[keep].rename("time"))
    for h in horizons:
        e, x = pos + 1, pos + 1 + int(h)
        ok = x < n
        xe, ee = np.clip(x, 0, n - 1), np.clip(e, 0, n - 1)
        ok &= (t[xe] - t[np.clip(pos, 0, n - 1)]) == (int(h) + 1) * step
        with np.errstate(invalid="ignore"):
            out[f"fwd_{int(h)}"] = np.where(ok, side_v * (o[xe] / o[ee] - 1.0) - cost_bps * 1e-4, np.nan)
    out.attrs["dropped"] = int((~keep).sum())
    return out


def matched_placebo(bars: pd.DataFrame, event_times, *, n_per_event: int = 1, exclude_bars: int = 24,
                    tail_bars: int = 0, vol_bounds: tuple[float, float] | None = None, seed: int = 0) -> pd.DataFrame:
    """Random control bars matched to real events on hour of day, volatility regime and trend
    state.

    For each real event a control bar is drawn without replacement from the bars that share its
    stratum = (UTC hour of the bar open, ``features.basic_regime`` volatility tercile, trend
    label), are at least ``exclude_bars`` bars away from every real event, and leave
    ``tail_bars`` bars after them (room for the forward window). The regime is computed on
    ``bars`` themselves and is causal; ``vol_bounds`` should be the DEV tercile bounds (default:
    fitted on ``bars``, which is right only when ``bars`` ARE the DEV bars).
    Returns a frame indexed by the control bar with ``matched_event``, ``hour``, ``vol``,
    ``trend``; ``attrs["unmatched"]`` counts events whose stratum had no free bar left.
    A control for a price ZONE (a level at the same distance from price, of the same size) is
    hypothesis-specific: build it in the family module and use this only for the timing part.
    """
    idx = bars.index
    ev_pos = idx.get_indexer(pd.DatetimeIndex(event_times))
    ev_pos = ev_pos[ev_pos >= 0]
    reg = _features.basic_regime(bars, vol_bounds=vol_bounds or _features.fit_vol_bounds(bars))
    hour = idx.hour.to_numpy()
    key = pd.Series(list(zip(hour, reg["vol"].to_numpy(), reg["trend"].to_numpy())), index=np.arange(len(idx)))
    blocked = np.zeros(len(idx) + 1)
    np.add.at(blocked, np.clip(ev_pos - exclude_bars, 0, len(idx)), 1.0)
    np.add.at(blocked, np.clip(ev_pos + exclude_bars + 1, 0, len(idx)), -1.0)
    free = np.cumsum(blocked)[:len(idx)] == 0
    if tail_bars:
        free[max(len(idx) - int(tail_bars), 0):] = False
    free &= (reg["vol"].to_numpy() != "na") & (reg["trend"].to_numpy() != "na")
    rng = np.random.default_rng(seed)
    pools = {k: rng.permutation(v.to_numpy()).tolist() for k, v in pd.Series(np.flatnonzero(free)).groupby(key[free].to_numpy())}
    rows, unmatched = [], 0
    for p in ev_pos:
        pool = pools.get(key[p], [])
        for _ in range(int(n_per_event)):
            if not pool:
                unmatched += 1
                break
            c = pool.pop()
            rows.append((idx[c], idx[p], int(hour[c]), reg["vol"].iat[c], reg["trend"].iat[c]))
    out = pd.DataFrame(rows, columns=["time", "matched_event", "hour", "vol", "trend"]).set_index("time").sort_index()
    out.attrs["unmatched"] = unmatched
    return out


def placebo_test(real, placebo, *, n_boot: int = 10_000, n_perm: int = 10_000, ci: float = 0.95, seed: int = 0) -> dict:
    """Real minus placebo: difference of means with a bootstrap CI and a permutation p-value.

    ``real`` / ``placebo`` are outcome values in TIME ORDER (NaN dropped). The CI resamples each
    group with a stationary block bootstrap (mean block n^(1/3): events cluster in time) and
    takes percentiles of the difference of the two bootstrap means. The permutation test
    shuffles the group labels (it assumes exchangeable observations: with strongly clustered
    events read the CI first). Returns {n_real, n_placebo, mean_real, mean_placebo, diff,
    ci_low, ci_high, ci_excludes_zero, p_two_sided, n_exceed_two_sided, at_floor (no permutation
    reached the observed difference: the p-value is a bound, not a measurement),
    p_real_greater, n_boot, n_perm}.
    """
    a = np.asarray(real, dtype="float64")
    b = np.asarray(placebo, dtype="float64")
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    out = {"n_real": int(a.size), "n_placebo": int(b.size), "n_boot": int(n_boot), "n_perm": int(n_perm)}
    if a.size < 2 or b.size < 2:
        return {**out, "mean_real": math.nan, "mean_placebo": math.nan, "diff": math.nan, "ci_low": math.nan,
                "ci_high": math.nan, "ci_excludes_zero": False, "p_two_sided": math.nan, "n_exceed_two_sided": 0,
                "at_floor": False, "p_real_greater": math.nan}
    rng = np.random.default_rng(seed)
    diff = float(a.mean() - b.mean())

    def boot_means(x):
        means = np.empty(n_boot)
        chunk = max(1, 2_000_000 // x.size)
        for lo in range(0, n_boot, chunk):
            m = min(chunk, n_boot - lo)
            means[lo:lo + m] = x[_stats.stationary_bootstrap_indices(x.size, m, max(1.0, round(x.size ** (1 / 3))), rng)].mean(axis=1)
        return means
    d = boot_means(a) - boot_means(b)
    alpha = (1.0 - ci) / 2.0
    lo_q, hi_q = (float(v) for v in np.quantile(d, [alpha, 1.0 - alpha]))
    pooled = np.concatenate([a, b])
    perm = np.empty(n_perm)
    chunk = max(1, 4_000_000 // pooled.size)
    for lo in range(0, n_perm, chunk):
        m = min(chunk, n_perm - lo)
        sh = rng.permuted(np.tile(pooled, (m, 1)), axis=1)
        perm[lo:lo + m] = sh[:, :a.size].mean(axis=1) - sh[:, a.size:].mean(axis=1)
    n_two = int(np.sum(np.abs(perm) >= abs(diff)))
    return {**out, "mean_real": float(a.mean()), "mean_placebo": float(b.mean()), "diff": diff,
            "ci_low": lo_q, "ci_high": hi_q, "ci_excludes_zero": bool(lo_q > 0 or hi_q < 0),
            "p_two_sided": float((1 + n_two) / (n_perm + 1)), "n_exceed_two_sided": n_two, "at_floor": n_two == 0,
            "p_real_greater": float((1 + np.sum(perm >= diff)) / (n_perm + 1))}


def parent_trade_events(ctx: ResearchContext, fn: Callable, params: Mapping | None = None, *, sides: str = "long_short",
                        engine: Mapping | None = None, costs: str = "exness_base",
                        rules: Mapping | None = None) -> pd.DataFrame:
    """Trades of a parent strategy as the events frame of a "stratified" trial.

    Runs ``fn(df, ctx, **params)`` through the engine the way ``evaluate_dev`` does (signals on
    the whole span of ``ctx``, backtest on its judged window, ``research_config(costs,
    sides=sides, engine=engine)`` plus the ``engine`` extras the function returns) and gives one
    row per trade, indexed by the trade's SIGNAL bar (index name "time"), with
    ``side`` (+1 / -1), ``r_multiple`` (net R), ``complete``, ``pending``, ``entry_time``,
    ``exit_time``, ``exit_reason``, ``bars_held``, ``stop_dist``.

    A row whose outcome is not known yet has ``r_multiple`` = NaN and ``complete`` = False:
      * a trade still open when the data ends, and
      * a signal on the LAST bar, whose entry bar does not exist yet (``pending`` = True).
    Both must be reported: ``evaluate_diagnostic`` cuts the data right after sampled events and
    requires every event whose decision bar had closed to be there. (The pending row is found by
    letting the engine see one flat extra bar after the data; no price of that bar is used.)

    The caller adds ``is_placebo`` = the stratum flag, computed only from what was known at the
    close of the signal bar, and returns ``{"events": frame, "outcomes": ["r_multiple"]}``.
    """
    cols = ["side", "r_multiple", "complete", "pending", "entry_time", "exit_time", "exit_reason", "bars_held", "stop_dist"]
    df = ctx.klines()
    strategy = BoundStrategy(fn, ctx, dict(params or {}), name=getattr(fn, "__name__", "parent"))
    sig_full = strategy(df)
    cfg = research_config(costs, sides=sides, engine={**dict(engine or {}), **(strategy.extras.get("engine") or {})},
                          rules=rules)
    a, b = _window(df, ctx.eval_start, ctx.eval_end)
    empty = pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], tz="UTC", name="time"))
    if b - a < 1:
        return empty
    bars, sig = df.iloc[a:b], _slice_signals(sig_full, a, b)
    n = len(bars)
    ghost = bars.iloc[[-1]].copy()
    ghost.index = bars.index[-1:] + pd.Timedelta(minutes=ctx.bar_minutes)
    last_close = float(bars["close"].iloc[-1])
    for c in ghost.columns:
        ghost[c] = last_close if c in ("open", "high", "low", "close") else 0.0
    ghost = ghost.astype(bars.dtypes.to_dict(), errors="ignore")

    def one_more(x):
        if x is None:
            return None
        x = np.asarray(x)
        return np.concatenate([x, np.full(1, np.nan) if x.dtype.kind == "f" else np.zeros(1, dtype=x.dtype)])
    sig2 = _engine.Signals(**{f.name: one_more(getattr(sig, f.name)) for f in fields(_engine.Signals)})
    t = _engine.run_backtest(pd.concat([bars, ghost]), sig2, cfg).trades
    if not len(t):
        return empty
    pending = t["entry_idx"].to_numpy() >= n
    complete = (t["exit_idx"].to_numpy() < n) & (t["exit_reason"].to_numpy() != "end") & ~pending
    side = t["side"].to_numpy()
    side = np.where(side == "long", 1.0, -1.0) if side.dtype.kind in "OUS" else np.sign(side.astype("float64"))
    out = pd.DataFrame({
        "side": side, "r_multiple": np.where(complete, t["r_multiple"].to_numpy(dtype="float64"), np.nan),
        "complete": complete, "pending": pending,
        "entry_time": t["entry_time"].where(~pending).to_numpy(), "exit_time": t["exit_time"].where(complete).to_numpy(),
        "exit_reason": np.where(complete, t["exit_reason"].to_numpy(dtype=object), None),
        "bars_held": np.where(complete, t["bars_held"].to_numpy(dtype="float64"), np.nan),
        "stop_dist": t["stop_dist"].to_numpy(dtype="float64"),
    }, index=pd.DatetimeIndex(t["signal_time"]).rename("time"))
    return out[cols]


def _events_of(out, trial_id: str) -> tuple[pd.DataFrame, list[str], str]:
    if not isinstance(out, Mapping) or not isinstance(out.get("events"), pd.DataFrame):
        raise HarnessError(f"trial {trial_id}: a diagnostic function must return a dict with an 'events' DataFrame")
    ev = out["events"]
    ev = ev.set_index("time") if "time" in ev.columns else ev
    if "is_placebo" not in ev.columns:
        raise HarnessError(f"trial {trial_id}: the events frame needs a boolean 'is_placebo' column "
                           "(False = real event / stratum under test, True = matched control)")
    outcomes = list(out.get("outcomes") or [c for c in ev.columns if c.startswith("fwd_") or c == "r_multiple"])
    if not outcomes:
        raise HarnessError(f"trial {trial_id}: no outcome columns (fwd_<h> or r_multiple, or name them in 'outcomes')")
    primary = out.get("primary") or outcomes[0]
    if primary not in outcomes:
        raise HarnessError(f"trial {trial_id}: primary outcome {primary!r} is not among the outcomes")
    return ev.sort_index(), outcomes, primary


def _event_keys(ev: pd.DataFrame, upto, every_row: bool) -> list:
    f = ev[ev.index <= upto]
    if not every_row:
        f = f[~f["is_placebo"].astype(bool)]
    side = f["side"].astype("float64").round(9).tolist() if "side" in f.columns else [0.0] * len(f)
    return sorted(zip(f.index.as_unit("ns").asi8.tolist(), side, f["is_placebo"].astype(bool).tolist()))


def _events_causal(fn: Callable, ctx: ResearchContext, trial: Mapping, ev: pd.DataFrame, *, n_event_cuts: int,
                   n_random_cuts: int, seed: int) -> dict:
    """Look-ahead gate of an event definition: re-run the function on truncated contexts.

    For a cut c the function only sees what was known at c; every event whose decision bar had
    closed by c must be reported exactly as in the full run (same bar, same side). Cuts are
    placed right after a random sample of real events (this catches a definition that needs the
    future to CREATE the event) and at random instants (this catches one that needs it to
    SUPPRESS an event). For a "diagnostic" trial only the real events are compared (the placebo
    draw may depend on the sample); for a "stratified" trial every row and its stratum flag.
    The cuts lie in the judged part of the sample: after the first fifth of the bars and not
    before the context's ``eval_start`` (the trial's ``effective_dev_start``; earlier events are
    not judged). A function that RAISES on a truncated context is not verified: ``passed`` is
    False and ``crashed`` True, so that a crash is never reported as a detected leak (nor as a
    pass). A sampled check: a pass is strong evidence, not proof.
    """
    idx = ctx.klines().index
    bar = pd.Timedelta(minutes=ctx.bar_minutes)
    rng = np.random.default_rng(seed)
    lo = len(idx) // 5                                            # leave the function some history
    if getattr(ctx, "eval_start", None) is not None:
        lo = max(lo, int(idx.searchsorted(ctx.eval_start, side="left")))
    lo = max(min(lo, len(idx) - 2), 0)
    first = idx[lo]
    every_row = trial["kind"] == "stratified"
    # a stratified trial is cut after rows of BOTH strata: a flag that needs the next bar is NaN at
    # the cut and silently falls into one stratum, so cuts after that stratum alone would not see it
    real_t = ev.index if every_row else ev.index[~ev["is_placebo"].astype(bool).to_numpy()]
    real_t = real_t[(real_t >= first) & (real_t < idx[-1])].unique()
    if len(real_t) > n_event_cuts:
        real_t = real_t[np.sort(rng.choice(len(real_t), size=n_event_cuts, replace=False))]
    random_t = idx[np.sort(rng.integers(lo, len(idx) - 1, size=n_random_cuts))] if n_random_cuts else idx[:0]
    out = {"passed": True, "crashed": False, "event_cuts": int(len(real_t)), "random_cuts": int(len(random_t)),
           "first_cut": first, "first_difference": None}
    for layer, times in (("event", real_t), ("random", random_t)):
        for t in times:
            cut = t + bar                                       # the bar opened at t has just closed
            try:
                part, _, _ = _events_of(fn(ctx.truncated(cut), **trial["params"]), trial["id"])
            except HarnessError:
                raise
            except Exception as exc:                              # noqa: BLE001 - reported, not hidden
                out.update(passed=False, crashed=True, first_difference={
                    "cut": cut, "layer": layer, "crashed": True,
                    "reason": "the function RAISED on the truncated context (a crash, not a detected leak; it must return NaN / "
                              f"no event while its inputs do not exist yet): {type(exc).__name__}: {exc}"})
                return out
            if _event_keys(part, t, every_row) != _event_keys(ev, t, every_row):
                out.update(passed=False, first_difference={"cut": cut, "layer": layer, "crashed": False,
                                                           "reason": "the events known at the cut differ from the full run"})
                return out
    return out


def evaluate_diagnostic(trial_id: str, round_no: int = 1, *, prereg_path=None, data_provider=None, results_dir=None,
                        registry_path=None) -> dict:
    """Evaluate a pre-registered trial of kind "diagnostic" or "stratified" on DEV.

    Contract: ``fn(ctx, **params)`` returns a dict with
      ``events``    DataFrame indexed by (or with a column ``time`` =) the open time of the
                    decision bar, with ``is_placebo`` (False = real event, or the stratum under
                    test; True = matched placebo, or the comparison group), optionally ``side``,
                    and one outcome column per pre-specified horizon named ``fwd_<h>`` (signed
                    so that positive = favourable; ``event_study`` builds them) and/or
                    ``r_multiple`` for a stratified analysis of another strategy's trades;
      ``outcomes``  optional list of outcome column names (default: all fwd_* and r_multiple);
      ``primary``   optional name of THE outcome the verdict is read from (default: the first).
    Events whose forward window is incomplete MUST stay in the frame with NaN outcomes (as
    ``event_study`` returns them): the harness re-runs the function on truncated contexts
    (``diag_event_cuts`` cuts right after sampled real events + ``diag_random_cuts`` random
    ones, all from ``effective_dev_start`` on) and requires every event whose decision bar had
    closed by the cut to be reported identically (same bar, same side; for "stratified" also
    the same stratum, and the cuts are placed after rows of both strata). A stratified function
    should build its rows with ``parent_trade_events`` (rows indexed by the parent's SIGNAL bar,
    open and pending trades included) and compute the stratum from what was known at that bar's
    close. An event definition that looks ahead, or a threshold fitted on the whole sample
    inside the function, is rejected: pre-register fitted numbers as params. A function that
    raises on a truncated context is rejected as "not verified" (``causality.crashed``), which
    is reported as a crash, not as a leak. Then, per outcome: real-minus-placebo difference,
    stationary-bootstrap 95 % CI, permutation p with max(40,000, 20 x family / 0.05) shuffles,
    on the events from ``effective_dev_start`` on. Verdict on the primary outcome: "differs from
    placebo" only if the CI excludes zero AND the two-sided p multiplied by the trial's family
    size (Bonferroni, the first Holm step) is below 0.05. One registry line (kind "primary",
    with the verdict). Writes ``<trial>.diag.json`` / ``.md``; a second call returns the stored
    result.
    """
    ws = _workspace(round_no, prereg_path, data_provider, results_dir, registry_path)
    trial = _trial(ws, trial_id)
    if trial["kind"] not in ("diagnostic", "stratified"):
        raise StageError(f"trial {trial_id} is of kind {trial['kind']!r}: use evaluate_dev")
    done = _checked(ws, trial_id, "diag")
    if done is not None:
        return {**done, "stored": True}
    fn = _callable(ws, trial)
    fp = trial_fingerprint(trial, fn, ws.sha)
    ctx = ResearchContext("dev", trial["timeframe"], trial, provider=ws.provider)
    t0 = time.perf_counter()
    ev, outcomes, primary = _events_of(fn(ctx, **trial["params"]), trial_id)
    causal = _events_causal(fn, ctx, trial, ev, n_event_cuts=int(ws.rules["diag_event_cuts"]),
                            n_random_cuts=int(ws.rules["diag_random_cuts"]), seed=int(ws.rules["seed"]))
    fam = _family(ws, trial)
    n_perm = max(int(ws.rules["mc_runs"]), required_mc_runs(fam["holm"]))      # same precision rule as the null
    judged = ev[ev.index >= ctx.eval_start]                                    # effective_dev_start
    real = judged[~judged["is_placebo"].astype(bool)]
    tests = {}
    if causal["passed"]:
        pl = judged[judged["is_placebo"].astype(bool)]
        for c in outcomes:
            tests[c] = placebo_test(real[c].to_numpy(), pl[c].to_numpy(), n_boot=int(ws.rules["bootstrap_runs"]),
                                    n_perm=n_perm, seed=int(ws.rules["seed"]))
    prim = tests.get(primary, {})
    p2 = prim.get("p_two_sided")
    holm = min(1.0, p2 * fam["holm"]) if p2 is not None and p2 == p2 else math.nan
    verdict = _verdict("diagnostic", [
        _criterion("events_causal", causal["passed"], True, "is",
                   note="not verified: the function raised on a truncated context (a crash, not a detected leak)"
                   if causal.get("crashed") else ""),
        _criterion("ci_excludes_zero", prim.get("ci_excludes_zero"), True, "is", applies=causal["passed"]),
        _criterion("holm_adjusted_p", holm, GATES[4]["alpha"], "<", applies=causal["passed"],
                   note=f"two-sided permutation p x {fam['holm']} ({fam['basis']})"),
    ], primary=primary, differs_from_placebo=None, tier=trial["tier"])
    verdict["differs_from_placebo"] = bool(verdict["passed"])
    rec = _registry.log_trial(trial_id, {**trial["params"], "tf": trial["timeframe"]}, "dev", "none (gross outcomes)",
                              {"n_real": prim.get("n_real"), "n_placebo": prim.get("n_placebo"), "diff": prim.get("diff"),
                               "ci_low": prim.get("ci_low"), "ci_high": prim.get("ci_high"), "p_two_sided": p2},
                              notes=f"{trial['kind']} trial, primary outcome {primary}", path=ws.registry,
                              extra=_line_extra(ws, trial, "primary", trial_kind=trial["kind"],
                                                gate=_gate_record({"verdict": verdict}, ("verdict",))))
    body = {"verdict": verdict, "tests": tests, "primary": primary, "outcomes": outcomes, "causality": causal,
            "family": fam, "n_events_real": int(len(real)), "n_events_placebo": int(len(ev) - len(real)),
            "registry_primary": rec["id"], "timings_s": {"total": time.perf_counter() - t0}}
    lines = [f"# {trial_id} — تحليل تشخيصي على DEV", "", trial.get("title_ar", ""), "",
             f"**الحكم: {'يختلف عن الضابط' if verdict['passed'] else 'لا فرق مثبت عن الضابط'}** (المخرج الأساسي: `{primary}`)", "",
             "> مقارنة عوائد إجمالية بين أحداث حقيقية وأحداث ضابطة. ليست اختبار ربحية.", "",
             "| المخرج | الحقيقي | الضابط | الفرق | فاصل الثقة 95% | p (جهتان) |", "|---|---|---|---|---|---|"]
    for c, st in tests.items():
        lines.append(f"| {c} | {_f(st['mean_real'], 5)} ({st['n_real']}) | {_f(st['mean_placebo'], 5)} ({st['n_placebo']}) | "
                     f"{_f(st['diff'], 5)} | {_f(st['ci_low'], 5)} .. {_f(st['ci_high'], 5)} | {_f(st['p_two_sided'], 4)} |")
    if causal.get("crashed"):
        lines += ["", "تعذّر التحقق: الدالة تعطّلت حين قُطعت البيانات. هذا عطل في الكود وليس دليلًا على النظر إلى المستقبل. "
                      "لا يُقبل التحليل قبل إصلاحه."]
    elif not causal["passed"]:
        lines += ["", "رُفض التحليل: تعريف الحدث يتغير حين يُقطع المستقبل (تسرب)."]
    return _store(ws, trial, "diag", body, fp, "\n".join(lines))


# =========================================================================== summary

def _file_problems(path: Path, trial_id: str, stage: str, prereg_sha: str | None, registry_path) -> tuple[dict | None, list[str]]:
    """(document, problems) of one result file, by the checks of the stage functions: readable,
    sealed, of this trial and stage, (given the hash) computed under this pre-registration,
    verdict derived again from the stored numbers, (given the registry) agreeing with its line."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, [f"unreadable: {exc}"]
    if not isinstance(doc, dict):
        return None, ["not a JSON object"]
    bad = []
    if not _sealed_ok(doc):
        bad.append("does not match its content hash (edited)")
    if doc.get("trial_id") != trial_id or doc.get("stage") != stage:
        bad.append("holds the result of another trial or stage")
    if prereg_sha is not None and doc.get("prereg_sha256") != prereg_sha:
        bad.append("was computed under another pre-registration hash")
    if not bad:
        bad += _verdict_problems(doc)
        if registry_path is not None:
            bad += _witness_problems(registry_path, doc)
    return doc, bad


def stage_reached(trial_id: str, results_dir, prereg_sha256: str | None = None, registry_path=None) -> dict:
    """Which result files exist for a trial and what they say (no lock check: read-only).

    ``{"stage": last stage with a file, "<stage>": document, ...}``. Every file goes through the
    checks of the stage functions (content hash, trial id and stage, verdict derived again; the
    pre-registration hash and the registry line when ``prereg_sha256`` / ``registry_path`` are
    given). A file that fails is NOT returned as a result: its entry is
    ``{"broken": True, "problems": [...]}`` and the stage is listed in ``out["broken"]``.
    """
    out: dict = {"stage": "none"}
    for stage in _STAGES + ("diag",):
        path = Path(results_dir) / f"{trial_id}.{stage}.json"
        if not path.exists():
            continue
        doc, bad = _file_problems(path, trial_id, stage, prereg_sha256, registry_path)
        out["stage"] = stage
        if bad:
            out[stage] = {"broken": True, "problems": bad}
            out.setdefault("broken", []).append(stage)
        else:
            out[stage] = doc
    return out


def summary_table(round_no: int = 1, *, prereg_path=None, results_dir=None, registry_path=None) -> pd.DataFrame:
    """One row per pre-registered trial: stage reached and the verdict of every gate.

    Columns: id, family, tier, kind, timeframe, stage, g1..g6 (True / False / None = not
    evaluated OR the result file is broken), small_sample, n_trades_dev, pf_dev, p_raw_dev
    (None when it sits at the Monte Carlo floor: then p_at_floor is True), holm_p, diagnostic
    (True / False / None), broken (None, or the stages whose result file failed the checks of
    ``stage_reached``: such a file contributes no verdict and no number to the table).
    Read-only; needs the pre-registration file but not its lock. The real round is checked
    against research/trials.jsonl; with a path override pass ``registry_path`` for that check.
    """
    doc = load_prereg(round_no, prereg_path)
    sha = prereg_sha256(round_no, prereg_path)
    results = Path(results_dir) if results_dir is not None else ROOT / "research" / f"round{int(round_no)}" / "results"
    registry = registry_path if registry_path is not None else (_canonical_registry() if prereg_path is None else None)
    rows = []
    for t in doc["trials"]:
        st = stage_reached(t["id"], results, sha, registry)

        def sound(stage):
            d = st.get(stage)
            return None if d is None or d.get("broken") else d

        def gate(stage, key):
            d = sound(stage)
            return None if d is None or key not in d else bool(d[key].get("passed"))
        dev = sound("dev") or {}
        base = (dev.get("runs") or {}).get("exness_base") or {}
        rows.append({
            "id": t["id"], "family": t["family"], "tier": t["tier"], "kind": t["kind"], "timeframe": t["timeframe"],
            "stage": st["stage"], "g1": gate("dev", "gate1"), "g2": gate("val", "gate2"), "g3": gate("wf", "gate3"),
            "g4": gate("robust", "gate4"), "g5": gate("robust", "gate5"), "g6": gate("holdout", "gate6"),
            "small_sample": (dev.get("gate1") or {}).get("small_sample"),
            "n_trades_dev": base.get("n_trades"), "pf_dev": base.get("profit_factor"),
            "p_raw_dev": (dev.get("null") or {}).get("p_value_published"),
            "p_at_floor": (dev.get("null") or {}).get("at_floor"),
            "holm_p": ((sound("robust") or {}).get("gate4") or {}).get("holm_adjusted_p"),
            "diagnostic": gate("diag", "verdict"),
            "broken": ", ".join(st["broken"]) if st.get("broken") else None,
        })
    return pd.DataFrame(rows)


def summary_markdown(round_no: int = 1, *, prereg_path=None, results_dir=None, registry_path=None) -> str:
    """Arabic markdown of ``summary_table`` (no profit claims: verdicts only). A broken or
    edited result file is shown as such, never as a verdict."""
    df = summary_table(round_no, prereg_path=prereg_path, results_dir=results_dir, registry_path=registry_path)
    mark = {True: "ناجحة", False: "راسبة", None: "-"}
    lines = [f"# ملخص جولة البحث {round_no}", "", _DISCLAIMER, "",
             "| التجربة | العائلة | الفئة | الإطار | آخر مرحلة | ب1 | ب2 | ب3 | ب4 | ب5 | ب6 | صفقات DEV | PF في DEV | p خام | p بعد Holm |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    n_broken = 0
    for r in df.to_dict("records"):
        g = [mark[None if v is None or (isinstance(v, float) and math.isnan(v)) else bool(v)]
             for v in (r["g1"], r["g2"], r["g3"], r["g4"], r["g5"], r["g6"])]
        if r["kind"] != "strategy":
            g[0] = {True: "يختلف عن الضابط", False: "لا فرق", None: "-"}[None if r["diagnostic"] is None or r["diagnostic"] != r["diagnostic"] else bool(r["diagnostic"])]
        small = " (عينة صغيرة)" if r["small_sample"] is True else ""
        broken = r["broken"] if isinstance(r["broken"], str) and r["broken"] else ""
        if broken:
            n_broken += 1
            small += f" (ملف نتيجة تالف أو معدَّل: {broken})"
        n = r["n_trades_dev"]
        n = None if n is None or n != n else int(n)
        p_raw = "عند أرضية الدقة (لا تُنشر)" if r["p_at_floor"] is True else _f(r["p_raw_dev"], 5)
        lines.append(f"| {r['id']} | {r['family']} | {r['tier']} | {r['timeframe']} | {r['stage']}{small} | " + " | ".join(g) +
                     f" | {_f(n)} | {_f(r['pf_dev'], 3)} | {p_raw} | {_f(r['holm_p'], 6)} |")
    passed = int((df["g1"] == True).sum()) if len(df) else 0      # noqa: E712
    lines += ["", f"تجارب اجتازت البوابة 1: {passed} من {len(df)}. اجتياز بوابة ليس اعتمادًا: الاعتماد يتطلب البوابات السبع كلها.", ""]
    if n_broken:
        lines += [f"تنبيه: {n_broken} تجربة لها ملف نتيجة لا يطابق بصمته أو سطره في سجل التجارب. لا يُعرض لها حكم من ذلك الملف.", ""]
    return "\n".join(lines)


# =========================================================================== self-check of the machinery

# docs/FORENSICS.md: Pine mode 5 on 1h DEV under pine_port.engine_config("research") (tables of
# sections "DEV" and "بروتوكول 1h، DEV"). Used ONLY to check that this harness reproduces them.
SELFCHECK_REFERENCE = {
    "n_trades": 1009, "profit_factor_exness_base": 1.039, "profit_factor_tv_phase2": 1.042,
    "net_profit_zero": 13008.0, "net_profit_tv_phase2": 3951.0, "net_profit_exness_base": 3341.0,
    "net_profit_stress2x": -2269.0, "max_drawdown_pct_exness_base": 28.0,
    "observed_mean_r": 0.039, "null_mean_r": -0.083, "null_exceed_of_40000": 105, "p_value": 0.0026,
}


def selfcheck(mode: int = 5, *, log: bool = True, registry_path=None, rules: Mapping | None = None) -> dict:
    """Run the DEV machinery on the Phase-2 Pine port (``btcpro.quant.pine_port``) on real 1h DEV
    bars and compare with the forensic numbers (``SELFCHECK_REFERENCE``, mode 5).

    This validates the HARNESS (same trade count, profit factor, cost ordering, null model). It
    is not a hypothesis test: the rule is a known failed Phase-2 strategy, it is not in any
    pre-registration, and no gate verdict printed here means anything for adoption.
    The backtests are appended to the trial registry with ``kind="diagnostic"`` (amendment 1,
    item 2: diagnostic runs stay out of the confirmatory denominator): by default to
    research/trials.jsonl ($BTCPRO_TRIALS_PATH is not consulted), or to ``registry_path``.
    ``log=False`` is the one explicit opt-out; the output then says ``"logged": False``.
    Returns the ``run_dev_machinery`` dict plus ``selfcheck`` = {config_equals_pine_port,
    measured, reference, differences}.
    """
    from . import pine_port as pp

    params = pp.PineParams(mode=int(mode))
    df = ResearchContext("dev", "1h").klines()
    cfg = research_config("exness_base", engine={"time_stop_bars": params.max_bars})
    same_cfg = cfg.to_dict() == pp.engine_config("research", params).to_dict()
    name = f"harness_selfcheck_pine_mode{int(mode)}_1h"
    registry = _canonical_registry() if registry_path is None else Path(registry_path)

    def log_one(kind, result, extra_params, notes, extra=None):
        rec = _registry.log_backtest(name, {"mode": int(mode), "tf": "1h", **(extra_params or {})}, "dev", result,
                                     notes="harness self-check on the Phase-2 port: validates the machinery, "
                                           "not a hypothesis test, not pre-registered. " + (notes or ""),
                                     path=registry, extra={"kind": "diagnostic", "machinery_kind": kind,
                                                           "harness": HARNESS_VERSION, **(extra or {})})
        return rec["id"]

    keep: dict = {}
    t0 = time.perf_counter()
    out = run_dev_machinery(df, pp.strategy(params), cfg, timeframe="1h", logger=log_one if log else None,
                            family_size=1, rules=rules, keep=keep)
    measured: dict = {}
    if out["lookahead"]["passed"]:
        tv = _engine.run_backtest(keep["bars"], keep["signals"], cfg.with_costs("tv_phase2"))
        if log:
            log_one("stress", tv, None, "cost preset tv_phase2, for the comparison with docs/FORENSICS.md")
        runs, nl = out["runs"], out["null"]
        measured = {
            "n_trades": runs["exness_base"]["n_trades"],
            "profit_factor_exness_base": runs["exness_base"]["profit_factor"],
            "profit_factor_tv_phase2": tv.metrics.get("profit_factor"),
            "net_profit_zero": runs["zero"]["net_profit"], "net_profit_tv_phase2": tv.metrics.get("net_profit"),
            "net_profit_exness_base": runs["exness_base"]["net_profit"],
            "net_profit_stress2x": runs["stress2x"]["net_profit"],
            "max_drawdown_pct_exness_base": runs["exness_base"]["max_drawdown_pct"],
            "observed_mean_r": nl.get("observed_mean_r"), "null_mean_r": nl.get("null_mean_r_mean"),
            # the forensic reference is the literal net-R null of harness 1.0
            "null_exceed_of_40000": nl.get("first_stage", {}).get("n_exceed_net_r", nl.get("first_stage", {}).get("n_exceed")),
            "p_value": nl.get("first_stage", {}).get("p_value_net_r", nl.get("first_stage", {}).get("p_value")),
            "p_value_decision": nl.get("first_stage", {}).get("p_value"),
        }
    ref = SELFCHECK_REFERENCE if int(mode) == 5 else {}
    out["selfcheck"] = {"mode": int(mode), "config_equals_pine_port": bool(same_cfg), "measured": measured, "reference": ref,
                        "differences": {k: measured[k] - ref[k] for k in ref if measured.get(k) is not None},
                        "logged_as_diagnostic": bool(log), "seconds": time.perf_counter() - t0,
                        "registry_lines_total": _registry.count_trials(registry)}
    return out


# =========================================================================== CLI

def _status(round_no: int) -> str:
    lines = [f"round {round_no}: prereg {prereg_file(round_no)}"]
    try:
        doc = load_prereg(round_no)
    except PreregError as exc:
        return "\n".join(lines + [f"  NOT USABLE: {exc}"])
    n_conf, n_expl = _counts(doc)
    sha = prereg_sha256(round_no)
    registry = _canonical_registry()
    lines.append(f"  trials: {len(doc['trials'])} ({n_conf} confirmatory, {n_expl} exploratory); "
                 f"analyses: {len(doc.get('analyses', []) or [])}; sha256 {sha}")
    try:
        lock = verify_lock(round_no)
        lines.append(f"  lock: OK, frozen {lock.get('frozen_utc')}")
    except PreregError as exc:
        lines.append(f"  lock: {exc}")
    fam = family_sizes(round_no)
    lines.append(f"  families: confirmatory {fam['confirmatory']}, +plateau {fam['plateau']}, forensics {fam['forensics']}; "
                 f"registry lines {_registry.count_trials(registry)}; MC runs needed {required_mc_runs(fam['confirmatory'])} / "
                 f"{required_mc_runs(fam['forensics'])} (forensics_486 trials)")
    results = ROOT / "research" / f"round{round_no}" / "results"
    for t in doc["trials"]:
        st = stage_reached(t["id"], results, sha, registry)
        flag = f"  BROKEN RESULT FILE: {', '.join(st['broken'])}" if st.get("broken") else ""
        lines.append(f"  {t['id']:<40} {t['tier']:<12} {t['kind']:<10} {t['timeframe']:<4} stage={st['stage']}{flag}")
    return "\n".join(lines)


def _brief(doc: dict) -> str:
    keys = [k for k in ("gate1", "gate2", "gate3", "gate4", "gate5", "gate6", "verdict") if k in doc]
    out = [f"{doc['trial_id']} [{doc['stage']}]" + (" (stored result, nothing recomputed)" if doc.get("stored") else "")]
    for k in keys:
        v = doc[k]
        out.append(f"  {k}: {'PASSED' if v['passed'] else 'FAILED'}")
        for c in v["criteria"]:
            state = "n/a" if not c["applies"] else ("ok" if c["passed"] else "FAIL")
            out.append(f"    {c['name']:<36} {str(c['value'])[:22]:<22} {c['op']} {c['threshold']!s:<8} {state}  {c['note'][:80]}")
    if "timings_s" in doc:
        out.append("  timings (s): " + ", ".join(f"{k} {v:.1f}" for k, v in doc["timings_s"].items()))
    out.append(f"  registry lines in total: {doc.get('registry_lines_total')}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """python -m btcpro.quant.research {status|dev|val|wf|robust|diag|summary|selfcheck} [trial_id] [--round N]

    There is no "holdout" command on purpose: gate 6 is opened by the final judge from Python
    with an explicit purpose (``evaluate_holdout``). ``selfcheck`` appends its runs to the
    registry as kind=diagnostic unless ``--no-log`` is given."""
    ap = argparse.ArgumentParser(prog="python -m btcpro.quant.research", description="Research-round evaluation harness")
    ap.add_argument("command", choices=["status", "dev", "val", "wf", "robust", "diag", "summary", "selfcheck"])
    ap.add_argument("trial_id", nargs="?")
    ap.add_argument("--round", type=int, default=1, dest="round_no")
    ap.add_argument("--write", action="store_true", help="summary: also write results/SUMMARY_AR.md")
    ap.add_argument("--log", action="store_true", help="selfcheck: accepted for compatibility (logging is the default)")
    ap.add_argument("--no-log", action="store_true", dest="no_log",
                    help="selfcheck: do NOT append the runs to the registry (they are logged as kind=diagnostic by default)")
    args = ap.parse_args(argv)
    try:
        if args.command == "status":
            print(_status(args.round_no))
            return 0
        if args.command == "summary":
            text = summary_markdown(args.round_no)
            print(text)
            if args.write:
                _write_text(ROOT / "research" / f"round{args.round_no}" / "results" / "SUMMARY_AR.md", text)
            return 0
        if args.command == "selfcheck":
            out = selfcheck(log=not args.no_log)
            sc = out["selfcheck"]
            print("harness self-check on the Phase-2 port, mode 5, 1h DEV (machinery check, NOT a hypothesis test)")
            print(f"  logged to the registry as kind=diagnostic: {sc['logged_as_diagnostic']}")
            print(f"  look-ahead gate: {out['lookahead']}")
            print(f"  engine config equals pine_port.engine_config('research'): {sc['config_equals_pine_port']}")
            for k, ref in sc["reference"].items():
                print(f"  {k:<32} measured {sc['measured'].get(k)!s:<24} reference {ref}")
            print("  timings (s): " + ", ".join(f"{k} {v:.1f}" for k, v in out["timings_s"].items()) + f", total {sc['seconds']:.1f}")
            return 0
        if not args.trial_id:
            ap.error(f"{args.command} needs a trial_id")
        fn = {"dev": evaluate_dev, "val": evaluate_val, "wf": walk_forward, "robust": robustness,
              "diag": evaluate_diagnostic}[args.command]
        print(_brief(fn(args.trial_id, args.round_no)))
        return 0
    except HarnessError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
