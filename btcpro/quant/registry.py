"""سجل التجارب: كل تشغيل اختبار يُضاف سطرًا في research/trials.jsonl ولا يُحذف شيء أبدًا.

Trial registry (docs/RESEARCH_PROTOCOL.md section 5). Every backtest of any variant
(strategy + parameters + split + costs) appends ONE JSON line. The number of lines is the
denominator of the multiple-testing correction, so failed trials are never removed: this
module has no delete, truncate or rewrite function, and the file is only opened for append.

Concurrency: a line is written with a single ``os.write`` on a descriptor opened with
``O_APPEND`` while holding an exclusive lock on the file (fcntl on POSIX, msvcrt on Windows)
and a process-wide thread lock, so parallel threads and processes cannot interleave lines.

The repository is public: do not put secrets or personal account values in params/notes.
"""
from __future__ import annotations

import json
import math
import os
import threading
import uuid
from dataclasses import asdict, is_dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["TRIALS_PATH", "log_trial", "log_backtest", "count_trials", "load_trials", "trials_path"]

ROOT = Path(__file__).resolve().parents[2]
TRIALS_PATH = ROOT / "research" / "trials.jsonl"
_THREAD_LOCK = threading.Lock()


def trials_path(path: str | os.PathLike | None = None) -> Path:
    """Resolved registry path: explicit argument, else $BTCPRO_TRIALS_PATH, else research/trials.jsonl."""
    if path is not None:
        return Path(path)
    env = os.environ.get("BTCPRO_TRIALS_PATH")
    return Path(env) if env else TRIALS_PATH


# --------------------------------------------------------------------------- JSON cleaning

def _clean(obj):
    """Make ``obj`` strict-JSON serialisable. Non-finite floats become null."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, pd.Timedelta):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return _clean(obj.to_dict() if hasattr(obj, "to_dict") else asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_clean(v) for v in obj.tolist()]
    if isinstance(obj, (pd.Series, pd.Index)):
        return [_clean(v) for v in obj.tolist()]
    if obj is pd.NaT or obj is pd.NA:
        return None
    if callable(obj):
        return getattr(obj, "__qualname__", repr(obj))
    return str(obj)


# --------------------------------------------------------------------------- locking

def _lock(fd: int) -> None:
    try:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX)
        return
    except ImportError:
        pass
    try:                                                 # Windows
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
    except (ImportError, OSError):
        pass                                             # O_APPEND single write is the fallback


def _unlock(fd: int) -> None:
    try:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_UN)
        return
    except ImportError:
        pass
    try:
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except (ImportError, OSError):
        pass


def _append_line(path: Path, line: str) -> None:
    data = line.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0)
    with _THREAD_LOCK:
        fd = os.open(path, flags, 0o644)
        try:
            _lock(fd)
            try:
                size = os.lseek(fd, 0, os.SEEK_END)
                if size > 0:                             # repair a torn last line from a crashed writer
                    os.lseek(fd, size - 1, os.SEEK_SET)
                    if os.read(fd, 1) != b"\n":
                        data = b"\n" + data
                written = os.write(fd, data)             # O_APPEND: always lands at the end
                while written < len(data):
                    written += os.write(fd, data[written:])
                os.fsync(fd)
            finally:
                _unlock(fd)
        finally:
            os.close(fd)


# --------------------------------------------------------------------------- public API

def log_trial(name: str, params: dict | None, split: str, costs, metrics: dict | None, notes: str = "",
              *, path: str | os.PathLike | None = None, extra: dict | None = None) -> dict:
    """Append one trial to the registry and return the stored record.

    name     strategy / hypothesis identifier, e.g. "H3_donchian_breakout".
    params   every parameter that defines the variant (including the timeframe).
    split    "dev" | "val" | "dev+val" | "holdout" | free text such as "wf:dev+val".
    costs    cost scenario: a preset name, a ``CostModel`` or a dict.
    metrics  result numbers (scalars or nested dicts); NaN/inf are stored as null.
    notes    free text. Log the trial even when it failed: failures are part of the count.
    extra    optional additional fields (e.g. {"engine": BTConfig.to_dict()}).
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")
    if not isinstance(split, str) or not split.strip():
        raise ValueError("split must be a non-empty string")
    record = {
        "id": uuid.uuid4().hex[:12],
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "name": name.strip(),
        "params": _clean(params or {}),
        "split": split.strip(),
        "costs": _clean(costs),
        "metrics": _clean(metrics or {}),
        "notes": str(notes or ""),
    }
    if extra:
        for key, value in extra.items():
            if key in record:
                raise ValueError(f"extra key {key!r} collides with a registry field")
            record[key] = _clean(value)
    line = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if "\n" in line or "\r" in line:                    # json.dumps escapes newlines; belt and braces
        raise ValueError("record cannot be written on one line")
    _append_line(trials_path(path), line + "\n")
    return record


def log_backtest(name: str, params: dict | None, split: str, result, notes: str = "",
                 *, path: str | os.PathLike | None = None, extra: dict | None = None) -> dict:
    """Convenience wrapper: log a ``BacktestResult`` (cost preset, engine settings, headline metrics)."""
    from .metrics import headline

    cfg = result.cfg
    metrics = headline(result.metrics)
    metrics["per_year"] = result.metrics.get("per_year", {})
    merged = {"engine": cfg.to_dict(), "period": [result.meta.get("start"), result.meta.get("end")],
              "n_bars": result.meta.get("n_bars")}
    if extra:
        merged.update(extra)
    return log_trial(name, params, split, cfg.costs.name, metrics, notes, path=path, extra=merged)


def load_trials(path: str | os.PathLike | None = None) -> list[dict]:
    """All readable records, in file order. Unreadable lines are skipped (but still counted by
    ``count_trials()`` without filters)."""
    p = trials_path(path)
    if not p.exists():
        return []
    out = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict):
                out.append(rec)
    return out


def count_trials(path: str | os.PathLike | None = None, *, name: str | None = None,
                 split: str | None = None) -> int:
    """Number of registered trials = the multiple-testing denominator.

    Without filters every non-empty line counts (even a damaged one: the conservative choice).
    ``name`` / ``split`` count only the matching readable records.
    """
    p = trials_path(path)
    if not p.exists():
        return 0
    if name is None and split is None:
        with p.open("rb") as fh:
            return sum(1 for line in fh if line.strip())
    return sum(1 for rec in load_trials(p)
               if (name is None or rec.get("name") == name) and (split is None or rec.get("split") == split))
