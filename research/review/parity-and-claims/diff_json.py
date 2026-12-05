"""Reviewer scratch: compare the lead's saved results/*.json with my re-run, value by value.

usage: python diff_json.py parity.json [rtol]
Prints every leaf that differs (numbers: relative tolerance; everything else: equality).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
A = ROOT / "research" / "forensics" / "results"
B = HERE / "rerun_results"


def walk(a, b, path, out, rtol):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append((path + "/" + k, "missing in " + ("saved" if k not in a else "rerun")))
            else:
                walk(a[k], b[k], path + "/" + k, out, rtol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((path, f"list len {len(a)} vs {len(b)}"))
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out, rtol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not math.isclose(a, b, rel_tol=rtol, abs_tol=1e-12):
            out.append((path, f"{a!r} vs {b!r}"))
    elif a != b:
        out.append((path, f"{a!r} vs {b!r}"))


def main():
    name = sys.argv[1]
    rtol = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-9
    a = json.loads((A / name).read_text(encoding="utf-8"))
    b = json.loads((B / name).read_text(encoding="utf-8"))
    out = []
    walk(a, b, "", out, rtol)
    n_leaves = sum(1 for _ in leaves(a))
    print(f"{name}: {n_leaves} leaves in saved file, {len(out)} differences (rtol={rtol})")
    for p, d in out[:60]:
        print("  ", p, d)


def leaves(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from leaves(v)
    elif isinstance(o, list):
        for v in o:
            yield from leaves(v)
    else:
        yield o


if __name__ == "__main__":
    main()
