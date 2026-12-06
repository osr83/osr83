"""مراجعة عدائية لأداة التقييم: محاولات كسر البوابات، السببية، نموذج العدم، الحساب، والسجل.

Adversarial review of the evaluation harness (btcpro/quant/research.py, btcpro/quant/features.py
and the null models added to btcpro/quant/stats.py). Reviewer-owned file.

Two kinds of tests live here:

  test_defect_*   a CONFIRMED DEFECT. The test states the behaviour a sound harness must have,
                  so it FAILS today and passes once the harness is fixed. Each one carries a
                  "# CONFIRMED DEFECT" comment with the required change.
  test_ok_*       an attack that was tried and did NOT break the harness. These pass.

Everything runs on synthetic bars inside pytest's tmp directories: the real pre-registration,
its lock, the real results directory and the real registry are never written. The single test
that reads real DEV data checks feature TIMING only (no returns, no PnL) and is skipped when the
data files are absent. VAL and HOLDOUT market data are never loaded.
"""
import importlib
import json
import math
import shutil
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_quant_research as T                                   # noqa: E402  (builder's synthetic market + fixture)
from btcpro.quant import engine, registry, stats, ta              # noqa: E402
from btcpro.quant import features as F                            # noqa: E402
from btcpro.quant import research as R                            # noqa: E402

ME = __name__
HOUR_NS = 3_600_000_000_000


def ts(text) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def range_atr(df, n=14):
    return (df["high"] - df["low"]).rolling(n).mean()


# =========================================================================== trial functions
# (named by the pre-registrations this file writes into tmp directories)

def hook_peek(df, ctx, stop_mult=2.0):
    """Entries on a clock (no information). The EXIT is decided by a position hook that reads the
    close of the NEXT bar from the frame it captured: a one-bar look-ahead inside the hook."""
    close = df["close"].to_numpy()
    n = len(df)
    h = df.index.as_unit("ns").asi8 // HOUR_NS

    def hook(view):
        j = view.i
        if j + 1 < n and close[j + 1] < close[j]:
            view.exit_now = True

    return {"long": h % 29 == 0, "stop_dist": stop_mult * range_atr(df), "engine": {"position_hook": hook}}


def provider_peek(df, ctx, ahead=3):
    """Reads the provider behind the context: bars that the truncated context does not show."""
    full = ctx.provider.klines(ctx.timeframe, "dev")["close"]
    fut = full.shift(-int(ahead)).reindex(df.index)
    return {"long": (fut > df["close"] * 1.002).fillna(False), "stop_dist": 2.0 * range_atr(df),
            "engine": {"time_stop_bars": 12}}


def quantile_peek(df, ctx, q=0.9):
    """A threshold fitted on the WHOLE sample given to the function (a classic silent leak)."""
    rv = ctx.features.relative_volume(df, 20)
    hot = (rv > rv.quantile(q)).fillna(False).to_numpy()
    up = (df["close"] > df["open"]).to_numpy()
    return {"long": hot & up, "short": hot & ~up, "stop_dist": 2.0 * range_atr(df), "engine": {"time_stop_bars": 12}}


def span_dependent_engine(df, ctx, stop_mult=2.0, tp_mult=4.0):
    """The planted-edge rule with an exit setting that depends on how much data it was given."""
    out = T.planted_edge(df, ctx, 3.0, stop_mult, tp_mult)
    out["engine"] = {"time_stop_bars": 12 if len(df) <= 17_520 else 3}        # DEV span = 17,520 bars
    return out


def override_engine(df, ctx, stop_mult=2.0, tp_mult=4.0):
    """The planted-edge rule; its extras ask for another time stop than the frozen trial."""
    out = T.planted_edge(df, ctx, 3.0, stop_mult, tp_mult)
    out["engine"] = {"time_stop_bars": 48}
    return out


def rigged_null(df, ctx, every=41, stop_mult=2.0, tp_mult=2.0):
    """The builder's zero-edge clock rule, unchanged; but it hands the harness "null_signals"
    whose stop and target are a quarter of its own (so a random trade pays four times the cost per R)."""
    out = T.zero_edge(df, ctx, every, stop_mult, tp_mult)
    out["null_signals"] = {"long": out["long"], "short": out["short"], "stop_dist": out["stop_dist"] * 0.25,
                           "tp_dist": out["tp_dist"] * 0.25}
    return out


def funding_user(df, ctx, stop_mult=2.0, tp_mult=2.0):
    """Causal: on a clock, the side is the direction of the last KNOWN funding rate."""
    f = ctx.funding_features()
    rate = f["funding_rate"]
    h = df.index.as_unit("ns").asi8 // HOUR_NS
    hit = (h % 37 == 0) & rate.notna().to_numpy()
    neg = (rate < 1e-4).fillna(False).to_numpy()
    a = range_atr(df)
    return {"long": hit & neg, "short": hit & ~neg, "stop_dist": stop_mult * a, "tp_dist": tp_mult * a,
            "engine": {"time_stop_bars": 12}}


def oi_events(ctx, max_horizon_bars=4):
    """Causal diagnostic: event = a bar at whose close the known open interest had risen."""
    df = ctx.klines()
    oi = ctx.metrics_features(columns=["oi"])["oi"]
    hit = ((oi / oi.shift(1) - 1.0) > 0.0015).fillna(False).to_numpy()
    real = R.event_study(df, df.index[hit], horizons=(4,))
    ctrl = R.event_study(df, df.index[::97], horizons=(4,))
    real["is_placebo"], ctrl["is_placebo"] = False, True
    return {"events": pd.concat([real, ctrl])}


# =========================================================================== workspaces

def _ns(folder: Path, prereg: Path, **provider_kw) -> SimpleNamespace:
    provider = R.SyntheticData(T.MARKET, splits=T.SPLITS, **provider_kw)
    kw = dict(prereg_path=prereg, data_provider=provider, results_dir=folder / "results", registry_path=folder / "trials.jsonl")
    return SimpleNamespace(dir=folder, prereg=prereg, provider=provider, kw=kw, results=folder / "results",
                           registry=folder / "trials.jsonl")


def own_prereg(folder: Path, trials: list, **provider_kw) -> SimpleNamespace:
    """A frozen pre-registration in ``folder`` holding ``trials`` (each one a patch of the
    fixture's T_EDGE, or of T_DIAG for kind "diagnostic"); functions live in this module."""
    folder.mkdir(parents=True, exist_ok=True)
    base = json.loads(T.FIXTURE.read_text(encoding="utf-8"))
    by_id = {t["id"]: t for t in base["trials"]}
    out = []
    for patch in trials:
        t = dict(by_id["T_DIAG" if patch.get("kind") == "diagnostic" else "T_EDGE"])
        t["module"] = ME
        t.update(patch)
        out.append(t)
    base["trials"] = out
    prereg = folder / "prereg_review.json"
    prereg.write_text(json.dumps(base, ensure_ascii=False, indent=1), encoding="utf-8")
    R.freeze_prereg(1, prereg)
    return _ns(folder, prereg, **provider_kw)


def clone(src: Path, dst: Path) -> SimpleNamespace:
    """A private copy of a workspace folder (pre-registration, lock, results, registry)."""
    shutil.copytree(src, dst)
    prereg = next(p for p in dst.glob("prereg*.json") if not p.name.endswith(".lock.json"))
    return _ns(dst, prereg)


def unlink_result(ws, trial_id, stage):
    for ext in ("json", "md"):
        (ws.results / f"{trial_id}.{stage}.{ext}").unlink()


@pytest.fixture(scope="module")
def gold(tmp_path_factory):
    """The builder's synthetic pre-registration, evaluated honestly once.
    after_val : T_ZERO DEV (gate 1 fails), T_EDGE DEV + VAL.
    live      : + T_EDGE walk-forward, robustness, HOLDOUT; T_SPENT DEV, walk-forward, robustness."""
    root = tmp_path_factory.mktemp("gold")
    ws = T.frozen(root / "live")
    docs = {"zero_dev": R.evaluate_dev("T_ZERO", **ws.kw), "edge_dev": R.evaluate_dev("T_EDGE", **ws.kw),
            "edge_val": R.evaluate_val("T_EDGE", **ws.kw)}
    shutil.copytree(ws.dir, root / "after_val")
    docs["edge_wf"] = R.walk_forward("T_EDGE", **ws.kw)
    docs["edge_robust"] = R.robustness("T_EDGE", **ws.kw)
    docs["edge_holdout"] = R.evaluate_holdout("T_EDGE", "review: the one honest look", **ws.kw)
    docs["spent_dev"] = R.evaluate_dev("T_SPENT", **ws.kw)
    docs["spent_wf"] = R.walk_forward("T_SPENT", **ws.kw)
    docs["spent_robust"] = R.robustness("T_SPENT", **ws.kw)
    assert not docs["zero_dev"]["gate1"]["passed"] and docs["edge_dev"]["gate1"]["passed"]
    assert docs["edge_val"]["gate2"]["passed"] and docs["edge_holdout"]["gate6"]["passed"]
    return SimpleNamespace(root=root, live=ws, docs=docs)


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    """One frozen pre-registration with the attack trials of this file (each test runs its own)."""
    return own_prereg(tmp_path_factory.mktemp("lab"), [
        dict(id="A_HOOK", function="hook_peek", params={"stop_mult": 2.0}, plateau=[], sides="long", engine={}),
        dict(id="A_PROV", function="provider_peek", params={"ahead": 3}, plateau=[], sides="long", engine={}),
        dict(id="A_QUANT", function="quantile_peek", params={"q": 0.9}, plateau=[], engine={}),
        dict(id="A_SPAN", function="span_dependent_engine", params={"stop_mult": 2.0, "tp_mult": 4.0}, plateau=[], engine={}),
        dict(id="A_OVR", function="override_engine", params={"stop_mult": 2.0, "tp_mult": 4.0}, plateau=[],
             engine={"time_stop_bars": 12}),
        dict(id="A_RIG", function="rigged_null", params={"every": 41, "stop_mult": 2.0, "tp_mult": 2.0}, plateau=[],
             engine={"time_stop_bars": 12}),
    ])


# =========================================================================== 1. gate enforcement

def test_ok_stage_order_single_shot_and_refusals(gold, tmp_path):
    ws = clone(gold.root / "live", tmp_path / "w")
    lines = registry.count_trials(ws.registry)
    # single shot: a second call computes nothing and logs nothing
    assert R.evaluate_val("T_EDGE", **ws.kw)["stored"] is True
    assert R.evaluate_holdout("T_EDGE", "again", **ws.kw)["stored"] is True
    assert ws.provider.holdout_log == [] and registry.count_trials(ws.registry) == lines
    # a trial that failed gate 1 goes nowhere
    for stage in (R.evaluate_val, R.walk_forward, R.robustness):
        with pytest.raises(R.StageError):
            stage("T_ZERO", **ws.kw)
    with pytest.raises(R.StageError):
        R.evaluate_holdout("T_ZERO", "curious", **ws.kw)
    with pytest.raises(R.StageError):                       # VAL is spent for this trial
        R.evaluate_val("T_SPENT", **ws.kw)
    with pytest.raises(R.StageError):                       # gates 1-5 passed but no VAL-independent holdout yet: fine,
        R.evaluate_dev("T_EDGE", **ws.kw)                   # and DEV is closed once later stages exist
    with pytest.raises(PermissionError):
        R.evaluate_holdout("T_SPENT", "  ", **ws.kw)
    with pytest.raises(R.PreregError):                      # not pre-registered
        R.evaluate_dev("T_NOT_REGISTERED", **ws.kw)
    with pytest.raises(R.StageError):                       # a diagnostic is not a strategy
        R.evaluate_dev("T_DIAG", **ws.kw)
    # non-DEV contexts cannot be made by a trial function through the public signature
    for split in ("val", "dev+val", "holdout"):
        with pytest.raises((R.StageError, PermissionError)):
            R.ResearchContext(split, "1h", provider=ws.provider)
    # test-only arguments are refused without a synthetic pre-registration, and the real file
    # cannot be passed as an "override" (neither call reaches any data)
    with pytest.raises(R.PreregError):
        R.evaluate_dev("T_EDGE", data_provider=ws.provider)
    with pytest.raises(R.PreregError):
        R.evaluate_dev("T_EDGE", **{**ws.kw, "prereg_path": R.prereg_file(1)})
    # one byte changed in the frozen file: everything stops
    ws.prereg.write_text(ws.prereg.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(R.PreregError):
        R.evaluate_val("T_EDGE", **ws.kw)
    assert registry.count_trials(ws.registry) == lines


def test_ok_changed_params_without_refreeze_are_refused(gold, tmp_path):
    ws = clone(gold.root / "after_val", tmp_path / "w")
    text = ws.prereg.read_text(encoding="utf-8")
    assert '"every": 41' in text
    ws.prereg.write_text(text.replace('"every": 41', '"every": 37'), encoding="utf-8")
    with pytest.raises(R.PreregError):
        R.evaluate_dev("T_ZERO", **ws.kw)


def test_ok_unsealed_edit_of_a_result_is_refused(gold, tmp_path):
    ws = clone(gold.root / "after_val", tmp_path / "w")
    p = ws.results / "T_ZERO.dev.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["gate1"]["passed"] = True
    p.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(R.StageError):
        R.evaluate_val("T_ZERO", **ws.kw)


def test_ok_copied_result_of_another_trial_is_refused(gold, tmp_path):
    ws = clone(gold.root / "after_val", tmp_path / "w")
    shutil.copy(ws.results / "T_EDGE.dev.json", ws.results / "T_ZERO.dev.json")      # a sealed, passing file
    with pytest.raises(R.StageError):
        R.evaluate_val("T_ZERO", **ws.kw)


def test_ok_full_sample_threshold_is_caught_by_the_lookahead_gate(lab):
    doc = R.evaluate_dev("A_QUANT", **lab.kw)
    assert doc["lookahead"]["passed"] is False and doc["gate1"]["passed"] is False


# CONFIRMED DEFECT (fails until fixed): the content hash of a result file is unkeyed and the
# registry "witness" compares only n_trades and the profit factor. Flipping gate1.passed and
# re-hashing the file (R._seal is importable) opens VAL for a trial that FAILED gate 1.
# Required change: derive the verdict again from the stored criteria/metrics (or log the gate
# verdict in the registry line and compare it), so that an edited verdict cannot open a stage.
def test_defect_flipped_verdict_with_a_new_hash_opens_val(gold, tmp_path):
    ws = clone(gold.root / "after_val", tmp_path / "w")
    p = ws.results / "T_ZERO.dev.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    assert doc["gate1"]["passed"] is False
    doc["gate1"]["passed"] = True
    p.write_text(json.dumps(R._seal(doc)), encoding="utf-8")
    with pytest.raises(R.StageError):
        R.evaluate_val("T_ZERO", **ws.kw)


# CONFIRMED DEFECT (fails until fixed): "single shot" rests on the existence of the result file
# alone. Delete <trial>.val.json and VAL is evaluated a second time, although the append-only
# registry already holds the first VAL line of this trial.
# Required change: before a single-shot stage, refuse when the registry already has a line of
# kind "primary" for (trial, split) with no matching sealed result (protocol amendment 1, item 9).
def test_defect_deleting_the_val_result_gives_a_second_val_shot(gold, tmp_path):
    ws = clone(gold.root / "after_val", tmp_path / "w")
    assert T.kinds(ws.registry)[("T_EDGE", "val", "primary")] == 1
    unlink_result(ws, "T_EDGE", "val")
    with pytest.raises(R.StageError):
        R.evaluate_val("T_EDGE", **ws.kw)


# CONFIRMED DEFECT (fails until fixed): same root cause. With the VAL result file gone, DEV is
# open again for a trial whose VAL outcome has been seen (then VAL can be run a third time).
# Required change: "DEV is closed" must be decided from the registry (a VAL / walk-forward /
# HOLDOUT line exists for the trial), not from files that can disappear.
def test_defect_dev_reopens_after_val_was_seen(gold, tmp_path):
    ws = clone(gold.root / "after_val", tmp_path / "w")
    unlink_result(ws, "T_EDGE", "val")
    with pytest.raises(R.StageError):
        R.evaluate_dev("T_EDGE", **ws.kw)


# CONFIRMED DEFECT (fails until fixed): same root cause on the sealed HOLDOUT. Delete
# <trial>.holdout.json and the HOLDOUT is loaded and judged a second time.
# Required change: refuse when the registry (or the holdout access log) already shows a HOLDOUT
# evaluation of the trial.
def test_defect_deleting_the_holdout_result_gives_a_second_holdout_look(gold, tmp_path):
    ws = clone(gold.root / "live", tmp_path / "w")
    assert T.kinds(ws.registry)[("T_EDGE", "holdout", "primary")] == 1
    unlink_result(ws, "T_EDGE", "holdout")
    with pytest.raises(R.StageError):
        R.evaluate_holdout("T_EDGE", "second look", **ws.kw)
    assert ws.provider.holdout_log == []


# CONFIRMED DEFECT (fails until fixed): after results exist, the pre-registration can be edited,
# its lock deleted and frozen again; the harness then accepts the changed parameter as if it
# were the frozen one (the registry holds lines of the same round under two different hashes).
# Required change: freeze_prereg / the stage functions must refuse (or demand an explicit,
# logged amendment) when the registry already holds lines of this round under another hash.
def test_defect_refreezing_with_a_changed_parameter_is_accepted(gold, tmp_path):
    ws = clone(gold.root / "after_val", tmp_path / "w")
    text = ws.prereg.read_text(encoding="utf-8")
    assert '"every": 41' in text
    ws.prereg.write_text(text.replace('"every": 41', '"every": 37'), encoding="utf-8")
    R.lock_file(1, ws.prereg).unlink()
    with pytest.raises(R.HarnessError):
        R.freeze_prereg(1, ws.prereg)
        R.evaluate_dev("T_ZERO", **ws.kw)


# CONFIRMED DEFECT (fails until fixed): the path override ("tests only") is granted to ANY object
# that carries is_synthetic = True. A wrapper around a real provider therefore runs any stage,
# any number of times, with its own results directory and its own registry file.
# Required change: accept only isinstance(data_provider, SyntheticData) with a path override.
def test_defect_any_object_with_the_synthetic_flag_gets_the_path_override(tmp_path):
    ws = T.frozen(tmp_path / "w")

    class Wrapper:
        is_synthetic = True
        name = "binance_public"

        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, key):
            return getattr(self._inner, key)

    with pytest.raises(R.PreregError):
        R.evaluate_dev("T_PEEK", **{**ws.kw, "data_provider": Wrapper(ws.provider)})


@pytest.fixture(scope="module")
def modlab(tmp_path_factory):
    """A trial whose function lives in its own module file and uses a HELPER module, with DEV done."""
    root = tmp_path_factory.mktemp("modlab")
    mods = root / "mods"
    mods.mkdir()
    (mods / "rvh_review_helper.py").write_text("MULT = 3.0\n\n\ndef spike(rv):\n    return rv > MULT\n", encoding="utf-8")
    (mods / "rvh_review_trial.py").write_text(
        "import rvh_review_helper\n\n\n"
        "def spike_trend(df, ctx, stop_mult=2.0, tp_mult=4.0):\n"
        "    spike = rvh_review_helper.spike(ctx.features.relative_volume(df, 20)).to_numpy()\n"
        "    up = (df['close'] > df['open']).to_numpy()\n"
        "    atr = (df['high'] - df['low']).rolling(14).mean()\n"
        "    return {'long': spike & up, 'short': spike & ~up, 'stop_dist': stop_mult * atr, 'tp_dist': tp_mult * atr}\n",
        encoding="utf-8")
    sys.path.insert(0, str(mods))
    for name in ("rvh_review_helper", "rvh_review_trial"):
        sys.modules.pop(name, None)
    importlib.invalidate_caches()
    ws = own_prereg(root / "ws", [dict(id="A_MOD", module="rvh_review_trial", function="spike_trend",
                                       params={"stop_mult": 2.0, "tp_mult": 4.0}, plateau=[])])
    dev = R.evaluate_dev("A_MOD", **ws.kw)
    assert dev["gate1"]["passed"]
    yield SimpleNamespace(root=root, mods=mods, ws=ws, dev=dev)
    sys.path.remove(str(mods))
    for name in ("rvh_review_helper", "rvh_review_trial"):
        sys.modules.pop(name, None)


def test_ok_change_of_the_trial_module_after_dev_is_refused(modlab, tmp_path):
    ws = clone(modlab.ws.dir, tmp_path / "w")
    src = modlab.mods / "rvh_review_trial.py"
    original = src.read_text(encoding="utf-8")
    try:
        src.write_text(original + "\n# an edit after the DEV gate\n", encoding="utf-8")
        with pytest.raises(R.StageError):
            R.evaluate_val("A_MOD", **ws.kw)
    finally:
        src.write_text(original, encoding="utf-8")


# CONFIRMED DEFECT (fails until fixed): the code fingerprint hashes ONE file, the module that
# defines the trial function. A change in a module it imports (a shared helper of the family, or
# btcpro.quant.features / ta themselves) changes the trades and is not noticed: VAL runs.
# Required change: fingerprint every project module the function's module imports (transitively:
# research.round<N>.* and btcpro.quant.*), or pin the DEV signals/trades hash and compare it on
# the DEV span before VAL / HOLDOUT.
def test_defect_change_of_a_helper_module_after_dev_is_not_noticed(modlab, tmp_path):
    ws = clone(modlab.ws.dir, tmp_path / "w")
    helper = modlab.mods / "rvh_review_helper.py"
    original = helper.read_text(encoding="utf-8")
    ctx = R.ResearchContext("dev", "1h", provider=ws.provider)
    df = ctx.klines()
    fn = sys.modules["rvh_review_trial"].spike_trend
    before = int(np.sum(fn(df, ctx)["long"]))
    try:
        helper.write_text(original.replace("MULT = 3.0", "MULT = 1.15"), encoding="utf-8")   # many more "spikes"
        importlib.invalidate_caches()
        importlib.reload(sys.modules["rvh_review_helper"])
        assert int(np.sum(fn(df, ctx)["long"])) != before          # the rule really changed
        with pytest.raises(R.StageError):
            R.evaluate_val("A_MOD", **ws.kw)
    finally:
        helper.write_text(original, encoding="utf-8")
        importlib.invalidate_caches()
        importlib.reload(sys.modules["rvh_review_helper"])


# CONFIRMED DEFECT (fails until fixed): the "engine" extras returned by the trial FUNCTION
# override the "engine" block frozen in the pre-registration, silently. The frozen trial says
# time_stop_bars = 12; the run uses 48.
# Required change: a frozen engine key must win (or any disagreement must raise); function
# extras may only fill keys the trial does not define, and must be recorded in the fingerprint.
def test_defect_function_extras_override_the_frozen_engine_block(lab):
    try:
        doc = R.evaluate_dev("A_OVR", **lab.kw)
    except R.HarnessError:
        return                                                       # refusing is a correct fix
    assert doc["engine"]["time_stop_bars"] == 12


# CONFIRMED DEFECT (fails until fixed): the engine extras are collected again at every stage
# from that stage's data. A function can therefore run DEV with one exit setting and VAL with
# another (here 12 bars on the DEV span, 3 bars on DEV+VAL) and nothing objects, although
# amendment 1 item 9 forbids any change after the DEV gate.
# Required change: store the DEV engine configuration in the DEV result and require the same
# configuration in VAL / walk-forward / robustness / HOLDOUT.
def test_defect_engine_settings_may_differ_between_dev_and_val(lab):
    dev = R.evaluate_dev("A_SPAN", **lab.kw)
    assert dev["gate1"]["passed"] and dev["engine"]["time_stop_bars"] == 12
    try:
        val = R.evaluate_val("A_SPAN", **lab.kw)
    except R.HarnessError:
        return                                                       # refusing is a correct fix
    assert val["engine"]["time_stop_bars"] == dev["engine"]["time_stop_bars"]


# CONFIRMED DEFECT (fails until fixed): a position hook is on the engine whitelist, but the
# look-ahead gate cannot see into it: the hook is a closure over the FULL frame and is re-used
# unchanged for the truncated runs. A hook that exits when the NEXT close is lower passes the
# gate (and gate 1) on a clock entry with no information.
# Required change: rebuild the hook from the truncated call for every truncated run and compare
# TRADES (exit bar, exit price), not only signals; or remove position_hook from the whitelist.
def test_defect_lookahead_inside_a_position_hook_passes_the_gate(lab):
    doc = R.evaluate_dev("A_HOOK", **lab.kw)
    assert doc["lookahead"]["passed"] is False, (
        f"hook reading close[i+1] passed the look-ahead gate; profit factor "
        f"{doc['runs']['exness_base']['profit_factor']:.2f}, gate 1 passed = {doc['gate1']['passed']}")


# CONFIRMED DEFECT (fails until fixed): ctx.truncated() cuts what the context's own loaders
# return, but the provider behind it stays whole and public (ctx.provider). A function that
# reads ctx.provider.klines(...) sees the future on every truncated run and passes the gate.
# Required change: hand the function a context without a public provider (or wrap the provider
# so that it is cut at the same instant).
def test_defect_provider_behind_the_context_is_not_truncated(lab):
    doc = R.evaluate_dev("A_PROV", **lab.kw)
    assert doc["lookahead"]["passed"] is False


# CONFIRMED DEFECT (fails until fixed): the summary (what the reader sees) takes result files
# as they are: no content hash, no trial id, no pre-registration hash is checked. An edited,
# unsealed file is printed as "gate 1 passed, PF 9.99".
# Required change: summary_table / stage_reached must read through the same checks as the
# stage functions and show a broken file as broken.
def test_defect_summary_prints_an_edited_unsealed_result(gold, tmp_path):
    ws = clone(gold.root / "after_val", tmp_path / "w")
    p = ws.results / "T_ZERO.dev.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["gate1"]["passed"] = True
    doc["runs"]["exness_base"]["profit_factor"] = 9.99
    p.write_text(json.dumps(doc), encoding="utf-8")                  # not re-hashed
    try:
        table = R.summary_table(1, prereg_path=ws.prereg, results_dir=ws.results)
    except R.HarnessError:
        return                                                       # refusing is a correct fix
    row = table[table["id"] == "T_ZERO"].iloc[0]
    assert not bool(row["g1"]) and row["pf_dev"] != 9.99


# =========================================================================== 2. registry logging

def test_ok_every_stage_logs_once_with_the_right_kind(gold):
    want = {
        ("T_ZERO", "dev", "primary"): 1, ("T_ZERO", "dev", "stress"): 4, ("T_ZERO", "dev", "plateau"): 1,
        ("T_EDGE", "dev", "primary"): 1, ("T_EDGE", "dev", "stress"): 4, ("T_EDGE", "dev", "plateau"): 2,
        ("T_EDGE", "val", "primary"): 1, ("T_EDGE", "val", "stress"): 4,
        ("T_EDGE", "wf:dev+val", "wf"): 1, ("T_EDGE", "regime:dev+val", "robust"): 1,
        ("T_EDGE", "holdout", "primary"): 1, ("T_EDGE", "holdout", "stress"): 4,
        ("T_SPENT", "dev", "primary"): 1, ("T_SPENT", "dev", "stress"): 4, ("T_SPENT", "dev", "plateau"): 1,
        ("T_SPENT", "wf:dev", "wf"): 1, ("T_SPENT", "regime:dev", "robust"): 1,
    }
    assert T.kinds(gold.live.registry) == want
    recs = registry.load_trials(gold.live.registry)
    sha = gold.docs["edge_dev"]["prereg_sha256"]
    assert all(r.get("round") == 1 and r.get("prereg_sha256") == sha for r in recs)
    ids = [r["id"] for r in recs]
    assert len(set(ids)) == len(ids)
    for key in ("zero_dev", "edge_dev", "edge_val", "edge_holdout", "spent_dev"):
        assert gold.docs[key]["registry_primary"] in ids
    assert gold.live.provider.holdout_log and all(p for _, _, p in gold.live.provider.holdout_log)


def test_ok_rejected_and_diagnostic_runs_are_logged_too(tmp_path):
    ws = T.frozen(tmp_path / "w")
    R.evaluate_dev("T_PEEK", **ws.kw)
    assert T.kinds(ws.registry) == {("T_PEEK", "dev", "primary"): 1}
    R.evaluate_diagnostic("T_DIAG", **ws.kw)
    assert sum(n for (name, _, _), n in T.kinds(ws.registry).items() if name == "T_DIAG") == 1


# CONFIRMED DEFECT (fails until fixed): run_dev_machinery is public and does the whole gate-1
# analysis (five cost presets, random-entry p-value, bootstrap) for ANY callable; with the
# default logger=None nothing reaches the registry. One call = one silent trial.
# Required change: make the logger mandatory (or log to the registry by default with kind
# "adhoc"), keeping an explicit, visible opt-out for the harness's own self-check only.
def test_defect_run_dev_machinery_leaves_no_registry_line(tmp_path, monkeypatch):
    reg = tmp_path / "trials.jsonl"
    monkeypatch.setenv("BTCPRO_TRIALS_PATH", str(reg))               # a fixed harness must not touch the real file
    monkeypatch.setattr(registry, "TRIALS_PATH", reg)
    ctx = R.ResearchContext("dev", "1h", provider=R.SyntheticData(T.MARKET, splits=T.SPLITS))
    strategy = R.BoundStrategy(T.planted_edge, ctx, {"vol_mult": 3.0}, name="idea_nobody_registered")
    try:
        out = R.run_dev_machinery(ctx.klines(), strategy, R.research_config(engine={"time_stop_bars": 12}), timeframe="1h",
                                  rules={"lookahead_signal_cuts": 20, "lookahead_random_cuts": 20, "bootstrap_runs": 200})
    except (TypeError, R.HarnessError):
        return                                                       # refusing to run unlogged is a correct fix
    assert out["runs"]["exness_base"]["n_trades"] > 0
    assert registry.count_trials(reg) >= 1, "a full gate-1 analysis ran and the registry has no line of it"


# CONFIRMED DEFECT (fails until fixed): in real mode the harness passes path=None to the
# registry, and registry.trials_path(None) obeys $BTCPRO_TRIALS_PATH. With that variable set,
# every line of a REAL stage run goes to another file: research/trials.jsonl stays empty, and
# dev_attempts / registry-wide counts are read from the decoy.
# Required change: in real mode pass the canonical path (ROOT/research/trials.jsonl) explicitly.
# (The test redirects ROOT, the canonical registry and the data provider into tmp_path: the real
# pre-registration, lock, registry and market data are not touched.)
def test_defect_environment_variable_diverts_the_registry_of_a_real_run(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    (root / "research" / "prereg").mkdir(parents=True)
    canonical = root / "research" / "trials.jsonl"
    monkeypatch.setattr(R, "ROOT", root)
    monkeypatch.setattr(registry, "TRIALS_PATH", canonical)
    monkeypatch.setattr(R, "RealData", lambda: R.SyntheticData(T.MARKET, splits=T.SPLITS))
    assert tmp_path in R.prereg_file(1).parents and tmp_path in R.lock_file(1).parents
    base = json.loads(T.FIXTURE.read_text(encoding="utf-8"))
    trial = dict(next(t for t in base["trials"] if t["id"] == "T_PEEK"), module="research.round1.rvh_review_fake")
    base["trials"] = [trial]
    R.prereg_file(1).write_text(json.dumps(base, ensure_ascii=False), encoding="utf-8")
    fake = types.ModuleType("research.round1.rvh_review_fake")
    fake.peeking = T.peeking
    monkeypatch.setitem(sys.modules, "research.round1.rvh_review_fake", fake)
    R.freeze_prereg(1)
    decoy = tmp_path / "decoy.jsonl"
    monkeypatch.setenv("BTCPRO_TRIALS_PATH", str(decoy))
    doc = R.evaluate_dev("T_PEEK")                                   # "real mode": no test-only argument
    assert doc["stage"] == "dev" and tmp_path in (root / "research" / "round1" / "results").parents
    assert not decoy.exists(), "the registry line of a real-mode run went to $BTCPRO_TRIALS_PATH"
    assert registry.count_trials(canonical) >= 1


# =========================================================================== 3. feature causality

def make_bars(start, days, freq, seed=3, price=50_000.0, holes=()):
    step = pd.Timedelta(freq)
    n = int(pd.Timedelta(days=days) / step)
    idx = pd.date_range(start, periods=n, freq=freq, tz="UTC").rename("open_time")
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    open_ = np.concatenate(([price], close[:-1]))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0005, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0005, n)))
    volume = rng.uniform(5, 50, n) * (1 + 0.5 * np.sin(np.arange(n) * 2 * np.pi / 288))
    buy = volume * rng.uniform(0.3, 0.7, n)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume,
                       "quote_volume": volume * close, "trades": rng.integers(10, 500, n).astype(float),
                       "taker_buy_base": buy, "taker_buy_quote": buy * close}, index=idx)
    return df.drop(df.index[list(holes)]) if len(holes) else df


def difference(a, b):
    """None when two Series / DataFrames are equal (NaN-aware), else a short description."""
    if isinstance(a, pd.Series):
        a, b = a.to_frame("x"), b.to_frame("x")
    if list(a.columns) != list(b.columns) or not a.index.equals(b.index):
        return "columns or index differ"
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind in "fc" or y.dtype.kind in "fc":
            ok = np.isclose(x.astype("float64"), y.astype("float64"), rtol=1e-9, atol=1e-10, equal_nan=True)
        else:
            ok = (x == y) | (pd.isna(x) & pd.isna(y))
        if not ok.all():
            i = int(np.flatnonzero(~ok)[0])
            return f"column {c}, row {i} ({a.index[i]}): {x[i]!r} vs {y[i]!r} ({int((~ok).sum())} rows differ)"
    return None


def perturb(df, k, seed):
    """The same index, but every bar from row k on gets other prices and volumes."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    m = len(df) - k
    if m <= 0:
        return out
    f = np.exp(rng.normal(0.05, 0.03, m))
    for c in ("open", "high", "low", "close"):
        out.iloc[k:, out.columns.get_loc(c)] = df[c].to_numpy()[k:] * f
    for c in ("volume", "quote_volume", "taker_buy_base", "taker_buy_quote", "trades"):
        out.iloc[k:, out.columns.get_loc(c)] = df[c].to_numpy()[k:] * rng.uniform(0.1, 9.0, m)
    return out


def bar_features(bm):
    vb = (0.0008, 0.0012)
    out = {
        "taker_delta": F.taker_delta, "taker_buy_share": F.taker_buy_share,
        "cvd_day": lambda d: F.cvd(d, "day"), "cvd_rolling": lambda d: F.cvd(d, "rolling", 12),
        "relative_volume": lambda d: F.relative_volume(d, 20),
        "relative_volume_tod": lambda d: F.relative_volume_tod(d, n_days=5, min_days=3),
        "session_flags": F.session_flags, "daily_vwap": F.daily_vwap, "prior_day_levels": F.prior_day_levels,
        "prior_day_volume_profile": F.prior_day_volume_profile,
        "realised_vol": lambda d: F.realised_vol(d, 24, bar_minutes=bm), "atr_pct": lambda d: F.atr_pct(d, 14),
        "regime_inputs": F.regime_inputs, "basic_regime": lambda d: F.basic_regime(d, vol_bounds=vb),
    }
    if bm <= 30:
        for session, minutes in (("us_cash", 60), ("us_cash", 30), ("london", 60), ("asia", 60)):
            out[f"opening_range_{session}_{minutes}"] = (
                lambda d, s=session, m=minutes: F.opening_range(d, s, m, bar_minutes=bm))
    if bm < 60:
        out["htf_1h_ema"] = lambda d: F.htf_feature(d, "1h", lambda h: ta.ema(h["close"], 10), bar_minutes=bm)
    if bm < 240:
        out["htf_4h_frame"] = lambda d: F.htf_feature(d, "4h", lambda h: h[["high", "low"]], bar_minutes=bm)
    if bm < 1440:
        out["htf_1D_frame"] = lambda d: F.htf_feature(d, "1D", lambda h: h[["high", "low", "close"]], bar_minutes=bm)
    return out


@pytest.mark.parametrize("freq, bm, days, start, n_cuts", [
    ("5min", 5, 9, "2021-03-08", 60),          # the week New York moves its clocks
    ("15min", 15, 24, "2021-10-20", 70),       # London and New York move back
    ("1h", 60, 60, "2021-10-15", 80),
    ("4h", 240, 200, "2021-01-01", 80),
])
def test_ok_features_survive_truncation_and_future_perturbation_at_many_cuts(freq, bm, days, start, n_cuts):
    """Every bar feature, on bars with a ~26 h outage across midnight, a short hole and single
    missing bars: (a) the value on rows < k is the same when the frame ends at k, (b) and the
    same when everything from row k on is replaced by other prices and volumes."""
    n = int(pd.Timedelta(days=days) / pd.Timedelta(freq))
    rng = np.random.default_rng(bm)
    hole = set(range(n // 3, n // 3 + max(3, int(26 * 60 / bm))))
    hole |= set(range(n // 2, n // 2 + 2)) | {int(x) for x in rng.integers(50, n - 50, 6)}
    df = make_bars(start, days, freq, seed=bm, holes=sorted(hole))
    first = int(2 * 1440 / bm)                 # two days of bars: every higher timeframe has a closed bar
    cuts = sorted(set(rng.integers(first, len(df), n_cuts).tolist()) | set(range(len(df) - 12, len(df))))
    problems = []
    for name, fn in bar_features(bm).items():
        full = fn(df)
        for k in cuts:
            bad = difference(fn(df.iloc[:k]), full.iloc[:k])
            if bad is None:
                bad = difference(fn(perturb(df, k, k)).iloc[:k], full.iloc[:k])
                bad = None if bad is None else "future perturbation: " + bad
            if bad:
                problems.append(f"{name} @ cut {k}: {bad}")
                break
    assert not problems, "\n".join(problems)


# CONFIRMED DEFECT (fails until fixed): htf_feature raises IndexError when the frame is shorter
# than one complete higher-timeframe bar (ta.htf_asof indexes an empty array) instead of
# returning NaN. A truncated context with a very short history therefore crashes the function.
# Required change: return an all-NaN result when no higher-timeframe bar has closed yet.
def test_defect_htf_feature_crashes_before_the_first_closed_higher_bar():
    df = make_bars("2021-03-08", 1, "5min")
    out = F.htf_feature(df.iloc[:10], "1h", lambda h: ta.ema(h["close"], 3), bar_minutes=5)
    assert len(out) == 10 and out.isna().all()


def funding_frame(start, periods, seed=5):
    idx = pd.date_range(start, periods=periods, freq="8h", tz="UTC").rename("funding_time")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"funding_rate": rng.normal(1e-4, 5e-5, periods), "interval_hours": 8.0}, index=idx)


def metrics_frame(start, end, seed=9):
    idx = pd.date_range(start, end, freq="5min", tz="UTC").rename("open_time")
    rng = np.random.default_rng(seed)
    n = len(idx)
    oi = 80_000 * np.exp(np.cumsum(rng.normal(0, 0.0008, n)))
    return pd.DataFrame({"oi": oi, "oi_value": oi * 50_000, "top_ls_accounts": rng.uniform(0.8, 1.6, n),
                         "top_ls_positions": rng.uniform(0.8, 1.6, n), "global_ls_accounts": rng.uniform(0.8, 1.6, n),
                         "taker_ls_vol": rng.uniform(0.6, 1.5, n)}, index=idx)


LATE_FUNDING = funding_frame("2021-06-01", 3 * 600)                 # starts five months into the synthetic DEV


def test_ok_derivative_features_are_known_in_time_on_synthetic_data():
    prov = R.SyntheticData(T.MARKET, splits=T.SPLITS, funding=LATE_FUNDING, metrics=metrics_frame("2022-06-01", "2022-08-31 23:55"))
    ctx = R.ResearchContext("dev", "1h", provider=prov)
    bars = ctx.klines()
    close = bars.index + pd.Timedelta(hours=1)
    ff = ctx.funding_features()
    when = pd.DatetimeIndex(ff["funding_time"])
    assert (when.isna() | (when + pd.Timedelta(minutes=1) <= close)).all()          # known one minute after settlement
    assert not ((when == close) & when.notna()).any()                              # never on the bar closing AT it
    assert ff["funding_rate"].first_valid_index() == ts("2021-06-01 00:00")
    mf = ctx.metrics_features(columns=["oi"])
    raw = prov.metrics("dev")["oi"]
    for t in (ts("2022-06-01 00:00"), ts("2022-07-04 13:00"), ts("2022-08-31 23:00")):
        assert mf.at[t, "oi"] == raw[t + pd.Timedelta(minutes=55)]                  # the last 5m row closed by the bar close
    assert mf["oi"].loc[:ts("2022-05-31 22:00")].isna().all() and np.isnan(mf.at[ts("2022-09-01 01:00"), "oi"])
    # the context cut at an instant gives the same rows as the full one up to that instant
    cut = ts("2022-07-10 00:00")
    past = ctx.truncated(cut)
    k = len(past.klines())
    assert difference(past.funding_features(), ff.iloc[:k]) is None
    assert difference(past.metrics_features(columns=["oi", "oi_chg_24h"]), ctx.metrics_features(columns=["oi", "oi_chg_24h"]).iloc[:k]) is None


# CONFIRMED DEFECT (fails until fixed): when the context is cut at an instant BEFORE the first
# funding settlement (real data: funding starts 2020-01, DEV bars start 2019-01),
# funding_features raises IndexError instead of returning NaN rows. The look-ahead gate cuts
# there, so a causal strategy that uses funding cannot be evaluated at all.
# Required change: funding_asof / data.macro_asof must return an all-NaN frame with the normal
# columns when the source is empty.
def test_defect_funding_features_crash_when_cut_before_the_first_settlement():
    prov = R.SyntheticData(T.MARKET, splits=T.SPLITS, funding=LATE_FUNDING)
    ctx = R.ResearchContext("dev", "1h", provider=prov)
    past = ctx.truncated(ts("2021-03-01"))
    out = past.funding_features()
    assert len(out) == len(past.klines()) and out["funding_rate"].isna().all()
    assert list(out.columns) == list(ctx.funding_features().columns)


# CONFIRMED DEFECT (fails until fixed): the same for futures metrics (real data from 2020-09).
# oi_features returns a frame WITHOUT columns for an empty source, so metrics_features(columns=
# [...]) raises KeyError and metrics_features() silently returns no columns.
# Required change: oi_features must return its normal columns (all NaN, zero rows) for an empty
# frame, so that metrics_asof yields NaN rows.
def test_defect_metrics_features_lose_their_columns_when_cut_before_the_data_starts():
    prov = R.SyntheticData(T.MARKET, splits=T.SPLITS, metrics=metrics_frame("2022-06-01", "2022-06-30 23:55"))
    ctx = R.ResearchContext("dev", "1h", provider=prov)
    past = ctx.truncated(ts("2021-03-01"))
    out = past.metrics_features(columns=["oi", "oi_chg_24h"])
    assert list(out.columns) == ["oi", "oi_chg_24h"] and len(out) == len(past.klines()) and out.isna().all().all()
    assert list(past.metrics_features().columns) == list(ctx.metrics_features().columns)


# CONFIRMED DEFECT (fails until fixed): consequence of the two above inside the harness. A
# causal strategy that reads ctx.funding_features() cannot be evaluated: evaluate_dev raises
# IndexError out of the look-ahead gate (its cuts start at 5 % of the DEV bars, before the
# funding series exists), although the trial declares a later effective_dev_start.
# Required change: fix the features (above) and/or start the look-ahead cuts at the first
# instant every declared data need is available.
def test_defect_causal_strategy_using_funding_cannot_be_evaluated(tmp_path):
    ws = own_prereg(tmp_path / "w", [dict(id="A_FUND", function="funding_user", params={}, plateau=[], engine={},
                                         data_needs=["klines", "funding"], effective_dev_start="2021-07-01")],
                    funding=LATE_FUNDING)
    doc = R.evaluate_dev("A_FUND", **ws.kw)
    assert doc["lookahead"]["passed"] is True


# CONFIRMED DEFECT (fails until fixed): and for diagnostics. The causality check of
# evaluate_diagnostic draws random cuts over the whole DEV span; at a cut before the metrics
# exist the function fails (KeyError above) and the harness reports the CAUSAL diagnostic as
# leaking ("the function failed on the truncated context"). The same function passes when the
# metrics cover the whole span. In round 1 this hits the funding / open-interest diagnostics
# (data from 2020-01 / 2020-09, DEV from 2019-01).
# Required change: as above; a crash on a truncated context must not be reported as a leak
# without saying so, and cuts must respect the data-availability start.
def test_defect_causal_diagnostic_using_metrics_is_reported_as_leaking(tmp_path):
    spec = [dict(id="A_OI", kind="diagnostic", function="oi_events", params={"max_horizon_bars": 4},
                 data_needs=["klines", "metrics"], effective_dev_start="2022-07-01")]
    whole = own_prereg(tmp_path / "whole", spec, metrics=metrics_frame("2021-01-01", "2022-12-31 23:55"))
    assert R.evaluate_diagnostic("A_OI", **whole.kw)["causality"]["passed"] is True       # the function is causal
    late = own_prereg(tmp_path / "late", spec, metrics=metrics_frame("2022-06-01", "2022-12-31 23:55"))
    doc = R.evaluate_diagnostic("A_OI", **late.kw)
    assert doc["causality"]["passed"] is True, doc["causality"].get("first_difference")


def _session_span(day, column):
    idx = pd.date_range(day, periods=288, freq="5min", tz="UTC")
    hit = idx[F.session_flags(idx)[column].to_numpy()]
    return (hit[0].strftime("%H:%M"), hit[-1].strftime("%H:%M")) if len(hit) else None


def test_ok_sessions_follow_daylight_saving_and_holidays_on_real_dates():
    # New York cash session 09:30-16:00 local: 14:30 UTC in winter, 13:30 UTC in summer
    assert _session_span("2021-03-12", "in_us_cash") == ("14:30", "20:55")        # Friday before the US change
    assert _session_span("2021-03-15", "in_us_cash") == ("13:30", "19:55")        # Monday after it
    assert _session_span("2021-11-05", "in_us_cash") == ("13:30", "19:55")
    assert _session_span("2021-11-08", "in_us_cash") == ("14:30", "20:55")
    # London 08:00-16:30 local; it changes two weeks after / one week before New York
    assert _session_span("2021-03-22", "in_london") == ("08:00", "16:25") and _session_span("2021-03-22", "in_us_cash")[0] == "13:30"
    assert _session_span("2021-03-26", "in_london") == ("08:00", "16:25")
    assert _session_span("2021-03-29", "in_london") == ("07:00", "15:25")
    assert _session_span("2021-10-29", "in_london") == ("07:00", "15:25")
    assert _session_span("2021-11-01", "in_london") == ("08:00", "16:25") and _session_span("2021-11-01", "in_us_cash")[0] == "13:30"
    assert _session_span("2021-03-15", "in_asia") == ("00:00", "05:55")
    # NYSE full-day holidays inside DEV (observed dates), and a Saturday
    for day in ("2019-04-19", "2019-07-04", "2020-07-03", "2021-07-05", "2021-12-24", "2022-01-17", "2022-06-20",
                "2023-01-02", "2023-06-19", "2023-11-23", "2021-03-13"):
        assert _session_span(day, "in_us_cash") is None, day
    # open days that look like holidays: New Year's Eve 2021 (1 Jan 2022 was a Saturday: no
    # observance), and Juneteenth before it became an exchange holiday in 2022
    for day in ("2021-12-31", "2021-06-18"):
        assert _session_span(day, "in_us_cash") is not None, day


def test_ok_opening_range_is_visible_only_from_the_bar_that_completes_it():
    df = make_bars("2021-03-10", 7, "5min", seed=4)
    rng_ = F.opening_range(df, "us_cash", 60)
    for day, open_ in (("2021-03-12", "14:30"), ("2021-03-15", "13:30")):       # across the US clock change
        o = ts(f"{day} {open_}")
        last = o + pd.Timedelta(minutes=55)                                     # closes exactly at open + 60 min
        assert rng_.loc[o - pd.Timedelta(minutes=10):o + pd.Timedelta(minutes=50), "or_high"].isna().all()
        window = df.loc[o:last]
        assert len(window) == 12
        assert rng_.at[last, "or_high"] == window["high"].max() and rng_.at[last, "or_low"] == window["low"].min()
        assert rng_.at[last, "or_open"] == window["open"].iloc[0] and rng_.at[last, "or_close"] == window["close"].iloc[-1]
    # a data hole on the open: no opening range that day (strict), and the "first bar" flag sits
    # on the first bar that exists, which is NOT the open (documented; rules must not read it as 14:30)
    o = ts("2021-03-11 14:30")
    holed = df.drop(df.loc[o:o + pd.Timedelta(minutes=10)].index)
    day = holed.index.normalize() == ts("2021-03-11")
    assert F.opening_range(holed, "us_cash", 60).loc[day, "or_high"].isna().all()
    flags = F.session_flags(holed.index)
    assert flags.index[flags["us_cash_first_bar"].to_numpy() & day][0] == o + pd.Timedelta(minutes=15)


def test_ok_prior_day_levels_and_profile_switch_exactly_at_the_day_boundary():
    full = make_bars("2021-05-17", 5, "5min", seed=6)
    hole = full.loc[ts("2021-05-18 22:00"):ts("2021-05-18 23:55")].index      # an outage up to midnight
    df = full.drop(hole)
    levels, profile = F.prior_day_levels(df), F.prior_day_volume_profile(df)
    days = sorted(set(df.index.normalize()))
    assert levels.loc[df.index.normalize() == days[0]].isna().all().all()       # nothing before the first full day
    for d in days[1:]:
        prev = df[df.index.normalize() == d - pd.Timedelta(days=1)]
        rows = df.index.normalize() == d
        lv = levels.loc[rows]
        assert lv.index[0] == d                                                 # visible from the 00:00 bar
        assert (lv["pd_high"] == prev["high"].max()).all() and (lv["pd_low"] == prev["low"].min()).all()
        assert (lv["pd_open"] == prev["open"].iloc[0]).all() and (lv["pd_close"] == prev["close"].iloc[-1]).all()
        vp = profile.loc[rows]
        assert vp.nunique().max() == 1                                          # constant through the day
        assert ((vp["pd_val"] <= vp["pd_poc"]) & (vp["pd_poc"] <= vp["pd_vah"])).all()
        assert vp["pd_val"].iloc[0] >= prev["low"].min() - 30 and vp["pd_vah"].iloc[0] <= prev["high"].max() + 30
    # the last bar of a day still shows the day BEFORE it, the next bar switches
    a, b = ts("2021-05-19 23:55"), ts("2021-05-20 00:00")
    assert levels.at[a, "pd_close"] == df.at[ts("2021-05-18 21:55"), "close"]    # last bar that exists on the 18th
    assert levels.at[b, "pd_close"] == df.at[a, "close"]


def test_ok_real_dev_funding_and_metrics_are_joined_without_seeing_ahead():
    """Timing only, on the real DEV split (4h bars): no return, no PnL is computed."""
    try:
        ctx = R.ResearchContext("dev", "4h")
        bars = ctx.klines()
        funding, metrics = ctx.funding(), ctx.metrics()
    except (FileNotFoundError, OSError) as exc:
        pytest.skip(f"real DEV data not available: {exc}")
    assert bars.index[0] >= ts("2019-01-01") and bars.index[-1] < ts("2024-01-01")
    close = bars.index + pd.Timedelta(hours=4)
    ff = ctx.funding_features()
    when = pd.DatetimeIndex(ff["funding_time"])
    assert (when.isna() | (when + pd.Timedelta(minutes=1) <= close)).all()
    assert not ((when == close) & when.notna()).any()
    assert len(funding) > 0 and ff["funding_rate"].notna().any()
    mf = ctx.metrics_features(columns=["oi"])
    assert int((metrics.index.asi8 % (300 * 10 ** 9) != 0).sum()) == 0            # on the 5m grid
    first = mf["oi"].first_valid_index()
    assert first is not None and first + pd.Timedelta(hours=4) > metrics.index[0]
    have = mf["oi"].dropna()
    sample = have.iloc[np.linspace(0, len(have) - 1, 200).astype(int)]
    for t, value in sample.items():
        src = t + pd.Timedelta(minutes=235)                                      # the 5m row that closes with the bar
        assert src in metrics.index and metrics.at[src, "oi"] == value


# =========================================================================== 4. null models

def sv_market(n, seed, price=9000.0, vol=0.002, freq="15min", persist=0.97, volvol=0.25, sub=6):
    """A driftless random walk with persistent (stochastic) volatility: no rule has an edge."""
    rng = np.random.default_rng(seed)
    lv = np.zeros(n)
    eps = rng.normal(0, volvol, n)
    for i in range(1, n):
        lv[i] = persist * lv[i - 1] + eps[i]
    sig = vol * np.exp(lv - lv.var() / 2)
    path = np.cumsum(rng.normal(0, 1, (n, sub)) * (sig[:, None] / np.sqrt(sub)), axis=1)
    logc = np.log(price) + np.cumsum(path[:, -1])
    logo = np.concatenate(([np.log(price)], logc[:-1]))
    o, c = np.exp(logo), np.exp(logc)
    hi = np.maximum(np.exp(logo + np.maximum(path.max(axis=1), 0.0)), np.maximum(o, c))
    lo = np.minimum(np.exp(logo + np.minimum(path.min(axis=1), 0.0)), np.minimum(o, c))
    idx = pd.date_range("2019-01-01", periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": 1.0}, index=idx)


def vol_timed(df, seed, mult=1.5, stop=2.0, tp=3.0):
    """Enter when the 14-bar range is 1.5 x its 200-bar median; the SIDE is a coin: no edge."""
    a = range_atr(df)
    hot = (a > mult * a.rolling(200).median()).to_numpy()
    coin = np.random.default_rng(seed).random(len(df)) < 0.5
    return engine.make_signals(df, long=hot & coin, short=hot & ~coin, stop_dist=stop * a, tp_dist=tp * a)


def vol_timed_signal_exit(df, seed, mult=1.5, stop=2.0, hold=12):
    """The same entries, left on an exit SIGNAL 12 bars later (the "duration" null's case)."""
    a = range_atr(df)
    hot = (a > mult * a.rolling(200).median()).to_numpy()
    coin = np.random.default_rng(seed).random(len(df)) < 0.5
    lg, sh = hot & coin, hot & ~coin
    xl = pd.Series(lg, index=df.index).shift(hold, fill_value=False).to_numpy()
    xs = pd.Series(sh, index=df.index).shift(hold, fill_value=False).to_numpy()
    return engine.make_signals(df, long=lg, short=sh, stop_dist=stop * a, exit_long=xl, exit_short=xs)


def clock_entries(df, seed, every=17, stop=2.0, tp=3.0):
    a = range_atr(df)
    k = np.arange(len(df))
    hit = (k % every == 0) & (k > 220)
    coin = np.random.default_rng(seed).random(len(df)) < 0.5
    return engine.make_signals(df, long=hit & coin, short=hit & ~coin, stop_dist=stop * a, tp_dist=tp * a)


def edge_market(n, seed, drift, **kw):
    """sv_market plus a small drift for 8 bars after a marker every 40 bars, in the marker's direction."""
    df = sv_market(n, seed, **kw)
    rng = np.random.default_rng(seed + 5)
    pos = np.arange(250, n - 20, 40)
    sign = rng.choice([-1.0, 1.0], size=len(pos))
    first = df["open"].iloc[0]
    lr = np.diff(np.log(df["close"].to_numpy()), prepend=np.log(first))
    for k in range(1, 9):
        lr[pos + k] += sign * drift
    c = first * np.exp(np.cumsum(lr))
    o = np.concatenate(([first], c[:-1]))
    f = c / df["close"].to_numpy()
    out = pd.DataFrame({"open": o, "high": np.maximum(df["high"].to_numpy() * f, np.maximum(o, c)),
                        "low": np.minimum(df["low"].to_numpy() * f, np.minimum(o, c)), "close": c, "volume": 1.0}, index=df.index)
    out.attrs["pos"], out.attrs["sign"] = pos, sign
    return out


def marker_rule(df, seed, stop=2.0, tp=3.0):
    a = range_atr(df)
    lg, sh = np.zeros(len(df), bool), np.zeros(len(df), bool)
    lg[df.attrs["pos"][df.attrs["sign"] > 0]] = True
    sh[df.attrs["pos"][df.attrs["sign"] < 0]] = True
    return engine.make_signals(df, long=lg, short=sh, stop_dist=stop * a, tp_dist=tp * a)


def rejection_rate(make, n_markets, n_runs, *, costs="exness_base", plan="same_exits", market=sv_market, n=8000,
                   alpha=0.05, **market_kw):
    """Share of independent markets in which the harness's null gives p < alpha."""
    cfg = R.research_config(costs, engine={"time_stop_bars": 12} if plan == "same_exits" else {})
    build = stats.plan_random_entry if plan == "same_exits" else stats.plan_duration_null
    ps = []
    for s in range(n_markets):
        df = market(n, 1000 + s, **market_kw)
        sig = make(df, s)
        res = engine.run_backtest(df, sig, cfg)
        if len(res.trades) >= 30:
            ps.append(build(df, sig, cfg, result=res).run(n_runs, seed=s).p_value)
    assert len(ps) >= 0.8 * n_markets
    return float(np.mean(np.array(ps) < alpha))


HEAVY = dict(price=9000.0, vol=0.002, freq="15min")                           # 15m bars, low price: the spread floor bites
MILD = dict(price=30000.0, vol=0.004, freq="1h", volvol=0.15)                 # 1h bars, milder volatility clustering


def test_ok_null_p_value_is_not_anticonservative_for_clock_entries_or_without_costs():
    # a calibrated test rejects 5 % of true nulls; 30 markets: more than 6 rejections has probability < 0.1 %
    assert rejection_rate(clock_entries, 30, 400, **HEAVY) <= 0.2
    assert rejection_rate(vol_timed, 30, 400, costs="zero", **HEAVY) <= 0.2


def test_ok_small_planted_edge_is_detected():
    make = lambda n, s, **kw: edge_market(n, s, 0.0004, **kw)                 # about +0.3 R per trade net  # noqa: E731
    assert rejection_rate(marker_rule, 20, 400, market=make, **MILD) >= 0.8


# CONFIRMED DEFECT (fails until fixed): the random-entry p-value is ANTI-CONSERVATIVE for a rule
# with NO directional information whose entries sit on high-volatility bars (wide ATR stops).
# R is net of costs, and a fixed-dollar cost is a smaller fraction of a wide stop: the rule
# "beats" random bars only by paying less cost per unit of risk. On driftless markets the test
# rejects at 5 % in (almost) every market on 15m bars at a 9,000 USD price; with zero costs the
# same rule is calibrated (test above).
# Required change: make the null pay the strategy's own cost-in-R (e.g. compare gross R plus
# the strategy's per-trade cost, or draw random entries matched on the stop-distance / ATR
# bucket of the signal bars), and report the gross-R p-value next to the net one.
def test_defect_random_entry_p_value_is_anticonservative_for_volatility_timed_entries():
    rate = rejection_rate(vol_timed, 30, 400, **HEAVY)
    assert rate <= 0.2, f"a zero-edge rule is 'significant' at 5 % in {rate:.0%} of driftless markets"


# CONFIRMED DEFECT (fails until fixed): the same bias in the "duration" null (the model most
# round-1 strategy trials use): a random block is measured in R "with the stop distance of its
# own random bar", so its cost per R is larger than the strategy's.
# Required change: as above (measure a random block with the cost-in-R of the strategy's trade
# it re-places, or match the random bar on stop distance).
# (The zero-cost rate of the same rule is the baseline: on these simulated bars it is itself a
# little above 5 %, because the rule's stop fills at the stop price between two simulated steps
# while a duration block has no stop. That part is a property of the simulation, not claimed as
# a defect; the defect is what switching the costs on adds.)
def test_defect_duration_null_p_value_is_anticonservative_under_costs():
    free = rejection_rate(vol_timed_signal_exit, 40, 400, plan="duration", costs="zero", **MILD)
    rate = rejection_rate(vol_timed_signal_exit, 40, 400, plan="duration", **MILD)
    assert rate <= max(0.2, free + 0.1), (
        f"a zero-edge rule is 'significant' at 5 % in {rate:.0%} of driftless markets with costs, {free:.0%} without")


# CONFIRMED DEFECT (fails until fixed): the trial FUNCTION hands the harness the signals its null
# is built from ("null_signals", also "eligible*"), and nothing compares them with the rule's own
# signals. The zero-edge clock rule of the fixture (honest p-value far from significant) becomes
# "significant" when its function returns null_signals with a quarter of its own stop distance.
# Required change: on the strategy's own signal bars the null signals must carry the strategy's
# own stop / target distances (raise otherwise), the ratio of the median null stop distance to
# the median traded stop distance must be reported and bounded, and null_signals / eligible must
# be declared in the frozen trial (they are part of the test, not of the rule).
def test_defect_trial_function_can_weaken_its_own_null(lab, gold):
    honest = gold.docs["zero_dev"]["null"]
    assert honest["p_value"] > 0.05                                   # same rule, same market, the harness's own null
    try:
        doc = R.evaluate_dev("A_RIG", **lab.kw)
    except R.HarnessError:
        return                                                       # refusing is a correct fix
    assert doc["runs"]["exness_base"]["n_trades"] == gold.docs["zero_dev"]["runs"]["exness_base"]["n_trades"]
    assert doc["null"]["p_value"] > 0.05, (
        f"zero-edge rule: honest null p = {honest['p_value']:.3f}, with its own null_signals p = {doc['null']['p_value']:.2g}")


def test_ok_duration_null_keeps_sides_and_holding_times_together():
    """On a straight price line with zero costs a block earns slope x holding length (minus for a
    short), so EVERY random history must total exactly the strategy's own net R - but only if
    each history re-places the same (side, holding length) pairs."""
    n = 4000
    idx = pd.date_range("2021-01-01", periods=n, freq="1h", tz="UTC")
    o = 100.0 + 0.01 * np.arange(n)
    c = o + 0.01
    df = pd.DataFrame({"open": o, "high": c, "low": o, "close": c, "volume": 1.0}, index=idx)
    lg, sh, xl, xs = (np.zeros(n, bool) for _ in range(4))
    longs = [(100 + 150 * i, h) for i, h in enumerate([3, 7, 12, 5, 9, 14, 4, 11, 6, 13, 8, 10, 15, 16, 2, 17, 18])]
    shorts = [(170 + 150 * i, h) for i, h in enumerate([5, 9, 3, 12, 7, 2, 10])]
    for s, h in longs:
        lg[s], xl[s + h] = True, True
    for s, h in shorts:
        sh[s], xs[s + h] = True, True
    sig = engine.make_signals(df, long=lg, short=sh, stop_dist=pd.Series(1.0, index=idx), exit_long=xl, exit_short=xs)
    cfg = R.research_config("zero")
    res = engine.run_backtest(df, sig, cfg)
    tr = res.trades
    assert len(tr) == 24 and set(tr["exit_reason"]) == {"signal"}
    plan = stats.plan_duration_null(df, sig, cfg, result=res)
    assert (plan.n_long, plan.n_short) == (17, 7)
    assert sorted(plan.holds.tolist()) == sorted((tr["exit_idx"] - tr["entry_idx"]).tolist())
    signed = float(np.sum(np.where(tr["side"] == "long", 1, -1) * (tr["exit_idx"] - tr["entry_idx"]))) * 0.01
    assert tr["r_multiple"].sum() == pytest.approx(signed, abs=1e-9)
    out = plan.run(3000, seed=3)
    placed_all = out.null_n_trades == plan.k
    assert placed_all.mean() > 0.95
    exact = np.isclose(out.null_net_r[placed_all], signed, atol=1e-9)
    # the only exception is documented: a block that runs past the last bar leaves at the last
    # close, i.e. it is held for fewer bars (here 18 of 3000 histories, checked by replaying the draw)
    assert exact.mean() > 0.98
    assert np.abs(out.null_net_r[placed_all] - signed).max() <= 0.01 * plan.holds.max() + 1e-9


def test_ok_random_entry_null_keeps_side_counts_eligibility_and_exit_rule():
    df = T.MARKET.iloc[:4000]
    ctx = SimpleNamespace(features=F)
    raw = T.planted_edge(df, ctx)
    sig = engine.make_signals(df, long=raw["long"], short=raw["short"], stop_dist=raw["stop_dist"], tp_dist=raw["tp_dist"])
    cfg = R.research_config("exness_base", engine={"time_stop_bars": 12})
    res = engine.run_backtest(df, sig, cfg)
    n_long, n_short = int((res.trades["side"] == "long").sum()), int((res.trades["side"] == "short").sum())
    assert n_long > 10 and n_short > 10
    even = (df.index.hour % 2 == 0)
    plan = stats.plan_random_entry(df, sig, cfg, result=res, eligible_long=even)
    assert (plan.n_long, plan.n_short, plan.k) == (n_long, n_short, n_long + n_short)
    # side mix: every history draws exactly the strategy's number of longs (order is random)
    rng = np.random.default_rng(0)
    left = np.full(400, plan.n_long, dtype=np.int64)
    count = np.zeros(400, dtype=np.int64)
    for i in range(plan.k):
        is_long, _ = plan._pick_side(rng, 400, i, left)
        count += is_long
    assert (count == plan.n_long).all()
    # per-side eligibility: a random long can only start on a bar of the long mask
    finite = np.isfinite(raw["stop_dist"].to_numpy())
    finite[-1] = False                                              # no next open to enter on after the last bar
    assert plan.eligible_long == int((even & finite).sum()) and plan.eligible_short == int(finite.sum())
    reach = plan.next_long[plan.next_long < len(df)]
    assert even[reach].all()
    # exit rule: the R the null books for a long started at bar s is the engine's own trade from s
    for s in np.random.default_rng(1).choice(np.flatnonzero(even & finite)[20:-40], 25, replace=False):
        one = np.zeros(len(df), bool)
        one[s] = True
        single = engine.run_backtest(df, engine.make_signals(df, long=one, stop_dist=raw["stop_dist"], tp_dist=raw["tp_dist"]), cfg)
        assert len(single.trades) == 1
        assert plan.r_long[s] == pytest.approx(float(single.trades["r_multiple"].iloc[0]), abs=1e-9)
    out = plan.run(2000, seed=2)
    assert out.null_trades_share > 0.97 and (out.null_n_trades <= plan.k).all()


def test_ok_two_stage_monte_carlo_rule(gold):
    assert [R.required_mc_runs(f) for f in (1, 20, 100, 101, 490, 506)] == [40_000, 40_000, 40_000, 40_400, 196_000, 202_400]
    edge, zero, spent = (gold.docs[k]["null"] for k in ("edge_dev", "zero_dev", "spent_dev"))
    # fewer than 20 exceedances in stage 1 -> an independent stage of 400,000, reported alone
    assert edge["first_stage"]["n_runs"] == 40_000 and edge["first_stage"]["n_exceed"] < 20
    assert edge["stage"] == 2 and edge["n_runs"] == 400_000
    assert edge["p_value"] == pytest.approx((1 + edge["n_exceed"]) / (edge["n_runs"] + 1))
    # a p-value at the Monte Carlo floor is a bound: it is not published
    assert edge["n_exceed"] == 0 and edge["at_floor"] and edge["p_value_published"] is None
    # enough exceedances: one stage, the p-value is published as it is
    assert zero["stage"] == 1 and zero["n_exceed"] >= 20 and zero["n_runs"] == 40_000
    assert zero["p_value_published"] == zero["p_value"] == pytest.approx((1 + zero["n_exceed"]) / 40_001)
    # a forensics-born trial pays for the grid: family 486 + confirmatory, runs = 20 x family / 0.05
    assert spent["family_size"] == 490 and spent["n_runs_required"] == 196_000 and spent["n_runs"] >= 196_000
    assert spent["model"] == "duration" and edge["model"] == "same_exits"


def test_ok_second_monte_carlo_stage_is_independent_of_the_first():
    df = sv_market(4000, 5, **MILD)
    sig = clock_entries(df, 5)
    cfg = R.research_config("exness_base", engine={"time_stop_bars": 12})
    plan = stats.plan_random_entry(df, sig, cfg, result=engine.run_backtest(df, sig, cfg))
    a, b, a2 = plan.run(2000, seed=11), plan.run(2000, seed=12), plan.run(2000, seed=11)
    assert np.array_equal(a.null_net_r, a2.null_net_r)                           # reproducible
    assert abs(np.corrcoef(a.null_net_r, b.null_net_r)[0, 1]) < 0.08             # seed + 1: other histories


# =========================================================================== 5. gate arithmetic

def test_ok_profit_factor_drawdown_and_trade_count_by_hand():
    idx = pd.date_range("2021-01-01", periods=40, freq="1h", tz="UTC")
    o = np.full(40, 100.0)
    c, h, l = o.copy(), o + 0.5, o - 0.5
    h[5], c[5] = 104.0, 103.5                       # trade 1: in at 100 (bar 3), target 103 hit on bar 5
    o[6:], c[6:], h[6:], l[6:] = 103.5, 103.5, 104.0, 103.0
    l[13], c[13] = 100.0, 100.5                     # trade 2: in at 103.5 (bar 11), stop 101.5 hit on bar 13
    o[14:], c[14:], h[14:], l[14:] = 100.5, 100.5, 101.0, 100.0
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1.0}, index=idx)
    lg = np.zeros(40, bool)
    lg[[2, 10]] = True
    sig = engine.make_signals(df, long=lg, stop_dist=pd.Series(2.0, index=idx), tp_dist=pd.Series(3.0, index=idx))
    res = engine.run_backtest(df, sig, R.research_config("zero", sides="long"))
    s = R._run_summary(res)
    # 1 % of 10,000 over a 2.00 stop = 50 BTC -> +150; then 1 % of 10,150 = 101.5 lost
    assert res.trades["pnl"].tolist() == pytest.approx([150.0, -101.5])
    assert s["n_trades"] == 2 and s["net_profit"] == pytest.approx(48.5)
    assert s["profit_factor"] == pytest.approx(150.0 / 101.5)
    assert s["max_drawdown_pct"] == pytest.approx(101.5 / 10_150 * 100)
    assert s["expectancy_r"] == pytest.approx((1.5 - 1.0) / 2)


def test_ok_reported_metrics_equal_a_recomputation_from_trades_and_equity():
    df = T.MARKET.iloc[:6000]
    raw = T.planted_edge(df, SimpleNamespace(features=F))
    sig = engine.make_signals(df, long=raw["long"], short=raw["short"], stop_dist=raw["stop_dist"], tp_dist=raw["tp_dist"])
    res = engine.run_backtest(df, sig, R.research_config("exness_base", engine={"time_stop_bars": 12}))
    s, tr = R._run_summary(res), res.trades
    pnl = tr["pnl"].to_numpy()
    assert s["n_trades"] == len(tr) > 100
    assert s["profit_factor"] == pytest.approx(pnl[pnl > 0].sum() / -pnl[pnl < 0].sum())
    assert s["net_profit"] == pytest.approx(pnl.sum()) and s["final_equity"] == pytest.approx(10_000 + pnl.sum())
    eq = res.equity.to_numpy()
    assert s["max_drawdown_pct"] == pytest.approx(float(np.max(1 - eq / np.maximum.accumulate(eq))) * 100, rel=1e-6)
    np.testing.assert_allclose(tr["r_multiple"], tr["pnl"] / tr["risk_usd"], rtol=1e-9)
    assert s["expectancy_r"] == pytest.approx(tr["r_multiple"].mean())
    assert (tr["pnl"] < tr["pnl_gross"]).all()                                   # every trade pays costs


def _gate1_input(n=250, pf=1.3, dd=12.0, net=500.0, net2=100.0, plateau=(True, True), ci_low=None, beats=None):
    return {"runs": {"exness_base": {"n_trades": n, "profit_factor": pf, "max_drawdown_pct": dd, "net_profit": net},
                     "stress2x": {"net_profit": net2}},
            "bootstrap": {"mean_daily_return": {"ci_low": ci_low}}, "buy_hold": {"outperforms": beats},
            "plateau": [{"positive": p} for p in plateau]}


def test_ok_gate_1_thresholds_by_hand():
    ok = lambda tf=60, **kw: R._gate1(_gate1_input(**kw), tf)["passed"]         # noqa: E731
    assert ok() and ok(n=200, pf=1.15, dd=20.0, net=0.01, net2=0.01)
    assert not ok(n=199) and not ok(pf=1.1499) and not ok(dd=20.01) and not ok(net=0.0) and not ok(net2=0.0)
    assert not ok(pf=None) and not ok(pf=math.nan)
    assert not ok(plateau=(True, False))                                        # one losing neighbour: no plateau
    # 4h and above: 100 trades are enough; 40..99 trades = the slow track with its two extra conditions
    assert ok(tf=240, n=100) and not ok(tf=60, n=100)
    assert not ok(tf=240, n=99) and not ok(tf=240, n=99, ci_low=0.001) and not ok(tf=240, n=99, beats=True)
    assert ok(tf=240, n=99, ci_low=0.001, beats=True) and ok(tf=240, n=40, ci_low=0.001, beats=True)
    assert not ok(tf=240, n=39, ci_low=0.001, beats=True) and not ok(tf=240, n=99, ci_low=0.0, beats=True)
    slow = R._gate1(_gate1_input(n=60, ci_low=0.001, beats=True), 240)
    assert slow["track"] == "slow_small_sample" and slow["small_sample"] is True
    assert R.GATES[2] == {"pf_min": 1.10, "max_year_share_pct": 60.0} and R.GATES[3]["min_positive_share"] == 0.60
    assert R.GATES[4] == {"alpha": 0.05, "dsr_min": 0.95} and R.GATES[6]["pf_min"] == 1.0


def test_ok_year_share_arithmetic_and_its_reading():
    dev = {"2021": {"net_r": 10.0}, "2022": {"net_r": -4.0}}
    val = {"2023": {"net_r": 6.0}}
    # best year over the sum of the POSITIVE years, DEV and VAL pooled: 10 / 16
    assert R._year_share_r(dev, val) == pytest.approx(62.5)
    # (the stricter readings: 10 / 12 = 83.3 % of the NET total; VAL alone = 100 %. See the review notes.)
    assert R._year_share_r(val) == pytest.approx(100.0)
    assert math.isnan(R._year_share_r({"2021": {"net_r": -1.0}}))


def test_ok_holm_by_hand_and_early_readings_are_conservative():
    out = stats.holm_bonferroni([0.01, 0.04, 0.03])
    assert out["adjusted"].tolist() == pytest.approx([0.03, 0.06, 0.06]) and out["reject"].tolist() == [True, False, False]
    wide = stats.holm_bonferroni([0.01, 0.04, 0.03], n_tests=10)                # 7 unseen tests counted as larger
    assert wide["adjusted"].tolist() == pytest.approx([0.10, 0.32, 0.27])
    assert stats.holm_bonferroni([0.0001], n_tests=490)["adjusted"][0] == pytest.approx(0.049)
    # the harness adjusts a trial with the p-values known SO FAR: that reading is never smaller
    # than the final Holm value once every trial of the family has been run
    rng = np.random.default_rng(4)
    for _ in range(300):
        m = int(rng.integers(2, 21))
        p = rng.uniform(0, 0.02, m) ** rng.uniform(0.5, 2.0)
        final = stats.holm_bonferroni(p)["adjusted"]
        known = rng.random(m) < 0.5
        known[0] = True
        early = stats.holm_bonferroni(p[known], n_tests=m)["adjusted"][0]
        assert early >= final[0] - 1e-15


def test_ok_deflated_sharpe_by_hand():
    sr, n, skew, kurt, trials = 0.11, 730, -0.4, 5.5, 24
    got = stats.deflated_sharpe_ratio(n_trials=trials, sr=sr, n=n, skew=skew, kurt=kurt)
    sd = math.sqrt(1.0 / (n - 1))
    gamma = 0.5772156649015329
    sr0 = sd * ((1 - gamma) * sps.norm.ppf(1 - 1 / trials) + gamma * sps.norm.ppf(1 - 1 / (trials * math.e)))
    want = sps.norm.cdf((sr - sr0) * math.sqrt(n - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr * sr))
    assert got["sr_expected_max"] == pytest.approx(sr0, rel=1e-9) and got["dsr"] == pytest.approx(want, rel=1e-9)
    assert got["sr_std_source"] == "null_approx" and got["n_trials"] == trials
    more = stats.deflated_sharpe_ratio(n_trials=510, sr=sr, n=n, skew=skew, kurt=kurt)
    assert more["dsr"] < got["dsr"]                                               # more trials: harder to pass
    moments = stats.sharpe_moments(np.array([0.01, -0.02, 0.03, 0.00, 0.015]))
    x = np.array([0.01, -0.02, 0.03, 0.00, 0.015])
    assert moments["sr"] == pytest.approx(x.mean() / x.std(ddof=1)) and moments["kurt"] == pytest.approx(sps.kurtosis(x, fisher=False))


def test_ok_minimum_balance_by_hand():
    stops = np.arange(100.0, 1001.0, 100.0)                                       # ten trades, stops 100..1000 USD per BTC
    out = R.min_balance_analysis(stops)
    # 0.01 BTC x stop = 1..10 USD at risk; at 1 % that needs a balance of 100..1000 USD
    assert out["balance_for_all"] == pytest.approx(1000.0) and out["balance_for_half"] == pytest.approx(500.0)
    assert out["balance_for_target"] == pytest.approx(900.0)                      # the 9th of 10 = 90 %
    assert out["share_placeable"] == pytest.approx({"100": 0.1, "500": 0.5, "1000": 1.0, "2000": 1.0, "5000": 1.0, "10000": 1.0})
    assert out["median_risk_at_min_lot_usd"] == pytest.approx(5.5)
    eleven = R.min_balance_analysis(np.arange(100.0, 1101.0, 100.0))             # ceil(0.9 x 11) = 10th of 11
    assert eleven["balance_for_target"] == pytest.approx(1000.0)


def test_ok_holm_family_of_the_gate_4_result(gold):
    g4 = gold.docs["edge_robust"]["gate4"]
    fam = g4["family"]
    assert (fam["confirmatory"], fam["plateau"], fam["holm"]) == (4, 4, 4)
    raw = gold.docs["edge_dev"]["null"]["p_value"]
    others = [gold.docs["zero_dev"]["null"]["p_value"]]                           # the other confirmatory DEV result on file then
    want = stats.holm_bonferroni([raw] + others, n_tests=4)["adjusted"][0]
    assert g4["raw_p"] == raw and g4["holm_adjusted_p"] == pytest.approx(want) == pytest.approx(4 * raw)
    spent = gold.docs["spent_robust"]["gate4"]
    assert spent["family"]["holm"] == 490 and spent["holm_adjusted_p"] == pytest.approx(490 * spent["raw_p"])


# CONFIRMED DEFECT (fails until fixed): gate 4 passes on "Holm p < 0.05 OR Deflated Sharpe >
# 0.95". For a hypothesis born from the forensic grid (denominator "forensics_486") the Holm
# route pays for 486 + confirmatory tests, but the Deflated Sharpe route still counts only
# confirmatory + plateau trials (8 here). The strict exception of amendment 1 item 2 is thereby
# optional: such a trial can pass gate 4 through the small-family DSR alone.
# Required change: for a "forensics_486" trial the DSR must use at least the forensic
# denominator as n_trials (or the DSR route must be closed for these trials). This needs a
# one-line protocol clarification by the owner, because item 2 words the DSR family generally.
def test_defect_deflated_sharpe_route_ignores_the_forensics_denominator(gold):
    g4 = gold.docs["spent_robust"]["gate4"]
    assert g4["family"]["holm"] == 490
    assert g4["deflated_sharpe"]["n_trials"] >= 490, (
        f"forensics-born trial: Holm over {g4['family']['holm']} tests, Deflated Sharpe over only "
        f"{g4['deflated_sharpe']['n_trials']} trials")
