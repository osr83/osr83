"""Schema and consistency checks of the REAL round-1 pre-registration.

Checked: ``research/prereg/round1.json`` against the shared contract (the fields of a trial,
ids, caps, tier / denominator / VAL status / HOLDOUT eligibility, module and function
identifiers) and against what ``btcpro.quant.research`` really supports (engine block, null
models, declared null inputs, timeframes, data loaders, rule-level numbers). When
``research/prereg/round1.lock.json`` exists it must freeze exactly this file.

NOT done here: no market data is loaded, no trial is evaluated, no outcome is computed, no
module of ``research.round1`` is imported (its source is only parsed), and the real file is
never frozen (the freeze test works on a copy inside ``tmp_path`` with synthetic bars).
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
import keyword
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from btcpro.quant import data as D
from btcpro.quant import registry
from btcpro.quant import research as R
from btcpro.quant import stats as S

ROOT = Path(__file__).resolve().parent.parent
PREREG = ROOT / "research" / "prereg" / "round1.json"
LOCK = ROOT / "research" / "prereg" / "round1.lock.json"
REGISTRY = ROOT / "research" / "trials.jsonl"

# the shared contract: every trial carries every one of these
TRIAL_FIELDS = {
    "id": str, "family": str, "tier": str, "kind": str, "title_ar": str, "timeframe": str, "sides": str,
    "module": str, "function": str, "params": dict, "plateau": list,
    "entry_rule": str, "exit_rule": str, "stop_rule": str, "data_needs": list, "effective_dev_start": str,
    "val_status": str, "holdout_eligible": bool, "denominator": str, "null_model": str,
    "expected_trades_dev": int, "falsification": str, "source": str, "notes": str,
}
OPTIONAL_TRIAL_FIELDS = {"engine": dict, "source_sample": dict, "null_inputs": list, "null_stop_ratio_bounds": list,
                         "regime_restriction": dict}
ANALYSIS_FIELDS = {"id": str, "track": str, "question": str, "method": str, "metric": str, "baselines": list,
                   "adoption_rule": str, "data_needs": list, "notes": str}
CAPS = {"confirmatory": 24, "exploratory": 30, "plateau": 6}
DATA_LOADERS = {"klines": "klines", "funding": "funding", "metrics": "metrics", "macro": "macro"}
DATA_STARTS = {"funding": "2020-01-01", "metrics": "2020-09-01"}          # protocol amendment 1, item 7
# the keys of the "rules" block the harness read when the file was written (later harness keys are not required)
HARNESS_RULE_KEYS = (
    "initial_capital", "risk_pct", "max_leverage", "mc_runs", "mc_runs_deep", "mc_min_exceed", "bootstrap_runs",
    "forensics_denominator", "min_lot", "contract_size", "balances", "wf_train_days", "wf_test_days",
    "spent_year_share_binding", "lookahead_signal_cuts", "lookahead_random_cuts", "lookahead_hook_cuts",
    "diag_event_cuts", "diag_random_cuts", "seed")
# what a trial function may hand to ITS OWN null model, and which trials declared it (part of the test, so pre-registered)
DECLARED_NULL_INPUTS = {
    "F4a_nyopen_first60_momentum_30m_long_short": {"eligible"},
    "F4b_orb30_breakout_15m_long_short": {"eligible", "null_signals"},
    "F6a_flow_reversal_15m_long_short": {"eligible_long", "eligible_short"},
    "F6b_flow_reversal_1h_long_short": {"eligible_long", "eligible_short"},
    "F6c_fade_breakout_1h_long_short": {"null_signals"},
    "F14c_phase2_momentum_1h_long_lowvol": {"eligible_long"},
}
ARABIC = re.compile(r"[؀-ۿ]")
TRIAL_ID = re.compile(r"^F(\d+)[a-z]_[a-z0-9_]+$")
FAMILY_ID = re.compile(r"^F(\d+)_[a-z0-9_]+$")
MODULE = re.compile(r"^research\.round1\.f(\d+)_[a-z][a-z0-9_]*$")
FUNCTION = re.compile(r"^[a-z][a-z0-9_]*$")


@pytest.fixture(scope="module")
def doc() -> dict:
    return R.load_prereg(1)                       # raises PreregError listing every schema problem


@pytest.fixture(scope="module")
def trials(doc) -> list:
    return doc["trials"]


@pytest.fixture(scope="module")
def by_id(trials) -> dict:
    return {t["id"]: t for t in trials}


def _file_sha() -> str:
    return hashlib.sha256(PREREG.read_bytes()).hexdigest()


def _declared_null_inputs(trial) -> set:
    """Keys the harness accepts from this trial's function for its own null model."""
    everything = dict.fromkeys(R._NULL_KEYS, True)
    return set(R._NULL_KEYS) - set(R._undeclared_null_inputs(trial, everything))


def _harness_rules(doc) -> dict:
    return {k: v for k, v in doc["rules"].items() if k in R.DEFAULT_RULES and v is not None}


def _version(text: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", text)[:2])


# ------------------------------------------------------------------------------------------ the file itself

def test_the_real_file_is_utf8_json_that_the_harness_loads_and_validates(doc):
    raw = PREREG.read_bytes()
    assert json.loads(raw.decode("utf-8")) == doc
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r\n" not in raw          # the hash is over the bytes: no BOM, no CRLF
    assert R.validate_prereg(doc) == []
    assert doc["round"] == 1 and set(doc) >= {"round", "created_utc", "rules", "trials", "analyses"}
    assert R.prereg_sha256(1) == _file_sha()
    assert pd.Timestamp(doc["created_utc"]).tzinfo is not None
    assert doc["rules"].get("analysis_only"), "the project is analysis-only: the file says so"


def test_every_trial_has_every_contract_field_with_the_right_type(trials):
    for t in trials:
        tid = t.get("id")
        missing = sorted(set(TRIAL_FIELDS) - set(t))
        assert not missing, f"{tid}: missing contract fields {missing}"
        unknown = sorted(set(t) - set(TRIAL_FIELDS) - set(OPTIONAL_TRIAL_FIELDS))
        assert not unknown, f"{tid}: fields outside the contract {unknown}"
        for key, kind in {**TRIAL_FIELDS, **OPTIONAL_TRIAL_FIELDS}.items():
            if key not in t:
                continue
            value = t[key]
            assert isinstance(value, kind) and not (kind is int and isinstance(value, bool)), f"{tid}.{key}: {type(value).__name__}"
            if kind is str:
                assert value.strip(), f"{tid}.{key} is empty"
        assert ARABIC.search(t["title_ar"]), f"{tid}.title_ar is not Arabic"
        assert t["expected_trades_dev"] > 0, tid
        assert t["tier"] in ("confirmatory", "exploratory") and t["kind"] in ("strategy", "diagnostic", "stratified"), tid
        assert t["sides"] in ("long", "short", "long_short") and t["val_status"] in ("independent", "spent"), tid
        assert t["denominator"] in ("confirmatory", "forensics_486"), tid
        assert all(isinstance(p, dict) for p in t["plateau"]), tid


def test_trial_ids_are_unique_identifiers_that_carry_their_family(trials, doc):
    ids = [t["id"] for t in trials]
    assert len(ids) == len(set(ids)), [i for i, n in Counter(ids).items() if n > 1]
    lower = [i.lower() for i in ids]
    assert len(lower) == len(set(lower)), "two ids differ only by letter case (result files would collide on some file systems)"
    for t in trials:
        m, f = TRIAL_ID.match(t["id"]), FAMILY_ID.match(t["family"])
        assert m and R.ID_RE.match(t["id"]), f"{t['id']}: id must look like F<n><letter>_<snake_case>"
        assert f, f"{t['id']}: family {t['family']!r} must look like F<n>_<snake_case>"
        assert m.group(1) == f.group(1), f"{t['id']} is filed under family {t['family']}"
    numbers = {FAMILY_ID.match(t["family"]).group(1): t["family"] for t in trials}
    assert len(numbers) == len({t["family"] for t in trials}), "two families share a number"
    analysis_ids = [a["id"] for a in doc["analyses"]]
    assert len(analysis_ids) == len(set(analysis_ids)) and not set(analysis_ids) & set(ids)


def test_caps_and_rule_level_counts_agree_with_the_trials_and_the_harness(doc, trials):
    rules = doc["rules"]
    n_conf = sum(t["tier"] == "confirmatory" for t in trials)
    n_expl = sum(t["tier"] == "exploratory" for t in trials)
    n_plateau = sum(len(t["plateau"]) for t in trials if t["tier"] == "confirmatory")
    assert n_conf + n_expl == len(trials)
    assert 0 < n_conf <= CAPS["confirmatory"] and n_expl <= CAPS["exploratory"]
    assert all(len(t["plateau"]) <= CAPS["plateau"] for t in trials)
    caps = rules["caps"]
    assert (caps["confirmatory_max"], caps["exploratory_max"], caps["plateau_neighbours_max_per_trial"]) == (
        CAPS["confirmatory"], CAPS["exploratory"], CAPS["plateau"])
    assert rules["plateau"]["max_per_trial"] == CAPS["plateau"]

    mt = rules["multiple_testing"]
    assert (mt["n_confirmatory"], mt["n_exploratory"], mt["n_plateau_neighbours_confirmatory"]) == (n_conf, n_expl, n_plateau)
    assert mt["deflated_sharpe_n_trials"] == n_conf + n_plateau
    grid = rules["forensics_denominator"]
    assert mt["forensic_grid_lines"] == mt["registry_lines_before_round1"] == grid >= R.DEFAULT_RULES["forensics_denominator"]
    assert mt["forensics_denominator"] == grid + n_conf
    assert mt["bonferroni_first_step_threshold"] == pytest.approx(0.05 / n_conf, abs=5e-7)
    assert mt["forensics_threshold"] == pytest.approx(0.05 / (grid + n_conf), rel=1e-3)
    assert R.family_sizes(1) == {"confirmatory": n_conf, "plateau": n_plateau, "forensics": grid + n_conf, "forensics_grid": grid}

    mc = rules["monte_carlo"]
    assert mc["n_runs_stage1"] == {"confirmatory": R.required_mc_runs(n_conf), "forensics_486": R.required_mc_runs(grid + n_conf)}
    assert mc["n_runs_stage2"] == rules["mc_runs_deep"] == R.MC_DEEP_FLOOR and rules["mc_runs"] == R.MC_FLOOR
    assert mc["seed"] == rules["seed"]

    counts = {}
    for t in trials:
        counts.setdefault(t["family"], {"confirmatory": 0, "exploratory": 0})[t["tier"]] += 1
    assert rules["family_counts"] == counts
    assert rules["plateau"]["count_per_confirmatory_trial"] == {
        t["id"]: len(t["plateau"]) for t in trials if t["tier"] == "confirmatory" and t["plateau"]}


def test_tier_denominator_val_status_and_holdout_eligibility_are_consistent(trials):
    for t in trials:
        tid = t["id"]
        if t["holdout_eligible"]:
            assert t["tier"] == "confirmatory" and t["kind"] == "strategy", f"{tid}: only confirmatory strategies reach HOLDOUT"
        if t["denominator"] == "forensics_486":
            assert t["val_status"] == "spent", f"{tid}: a hypothesis born from the forensics has no independent VAL"
        if t["tier"] == "confirmatory" and t["kind"] == "strategy":
            assert t["plateau"], f"{tid}: a confirmatory strategy needs plateau neighbours (gate 1)"
            m = re.search(r"Trade-count gate: >= (\d+)", t["falsification"])
            g = R.GATES[1]
            need = g["min_trades_htf"] if D.TF_MINUTES[D.canon_tf(t["timeframe"])] >= g["htf_minutes"] else g["min_trades"]
            assert m and int(m.group(1)) == need, f"{tid}: the trade-count gate in the text is not the harness's ({need})"
        if t["kind"] != "strategy":
            assert not t["plateau"] and "engine" not in t, f"{tid}: plateau and engine belong to strategy trials"
    eligible = [t["id"] for t in trials if t["holdout_eligible"]]
    assert eligible, "no trial could ever reach gate 6"
    # the forensic denominator is the single strict exception of amendment 1 item 2: it must not be empty by accident
    assert any(t["denominator"] == "forensics_486" for t in trials)


def test_gate_numbers_written_in_the_file_are_the_harness_constants(doc):
    g = doc["rules"]["gates"]
    h = R.GATES
    assert g["gate1_dev"]["min_trades"]["timeframe_below_4h"] == h[1]["min_trades"]
    assert g["gate1_dev"]["min_trades"]["timeframe_4h_or_more"] == h[1]["min_trades_htf"]
    assert g["gate1_dev"]["min_trades"]["slow_track_4h_or_more"].startswith(f"{h[1]['min_trades_slow']}..")
    assert g["gate1_dev"]["net_profit_factor_min_exness_base"] == h[1]["pf_min"]
    assert g["gate1_dev"]["max_drawdown_pct_max"] == h[1]["max_drawdown_pct"]
    assert g["gate1_dev"]["net_profit_positive_under"] == list(R.ADOPTION_PRESETS)
    assert g["gate2_val"]["net_profit_factor_min"] == h[2]["pf_min"]
    assert g["gate2_val"]["net_profit_positive_under"] == list(R.ADOPTION_PRESETS)
    assert doc["rules"]["wf_train_days"] == 365 and doc["rules"]["wf_test_days"] == 180
    assert doc["rules"]["risk_pct"] == 1.0 and 0 < doc["rules"]["max_leverage"] <= R.DEFAULT_RULES["max_leverage"]


# ------------------------------------------------------------------------------------------ code identifiers

def _top_level_function(path: Path, name: str):
    """(found as a def, bound at module level at all) without importing the module."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    bound = False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node, True
        if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == name for x in node.targets):
            bound = True
        if isinstance(node, (ast.Import, ast.ImportFrom)) and any((a.asname or a.name.split(".")[0]) == name for a in node.names):
            bound = True
    return None, bound


def _accepts(node, leading: int, keys: set, tid: str) -> None:
    """The harness calls fn(<leading positional arguments>, **params): the signature must take it."""
    a = node.args
    positional = [x.arg for x in a.posonlyargs + a.args]
    assert len(positional) >= leading or a.vararg is not None, f"{tid}: {node.name} must take {leading} leading arguments"
    named = positional[leading:] + [x.arg for x in a.kwonlyargs]
    if a.kwarg is None:
        assert keys <= set(named), f"{tid}: {node.name} does not accept the params {sorted(keys - set(named))}"
    n_defaults = len(a.defaults)
    required = [n for n in positional[leading:len(positional) - n_defaults] if n not in positional[:leading]]
    required += [x.arg for x, dflt in zip(a.kwonlyargs, a.kw_defaults) if dflt is None]
    assert set(required) <= keys, f"{tid}: {node.name} requires {sorted(set(required) - keys)}, which the frozen params do not give"


def test_modules_and_functions_are_identifiers_inside_research_round1(trials, by_id):
    assert (ROOT / "research" / "round1" / "__init__.py").is_file() and (ROOT / "research" / "__init__.py").is_file()
    family_module = {}
    for t in trials:
        tid = t["id"]
        m = MODULE.match(t["module"])
        assert m, f"{tid}: module {t['module']!r} must be research.round1.f<n>_<name> (the harness refuses any other package)"
        assert m.group(1) == FAMILY_ID.match(t["family"]).group(1), f"{tid}: module {t['module']} belongs to another family"
        assert all(p.isidentifier() and not keyword.iskeyword(p) for p in t["module"].split(".")), tid
        assert FUNCTION.match(t["function"]) and not keyword.iskeyword(t["function"]), f"{tid}: function {t['function']!r}"
        assert family_module.setdefault(t["family"], t["module"]) == t["module"], f"{tid}: one module per family"
        assert all(isinstance(k, str) and k.isidentifier() and not keyword.iskeyword(k) for k in t["params"]), \
            f"{tid}: params are passed as keyword arguments"
    assert len(set(family_module.values())) == len(family_module), "two families share a module"

    # once a family module exists, the registered function must be in it with a signature the harness can call
    for t in trials:
        path = ROOT.joinpath(*t["module"].split(".")).with_suffix(".py")
        if not path.is_file():
            continue
        node, bound = _top_level_function(path, t["function"])
        assert bound, f"{t['id']}: {t['module']} has no top-level {t['function']}"
        if node is not None:
            keys = set(t["params"]) | {k for p in t["plateau"] for k in p}
            _accepts(node, 2 if t["kind"] == "strategy" else 1, keys, t["id"])


def test_code_references_in_the_text_resolve(doc):
    """Every btcpro.quant.<module>.<name> the file names (features, null models, helpers) exists."""
    text = json.dumps(doc, ensure_ascii=False)
    refs = sorted(set(re.findall(r"btcpro\.quant\.[a-z_]+(?:\.[A-Za-z_][A-Za-z0-9_]*)?", text)))
    assert len(refs) >= 10, refs
    for ref in refs:
        parts = ref.split(".")
        mod = importlib.import_module(".".join(parts[:3]))
        if len(parts) > 3:
            assert hasattr(mod, parts[3]), f"the file names {ref}, which does not exist"
    named = re.search(r"HARNESS_VERSION (\d+\.\d+)", doc["rules"]["harness"]["module"])
    assert named and _version(named.group(1)) <= _version(R.HARNESS_VERSION), \
        "the file was written against a harness newer than the code"


# ------------------------------------------------------------------------------------------ what the harness supports

def test_timeframes_data_needs_and_start_dates_exist_in_the_data_layer(trials):
    lo, hi = D.split_bounds("dev")
    for t in trials:
        tid = t["id"]
        tf = D.canon_tf(t["timeframe"])
        assert tf in D.TF_MINUTES and D.TF_MINUTES[tf] >= 5, f"{tid}: the research context has no 1-minute bars on DEV"
        needs = t["data_needs"]
        assert needs and needs[0] == "klines" and len(needs) == len(set(needs)), f"{tid}: data_needs {needs}"
        for need in needs:
            assert need in DATA_LOADERS and callable(getattr(R.ResearchContext, DATA_LOADERS[need], None)), f"{tid}: {need}"
        start = pd.Timestamp(t["effective_dev_start"], tz="UTC")
        assert lo <= start < hi, f"{tid}: effective_dev_start outside DEV"
        for need, first in DATA_STARTS.items():
            if need in needs:
                assert start >= pd.Timestamp(first, tz="UTC"), f"{tid}: {need} does not exist before {first}"
        if set(needs) == {"klines"}:
            assert start < lo + pd.Timedelta(days=60), f"{tid}: a klines-only trial needs a warm-up, not a late start"


def test_engine_blocks_and_sides_are_accepted_by_the_harness(doc, trials):
    rules = _harness_rules(doc)
    allowed = set(R.ENGINE_WHITELIST) - {"position_hook"}
    for t in trials:
        engine = t.get("engine") or {}
        assert set(engine) <= allowed, f"{t['id']}: engine keys {sorted(set(engine) - allowed)}"
        cfg = R.research_config("exness_base", sides=t["sides"], engine=engine, rules=rules)
        assert float(cfg.risk_pct) == 1.0 and float(cfg.initial_capital) == rules["initial_capital"], t["id"]
        for key, value in engine.items():
            assert getattr(cfg, key) == value, f"{t['id']}: engine.{key} did not reach the configuration"
        if "side_mode" in t["params"]:
            assert t["params"]["side_mode"] == t["sides"], f"{t['id']}: side_mode repeats sides"
            assert all(p.get("side_mode", t["sides"]) == t["sides"] for p in t["plateau"]), f"{t['id']}: a neighbour changes the side"


def test_null_models_named_in_the_trials_are_the_ones_the_harness_will_choose(doc, trials):
    assert callable(S.plan_random_entry) and callable(S.plan_duration_null) and callable(S.matched_exposure_buy_hold)
    text_rules = doc["rules"]["null_models"]
    assert {"same_exits", "duration", "buy_and_hold_same_exposure", "matched_control", "bucket_split"} <= set(text_rules)
    for t in trials:
        named = R._named_null_model(t["null_model"])
        if t["kind"] == "strategy":
            assert named in ("duration", "same_exits"), f"{t['id']}: the null_model text names no harness null model"
            if (t.get("engine") or {}).get("on_opposite", "ignore") != "ignore":
                assert named == "duration", f"{t['id']}: with on_opposite set the harness uses the duration null"
        else:
            assert named is None and "permutation" in t["null_model"] and "bootstrap" in t["null_model"], \
                f"{t['id']}: diagnostics and stratified trials are judged by the placebo test (bootstrap CI + label permutation)"
        declared = _declared_null_inputs(t)
        assert declared == DECLARED_NULL_INPUTS.get(t["id"], set()), \
            f"{t['id']}: declared null inputs {sorted(declared)} (a quoted key in null_model declares it)"
        if declared:
            assert t["kind"] == "strategy"
        if "null_stop_ratio_bounds" in t:
            low, high = t["null_stop_ratio_bounds"]
            assert 0 < low < high
    assert set(DECLARED_NULL_INPUTS) <= {t["id"] for t in trials}


def test_plateau_neighbours_are_full_distinct_parameter_sets(trials):
    for t in trials:
        seen = []
        for p in t["plateau"]:
            assert set(p) == set(t["params"]), f"{t['id']}: a neighbour must give every parameter (it is merged over params)"
            assert p != t["params"], f"{t['id']}: a neighbour equals the primary parameters"
            assert p not in seen, f"{t['id']}: duplicate neighbour"
            seen.append(p)
            assert all(type(p[k]) is type(t["params"][k]) or isinstance(p[k], (int, float)) and isinstance(t["params"][k], (int, float))
                       for k in p), f"{t['id']}: a neighbour changes the type of a parameter"


def test_diagnostic_and_stratified_trials_name_their_outcomes(trials):
    for t in trials:
        if t["kind"] == "strategy":
            continue
        outcomes, primary = t["params"].get("outcomes"), t["params"].get("primary")
        assert isinstance(outcomes, list) and outcomes and len(outcomes) == len(set(outcomes)), t["id"]
        assert all(isinstance(c, str) and c.isidentifier() for c in outcomes), t["id"]
        assert primary in outcomes and outcomes[0] == primary, f"{t['id']}: the primary outcome comes first"
        if t["kind"] == "stratified":
            assert primary == "r_multiple", t["id"]
        else:
            assert re.fullmatch(r"fwd_\d+", primary), f"{t['id']}: primary outcome {primary!r}"
            assert t["sides"] in ("long", "short", "long_short")


def test_stratified_trials_pin_their_registered_parent(trials, by_id):
    stratified = [t for t in trials if t["kind"] == "stratified"]
    assert stratified
    for t in stratified:
        p = t["params"]
        parent = by_id.get(p.get("parent_trial"))
        assert parent is not None and parent["kind"] == "strategy", f"{t['id']}: parent {p.get('parent_trial')!r}"
        assert p["parent_module"] == parent["module"] and p["parent_function"] == parent["function"], t["id"]
        assert p["parent_params"] == parent["params"] and p["parent_sides"] == parent["sides"], t["id"]
        assert p["parent_engine"] == parent.get("engine", {}), t["id"]
        assert (t["timeframe"], t["val_status"], t["denominator"]) == (parent["timeframe"], parent["val_status"], parent["denominator"]), \
            f"{t['id']}: timeframe, VAL status and denominator are inherited from the parent"
        assert pd.Timestamp(t["effective_dev_start"]) >= pd.Timestamp(parent["effective_dev_start"]), t["id"]
        assert isinstance(p.get("min_bucket"), int) and p["min_bucket"] >= 30, t["id"]
        R.research_config("exness_base", sides=p["parent_sides"], engine=p["parent_engine"])      # raises if not accepted


def test_harness_rule_keys_are_present_and_known(doc):
    rules = doc["rules"]
    for key in HARNESS_RULE_KEYS:
        assert key in rules, f"rules.{key} is missing"
        assert key in R.DEFAULT_RULES, f"rules.{key} is no longer read by the harness"
        default = R.DEFAULT_RULES[key]
        if rules[key] is not None and default is not None:
            assert isinstance(rules[key], type(default)) or isinstance(rules[key], (int, float)) and isinstance(default, (int, float)), key
    effective = R._rules(doc)
    assert effective["forensics_denominator"] == rules["forensics_denominator"]
    assert effective["spent_year_share_binding"] is True
    assert effective["lookahead_hook_cuts"] >= R.DEFAULT_RULES["lookahead_hook_cuts"]
    assert effective["seed"] == rules["seed"]


def test_analyses_have_their_fields(doc):
    analyses = doc["analyses"]
    assert analyses
    for a in analyses:
        missing = sorted(set(ANALYSIS_FIELDS) - set(a))
        assert not missing, f"{a.get('id')}: missing {missing}"
        for key, kind in ANALYSIS_FIELDS.items():
            assert isinstance(a[key], kind), f"{a['id']}.{key}"
        assert R.ID_RE.match(a["id"]) and re.match(r"^[RM]\d+_", a["id"]), a["id"]
        assert a["track"] in ("regime", "ml"), a["id"]
        assert set(a["data_needs"]) <= set(DATA_LOADERS), a["id"]
        assert a["id"].startswith("R") == (a["track"] == "regime"), a["id"]


# ------------------------------------------------------------------------------------------ the freeze

def test_the_lock_when_it_exists_freezes_exactly_this_file(doc, trials):
    sha = _file_sha()
    if not LOCK.exists():
        # not frozen yet: nothing can be evaluated, and the harness says so before it touches anything
        with pytest.raises(R.PreregError, match="not frozen"):
            R.verify_lock(1)
        with pytest.raises(R.PreregError, match="not frozen"):
            R.get_trial(trials[0]["id"])
        return
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    assert {"round", "sha256", "frozen_utc", "n_confirmatory", "n_exploratory"} <= set(lock)
    assert lock["sha256"] == sha, "research/prereg/round1.json was edited after the freeze"
    assert lock["round"] == doc["round"] == 1
    assert lock["n_confirmatory"] == sum(t["tier"] == "confirmatory" for t in trials)
    assert lock["n_exploratory"] == sum(t["tier"] == "exploratory" for t in trials)
    assert pd.Timestamp(lock["frozen_utc"]) >= pd.Timestamp(doc["created_utc"]), "frozen before it was written"
    assert R.verify_lock(1) == lock
    for t in trials:
        assert R.get_trial(t["id"]) == t


def test_forensic_denominator_counts_every_registry_line_that_existed_before_the_round(doc):
    """rules.multiple_testing.registry_check_at_freeze: the grid is every line that was in
    research/trials.jsonl before round 1. Lines of round 1 itself, and lines written after the
    freeze, do not count."""
    frozen = pd.Timestamp(json.loads(LOCK.read_text(encoding="utf-8"))["frozen_utc"]) if LOCK.exists() else None
    before = 0
    for row in registry.load_trials(REGISTRY):
        if row.get("round") == 1:
            continue
        if frozen is not None and pd.Timestamp(row["ts"]) > frozen:
            continue
        before += 1
    assert before == doc["rules"]["forensics_denominator"], \
        "the registry grew before the freeze: rules.forensics_denominator must be raised to the new line count"


def _synthetic_bars(n: int = 400) -> pd.DataFrame:
    """Made-up hourly bars for the freeze test (no market data)."""
    rng = np.random.default_rng(7)
    index = pd.date_range("2019-01-01", periods=n, freq="1h", tz="UTC")
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, n)))
    open_ = np.concatenate(([100.0], close[:-1]))
    high, low = np.maximum(open_, close) * 1.001, np.minimum(open_, close) * 0.999
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": 1.0}, index=index)


def test_a_copy_of_the_file_freezes_cleanly_and_one_changed_byte_is_refused(tmp_path, trials):
    """The freeze contract, on a COPY in tmp_path: the real file and the real lock are not touched."""
    lock_before = LOCK.read_bytes() if LOCK.exists() else None
    copy, reg, results = tmp_path / "round1.json", tmp_path / "trials.jsonl", tmp_path / "results"
    copy.write_bytes(PREREG.read_bytes())
    tid = next(t["id"] for t in trials if t["kind"] == "strategy")
    with pytest.raises(R.PreregError, match="not frozen"):
        R.get_trial(tid, 1, copy)
    with pytest.raises(R.PreregError, match="not frozen"):            # refused before any import, data access or backtest
        R.evaluate_dev(tid, prereg_path=copy, data_provider=R.SyntheticData(_synthetic_bars()), results_dir=results,
                       registry_path=reg)
    assert not results.exists() and not reg.exists()

    lock = R.freeze_prereg(1, copy, registry_path=reg)
    assert set(lock) == {"round", "sha256", "frozen_utc", "n_confirmatory", "n_exploratory"}
    assert lock["sha256"] == _file_sha() and lock["round"] == 1
    assert (lock["n_confirmatory"], lock["n_exploratory"]) == (
        sum(t["tier"] == "confirmatory" for t in trials), sum(t["tier"] == "exploratory" for t in trials))
    assert json.loads(R.lock_file(1, copy).read_text(encoding="utf-8")) == lock
    assert R.freeze_prereg(1, copy, registry_path=reg) == lock        # idempotent for an unchanged file
    for t in trials:
        assert R.get_trial(t["id"], 1, copy) == t
    with pytest.raises(R.PreregError, match="not pre-registered"):
        R.get_trial("F99z_not_registered", 1, copy)

    copy.write_bytes(copy.read_bytes().replace(b'"round": 1', b'"round":  1', 1))      # still valid JSON, one byte more
    assert R.load_prereg(1, copy)["round"] == 1
    with pytest.raises(R.PreregError, match="hash mismatch"):
        R.verify_lock(1, copy)
    with pytest.raises(R.PreregError, match="never overwritten"):
        R.freeze_prereg(1, copy, registry_path=reg)
    assert (LOCK.read_bytes() if LOCK.exists() else None) == lock_before
