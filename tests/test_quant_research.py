"""اختبارات أداة التقييم الموحّدة: القفل، ترتيب البوابات، كشف التسرب، ونموذج العدم.

Tests for btcpro.quant.research (the gate-enforcing harness), for the vectorised null models
added to btcpro.quant.stats and for the bps_only cost preset added to btcpro.quant.engine.

Everything here runs on SYNTHETIC bars generated in this file. The pre-registration used is
tests/fixtures/prereg_test.json, copied into pytest's tmp_path and frozen THERE: no lock, result
or registry line is ever written into the repository, and no market data file is read.
The "edge" that passes the gates below is planted by ``make_market`` itself: these tests prove
that the machinery works, they say nothing about any real strategy.
"""
import json
import math
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

from btcpro.quant import engine, registry, stats
from btcpro.quant import research as R
from btcpro.quant.engine import BTConfig, CostModel, make_signals, run_backtest

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "prereg_test.json"
SPLITS = {"dev": ("2021-01-01", "2022-12-31"), "val": ("2023-01-01", "2023-08-31"), "holdout": ("2023-09-01", None)}
HOUR_NS = 3_600_000_000_000


# =========================================================================== synthetic market

def make_market(seed: int = 7, planted: bool = True, start="2021-01-01", end="2023-12-31 23:00") -> pd.DataFrame:
    """Hourly random-walk bars. With ``planted``: every 24-31 bars a "marker" bar has six times
    the usual volume and a visible direction, and the 12 bars after it drift in that direction
    (+-0.12 % per bar). Up and down markers are equally likely, so the price has no trend."""
    idx = pd.date_range(start, end, freq="1h", tz="UTC").rename("open_time")
    n = len(idx)
    rng = np.random.default_rng(seed)
    vol = 0.004
    ret = rng.normal(0, vol, n)
    volume = rng.uniform(80, 120, n)
    if planted:
        pos = np.arange(30, n - 20, 24)
        pos = pos + rng.integers(0, 8, size=len(pos))
        sign = rng.choice([-1.0, 1.0], size=len(pos))
        ret[pos] = sign * 0.003
        volume[pos] *= 6.0
        for k in range(1, 13):
            ret[pos + k] += sign * 0.0012
    close = 30_000 * np.exp(np.cumsum(ret))
    open_ = np.concatenate(([30_000.0], close[:-1]))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    buy = volume * rng.uniform(0.4, 0.6, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": volume,
                         "quote_volume": volume * close, "trades": np.full(n, 100.0),
                         "taker_buy_base": buy, "taker_buy_quote": buy * close}, index=idx)


MARKET = make_market()


def range_atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return (df["high"] - df["low"]).rolling(n).mean()


# ---- trial functions named by tests/fixtures/prereg_test.json (module "test_quant_research")

def planted_edge(df, ctx, vol_mult=3.0, stop_mult=2.0, tp_mult=4.0, exit_bars=None):
    """Trade in the direction of a volume-spike bar. Causal: relative volume uses earlier bars."""
    spike = (ctx.features.relative_volume(df, 20) > vol_mult).to_numpy()
    up = (df["close"] > df["open"]).to_numpy()
    atr = range_atr(df)
    out = {"long": spike & up, "short": spike & ~up, "stop_dist": stop_mult * atr, "tp_dist": tp_mult * atr}
    if exit_bars:
        out["exit_long"] = pd.Series(spike & up, index=df.index).shift(int(exit_bars), fill_value=False)
        out["exit_short"] = pd.Series(spike & ~up, index=df.index).shift(int(exit_bars), fill_value=False)
    return out


def zero_edge(df, ctx, every=41, stop_mult=2.0, tp_mult=2.0):
    """Entries on a fixed clock, sides alternating: no information about the future."""
    h = df.index.as_unit("ns").asi8 // HOUR_NS
    hit = h % int(every) == 0
    odd = (h // int(every)) % 2 == 1
    atr = range_atr(df)
    return {"long": hit & ~odd, "short": hit & odd, "stop_dist": stop_mult * atr, "tp_dist": tp_mult * atr}


def peeking(df, ctx, ahead=3):
    """A deliberate leak: buys when the close ``ahead`` bars LATER is higher."""
    future = df["close"].shift(-int(ahead))
    return {"long": (future > df["close"] * 1.002).fillna(False), "stop_dist": 2.0 * range_atr(df),
            "engine": {"time_stop_bars": 12}}


VOL_BOUNDS = (0.006, 0.008)             # fixed numbers: a bound fitted inside the function would leak


def marker_events(ctx, vol_mult=3.0, max_horizon_bars=12):
    df = ctx.klines()
    spike = ctx.features.relative_volume(df, 20) > vol_mult
    side = np.where(df["close"] > df["open"], 1.0, -1.0)
    real = R.event_study(df, pd.DataFrame({"side": side[spike.to_numpy()]}, index=df.index[spike.to_numpy()]),
                         horizons=(4, 12))
    ctrl = R.matched_placebo(df, real.index, exclude_bars=1, tail_bars=13, vol_bounds=VOL_BOUNDS, seed=1)
    ctrl_side = real["side"].reindex(ctrl["matched_event"]).to_numpy()
    placebo = R.event_study(df, pd.DataFrame({"side": ctrl_side}, index=ctrl.index), horizons=(4, 12))
    real["is_placebo"], placebo["is_placebo"] = False, True
    return {"events": pd.concat([real, placebo]), "primary": "fwd_12"}


def peeking_events(ctx, max_horizon_bars=4):
    df = ctx.klines()
    hit = (df["close"].shift(-2) > df["close"] * 1.006).fillna(False).to_numpy()     # needs two future bars
    real = R.event_study(df, df.index[hit], horizons=(4,))
    ctrl = R.event_study(df, df.index[::97], horizons=(4,))
    real["is_placebo"], ctrl["is_placebo"] = False, True
    return {"events": pd.concat([real, ctrl])}


# =========================================================================== workspaces

def workspace(tmp: Path, bars: pd.DataFrame = MARKET, **provider_kw) -> SimpleNamespace:
    """A private copy of the synthetic pre-registration in ``tmp`` (not yet frozen)."""
    tmp.mkdir(parents=True, exist_ok=True)
    prereg = tmp / "prereg_test.json"
    shutil.copy(FIXTURE, prereg)
    provider = R.SyntheticData(bars, splits=SPLITS, **provider_kw)
    kw = dict(prereg_path=prereg, data_provider=provider, results_dir=tmp / "results", registry_path=tmp / "trials.jsonl")
    return SimpleNamespace(dir=tmp, prereg=prereg, provider=provider, kw=kw, results=tmp / "results",
                           registry=tmp / "trials.jsonl")


def frozen(tmp: Path, **kw) -> SimpleNamespace:
    ws = workspace(tmp, **kw)
    R.freeze_prereg(1, ws.prereg)
    return ws


def refused(exc, fn, *args, **kwargs) -> str:
    with pytest.raises(exc) as info:
        fn(*args, **kwargs)
    return str(info.value)


def crit(verdict: dict, name: str) -> dict:
    return next(c for c in verdict["criteria"] if c["name"] == name)


def kinds(path) -> dict:
    out: dict = {}
    for rec in registry.load_trials(path):
        key = (rec["name"], rec["split"], rec.get("kind"))
        out[key] = out.get(key, 0) + 1
    return out


@pytest.fixture(scope="module")
def ws(tmp_path_factory):
    return frozen(tmp_path_factory.mktemp("harness"))


@pytest.fixture(scope="module")
def failures(ws):
    """DEV evaluations of the zero-edge and of the look-ahead trial."""
    return {"zero": R.evaluate_dev("T_ZERO", **ws.kw), "peek": R.evaluate_dev("T_PEEK", **ws.kw)}


@pytest.fixture(scope="module")
def edge(ws, failures):
    """The whole chain for the planted-edge trial, with the order checks done on the way."""
    out = {"val_before_dev": refused(R.StageError, R.evaluate_val, "T_EDGE", **ws.kw)}
    out["dev"] = R.evaluate_dev("T_EDGE", **ws.kw)
    out["registry_after_dev"] = kinds(ws.registry)
    out["wf_before_val"] = refused(R.StageError, R.walk_forward, "T_EDGE", **ws.kw)
    out["holdout_before_val"] = refused(R.StageError, R.evaluate_holdout, "T_EDGE", "too early", **ws.kw)
    out["val"] = R.evaluate_val("T_EDGE", **ws.kw)
    n = registry.count_trials(ws.registry)
    out["val_again"] = R.evaluate_val("T_EDGE", **ws.kw)
    out["val_again_logged"] = registry.count_trials(ws.registry) - n
    out["dev_after_val"] = refused(R.StageError, R.evaluate_dev, "T_EDGE", **ws.kw)
    out["robust_before_wf"] = refused(R.StageError, R.robustness, "T_EDGE", **ws.kw)
    out["wf"] = R.walk_forward("T_EDGE", **ws.kw)
    out["holdout_before_robust"] = refused(R.StageError, R.evaluate_holdout, "T_EDGE", "too early", **ws.kw)
    out["holdout_log_before"] = len(ws.provider.holdout_log)
    out["robust"] = R.robustness("T_EDGE", **ws.kw)
    out["holdout"] = R.evaluate_holdout("T_EDGE", "unit test of the single-shot rule", **ws.kw)
    out["holdout_log_after"] = list(ws.provider.holdout_log)
    out["holdout_again"] = R.evaluate_holdout("T_EDGE", "second attempt", **ws.kw)
    out["holdout_log_final"] = len(ws.provider.holdout_log)
    return out


@pytest.fixture(scope="module")
def spent(ws, failures):
    """The chain of the trial whose VAL is spent (forensics denominator, duration null)."""
    out = {"dev": R.evaluate_dev("T_SPENT", **ws.kw)}
    out["val_refused"] = refused(R.StageError, R.evaluate_val, "T_SPENT", **ws.kw)
    real_fp = R.trial_fingerprint
    try:                                    # the strategy code "changes" after the DEV evaluation
        R.trial_fingerprint = lambda trial, fn, sha="": {"module_sha256": "x", "params_sha256": "y", "fingerprint": "other"}
        out["changed_code"] = refused(R.StageError, R.walk_forward, "T_SPENT", **ws.kw)
    finally:
        R.trial_fingerprint = real_fp
    out["wf"] = R.walk_forward("T_SPENT", **ws.kw)
    out["robust"] = R.robustness("T_SPENT", **ws.kw)
    return out


# =========================================================================== A. pre-registration and lock

def test_fixture_prereg_is_valid():
    doc = R.load_prereg(1, FIXTURE)
    assert [t["id"] for t in doc["trials"]] == ["T_EDGE", "T_ZERO", "T_PEEK", "T_SPENT", "T_DIAG", "T_DIAG_PEEK"]
    assert R.validate_prereg(doc) == []
    assert len(R.prereg_sha256(1, FIXTURE)) == 64
    assert not R.lock_file(1, FIXTURE).exists(), "the fixture must never be frozen inside the repository"
    assert R.lock_file(1, FIXTURE).name == "prereg_test.lock.json"
    assert R.prereg_file(3).as_posix().endswith("research/prereg/round3.json")
    assert R.lock_file(3).name == "round3.lock.json"


def test_validation_lists_every_problem(tmp_path):
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    doc["trials"][1]["id"] = "T_EDGE"                       # duplicate
    doc["trials"][2]["tier"] = "primary"
    doc["trials"][3]["timeframe"] = "7h"
    doc["trials"][3]["engine"] = {"risk_pct": 5}            # not an exit-management field
    doc["trials"][4]["id"] = "bad id!"
    doc["trials"][5]["effective_dev_start"] = "2031-01-01"
    doc["rules"]["mc_runs"] = 500
    doc["rules"]["risk_pct"] = 2.0
    problems = "\n".join(R.validate_prereg(doc))
    for text in ("duplicate trial id 'T_EDGE'", "T_PEEK.tier", "'7h' is not a known timeframe", "T_SPENT.engine may only set",
                 "'bad id!'", "effective_dev_start must lie inside DEV", "mc_runs is below the protocol floor", "risk_pct must be 1.0"):
        assert text in problems, text
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(R.PreregError, match="not a valid pre-registration"):
        R.load_prereg(1, bad)
    with pytest.raises(R.PreregError, match="no pre-registration file"):
        R.load_prereg(1, tmp_path / "missing.json")
    assert R.validate_prereg([]) == ["the file is not a JSON object"]
    assert R.validate_prereg({"round": 1, "trials": []}) == ["'trials' must be a non-empty list"]


def test_nothing_runs_without_a_lock(tmp_path):
    w = workspace(tmp_path)
    for fn, args in ((R.evaluate_dev, ("T_EDGE",)), (R.evaluate_val, ("T_EDGE",)), (R.walk_forward, ("T_EDGE",)),
                     (R.robustness, ("T_EDGE",)), (R.evaluate_holdout, ("T_EDGE", "why")), (R.evaluate_diagnostic, ("T_DIAG",))):
        assert "not frozen" in refused(R.PreregError, fn, *args, **w.kw)
    with pytest.raises(R.PreregError, match="not frozen"):
        R.verify_lock(1, w.prereg)
    with pytest.raises(R.PreregError, match="not frozen"):
        R.get_trial("T_EDGE", 1, w.prereg)
    assert not w.results.exists() and not w.registry.exists() and w.provider.holdout_log == []


def test_freeze_is_idempotent_and_never_overwrites(tmp_path):
    w = workspace(tmp_path)
    lock = R.freeze_prereg(1, w.prereg)
    assert lock["sha256"] == R.prereg_sha256(1, w.prereg) and lock["round"] == 1
    assert (lock["n_confirmatory"], lock["n_exploratory"]) == (4, 2)
    assert set(lock) == {"round", "sha256", "frozen_utc", "n_confirmatory", "n_exploratory"}
    assert R.freeze_prereg(1, w.prereg) == lock                       # same file: same lock, not rewritten
    assert R.verify_lock(1, w.prereg) == lock
    assert R.get_trial("T_EDGE", 1, w.prereg)["function"] == "planted_edge"
    # the file changes after the freeze: verification fails, and a second freeze is refused
    doc = json.loads(w.prereg.read_text(encoding="utf-8"))
    doc["trials"][0]["params"]["stop_mult"] = 1.0
    w.prereg.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(R.PreregError, match="changed after it was frozen"):
        R.verify_lock(1, w.prereg)
    with pytest.raises(R.PreregError, match="never overwritten"):
        R.freeze_prereg(1, w.prereg)
    assert json.loads(R.lock_file(1, w.prereg).read_text())["sha256"] == lock["sha256"]


def test_tampered_prereg_blocks_every_stage(tmp_path):
    w = frozen(tmp_path)
    w.prereg.write_text(w.prereg.read_text(encoding="utf-8").replace('"tp_mult": 4.0', '"tp_mult": 5.0'), encoding="utf-8")
    for fn, args in ((R.evaluate_dev, ("T_EDGE",)), (R.evaluate_val, ("T_EDGE",)), (R.walk_forward, ("T_EDGE",)),
                     (R.robustness, ("T_EDGE",)), (R.evaluate_holdout, ("T_EDGE", "why")), (R.evaluate_diagnostic, ("T_DIAG",))):
        assert "hash mismatch" in refused(R.PreregError, fn, *args, **w.kw)
    assert not w.results.exists() and not w.registry.exists()
    # even a whitespace-only edit counts: the hash is over the exact bytes
    w2 = frozen(tmp_path / "ws2")
    w2.prereg.write_text(w2.prereg.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(R.PreregError, match="hash mismatch"):
        R.evaluate_dev("T_EDGE", **w2.kw)


def test_unknown_trial_is_refused(tmp_path):
    w = frozen(tmp_path)
    for fn, args in ((R.evaluate_dev, ("T_NEW",)), (R.evaluate_val, ("T_NEW",)), (R.walk_forward, ("T_NEW",)),
                     (R.robustness, ("T_NEW",)), (R.evaluate_holdout, ("T_NEW", "why")), (R.evaluate_diagnostic, ("T_NEW",))):
        assert "not pre-registered" in refused(R.PreregError, fn, *args, **w.kw)
    with pytest.raises(R.PreregError, match="not pre-registered"):
        R.get_trial("T_NEW", 1, w.prereg)


def test_path_override_is_for_synthetic_data_only(tmp_path):
    w = frozen(tmp_path)
    with pytest.raises(R.PreregError, match="synthetic data provider"):
        R.evaluate_dev("T_EDGE", prereg_path=w.prereg, results_dir=w.results, registry_path=w.registry)
    with pytest.raises(R.PreregError, match="synthetic data provider"):
        R.evaluate_dev("T_EDGE", **{**w.kw, "data_provider": R.RealData()})
    with pytest.raises(R.PreregError, match="results_dir and registry_path"):
        R.evaluate_dev("T_EDGE", prereg_path=w.prereg, data_provider=w.provider)
    # and the other way round: the real round cannot be pointed at other data, results or registry
    for extra in ({"data_provider": w.provider}, {"results_dir": w.results}, {"registry_path": w.registry}):
        with pytest.raises(R.PreregError, match="test-only"):
            R.evaluate_dev("T_EDGE", **extra)
    with pytest.raises(R.PreregError, match="without a path override"):
        R.evaluate_dev("T_EDGE", **{**w.kw, "prereg_path": R.prereg_file(1)})


# =========================================================================== B. context and data access

def test_only_a_dev_context_can_be_built_by_hand():
    provider = R.SyntheticData(MARKET, splits=SPLITS)
    ctx = R.ResearchContext("dev", "1h", provider=provider)
    assert ctx.klines().index[0] == pd.Timestamp("2021-01-01", tz="UTC")
    assert ctx.klines().index[-1] == pd.Timestamp("2022-12-31 23:00", tz="UTC")
    assert ctx.eval_end == pd.Timestamp("2023-01-01", tz="UTC") and ctx.bar_minutes == 60
    for split in ("val", "dev+val", "holdout"):
        with pytest.raises(R.StageError, match="only by the harness"):
            R.ResearchContext(split, "1h", provider=provider)
    with pytest.raises(ValueError):
        R.ResearchContext("all", "1h", provider=provider)
    with pytest.raises(R.StageError, match="none in DEV"):
        ctx.klines_1m()
    with pytest.raises(R.StageError, match="none in DEV"):
        ctx.klines("1m")
    assert provider.holdout_log == []
    # effective_dev_start moves the judged window, not the loaded bars (they are warm-up)
    late = R.ResearchContext("dev", "4h", {"effective_dev_start": "2021-03-01", "params": {"a": 1}}, provider=provider)
    assert late.eval_start == pd.Timestamp("2021-03-01", tz="UTC") and late.params == {"a": 1}
    assert late.klines().index[0] == pd.Timestamp("2021-01-01", tz="UTC") and late.bar_minutes == 240
    assert len(late.klines("1D")) == 730


def test_synthetic_provider_reproduces_the_holdout_seal():
    provider = R.SyntheticData(MARKET, splits=SPLITS)
    with pytest.raises(PermissionError):
        provider.klines("1h", "holdout")
    with pytest.raises(PermissionError):
        provider.klines("1h", "holdout", purpose="  ")
    assert provider.holdout_log == []
    h = provider.klines("1h", "holdout", purpose="test of the seal")
    assert h.index[0] == pd.Timestamp("2023-09-01", tz="UTC") and provider.holdout_log == [("klines:1h", "holdout", "test of the seal")]
    assert provider.klines("4h", "val").index[-1] == pd.Timestamp("2023-08-31 20:00", tz="UTC")
    assert provider.klines("1h", "dev+val").index[-1] == pd.Timestamp("2023-08-31 23:00", tz="UTC")
    with pytest.raises(FileNotFoundError):
        provider.funding("dev")
    with pytest.raises(ValueError):
        provider.klines("1h", "all")


def _rich_provider():
    """Synthetic provider with funding, 5m metrics and a daily macro series."""
    bars5 = make_market(seed=3, planted=False, start="2021-01-01", end="2021-02-28 23:00")
    idx5 = pd.date_range("2021-01-01", "2021-02-28 23:55", freq="5min", tz="UTC").rename("open_time")
    rng = np.random.default_rng(1)
    base = pd.DataFrame({"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0 + rng.normal(0, 1, len(idx5)).cumsum() * 0.01,
                         "volume": 1.0, "quote_volume": 100.0, "trades": 1.0, "taker_buy_base": 0.5,
                         "taker_buy_quote": 50.0}, index=idx5)
    funding = pd.DataFrame({"funding_rate": np.arange(177) * 1e-6, "interval_hours": 8.0},
                           index=pd.date_range("2021-01-01", periods=177, freq="8h", tz="UTC").rename("funding_time"))
    metrics = pd.DataFrame({"oi": np.arange(len(idx5), dtype="float64") + 1000.0, "oi_value": 1.0}, index=idx5)
    days = pd.date_range("2021-01-01", "2021-02-28", freq="1D", tz="UTC").rename("date")
    macro = pd.DataFrame({"close": np.arange(len(days), dtype="float64"), "available_at": days + pd.Timedelta(hours=22)}, index=days)
    splits = {"dev": ("2021-01-01", "2021-02-28"), "val": ("2021-03-01", "2021-03-02"), "holdout": ("2021-03-03", None)}
    assert len(bars5)
    return R.SyntheticData(base, splits=splits, funding=funding, metrics=metrics, macro={"dxy": macro})


def test_context_loaders_join_causally_and_truncate_together():
    ctx = R.ResearchContext("dev", "1h", provider=_rich_provider())
    assert ctx.klines().index.freqstr in (None, "h") and len(ctx.klines()) == 59 * 24 and len(ctx.klines("5m")) == 59 * 288
    cut = pd.Timestamp("2021-02-01 08:00", tz="UTC")
    past = ctx.truncated(cut)
    # bars: only those CLOSED by the cut
    assert past.klines().index[-1] == cut - pd.Timedelta(hours=1)
    assert past.klines("4h").index[-1] == cut - pd.Timedelta(hours=4)
    assert past.klines("5m").index[-1] == cut - pd.Timedelta(minutes=5)
    assert past.klines("1D").index[-1] == pd.Timestamp("2021-01-31", tz="UTC")
    assert past.end == cut and ctx.end == pd.Timestamp("2021-03-01", tz="UTC")
    # funding stamped exactly at the cut is not known yet (one-minute lag); metrics need their 5m bar closed
    assert past.funding().index[-1] == cut - pd.Timedelta(hours=8)
    assert ctx.truncated(cut + pd.Timedelta(minutes=1)).funding().index[-1] == cut
    assert past.metrics().index[-1] == cut - pd.Timedelta(minutes=5)
    # macro: the daily close of 01-31 became available at 22:00 that day; 02-01 is not known at 08:00
    assert past.macro("dxy").index[-1] == pd.Timestamp("2021-01-31", tz="UTC")
    assert ctx.truncated(pd.Timestamp("2021-02-01 22:00", tz="UTC")).macro("dxy").index[-1] == pd.Timestamp("2021-02-01", tz="UTC")
    # a truncation never widens again
    assert past.truncated(cut + pd.Timedelta(days=3)).klines().index[-1] == cut - pd.Timedelta(hours=1)
    # the joins give the same past values with and without the future
    full = {"htf": ctx.htf("4h", lambda h: h["close"]), "ltf": ctx.ltf("5m", lambda m: m["close"]),
            "fund": ctx.funding_features(windows=(3,)), "oi": ctx.metrics_features(columns=["oi", "oi_chg_1h"]),
            "macro": ctx.macro_asof("dxy", columns=["close"])}
    part = {"htf": past.htf("4h", lambda h: h["close"]), "ltf": past.ltf("5m", lambda m: m["close"]),
            "fund": past.funding_features(windows=(3,)), "oi": past.metrics_features(columns=["oi", "oi_chg_1h"]),
            "macro": past.macro_asof("dxy", columns=["close"])}
    n = len(past.klines())
    for k in full:
        a, b = pd.DataFrame(full[k]).iloc[:n], pd.DataFrame(part[k])
        assert a.index.equals(b.index), k
        for c in a.columns:
            x, y = a[c].to_numpy(), b[c].to_numpy()
            assert ((x == y) | (pd.isna(x) & pd.isna(y))).all(), (k, c)
    # hand checks of the availability rules on the full context
    bar = pd.Timestamp("2021-02-01 07:00", tz="UTC")                 # closes at 08:00
    assert full["fund"].at[bar, "funding_time"] == pd.Timestamp("2021-02-01 00:00", tz="UTC")
    assert full["fund"].at[bar + pd.Timedelta(hours=1), "funding_time"] == cut
    assert full["oi"].at[bar, "oi"] == ctx.metrics().at[pd.Timestamp("2021-02-01 07:55", tz="UTC"), "oi"]
    assert full["ltf"][bar] == ctx.klines("5m").at[pd.Timestamp("2021-02-01 07:55", tz="UTC"), "close"]
    assert full["htf"][bar] == ctx.klines("4h").at[pd.Timestamp("2021-02-01 04:00", tz="UTC"), "close"]
    assert full["macro"].at[bar, "close"] == 30.0                    # the 2021-01-31 close (day 30)
    assert full["macro"].at[pd.Timestamp("2021-02-01 21:00", tz="UTC"), "close"] == 31.0


def test_bound_strategy_hands_a_truncated_context_to_prefix_calls():
    provider = R.SyntheticData(MARKET, splits=SPLITS)
    ctx = R.ResearchContext("dev", "1h", provider=provider)
    seen = []

    def fn(df, ctx, k=1):
        seen.append((len(df), len(ctx.klines()), ctx.klines("4h").index[-1], k))
        return {"long": np.zeros(len(df), bool), "stop_dist": 100.0, "eligible": np.ones(len(df), bool),
                "engine": {"time_stop_bars": 7}}

    strat = R.BoundStrategy(fn, ctx, {"k": 5}, name="demo")
    df = ctx.klines()
    sig = strat(df)
    assert isinstance(sig, engine.Signals) and strat.extras["engine"] == {"time_stop_bars": 7}
    assert strat(df) is sig and strat.calls == 1                      # the full-length call is computed once
    strat(df.iloc[:1000])
    assert seen[-1] == (1000, 1000, df.index[999] - pd.Timedelta(hours=3), 5)
    assert set(strat.extras) == {"engine", "eligible"}                # extras come from the full call only
    with pytest.raises(R.HarnessError, match="unknown harness keys"):
        R.BoundStrategy(lambda df, ctx: ({"long": np.zeros(len(df), bool)}, {"elligible": 1}), ctx)(df)
    with pytest.raises(ValueError, match="unknown signal columns"):
        R.BoundStrategy(lambda df, ctx: {"long": np.zeros(len(df), bool), "foo": 1}, ctx)(df)


# =========================================================================== C. configuration and small analyses

def test_research_config_is_the_protocol_and_only_exits_are_overridable():
    cfg = R.research_config()
    assert (cfg.fill, cfg.sizing, cfg.risk_pct, cfg.max_leverage, cfg.anchor) == ("next_open", "risk", 1.0, 5.0, "fill")
    assert (cfg.intrabar, cfg.exit_active_from, cfg.costs.name, cfg.initial_capital) == ("worst", "entry_bar", "exness_base", 10_000.0)
    assert cfg.allow_long and cfg.allow_short and cfg.close_at_end and cfg.time_stop_bars is None
    assert not R.research_config(sides="long").allow_short and not R.research_config(sides="short").allow_long
    c2 = R.research_config("stress2x", engine={"time_stop_bars": 24, "trail_r": 2.0, "on_opposite": "reverse"})
    assert (c2.costs.name, c2.time_stop_bars, c2.trail_r, c2.on_opposite) == ("stress2x", 24, 2.0, "reverse")
    for bad in ({"risk_pct": 3.0}, {"fill": "close"}, {"intrabar": "best"}, {"costs": "zero"}, {"max_leverage": 50},
                {"anchor": "signal"}, {"sizing": "fixed"}, {"initial_capital": 1e6}):
        with pytest.raises(R.HarnessError, match="not allowed"):
            R.research_config(engine=bad)
    with pytest.raises(R.HarnessError):
        R.research_config(sides="both")
    assert R.COST_PRESETS == ("zero", "exness_base", "stress2x", "stress3x", "bps_only")
    assert R.ADOPTION_PRESETS == ("exness_base", "stress2x")
    assert R.GATES[1]["pf_min"] == 1.15 and R.GATES[1]["max_drawdown_pct"] == 20.0 and R.GATES[2]["pf_min"] == 1.10
    assert R.GATES[3]["min_positive_share"] == 0.60 and R.GATES[4] == {"alpha": 0.05, "dsr_min": 0.95} and R.GATES[6]["pf_min"] == 1.0


def _one_trade_cost(preset: str, price: float) -> float:
    """Cost in USD per BTC of one round trip at a flat price (zero-cost run minus this preset)."""
    idx = pd.date_range("2022-01-01", periods=12, freq="1h", tz="UTC")
    df = pd.DataFrame({"open": price, "high": price, "low": price, "close": price, "volume": 1.0}, index=idx)
    long = np.zeros(12, bool)
    long[2] = True
    sig = make_signals(df, long=long, stop_dist=price * 0.5)
    out = []
    for costs in ("zero", preset):
        res = run_backtest(df, sig, BTConfig.research(costs, sizing="fixed", fixed_qty=1.0, time_stop_bars=3,
                                                       initial_capital=10_000_000.0))
        assert float(res.trades["qty"].iloc[0]) == 1.0
        assert len(res.trades) == 1
        out.append(float(res.trades["pnl"].iloc[0]))
    return out[0] - out[1]


def test_bps_only_preset_is_additive_and_has_no_dollar_floor():
    """Amendment 1, item 8: spread 1.5 bps of the price per round trip + 1 bp slippage per side."""
    m = CostModel.preset("bps_only")
    assert (m.name, m.spread_usd, m.spread_bps, m.slippage_bps) == ("bps_only", 0.0, 1.5, 1.0)
    for price in (5_000.0, 43_500.0, 100_000.0):
        assert _one_trade_cost("bps_only", price) == pytest.approx(price * 3.5e-4, rel=1e-6)
    # exness_base keeps its 6.4 USD floor: at 5,000 USD it is much dearer than the bps-only view
    assert _one_trade_cost("exness_base", 5_000.0) == pytest.approx(6.4 + 5_000.0 * 2e-4, rel=1e-6)
    assert _one_trade_cost("exness_base", 100_000.0) == pytest.approx(100_000.0 * 3.5e-4, rel=1e-6)
    assert _one_trade_cost("stress2x", 5_000.0) == pytest.approx(2 * (6.4 + 1.0), rel=1e-6)
    # the existing presets are untouched
    base = CostModel.preset("exness_base")
    assert (base.spread_usd, base.spread_bps, base.slippage_bps) == (6.4, 1.5, 1.0)
    assert {"zero", "tv_phase2", "exness_base", "stress2x", "stress3x", "bps_only"} <= set(engine._build_presets())


def test_min_balance_hand_example():
    """1% risk, lot 0.01 of a 1-BTC contract: a stop 500 USD away risks at least 5 USD, which is
    1 % of 500 USD. So the required balance equals the stop distance in USD."""
    out = R.min_balance_analysis([100, 200, 500, 1000], balances=(100, 250, 500, 1000, 5000))
    assert out["share_placeable"] == {"100": 0.25, "250": 0.5, "500": 0.75, "1000": 1.0, "5000": 1.0}
    assert out["balance_for_target"] == 1000.0            # 90 % of 4 trades = all 4 of them
    assert out["balance_for_half"] == 200.0 and out["balance_for_all"] == 1000.0
    assert out["median_risk_at_min_lot_usd"] == pytest.approx(3.5) and out["n_trades"] == 4
    ten = R.min_balance_analysis(np.arange(1, 11) * 100.0)
    assert ten["balance_for_target"] == 900.0             # the 9th of 10
    assert ten["share_placeable"]["500"] == 0.5 and ten["share_placeable"]["100"] == 0.1
    # a larger minimum lot or a smaller risk raises the requirement proportionally
    assert R.min_balance_analysis([500], min_lot=0.1)["balance_for_target"] == 5000.0
    assert R.min_balance_analysis([500], risk_pct=0.5)["balance_for_target"] == 1000.0
    assert R.min_balance_analysis([500], contract_size=0.1)["balance_for_target"] == 50.0
    empty = R.min_balance_analysis([])
    assert empty["n_trades"] == 0 and math.isnan(empty["balance_for_target"])
    assert R.min_balance_analysis([np.nan, 0.0, 300.0])["n_trades"] == 1


def test_monte_carlo_size_and_family_denominators(tmp_path):
    assert R.required_mc_runs(1) == 40_000 and R.required_mc_runs(100) == 40_000
    assert R.required_mc_runs(101) == 40_400 and R.required_mc_runs(490) == 196_000
    w = frozen(tmp_path)
    fam = R.family_sizes(1, w.prereg)
    assert fam == {"confirmatory": 4, "plateau": 4, "forensics": 490, "forensics_grid": 486}
    # a prereg cannot shrink the forensic grid or the Monte Carlo floors
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    doc["rules"].update({"forensics_denominator": 10, "mc_runs_deep": 400_000, "mc_min_exceed": 1})
    assert R._rules(doc)["mc_min_exceed"] == 20 and R._rules(doc)["mc_runs"] == 40_000
    assert R._rules(doc)["lookahead_signal_cuts"] == 200 and R._rules(doc)["lookahead_random_cuts"] == 300
    assert R._rules(doc, synthetic=True)["lookahead_signal_cuts"] == 40
    # ... nor raise the leverage cap or the risk per trade (it may tighten the cap)
    doc["rules"].update({"max_leverage": 50, "risk_pct": 3.0})
    assert R._rules(doc)["max_leverage"] == 5.0 and R._rules(doc)["risk_pct"] == 1.0
    problems = " | ".join(R.validate_prereg(doc))
    assert "rules.max_leverage" in problems and "rules.risk_pct" in problems
    doc["rules"].update({"max_leverage": 2, "risk_pct": 1.0})
    assert R.validate_prereg(doc) == [] and R._rules(doc)["max_leverage"] == 2.0
    assert R.research_config(rules=R._rules(doc)).max_leverage == 2.0
    other = tmp_path / "other.json"
    other.write_text(json.dumps(doc), encoding="utf-8")
    assert R.family_sizes(1, other)["forensics"] == 490


def test_fingerprint_follows_code_and_parameters():
    trial = R.load_prereg(1, FIXTURE)["trials"][0]
    a = R.trial_fingerprint(trial, planted_edge, "sha")
    assert a == R.trial_fingerprint(dict(trial), planted_edge, "sha") and len(a["fingerprint"]) == 64
    assert R.trial_fingerprint({**trial, "params": {**trial["params"], "stop_mult": 2.1}}, planted_edge, "sha")["params_sha256"] != a["params_sha256"]
    assert R.trial_fingerprint({**trial, "engine": {"time_stop_bars": 13}}, planted_edge, "sha")["fingerprint"] != a["fingerprint"]
    assert R.trial_fingerprint(trial, planted_edge, "other")["fingerprint"] != a["fingerprint"]
    assert R.trial_fingerprint(trial, np.mean, "sha")["module_sha256"] != a["module_sha256"]
    assert R.trial_fingerprint({**trial, "notes": "text only"}, planted_edge, "sha") == a
    # the code hash covers the trial's module and every project module it imports; btcpro.* is listed
    # for information only (a change there is caught by the DEV replay, not by this hash)
    assert set(a) == {"module_sha256", "modules", "code_sha256", "params_sha256", "fingerprint", "library"}
    assert list(a["modules"]) == ["test_quant_research"] and a["modules"]["test_quant_research"] == a["module_sha256"]
    assert "btcpro.quant.engine" in a["library"] and not any(k.startswith("btcpro") for k in a["modules"])


# =========================================================================== D. the stage chain

def test_stage_order_on_a_fresh_workspace(tmp_path):
    w = frozen(tmp_path)
    assert "has not been evaluated" in refused(R.StageError, R.evaluate_val, "T_EDGE", **w.kw)
    assert "has not been evaluated" in refused(R.StageError, R.walk_forward, "T_EDGE", **w.kw)
    assert "has not been evaluated" in refused(R.StageError, R.robustness, "T_EDGE", **w.kw)
    assert "has not been evaluated" in refused(R.StageError, R.evaluate_holdout, "T_EDGE", "too early", **w.kw)
    assert "spent" in refused(R.StageError, R.evaluate_val, "T_SPENT", **w.kw)
    assert "not holdout_eligible" in refused(R.StageError, R.evaluate_holdout, "T_PEEK", "why", **w.kw)
    with pytest.raises(PermissionError):
        R.evaluate_holdout("T_EDGE", "", **w.kw)
    assert "use evaluate_diagnostic" in refused(R.StageError, R.evaluate_dev, "T_DIAG", **w.kw)
    assert "use evaluate_dev" in refused(R.StageError, R.evaluate_diagnostic, "T_EDGE", **w.kw)
    # none of the refusals touched VAL or HOLDOUT data, wrote a result or logged a trial
    assert w.provider.holdout_log == [] and not w.registry.exists()
    assert not w.results.exists() or list(w.results.iterdir()) == []


def test_zero_edge_fails_gate_1_and_goes_no_further(ws, failures):
    dev = failures["zero"]
    g = dev["gate1"]
    assert g["passed"] is False and g["gate"] == 1 and g["track"] == "standard"
    assert crit(g, "no_lookahead")["passed"] and crit(g, "n_trades")["passed"]
    assert not crit(g, "profit_factor_exness_base")["passed"]
    assert dev["runs"]["exness_base"]["profit_factor"] < 1.15
    assert dev["null"]["stage"] == 1 and dev["null"]["n_runs"] == 40_000 and dev["null"]["n_exceed"] >= 20
    assert dev["null"]["p_value_published"] == dev["null"]["p_value"] > 0.05
    assert abs(dev["null"]["excess_r_per_trade_vs_random"]) < 0.25
    assert "did not pass" in refused(R.StageError, R.evaluate_val, "T_ZERO", **ws.kw)
    assert "did not pass" in refused(R.StageError, R.walk_forward, "T_ZERO", **ws.kw)
    assert "did not pass" in refused(R.StageError, R.evaluate_holdout, "T_ZERO", "why", **ws.kw)
    assert not ws.file_exists("T_ZERO", "val") if hasattr(ws, "file_exists") else not (ws.results / "T_ZERO.val.json").exists()
    assert "راسبة" in (ws.results / "T_ZERO.dev.md").read_text(encoding="utf-8")


def test_lookahead_strategy_is_rejected_before_any_number(ws, failures):
    dev = failures["peek"]
    assert dev["lookahead"]["passed"] is False and "lookahead" in dev["lookahead"]["error"]
    g = dev["gate1"]
    assert g["passed"] is False and g["track"] == "rejected" and [c["name"] for c in g["criteria"]] == ["no_lookahead"]
    assert "runs" not in dev and "null" not in dev            # no backtest result exists for a leaking rule
    recs = [r for r in registry.load_trials(ws.registry) if r["name"] == "T_PEEK"]
    assert len(recs) == 1 and recs[0]["kind"] == "primary" and "look-ahead" in recs[0]["notes"] and recs[0]["metrics"] == {}
    assert "did not pass" in refused(R.StageError, R.evaluate_val, "T_PEEK", **ws.kw)
    assert "رُفضت" in (ws.results / "T_PEEK.dev.md").read_text(encoding="utf-8")


def test_planted_edge_passes_gate_1(ws, edge):
    dev = edge["dev"]
    g = dev["gate1"]
    assert g["passed"] is True and g["track"] == "standard" and g["small_sample"] is False
    names = [c["name"] for c in g["criteria"]]
    assert names == ["no_lookahead", "n_trades", "profit_factor_exness_base", "max_drawdown_pct_exness_base",
                     "net_profit_exness_base", "net_profit_stress2x", "plateau_neighbours_positive",
                     "slow_track_daily_ci_low", "slow_track_beats_matched_buy_hold"]
    for c in g["criteria"]:
        assert set(c) == {"name", "value", "threshold", "op", "applies", "passed", "note"}
    assert [c["passed"] for c in g["criteria"][:7]] == [True] * 7
    assert [c["applies"] for c in g["criteria"][7:]] == [False, False]         # slow track is for 4h and above
    assert crit(g, "n_trades")["threshold"] == 200 and crit(g, "profit_factor_exness_base")["threshold"] == 1.15
    assert crit(g, "max_drawdown_pct_exness_base")["threshold"] == 20.0
    # all five cost presets, ordered from cheapest to dearest
    runs = dev["runs"]
    assert list(runs) == ["zero", "exness_base", "stress2x", "stress3x", "bps_only"]
    net = [runs[k]["net_profit"] for k in ("zero", "exness_base", "stress2x", "stress3x")]
    assert net == sorted(net, reverse=True) and len({runs[k]["n_trades"] for k in runs}) == 1
    base = runs["exness_base"]
    assert base["n_trades"] >= 200 and base["profit_factor"] > 1.15 and base["max_drawdown_pct"] <= 20
    for key in ("long", "short", "exit_reasons", "per_year", "costs", "sharpe", "sortino", "win_rate", "expectancy_r"):
        assert key in base
    assert set(base["per_year"]) == {"2021", "2022"} and base["long"]["n_trades"] + base["short"]["n_trades"] == base["n_trades"]
    assert {"target", "time"} & set(base["exit_reasons"])
    assert dev["engine"]["time_stop_bars"] == 12 and dev["engine"]["risk_pct"] == 1.0 and dev["engine"]["fill"] == "next_open"
    assert dev["data"]["start"].startswith("2021-01-01") and dev["data"]["end"].startswith("2022-12-31")
    # plateau: both neighbours ran, were logged as such and are positive
    assert [p["params"]["stop_mult"] for p in dev["plateau"]] == [1.5, 2.5] and all(p["positive"] for p in dev["plateau"])
    k = edge["registry_after_dev"]
    assert k[("T_EDGE", "dev", "primary")] == 1 and k[("T_EDGE", "dev", "stress")] == 4 and k[("T_EDGE", "dev", "plateau")] == 2
    rec = next(r for r in registry.load_trials(ws.registry) if r["id"] == dev["registry_primary"])
    assert rec["metrics"]["n_trades"] == base["n_trades"] and rec["prereg_sha256"] == dev["prereg_sha256"]
    assert rec["costs"] == "exness_base" and rec["params"]["tf"] == "1h" and rec["round"] == 1 and rec["tier"] == "confirmatory"
    # bookkeeping of the result file
    assert dev["stage"] == "dev" and dev["trial_id"] == "T_EDGE" and dev["harness"] == R.HARNESS_VERSION
    assert dev["prereg_sha256"] == R.prereg_sha256(1, ws.prereg) and len(dev["content_sha256"]) == 64
    assert dev["data_provider"] == "synthetic" and dev["registry_lines_total"] >= 7
    assert dev["family"]["holm"] == 4 and dev["family"]["dsr_trials"] == 8
    assert json.loads((ws.results / "T_EDGE.dev.json").read_text(encoding="utf-8")) == dev
    md = (ws.results / "T_EDGE.dev.md").read_text(encoding="utf-8")
    assert "البوابة 1: ناجحة" in md and "ليست دليل ربحية" in md and "bps_only" in md and "أدنى رصيد" in md
    assert set(dev["timings_s"]) >= {"lookahead", "backtests", "plateau", "null", "total"}
    assert dev["dev_attempts"] == 1 and dev["code_changed_since_previous_dev"] is None


def test_null_uses_the_two_stage_monte_carlo_rule(edge):
    nl = edge["dev"]["null"]
    assert nl["model"] == "same_exits" and nl["n_runs_required"] == 40_000
    assert nl["preregistered_model"] == "same_exits" and nl["model_matches_prereg"] is True
    assert nl["first_stage"]["n_runs"] == 40_000 and nl["first_stage"]["n_exceed"] < 20
    assert nl["stage"] == 2 and nl["n_runs"] == 400_000                 # independent re-run, reported alone
    assert nl["n_long"] + nl["n_short"] == nl["n_trades"] and nl["n_long"] > 50 and nl["n_short"] > 50
    assert 0.9 < nl["null_trades_share"] <= 1.0
    assert nl["observed_mean_r"] > 0.3 and abs(nl["null_mean_r_mean"]) < 0.15
    if nl["n_exceed"] == 0:                                             # a p-value at the floor is not published
        assert nl["at_floor"] and nl["p_value_published"] is None and nl["p_value"] == pytest.approx(1 / 400_001)
    else:
        assert nl["p_value_published"] == nl["p_value"]
    assert nl["eligible_long_bars"] > 10_000 and nl["eligible_short_bars"] > 10_000
    assert nl["thin_null"] is False and nl["eligible_bars_per_trade"] > 20


def test_dev_reports_bootstrap_buy_hold_and_small_account(edge):
    dev = edge["dev"]
    ci = dev["bootstrap"]["mean_r"]
    assert ci["ci_low"] < ci["mean"] < ci["ci_high"] and ci["ci_low"] > 0 and ci["method"] == "stationary"
    assert dev["bootstrap"]["mean_daily_return"]["ci_low"] > 0
    assert dev["sharpe_daily"]["n"] >= 729 and dev["sharpe_daily"]["sr"] > 0
    bh = dev["buy_hold"]
    assert abs(bh["avg_exposure"]) < 0.2 and 20 < bh["time_in_market_pct"] < 70 and bh["n_days"] >= 729
    mb = dev["min_balance"]
    assert list(mb["share_placeable"]) == ["100", "500", "1000", "2000", "5000", "10000"]
    shares = list(mb["share_placeable"].values())
    assert shares == sorted(shares) and shares[0] < 0.5 and shares[-1] == 1.0
    assert mb["balance_for_half"] <= mb["balance_for_target"] <= mb["balance_for_all"] and mb["min_lot"] == 0.01
    # stop about 2 x a 190-USD hourly range at ~30k: the requirement is a few hundred dollars
    assert 100 < mb["balance_for_target"] < 3000


def test_val_runs_once_and_only_after_dev(ws, edge):
    assert "has not been evaluated" in edge["val_before_dev"]
    val = edge["val"]
    g = val["gate2"]
    assert g["gate"] == 2 and g["passed"] is True
    assert [c["name"] for c in g["criteria"]] == ["profit_factor_exness_base", "expectancy_r", "net_profit_exness_base",
                                                 "net_profit_stress2x", "year_share_r_pct"]
    assert crit(g, "profit_factor_exness_base")["threshold"] == 1.10 and crit(g, "year_share_r_pct")["threshold"] == 60.0
    assert val["data"]["start"].startswith("2023-01-01") and val["data"]["end"].startswith("2023-08-31")
    assert set(val["runs"]["exness_base"]["per_year"]) == {"2023"}
    # three calendar years in DEV + VAL (12, 12 and 8 months): no year can hold 60 % of the profit
    assert 33.0 < val["year_share_r_pct"] <= 60.0 and val["year_share_r_pct_val_only"] == pytest.approx(100.0)
    assert val["fingerprint"] == edge["dev"]["fingerprint"]
    # the second call computes nothing: same document, flagged as stored, no new registry line
    again = edge["val_again"]
    assert again["stored"] is True and again["fingerprint_matches_current_code"] is True and edge["val_again_logged"] == 0
    assert {k: v for k, v in again.items() if k not in ("stored", "fingerprint_matches_current_code")} == val
    k = kinds(ws.registry)
    assert k[("T_EDGE", "val", "primary")] == 1 and k[("T_EDGE", "val", "stress")] == 4
    assert not (ws.results / "T_EDGE.val.started").exists()
    assert "DEV is closed" in edge["dev_after_val"]
    assert k[("T_EDGE", "dev", "primary")] == 1                         # the refused re-run logged nothing


def test_walk_forward_gate_3(ws, edge):
    assert "has not been evaluated" in edge["wf_before_val"]
    wf = edge["wf"]
    g = wf["gate3"]
    assert g["gate"] == 3 and g["passed"] is True and wf["split"] == "dev+val"
    assert crit(g, "positive_window_share")["threshold"] == 0.60 and crit(g, "total_net_r")["value"] > 0
    assert not crit(g, "year_share_r_pct")["applies"]
    # purge = holding horizon + 1 bar, embargo = horizon (12-bar time stop): the first test window
    # starts 180 days + 25 hours after the first bar; windows are 90 days and do not overlap
    assert (wf["purge_bars"], wf["embargo_bars"], wf["train_days"], wf["test_days"]) == (13, 12, 180, 90)
    w = wf["windows"]
    assert len(w) == 8
    first = pd.Timestamp(w[0]["test_start"])
    assert first == pd.Timestamp("2021-01-01", tz="UTC") + pd.Timedelta(days=180, hours=25)
    assert pd.Timestamp(w[0]["train_end"]) == pd.Timestamp("2021-01-01", tz="UTC") + pd.Timedelta(days=180) - pd.Timedelta(hours=1)
    starts = [pd.Timestamp(x["test_start"]) for x in w]
    assert all(b - a == pd.Timedelta(days=90) for a, b in zip(starts, starts[1:]))
    assert all(pd.Timestamp(x["test_end"]) - pd.Timestamp(x["test_start"]) == pd.Timedelta(days=90) - pd.Timedelta(hours=1) for x in w)
    assert pd.Timestamp(w[-1]["test_end"]) < pd.Timestamp("2023-09-01", tz="UTC")       # never into the holdout
    assert all(set(x["exness_base"]) == {"n_trades", "net_r", "net_profit", "profit_factor"} and "stress2x" in x for x in w)
    assert R.walk_forward("T_EDGE", **ws.kw)["stored"] is True


def test_robustness_gates_4_and_5(ws, edge):
    assert "has not been evaluated" in edge["robust_before_wf"]
    rob = edge["robust"]
    g4, g5 = rob["gate4"], rob["gate5"]
    assert g4["gate"] == 4 and g4["passed"] is True
    assert g4["family"]["holm"] == 4 and g4["family"]["basis"].startswith("confirmatory")
    assert g4["holm_adjusted_p"] < 0.05 and g4["holm_adjusted_p"] >= g4["raw_p"] * 4 * 0.999
    assert g4["other_p_values_used"] == 1                                # T_ZERO has a DEV p-value, T_PEEK has none
    assert g4["deflated_sharpe"]["n_trials"] == 8 and 0 <= g4["deflated_sharpe"]["dsr"] <= 1
    assert g4["registry_lines_total"] == registry.count_trials(ws.registry) - 1 or g4["registry_lines_total"] > 10
    assert g4["bonferroni_p_registry_wide"] >= g4["raw_p"]
    assert crit(g4, "confirmatory_tier")["passed"] and crit(g4, "holm_or_dsr")["passed"]
    assert not crit(g4, "beats_matched_buy_hold")["applies"] or crit(g4, "beats_matched_buy_hold")["passed"]
    assert g5["gate"] == 5 and g5["passed"] is True and g5["split"] == "dev+val"
    assert len(g5["vol_bounds_dev"]) == 2 and g5["vol_bounds_dev"][0] < g5["vol_bounds_dev"][1]
    reg = g5["regimes"]
    assert {"vol:low", "vol:mid", "vol:high"} <= set(reg) and any(k.startswith("trend:") for k in reg)
    n_all = edge["dev"]["runs"]["exness_base"]["n_trades"] + edge["val"]["runs"]["exness_base"]["n_trades"]
    for dim in ("trend", "vol"):
        assert abs(sum(v["n_trades"] for k, v in reg.items() if k.startswith(dim)) - n_all) <= 2
    assert all(not v["catastrophic"] for v in reg.values())
    assert "30 trades" in g5["definition"] and "0.8" in g5["definition"]
    md = (ws.results / "T_EDGE.robust.md").read_text(encoding="utf-8")
    assert "البوابة 5" in md and "سجل التجارب" in md


def test_holdout_is_single_shot_and_needs_every_gate(ws, edge):
    assert "has not been evaluated" in edge["holdout_before_val"]
    assert "has not been evaluated" in edge["holdout_before_robust"]
    assert edge["holdout_log_before"] == 0                               # no refusal ever loaded the holdout
    h = edge["holdout"]
    assert h["gate6"]["gate"] == 6 and h["purpose"] == "unit test of the single-shot rule"
    assert [c["name"] for c in h["gate6"]["criteria"]] == ["profit_factor", "net_profit"]
    assert h["data"]["start"].startswith("2023-09-01") and h["data"]["end"].startswith("2023-12-31")
    assert h["gate6"]["passed"] is True and h["runs"]["exness_base"]["n_trades"] > 50
    log = edge["holdout_log_after"]
    assert len(log) == 1 and log[0][0] == "klines:1h" and log[0][1] == "holdout"
    assert "T_EDGE" in log[0][2] and "unit test of the single-shot rule" in log[0][2]
    again = edge["holdout_again"]
    assert again["stored"] is True and again["purpose"] == h["purpose"] and edge["holdout_log_final"] == 1
    assert kinds(ws.registry)[("T_EDGE", "holdout", "primary")] == 1


def test_spent_trial_skips_val_and_pays_the_forensic_denominator(ws, spent):
    dev = spent["dev"]
    assert dev["gate1"]["passed"] is True
    assert dev["data"]["start"].startswith("2021-03-01")                 # effective_dev_start
    assert pd.Timestamp(dev["runs"]["exness_base"]["meta"]["start"]) >= pd.Timestamp("2021-03-01", tz="UTC")
    assert dev["data"]["warmup_bars"] == 59 * 24
    base = dev["runs"]["exness_base"]
    assert base["short"]["n_trades"] == 0 and base["long"]["n_trades"] == base["n_trades"] >= 200
    assert "signal" in base["exit_reasons"]
    # denominators: Holm over the forensic grid + the confirmatory family; Monte Carlo sized for it
    assert dev["family"]["holm"] == 490 and dev["family"]["basis"].startswith("forensics_486")
    nl = dev["null"]
    assert nl["model"] == "duration" and nl["n_runs_required"] == 196_000 and nl["first_stage"]["n_runs"] == 196_000
    assert nl["preregistered_model"] == "duration" and nl["model_matches_prereg"] is True
    assert nl["n_short"] == 0 and nl["stage"] == 2 and nl["n_runs"] == 400_000
    # long only: the matched-exposure buy and hold comparison is binding
    assert dev["buy_hold"]["applies"] is True and dev["buy_hold"]["avg_exposure"] > 0
    assert "spent" in spent["val_refused"] and not (ws.results / "T_SPENT.val.json").exists()
    assert "changed since stage 'dev'" in spent["changed_code"]
    wf = spent["wf"]
    assert wf["split"] == "dev" and wf["gate3"]["passed"] is True and len(wf["windows"]) == 5
    assert pd.Timestamp(wf["windows"][0]["test_start"]) == pd.Timestamp("2021-03-01", tz="UTC") + pd.Timedelta(days=180) + \
        wf["purge_bars"] * pd.Timedelta(hours=1) + wf["embargo_bars"] * pd.Timedelta(hours=1)
    assert pd.Timestamp(wf["windows"][-1]["test_end"]) < pd.Timestamp("2023-01-01", tz="UTC")      # DEV only
    # no VAL stage: the year-concentration check is binding in gate 3 because the fixture's rules say so
    ys = crit(wf["gate3"], "year_share_r_pct")
    assert ys["applies"] and ys["passed"] and ys["value"] == pytest.approx(dev["year_share_r_pct"]) and 40 < ys["value"] <= 60
    assert R.DEFAULT_RULES["spent_year_share_binding"] is False
    assert wf["purge_bars"] == wf["embargo_bars"] + 1 >= 13
    g4 = spent["robust"]["gate4"]
    assert g4["family"]["holm"] == 490 and g4["null_model"] == "duration" and g4["other_p_values_used"] == 0
    assert g4["holm_adjusted_p"] == pytest.approx(min(1.0, g4["raw_p"] * 490))
    assert crit(g4, "beats_matched_buy_hold")["applies"] and crit(g4, "beats_matched_buy_hold")["passed"]
    assert spent["robust"]["gate5"]["split"] == "dev"


def _clone(ws, tmp_path) -> SimpleNamespace:
    """A copy of the shared workspace that a test may damage."""
    shutil.copytree(ws.dir, tmp_path / "copy")
    d = tmp_path / "copy"
    kw = dict(prereg_path=d / "prereg_test.json", data_provider=R.SyntheticData(MARKET, splits=SPLITS),
              results_dir=d / "results", registry_path=d / "trials.jsonl")
    return SimpleNamespace(dir=d, kw=kw, results=d / "results", registry=d / "trials.jsonl", provider=kw["data_provider"])


def test_edited_result_files_are_detected(ws, failures, spent, tmp_path):
    c = _clone(ws, tmp_path)
    # turn the failed gate 1 of T_ZERO into a pass by hand
    p = c.results / "T_ZERO.dev.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["gate1"]["passed"] = True
    p.write_text(json.dumps(doc), encoding="utf-8")
    assert "does not match its content hash" in refused(R.StageError, R.evaluate_val, "T_ZERO", **c.kw)
    # re-sealing the edited file does not help either: VAL compares it with the registry line
    doc["runs"]["exness_base"]["profit_factor"] = 2.5
    p.write_text(json.dumps(R._seal(doc)), encoding="utf-8")
    assert "disagrees with its registry line" in refused(R.StageError, R.evaluate_val, "T_ZERO", **c.kw)
    # a DEV result without its registry line (registry deleted) is not accepted for the holdout
    c.registry.unlink()
    assert "no matching registry line" in refused(R.StageError, R.evaluate_holdout, "T_SPENT", "why", **c.kw)
    assert c.provider.holdout_log == []


def test_repeated_dev_runs_are_counted_in_the_result(ws, failures, tmp_path):
    """DEV may be re-run before VAL, but never quietly: every run is a registry line and the
    stored result says which attempt it is."""
    c = _clone(ws, tmp_path)
    again = R.evaluate_dev("T_ZERO", **c.kw)
    assert again["dev_attempts"] == 2 and again["code_changed_since_previous_dev"] is False
    assert kinds(c.registry)[("T_ZERO", "dev", "primary")] == 2 and kinds(c.registry)[("T_ZERO", "dev", "stress")] == 8
    assert again["runs"]["exness_base"]["net_profit"] == failures["zero"]["runs"]["exness_base"]["net_profit"]
    assert again["null"]["p_value"] == failures["zero"]["null"]["p_value"]          # deterministic: seeded
    assert "المحاولة رقم 2" in (c.results / "T_ZERO.dev.md").read_text(encoding="utf-8")


def test_interrupted_single_shot_stage_is_not_retried_silently(ws, edge, tmp_path):
    c = _clone(ws, tmp_path)
    (c.results / "T_EDGE.holdout.json").unlink()
    (c.results / "T_EDGE.holdout.started").write_text("2026-12-06T00:00:00Z", encoding="utf-8")
    assert "single-shot" in refused(R.StageError, R.evaluate_holdout, "T_EDGE", "retry", **c.kw)
    assert c.provider.holdout_log == []
    # a result computed under another pre-registration hash is not reused
    lock = c.dir / "prereg_test.lock.json"
    pre = c.dir / "prereg_test.json"
    pre.write_text(pre.read_text(encoding="utf-8") + " ", encoding="utf-8")
    lock.unlink()
    R.freeze_prereg(1, pre)
    assert "another pre-registration hash" in refused(R.StageError, R.evaluate_val, "T_EDGE", **c.kw)


# =========================================================================== E. diagnostics

def test_diagnostic_trial_against_a_matched_placebo(ws):
    doc = R.evaluate_diagnostic("T_DIAG", **ws.kw)
    v = doc["verdict"]
    assert v["gate"] == "diagnostic" and v["passed"] is True and v["differs_from_placebo"] is True and v["primary"] == "fwd_12"
    assert doc["outcomes"] == ["fwd_4", "fwd_12"] and doc["causality"]["passed"] is True
    assert doc["causality"]["event_cuts"] == 30 and doc["causality"]["random_cuts"] == 10
    t = doc["tests"]["fwd_12"]
    assert t["n_real"] > 400 and t["n_placebo"] > 300 and t["n_perm"] == 40_000
    # planted drift: 12 bars x 0.12 % = about 1.4 % in the direction of the marker
    assert 0.010 < t["diff"] < 0.019 and t["ci_low"] > 0.008 and t["ci_excludes_zero"] and abs(t["mean_placebo"]) < 0.004
    assert 0.002 < doc["tests"]["fwd_4"]["diff"] < 0.008
    assert doc["family"]["holm"] == 4 and crit(v, "holm_adjusted_p")["value"] < 0.05
    rec = [r for r in registry.load_trials(ws.registry) if r["name"] == "T_DIAG"]
    assert len(rec) == 1 and rec[0]["kind"] == "primary" and rec[0]["trial_kind"] == "diagnostic"
    assert R.evaluate_diagnostic("T_DIAG", **ws.kw)["stored"] is True
    assert "يختلف عن الضابط" in (ws.results / "T_DIAG.diag.md").read_text(encoding="utf-8")


def test_diagnostic_with_a_leaking_event_definition_is_rejected(ws):
    doc = R.evaluate_diagnostic("T_DIAG_PEEK", **ws.kw)
    assert doc["causality"]["passed"] is False and doc["causality"]["first_difference"]["layer"] == "event"
    assert doc["verdict"]["passed"] is False and doc["tests"] == {}
    assert crit(doc["verdict"], "events_causal")["passed"] is False
    assert not crit(doc["verdict"], "ci_excludes_zero")["applies"]
    assert "تسرب" in (ws.results / "T_DIAG_PEEK.diag.md").read_text(encoding="utf-8")


PARENT = {"vol_mult": 3.0, "stop_mult": 2.0, "tp_mult": 4.0}


def stratum_at_signal(ctx, cut=5.76):
    """A stratified analysis done right: the stratum is known at the close of the SIGNAL bar."""
    ev = R.parent_trade_events(ctx, planted_edge, PARENT, engine={"time_stop_bars": 12})
    rv = ctx.features.relative_volume(ctx.klines(), 20)
    ev["is_placebo"] = (rv.reindex(ev.index) < cut).to_numpy()
    return {"events": ev, "outcomes": ["r_multiple"]}


def stratum_at_entry_bar(ctx, cut=0.78):
    """The classic mistake: the stratum uses the volume of the ENTRY bar, which is not complete
    when the order is placed (one bar of look-ahead)."""
    ev = R.parent_trade_events(ctx, planted_edge, PARENT, engine={"time_stop_bars": 12})
    rv = ctx.features.relative_volume(ctx.klines(), 20).shift(-1)
    ev["is_placebo"] = (rv.reindex(ev.index) < cut).to_numpy()
    return {"events": ev, "outcomes": ["r_multiple"]}


def test_parent_trade_events_reports_open_and_pending_trades():
    ctx = R.ResearchContext("dev", "1h", provider=R.SyntheticData(MARKET, splits=SPLITS))
    df = ctx.klines()
    ev = R.parent_trade_events(ctx, planted_edge, PARENT, engine={"time_stop_bars": 12})
    ref = run_backtest(df, engine.as_signals(planted_edge(df, ctx, **PARENT), df),
                       R.research_config(engine={"time_stop_bars": 12})).trades
    done = ref[ref["exit_reason"] != "end"]
    full = ev[ev["complete"]]
    # the same trades, the same net R, indexed by the SIGNAL bar
    assert len(full) == len(done) > 400 and ev.index.name == "time" and not ev["pending"].any()
    assert list(full.index) == list(pd.DatetimeIndex(done["signal_time"]))
    assert np.allclose(full["r_multiple"], done["r_multiple"]) and set(ev["side"]) == {1.0, -1.0}
    assert (full["entry_time"] == full.index + pd.Timedelta(hours=1)).all()
    # cut right after a signal bar: the entry bar does not exist yet -> the row is there, pending
    k = int(np.flatnonzero(full["bars_held"].to_numpy() >= 6)[150])
    t = full.index[k]
    part = R.parent_trade_events(ctx.truncated(t + pd.Timedelta(hours=1)), planted_edge, PARENT, engine={"time_stop_bars": 12})
    last = part.iloc[-1]
    assert part.index[-1] == t and bool(last["pending"]) and not bool(last["complete"]) and math.isnan(last["r_multiple"])
    assert pd.isna(last["entry_time"]) and last["side"] == full["side"].iloc[k]
    assert list(part.index) == list(ev.index[ev.index <= t]) and np.array_equal(part["side"], ev["side"][ev.index <= t])
    assert np.allclose(part["r_multiple"].iloc[:-1], ev["r_multiple"][ev.index < t])
    # three bars later the trade is open: reported, not pending, outcome still unknown
    part3 = R.parent_trade_events(ctx.truncated(t + pd.Timedelta(hours=4)), planted_edge, PARENT, engine={"time_stop_bars": 12})
    last3 = part3.iloc[-1]
    assert part3.index[-1] == t and not bool(last3["pending"]) and not bool(last3["complete"]) and math.isnan(last3["r_multiple"])
    assert last3["entry_time"] == t + pd.Timedelta(hours=1) and pd.isna(last3["exit_time"])
    # no bars in the judged window, or no trade: an empty frame with the same columns
    none = R.parent_trade_events(ctx, planted_edge, {**PARENT, "vol_mult": 1e9})
    assert len(none) == 0 and list(none.columns) == list(ev.columns)


def test_stratified_causality_check_accepts_signal_bar_strata_and_rejects_entry_bar_strata():
    ctx = R.ResearchContext("dev", "1h", provider=R.SyntheticData(MARKET, splits=SPLITS))
    for fn, ok in ((stratum_at_signal, True), (stratum_at_entry_bar, False)):
        trial = {"id": "X", "kind": "stratified", "params": {}}
        ev, outcomes, primary = R._events_of(fn(ctx), "X")
        assert outcomes == ["r_multiple"] and primary == "r_multiple" and 0.1 < ev["is_placebo"].mean() < 0.9
        check = R._events_causal(fn, ctx, trial, ev, n_event_cuts=12, n_random_cuts=4, seed=3)
        assert check["passed"] is ok
        if not ok:
            assert check["first_difference"]["layer"] == "event"


def test_event_study_hand_example():
    idx = pd.date_range("2022-01-01", periods=10, freq="1h", tz="UTC")
    bars = pd.DataFrame({"open": [100, 101, 102, 104, 108, 110, 100, 90, 95, 99.0]}, index=idx)
    bars["high"] = bars["low"] = bars["close"] = bars["open"]
    ev = pd.DataFrame({"side": [1, -1, "long", 1]}, index=[idx[0], idx[2], idx[5], idx[8]])
    out = R.event_study(bars, ev, horizons=(1, 3))
    # event on bar 0: in at open[1] = 101, out one bar later at open[2] = 102, three bars later at open[4]
    assert out["fwd_1"].iloc[0] == pytest.approx(102 / 101 - 1) and out["fwd_3"].iloc[0] == pytest.approx(108 / 101 - 1)
    assert out["fwd_1"].iloc[1] == pytest.approx(-(108 / 104 - 1)) and out["side"].tolist() == [1.0, -1.0, 1.0, 1.0]
    assert out["fwd_3"].iloc[2] == pytest.approx(99 / 100 - 1)
    assert np.isnan(out["fwd_1"].iloc[3]) and np.isnan(out["fwd_3"].iloc[3])       # runs past the data: kept, NaN
    assert R.event_study(bars, idx[[0]], horizons=(1,), cost_bps=10)["fwd_1"].iloc[0] == pytest.approx(102 / 101 - 1 - 0.001)
    # an event on a bar that does not exist is dropped and counted; a window across a hole is NaN
    missing = R.event_study(bars, pd.DatetimeIndex([idx[0], idx[0] + pd.Timedelta(minutes=30)]), horizons=(1,))
    assert len(missing) == 1 and missing.attrs["dropped"] == 1
    holed = bars.drop(idx[3])
    out = R.event_study(holed, idx[[0, 1, 4]], horizons=(1, 2))
    assert out["fwd_1"].iloc[0] == pytest.approx(102 / 101 - 1) and np.isnan(out["fwd_2"].iloc[0])
    assert np.isnan(out["fwd_1"].iloc[1]) and out["fwd_1"].iloc[2] == pytest.approx(100 / 110 - 1)
    ev_col = R.event_study(bars, pd.DataFrame({"time": [idx[0]], "side": ["short"]}), horizons=(1,))
    assert ev_col["fwd_1"].iloc[0] == pytest.approx(-(102 / 101 - 1))


def test_matched_placebo_shares_hour_and_regime_and_avoids_events():
    bars = MARKET.iloc[:6000]
    events = bars.index[np.arange(300, 5900, 37)]
    ctrl = R.matched_placebo(bars, events, exclude_bars=5, tail_bars=13, vol_bounds=VOL_BOUNDS, seed=4)
    assert len(ctrl) + ctrl.attrs["unmatched"] == len(events) and len(ctrl) > 0.9 * len(events)
    assert ctrl.index.is_unique and not set(ctrl.index) & set(events)
    reg = R._features.basic_regime(bars, vol_bounds=VOL_BOUNDS)
    ev_reg = reg.loc[ctrl["matched_event"]]
    assert (ctrl["hour"].to_numpy() == pd.DatetimeIndex(ctrl["matched_event"]).hour.to_numpy()).all()
    assert (ctrl.index.hour == ctrl["hour"]).all()
    assert (ctrl["vol"].to_numpy() == ev_reg["vol"].to_numpy()).all() and (ctrl["trend"].to_numpy() == ev_reg["trend"].to_numpy()).all()
    assert (reg.loc[ctrl.index, "vol"].to_numpy() == ctrl["vol"].to_numpy()).all()
    pos, ev_pos = bars.index.get_indexer(ctrl.index), bars.index.get_indexer(events)
    assert np.abs(pos[:, None] - ev_pos[None, :]).min() > 5 and pos.max() < len(bars) - 13
    again = R.matched_placebo(bars, events, exclude_bars=5, tail_bars=13, vol_bounds=VOL_BOUNDS, seed=4)
    assert again.index.equals(ctrl.index)
    assert not R.matched_placebo(bars, events, exclude_bars=5, tail_bars=13, vol_bounds=VOL_BOUNDS, seed=5).index.equals(ctrl.index)
    two = R.matched_placebo(bars, events, n_per_event=2, exclude_bars=5, vol_bounds=VOL_BOUNDS, seed=4)
    assert len(two) > 1.8 * len(events) and two.index.is_unique


def test_placebo_test_finds_a_shift_and_not_noise():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.5, 1.0, 400), rng.normal(0.0, 1.0, 600)
    out = R.placebo_test(a, b, n_boot=2000, n_perm=5000, seed=1)
    assert out["diff"] == pytest.approx(a.mean() - b.mean()) and out["ci_low"] < out["diff"] < out["ci_high"]
    assert out["ci_excludes_zero"] and out["p_two_sided"] == pytest.approx(1 / 5001) and out["at_floor"]
    assert (out["n_real"], out["n_placebo"], out["n_perm"]) == (400, 600, 5000)
    # no difference: the p-values over many pairs are spread over (0, 1), not piled up near zero
    ps = [R.placebo_test(rng.normal(0, 1, 80), rng.normal(0, 1, 120), n_boot=200, n_perm=400, seed=s)["p_two_sided"]
          for s in range(60)]
    assert 0.35 < np.mean(ps) < 0.65 and np.mean(np.array(ps) < 0.05) <= 0.15
    nan = R.placebo_test([1.0, np.nan], [np.nan, np.nan])
    assert math.isnan(nan["diff"]) and nan["ci_excludes_zero"] is False and nan["n_real"] == 1


# =========================================================================== F. machinery without a prereg

def test_run_dev_machinery_on_a_plain_strategy_with_a_custom_logger():
    """What the part-D self-check uses: no pre-registration, registry kind chosen by the caller."""
    bars = make_market(seed=21, planted=False, end="2021-12-31 23:00")
    logged = []

    def strategy(df):
        return zero_edge(df, None, every=29)

    out = R.run_dev_machinery(bars, strategy, R.research_config(engine={"time_stop_bars": 12}), timeframe="1h",
                              eval_start="2021-02-01", plateau=[({"every": 31}, lambda df: zero_edge(df, None, every=31))],
                              rules={"bootstrap_runs": 500, "lookahead_signal_cuts": 20, "lookahead_random_cuts": 20},
                              logger=lambda kind, res, params, notes: logged.append((kind, res.cfg.costs.name, params)) or f"id{len(logged)}",
                              seed=3)
    assert [k for k, _, _ in logged] == ["primary", "stress", "stress", "stress", "stress", "plateau"]
    assert logged[0][1] == "exness_base" and logged[-1][2] == {"every": 31} and out["registry_primary"] == "id1"
    assert out["lookahead"]["passed"] and out["lookahead"]["signal_cuts"] == 20
    assert out["logged"] is True and out["lookahead"]["crashed"] is False and out["lookahead"]["first_cut"] == 31 * 24
    assert out["data"]["start"].startswith("2021-02-01") if isinstance(out["data"]["start"], str) else out["data"]["start"] == pd.Timestamp("2021-02-01", tz="UTC")
    assert out["data"]["warmup_bars"] == 31 * 24
    assert out["gate1"]["passed"] is False and out["null"]["model"] == "same_exits" and out["null"]["stage"] == 1
    assert 0.02 < out["null"]["p_value"] < 0.999 and len(out["plateau"]) == 1
    assert set(out) >= {"lookahead", "data", "engine", "runs", "plateau", "null", "bootstrap", "sharpe_daily", "buy_hold",
                        "min_balance", "gate1", "timings_s", "year_share_r_pct"}


def test_degenerate_null_is_an_error_not_a_number():
    """Stop distances that exist only on the signal bars leave the null nowhere to enter."""
    bars = make_market(seed=22, planted=False, end="2021-06-30 23:00")

    def strategy(df, thin=False):
        sig = zero_edge(df, None, every=29)
        stop = sig.pop("stop_dist")
        sig.pop("tp_dist")
        if thin:                               # a stop on every 12th bar only: about 7 eligible bars per trade
            keep = (np.arange(len(df)) % 12 == 0) | sig["long"] | sig["short"]
            return {**sig, "stop_dist": stop.where(keep)}
        return {**sig, "stop_dist_long": stop.where(sig["long"]), "stop_dist_short": stop.where(sig["short"])}

    # logger=None is the explicit opt-out of the registry (synthetic bars, nothing to record)
    kw = dict(timeframe="1h", logger=None,
              rules={"bootstrap_runs": 200, "lookahead_signal_cuts": 5, "lookahead_random_cuts": 5})
    with pytest.raises(R.HarnessError, match="null is degenerate"):
        R.run_dev_machinery(bars, strategy, R.research_config(engine={"time_stop_bars": 12}), **kw)
    # a thin but usable null is computed and flagged
    out = R.run_dev_machinery(bars, lambda df: strategy(df, thin=True), R.research_config(engine={"time_stop_bars": 12}), **kw)
    assert out["null"]["thin_null"] is True and 2 <= out["null"]["eligible_bars_per_trade"] < 10
    assert out["logged"] is False and "registry_primary" in out and out["registry_primary"] is None


def _gate1_input(n, pf=1.5, dd=10.0, net=100.0, net2=50.0, ci_low=0.001, beats=True, plateau=(True, True)):
    return {"runs": {"exness_base": {"n_trades": n, "profit_factor": pf, "max_drawdown_pct": dd, "net_profit": net},
                     "stress2x": {"net_profit": net2}},
            "bootstrap": {"mean_daily_return": {"ci_low": ci_low}}, "buy_hold": {"outperforms": beats},
            "plateau": [{"positive": p} for p in plateau]}


def test_gate_1_thresholds_and_the_slow_track():
    g = R._gate1
    assert g(_gate1_input(200), 60)["passed"] and not g(_gate1_input(199), 60)["passed"]
    assert g(_gate1_input(100), 240)["passed"] and g(_gate1_input(100), 240)["track"] == "standard"
    assert not g(_gate1_input(150), 60)["passed"]                         # 1h needs 200 whatever else is true
    # 4h and above with 40..99 trades: accepted only with both extra conditions, and labelled
    slow = g(_gate1_input(60), 240)
    assert slow["passed"] and slow["track"] == "slow_small_sample" and slow["small_sample"] is True
    assert crit(slow, "n_trades")["threshold"] == 40 and crit(slow, "slow_track_daily_ci_low")["applies"]
    assert not g(_gate1_input(60, ci_low=-0.0001), 240)["passed"]
    assert not g(_gate1_input(60, ci_low=None), 240)["passed"]
    assert not g(_gate1_input(60, beats=False), 240)["passed"]
    assert not g(_gate1_input(39), 240)["passed"] and not g(_gate1_input(39), 1440)["passed"]
    assert g(_gate1_input(45), 1440)["small_sample"] is True
    # the performance thresholds are the protocol's
    assert not g(_gate1_input(300, pf=1.149), 60)["passed"] and g(_gate1_input(300, pf=1.15), 60)["passed"]
    assert not g(_gate1_input(300, dd=20.01), 60)["passed"] and g(_gate1_input(300, dd=20.0), 60)["passed"]
    assert not g(_gate1_input(300, net2=-1.0), 60)["passed"] and not g(_gate1_input(300, net=0.0), 60)["passed"]
    assert not g(_gate1_input(300, pf=float("nan")), 60)["passed"]
    assert not g(_gate1_input(300, plateau=(True, False)), 60)["passed"]
    none = g(_gate1_input(300, plateau=()), 60)
    assert none["passed"] and not crit(none, "plateau_neighbours_positive")["applies"]


def test_summary_table_and_arabic_export(ws, edge, spent, failures):
    R.evaluate_diagnostic("T_DIAG", **ws.kw)
    df = R.summary_table(1, prereg_path=ws.prereg, results_dir=ws.results).set_index("id")
    assert list(df.index) == ["T_EDGE", "T_ZERO", "T_PEEK", "T_SPENT", "T_DIAG", "T_DIAG_PEEK"]
    row = df.loc["T_EDGE"]
    assert row["stage"] == "holdout" and all(bool(row[g]) is True for g in ("g1", "g2", "g3", "g4", "g5", "g6"))
    assert row["n_trades_dev"] == edge["dev"]["runs"]["exness_base"]["n_trades"]
    assert df.loc["T_ZERO", "stage"] == "dev" and bool(df.loc["T_ZERO", "g1"]) is False and pd.isna(df.loc["T_ZERO", "g2"])
    assert bool(df.loc["T_PEEK", "g1"]) is False and pd.isna(df.loc["T_PEEK", "n_trades_dev"])
    assert df.loc["T_SPENT", "stage"] == "robust" and pd.isna(df.loc["T_SPENT", "g2"]) and bool(df.loc["T_SPENT", "g3"]) is True
    assert df.loc["T_DIAG", "stage"] == "diag" and bool(df.loc["T_DIAG", "diagnostic"]) is True
    md = R.summary_markdown(1, prereg_path=ws.prereg, results_dir=ws.results)
    assert "ملخص جولة البحث 1" in md and "| T_EDGE |" in md and "ليست دليل ربحية" in md and "يختلف عن الضابط" in md
    assert "اجتياز بوابة ليس اعتمادًا" in md and f"| {int(row['n_trades_dev']):,} |" in md
    if edge["dev"]["null"]["at_floor"]:                                 # a p-value at the Monte Carlo floor is never printed
        assert pd.isna(row["p_raw_dev"]) and bool(row["p_at_floor"]) is True and "عند أرضية الدقة" in md
    st = R.stage_reached("T_ZERO", ws.results)
    assert st["stage"] == "dev" and st["dev"]["gate1"]["passed"] is False
    assert R.stage_reached("NOPE", ws.results) == {"stage": "none"}


def test_cli_refuses_politely_and_has_no_holdout_command(capsys):
    assert R.main(["status"]) == 0
    assert "round 1" in capsys.readouterr().out
    assert R.main(["dev", "NO_SUCH_TRIAL_ID_0"]) == 2                     # no lock, or an unknown id: refused
    assert "REFUSED" in capsys.readouterr().err
    for cmd in ("holdout", "freeze"):
        with pytest.raises(SystemExit):
            R.main([cmd, "X"])
    capsys.readouterr()


# =========================================================================== G. the null models (stats additions)

def walk(n, seed, vol=0.004):
    rng = np.random.default_rng(seed)
    close = 30_000 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    open_ = np.concatenate(([30_000.0], close[:-1]))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": 1.0}, index=idx)


def random_strategy(df, seed, p=1 / 30, exits=None):
    """Entries that know nothing: Bernoulli signals, fixed stop / target."""
    rng = np.random.default_rng(10_000 + seed)
    n = len(df)
    u = rng.random(n)
    kw = dict(long=u < p / 2, short=(u >= p / 2) & (u < p), stop_dist=300.0, tp_dist=450.0)
    if exits:
        kw.update(stop_dist=20_000.0, tp_dist=None, exit_long=rng.random(n) < exits, exit_short=rng.random(n) < exits)
    return make_signals(df, **kw)


CFG = BTConfig.research("exness_base", sizing="risk", risk_pct=1.0, anchor="fill", time_stop_bars=12)


def test_fast_null_agrees_with_the_reference_benchmark():
    df = walk(3000, 5)
    sig = random_strategy(df, 5)
    ref = stats.random_entry_benchmark(df, sig, CFG, n_runs=1500, seed=1)
    fast = stats.random_entry_benchmark_fast(df, sig, CFG, n_runs=20_000, seed=2)
    assert (fast.n_trades, fast.n_long, fast.n_short) == (ref.n_trades, ref.n_long, ref.n_short)
    assert fast.observed_net_r == pytest.approx(ref.observed_net_r) and fast.n_runs == 20_000
    se = math.sqrt(ref.null_net_r.var() / 1500 + fast.null_net_r.var() / 20_000)
    assert abs(ref.null_net_r.mean() - fast.null_net_r.mean()) < 4 * se
    assert fast.null_net_r.std() == pytest.approx(ref.null_net_r.std(), rel=0.12)
    assert abs(fast.p_value - ref.p_value) < 0.06
    assert fast.null_trades_share == pytest.approx(ref.null_trades_share, abs=0.02)
    # a plan is reusable and deterministic per seed; different seeds give independent stages
    plan = stats.plan_random_entry(df, sig, CFG)
    assert isinstance(plan, stats.NullPlan) and plan.model == "same_exits" and plan.n_bars == 3000
    a, b, c = plan.run(2000, seed=7), plan.run(2000, seed=7), plan.run(2000, seed=8)
    assert np.array_equal(a.null_net_r, b.null_net_r) and not np.array_equal(a.null_net_r, c.null_net_r)
    assert a.p_value == pytest.approx(fast.p_value, abs=0.05)


def test_null_p_values_are_roughly_uniform_for_a_strategy_without_edge():
    """Calibration (amendment 1, items 3-4): when entries carry no information the p-value of the
    random-entry benchmark must behave like a uniform number, not pile up near 0 or 1."""
    ps = []
    for seed in range(100):
        df = walk(1500, 100 + seed)
        ps.append(stats.random_entry_benchmark_fast(df, random_strategy(df, seed), CFG, n_runs=400, seed=seed).p_value)
    ps = np.array(ps)
    assert sps.kstest(ps, "uniform").pvalue > 0.01, (ps.mean(), np.quantile(ps, [0.1, 0.5, 0.9]))
    assert 0.40 < ps.mean() < 0.60 and np.mean(ps < 0.05) <= 0.12 and np.mean(ps > 0.95) <= 0.12


def test_duration_null_p_values_are_roughly_uniform_too():
    cfg = BTConfig.research("exness_base", sizing="risk", risk_pct=1.0, anchor="fill")
    ps, models = [], set()
    for seed in range(100):
        df = walk(1500, 300 + seed)
        sig = random_strategy(df, seed, p=1 / 25, exits=1 / 10)
        res = stats.duration_null_benchmark(df, sig, cfg, n_runs=400, seed=seed)
        ps.append(res.p_value)
        models.add(R._null_model_for(sig, cfg))
    ps = np.array(ps)
    assert models == {"duration"}
    assert sps.kstest(ps, "uniform").pvalue > 0.01, (ps.mean(), np.quantile(ps, [0.1, 0.5, 0.9]))
    assert 0.40 < ps.mean() < 0.60 and np.mean(ps < 0.05) <= 0.12


def test_null_model_choice_follows_the_exit_type():
    df = walk(400, 1)
    fixed = random_strategy(df, 1)
    assert R._null_model_for(fixed, CFG) == "same_exits"
    assert R._null_model_for(random_strategy(df, 1, exits=0.1), CFG) == "duration"
    assert R._null_model_for(fixed, BTConfig.research("exness_base", on_opposite="reverse")) == "duration"
    assert R._null_model_for(fixed, BTConfig.research("exness_base", position_hook=lambda view: None)) == "duration"
    assert R._null_model_for(fixed, BTConfig.research("exness_base", trail_r=2.0, time_stop_bars=5)) == "same_exits"
    # the trial's free-text field is only compared with that choice
    assert R._named_null_model("Harness null model 'duration' (plan_duration_null); not same_exits") == "duration"
    assert R._named_null_model("same_exits") == "same_exits" and R._named_null_model("matched placebo") is None
    assert R._named_null_model(None) is None


def test_both_nulls_detect_a_planted_edge_and_keep_the_side_mix():
    bars = MARKET.iloc[:6000]
    ctx = SimpleNamespace(features=R._features)
    sig = engine.as_signals(planted_edge(bars, ctx), bars)
    res = stats.random_entry_benchmark_fast(bars, sig, CFG, n_runs=5000, seed=1)
    assert res.n_exceed == 0 and res.p_value == pytest.approx(1 / 5001)
    assert res.n_long > 40 and res.n_short > 40 and 0.95 < res.null_trades_share <= 1.0
    sig_x = engine.as_signals(planted_edge(bars, ctx, exit_bars=12), bars)
    cfg = BTConfig.research("exness_base", sizing="risk", risk_pct=1.0, anchor="fill")
    plan = stats.plan_duration_null(bars, sig_x, cfg)
    dur = plan.run(5000, seed=1)
    assert plan.model == "duration" and dur.n_exceed == 0 and (dur.n_long, dur.n_short) == (plan.n_long, plan.n_short)
    assert dur.null_n_trades.mean() == pytest.approx(dur.n_trades, rel=0.05)
    # per-side eligibility: a mask restricts where the null may enter, separately for each side
    hours = bars.index.hour.to_numpy()
    only = stats.plan_random_entry(bars, sig, CFG, eligible_long=hours < 12, eligible_short=hours >= 12)
    every = stats.plan_random_entry(bars, sig, CFG)
    assert only.eligible_long < 0.55 * every.eligible_long and only.eligible_short < 0.55 * every.eligible_short
    assert only.eligible_long + only.eligible_short == pytest.approx(every.eligible_long, rel=0.02)


def test_matched_exposure_buy_and_hold():
    # a rising market: +0.02 % per bar, no noise
    n = 24 * 200
    idx = pd.date_range("2022-01-01", periods=n, freq="1h", tz="UTC")
    close = 30_000 * np.exp(np.arange(1, n + 1) * 0.0002)
    df = pd.DataFrame({"open": np.concatenate(([30_000.0], close[:-1])), "high": close, "low": np.concatenate(([30_000.0], close[:-1])),
                       "close": close, "volume": 1.0}, index=idx)
    cfg = BTConfig.research("zero", sizing="fraction", fraction=0.5)
    always = np.zeros(n, bool)
    always[0] = True
    held = run_backtest(df, make_signals(df, long=always), cfg)                 # one long, never closed
    bh = stats.matched_exposure_buy_hold(df, held, n_boot=500, seed=1)
    assert bh["applies"] is True and 0.45 < bh["avg_exposure"] < 0.75 and bh["time_in_market_pct"] > 99
    assert bh["btc_total_return_pct"] == pytest.approx((math.exp(n * 0.0002) - 1) * 100, rel=1e-6)
    # merely holding the asset does not beat holding the same exposure: the excess is ~0, not "skill"
    assert abs(bh["strategy_total_return_pct"] - bh["benchmark_total_return_pct"]) < 0.12 * bh["btc_total_return_pct"]
    assert abs(bh["excess_mean_daily"]) < 0.0006
    # a flat book has zero exposure: buy and hold is not the alternative
    flat = run_backtest(df, make_signals(df, long=np.zeros(n, bool)), cfg)
    out = stats.matched_exposure_buy_hold(df, flat, n_boot=200)
    assert out["applies"] is False and out["avg_exposure"] == 0.0 and out["benchmark_total_return_pct"] == 0.0
    # a short-only book in a rising market has negative exposure: not judged against buy and hold
    short = np.zeros(n, bool)
    short[::48] = True
    sres = run_backtest(df, make_signals(df, short=short, stop_dist=5_000.0), BTConfig.research("zero", sizing="fraction", fraction=0.5, time_stop_bars=24))
    assert stats.matched_exposure_buy_hold(df, sres, n_boot=200)["applies"] is False


# =========================================================================== H. contracts added after the independent review
# (the attacks themselves are tests/test_review_harness.py; these tests pin the new behaviour
#  from the inside and check that honest code still gets through)

MACH = {"timeframe": "1h", "logger": None,           # logger=None: synthetic bars, nothing to record
        "rules": {"bootstrap_runs": 200, "lookahead_signal_cuts": 5, "lookahead_random_cuts": 5, "lookahead_hook_cuts": 30}}


def hooked(df, min_bars=5, leak=False):
    """Long on a clock; a position hook leaves a losing trade after ``min_bars`` bars. It reads
    its view only (causal). With ``leak`` it looks the NEXT close up in the frame it captured."""
    close = df["close"].to_numpy()
    h = df.index.as_unit("ns").asi8 // HOUR_NS

    def hook(view):
        if leak:
            j = int(df.index.get_loc(view.time))
            if j + 1 < len(close) and close[j + 1] < close[j]:
                view.exit_now = True
        elif view.bars_held >= min_bars and view.close < view.entry_price:
            view.exit_now = True

    return {"long": h % 29 == 0, "stop_dist": 2.0 * range_atr(df), "engine": {"position_hook": hook}}


def session_rule(df, ctx, every=41, stop_mult=2.0, tp_mult=2.0):
    """The zero-edge clock rule inside a daily window only; the window goes to the null as 'eligible'."""
    hour = df.index.hour.to_numpy()
    inside = (hour >= 8) & (hour < 20)
    out = zero_edge(df, ctx, every, stop_mult, tp_mult)
    return {**out, "long": out["long"] & inside, "short": out["short"] & inside, "eligible": inside}


def _with_trial(tmp: Path, **changes) -> SimpleNamespace:
    """A fresh frozen workspace whose pre-registration holds one more trial: T_ZERO with ``changes``."""
    w = workspace(tmp)
    doc = json.loads(w.prereg.read_text(encoding="utf-8"))
    base = next(t for t in doc["trials"] if t["id"] == "T_ZERO")
    doc["trials"].append({**base, "id": "T_NEW", "plateau": [], **changes})
    w.prereg.write_text(json.dumps(doc), encoding="utf-8")
    R.freeze_prereg(1, w.prereg)
    return w


def _hook_run(bars, **params):
    strategy = R.BoundStrategy(hooked, params=params)
    strategy(bars)                                          # the full-length call hands the hook over
    cfg = R.research_config(sides="long", engine={"time_stop_bars": 24, **strategy.extras["engine"]})
    return R.run_dev_machinery(bars, strategy, cfg, eval_start="2021-01-15", **MACH)


def test_a_causal_position_hook_passes_its_lookahead_check_and_a_leaking_one_does_not():
    bars = make_market(seed=23, planted=False, end="2021-04-30 23:00")
    ok = _hook_run(bars)
    hook = ok["lookahead"]["hook"]
    assert ok["lookahead"]["passed"] and ok["lookahead"]["first_cut"] == 14 * 24
    assert hook["passed"] and hook["bars_acted"] > 0 and 10 <= hook["cuts"] <= 30 and hook["hook_calls"] > hook["cuts"]
    assert ok["null"]["model"] == "duration" and ok["runs"]["exness_base"]["n_trades"] == hook["full_trades"]
    bad = _hook_run(bars, leak=True)
    assert bad["lookahead"]["passed"] is False and bad["lookahead"]["crashed"] is False and "runs" not in bad
    assert "position hook decides differently" in bad["lookahead"]["error"] and bad["gate1"]["track"] == "rejected"
    # a strategy that does not rebuild its hook on every call cannot be verified: rejected, never waved through
    plain = lambda df: {k: v for k, v in hooked(df).items() if k != "engine"}             # noqa: E731
    cfg = R.research_config(sides="long", engine={"position_hook": hooked(bars)["engine"]["position_hook"]})
    out = R.run_dev_machinery(bars, plain, cfg, **MACH)
    assert out["lookahead"]["passed"] is False and "cannot be checked" in out["lookahead"]["error"]


def test_a_crash_on_a_truncated_history_is_reported_as_a_crash_not_as_a_leak(failures):
    bars = make_market(seed=24, planted=False, end="2021-03-31 23:00")

    def fragile(df):
        if len(df) < len(bars):
            raise KeyError("needs the whole history")
        return zero_edge(df, None, every=29)

    out = R.run_dev_machinery(bars, fragile, R.research_config(engine={"time_stop_bars": 12}), **MACH)
    la = out["lookahead"]
    assert la["passed"] is False and la["crashed"] is True and "a crash, not a detected leak" in la["error"]
    assert out["gate1"]["passed"] is False and out["gate1"]["track"] == "rejected" and "runs" not in out
    peek = failures["peek"]["lookahead"]                                # a real leak is reported as a leak
    assert peek["passed"] is False and peek["crashed"] is False


def test_lookahead_cuts_start_at_the_judged_window():
    """Bars before the judged window are warm-up: no cut is placed there (a rule may be unable to
    say anything on its first bars; the default ``first_cut=0`` keeps the old behaviour)."""
    bars = make_market(seed=26, planted=False, end="2021-03-31 23:00")
    cfg = R.research_config(engine={"time_stop_bars": 12})
    seen = []

    def spying(df):
        seen.append(len(df))
        return zero_edge(df, None, every=29)

    a = 20 * 24
    rep = engine.verify_no_lookahead(bars, spying, cfg, n_signal_cuts=10, n_random_cuts=10, first_cut=a)
    assert rep["first_cut"] == a and min(seen) > a and max(seen) == len(bars)
    assert rep["signal_cuts"] == 10 and rep["random_cuts"] == 10
    seen.clear()
    rep0 = engine.verify_no_lookahead(bars, spying, cfg, n_signal_cuts=10, n_random_cuts=10)
    assert rep0["first_cut"] == 0 and min(seen) < a


def test_run_dev_machinery_never_runs_unlogged_by_accident():
    bars = make_market(seed=22, planted=False, end="2021-06-30 23:00")
    cfg = R.research_config(engine={"time_stop_bars": 12})
    with pytest.raises(TypeError, match="logger"):
        R.run_dev_machinery(bars, lambda df: zero_edge(df, None, every=29), cfg, timeframe="1h")
    lines = []

    def log(kind, result, params, notes, extra=None):
        lines.append((kind, result.cfg.costs.name, extra))
        return f"id{len(lines)}"

    def no_room_for_a_null(df):
        sig = zero_edge(df, None, every=29)
        stop = sig.pop("stop_dist")
        sig.pop("tp_dist")
        return {**sig, "stop_dist_long": stop.where(sig["long"]), "stop_dist_short": stop.where(sig["short"])}

    kw = {**MACH, "logger": log}
    with pytest.raises(R.HarnessError, match="null is degenerate"):
        R.run_dev_machinery(bars, no_room_for_a_null, cfg, **kw)
    # the five backtests ran before the error: they are in the registry, without a verdict
    assert [(k, c) for k, c, _ in lines] == [("primary", "exness_base"), ("stress", "zero"), ("stress", "stress2x"),
                                              ("stress", "stress3x"), ("stress", "bps_only")]
    assert all(extra is None for _, _, extra in lines)
    lines.clear()
    out = R.run_dev_machinery(bars, lambda df: zero_edge(df, None, every=29), cfg, **kw)
    assert out["logged"] is True and out["registry_primary"] == "id1" and len(lines) == 5
    gate = lines[0][2]["gate"]["gate1"]                                 # the primary line carries the verdict record
    assert gate["passed"] is out["gate1"]["passed"]
    assert [c[0] for c in gate["criteria"]] == [c["name"] for c in out["gate1"]["criteria"]]
    assert all(extra is None for _, _, extra in lines[1:])


def test_decision_p_is_the_larger_of_the_net_and_the_cost_matched_p(ws, edge, failures):
    for null in (edge["dev"]["null"], failures["zero"]["null"]):
        assert null["p_value_rule"] == "max(p_value_net_r, p_value_cost_matched)"
        assert null["p_value"] == max(null["p_value_net_r"], null["p_value_cost_matched"])
        assert null["n_exceed"] == max(null["n_exceed_net_r"], null["n_exceed_cost_matched"])
        assert null["strategy_cost_r_per_trade"] > 0 and null["null_cost_r_per_trade"] > 0
        inputs = null["inputs"]
        assert inputs["supplied"] == [] and inputs["null_stop_ratio_enforced"] is False
        assert inputs["null_stop_ratio_bounds"] == list(R.NULL_STOP_RATIO_BOUNDS) and 0.5 < inputs["null_stop_ratio"] < 2.0
    # the Arabic report says how the decision p was formed and never prints a value that sits at the floor
    zero_md = (ws.results / "T_ZERO.dev.md").read_text(encoding="utf-8")
    assert "حُسبت p بطريقتين" in zero_md and "المعتمدة هي الأكبر من القيمتين" in zero_md
    assert failures["zero"]["null"]["at_floor"] is False and f"{failures['zero']['null']['p_value']:.5f}" in zero_md
    if edge["dev"]["null"]["at_floor"]:
        edge_md = (ws.results / "T_EDGE.dev.md").read_text(encoding="utf-8")
        assert "كلتاهما عند أرضية الدقة" in edge_md and "p الخام = أقل من" in edge_md and "لا تُنشر كقياس" in edge_md


def test_null_inputs_are_checked_against_the_rule_itself():
    bars = make_market(seed=25, planted=False, end="2021-06-30 23:00")
    cfg = R.research_config(engine={"time_stop_bars": 12})
    raw = zero_edge(bars, None, every=29)
    sig = engine.as_signals(raw, bars)
    primary = run_backtest(bars, sig, cfg)
    assert len(primary.trades) > 100

    def check(extras, **kw):
        return R._null_inputs_check(bars, sig, primary, extras, **kw)

    plain = check({})
    assert plain["supplied"] == [] and plain["null_stop_ratio_enforced"] is False and 0.8 < plain["null_stop_ratio"] < 1.25
    assert plain["sha256"] is None                                      # nothing was handed over
    # 1. an eligibility mask must contain every bar the rule itself traded on
    everywhere = np.ones(len(bars), dtype=bool)
    assert check({"eligible": everywhere})["supplied"] == ["eligible"]
    daytime = bars.index.hour.to_numpy() < 24
    assert len(check({"eligible": everywhere})["sha256"]) == 64
    assert check({"eligible": everywhere})["sha256"] == check({"eligible": daytime})["sha256"]      # same content
    assert check({"eligible": everywhere})["sha256"] != check({"eligible_long": everywhere})["sha256"]
    third = primary.trades.iloc[3]
    side, other = (("long", "short") if third["side"] == "long" else ("short", "long"))
    holed = everywhere.copy()
    holed[int(third["signal_idx"])] = False
    assert "excludes" in refused(R.HarnessError, check, {"eligible": holed})
    assert "excludes" in refused(R.HarnessError, check, {f"eligible_{side}": holed})
    assert check({f"eligible_{other}": holed})["supplied"] == [f"eligible_{other}"]    # not a bar of that side
    # 2. on its own signal bars the null must use the rule's own distances
    quarter = engine.as_signals({**raw, "stop_dist": raw["stop_dist"] * 0.25, "tp_dist": raw["tp_dist"] * 0.25}, bars)
    assert "another stop distance" in refused(R.HarnessError, check, {"null_signals": quarter})
    far = engine.as_signals({**raw, "tp_dist": raw["tp_dist"] * 3.0}, bars)
    assert "another target distance" in refused(R.HarnessError, check, {"null_signals": far})
    # 3. elsewhere it may differ, but only inside the pre-registered bounds of the stop ratio
    traded = np.zeros(len(bars), dtype=bool)
    traded[primary.trades["signal_idx"].to_numpy()] = True
    wide = engine.as_signals({**raw, "stop_dist": raw["stop_dist"].where(traded, raw["stop_dist"] * 3.0)}, bars)
    assert "allowed 0.5..2" in refused(R.HarnessError, check, {"null_signals": wide})
    ok = check({"null_signals": wide}, ratio_bounds=(0.5, 4.0))
    assert ok["supplied"] == ["null_signals"] and ok["null_stop_ratio_enforced"] is True and 2.5 < ok["null_stop_ratio"] < 3.5


def test_null_inputs_of_a_trial_must_be_pre_registered(tmp_path):
    undeclared = _with_trial(tmp_path / "a", function="session_rule")
    msg = refused(R.HarnessError, R.evaluate_dev, "T_NEW", **undeclared.kw)
    assert "['eligible']" in msg and "does not" in msg and registry.count_trials(undeclared.registry) == 0
    declared = _with_trial(tmp_path / "b", function="session_rule", null_inputs=["eligible"])
    null = R.evaluate_dev("T_NEW", **declared.kw)["null"]
    assert null["inputs"]["supplied"] == ["eligible"] and null["model"] == "same_exits"
    assert len(null["inputs"]["sha256"]) == 64                          # what was handed over is on record
    assert null["eligible_long_bars"] <= 0.5 * null["n_bars"] and null["eligible_short_bars"] <= 0.5 * null["n_bars"]
    # the two ways of declaring: the list, or the key name in quotes inside the null_model text
    und = R._undeclared_null_inputs
    assert und({"null_model": "same_exits; the function returns 'eligible' = the 08-20 UTC window"}, {"eligible": 1}) == []
    assert und({"null_model": "eligible bars only"}, {"eligible": 1, "null_signals": None}) == ["eligible"]
    assert und({"null_model": "returns 'eligible_long'", "null_inputs": ["null_signals"]},
               {"eligible": 1, "eligible_long": 1, "null_signals": 1}) == ["eligible"]
    # and the pre-registration format knows both new keys
    doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
    doc["trials"][0].update(null_inputs=["eligible", "null_signals"], null_stop_ratio_bounds=[0.5, 3])
    assert R.validate_prereg(doc) == []
    doc["trials"][0]["null_inputs"] = ["eligible", "stops"]
    doc["trials"][1]["null_inputs"] = "eligible"
    doc["trials"][2]["null_stop_ratio_bounds"] = [2.0, 0.5]
    doc["trials"][3]["null_stop_ratio_bounds"] = [0.5]
    problems = R.validate_prereg(doc)
    assert sum("null_inputs must be a list" in x for x in problems) == 2
    assert sum("null_stop_ratio_bounds must be [low, high]" in x for x in problems) == 2 and len(problems) == 4


def test_engine_extras_fill_only_what_the_frozen_trial_leaves_open(failures, tmp_path):
    assert failures["peek"]["engine"]["time_stop_bars"] == 12           # T_PEEK freezes no engine block: its extras apply
    clash = _with_trial(tmp_path / "a", function="peeking", params={"ahead": 3}, sides="long", engine={"time_stop_bars": 6})
    msg = refused(R.HarnessError, R.evaluate_dev, "T_NEW", **clash.kw)
    assert "time_stop_bars" in msg and "frozen" in msg and registry.count_trials(clash.registry) == 0
    same = _with_trial(tmp_path / "b", function="peeking", params={"ahead": 3}, sides="long", engine={"time_stop_bars": 12})
    assert R.evaluate_dev("T_NEW", **same.kw)["lookahead"]["passed"] is False      # no clash: it reaches the look-ahead gate


def test_the_provider_behind_a_context_is_a_view_cut_like_the_context():
    provider = R.SyntheticData(MARKET, splits=SPLITS)
    ctx = R.ResearchContext("dev", "1h", provider=provider)
    view = ctx.provider
    assert view.is_synthetic and not isinstance(view, R.SyntheticData)
    assert view.klines("1h", "dev").index.equals(ctx.klines().index) and view.bounds() == (ctx.eval_start, ctx.eval_end)
    for split in ("val", "dev+val", "holdout", "all"):
        with pytest.raises(R.StageError, match="its own split"):
            view.klines("1h", split)
        with pytest.raises(R.StageError, match="its own split"):
            view.bounds(split)
    cut = pd.Timestamp("2021-06-01", tz="UTC")
    early = ctx.truncated(cut)
    assert early.provider.klines().index[-1] == cut - pd.Timedelta(hours=1)
    assert early.provider.klines("4h", "dev").index[-1] == cut - pd.Timedelta(hours=4)
    assert provider.holdout_log == []


def test_a_registry_with_lines_of_the_round_refuses_another_hash(ws, failures, tmp_path):
    c = _clone(ws, tmp_path)
    pre, lock = c.dir / "prereg_test.json", c.dir / "prereg_test.lock.json"
    assert R.freeze_prereg(1, pre, registry_path=c.registry)["sha256"] == R.prereg_sha256(1, pre)    # unchanged: idempotent
    doc = json.loads(pre.read_text(encoding="utf-8"))
    doc["trials"][1]["params"]["every"] = 37                            # "improve" T_ZERO after its DEV result
    pre.write_text(json.dumps(doc), encoding="utf-8")
    lock.unlink()
    msg = refused(R.RefreezeError, R.freeze_prereg, 1, pre, registry_path=c.registry)
    assert "another pre-registration hash" in msg and not lock.exists()
    assert issubclass(R.RefreezeError, R.PreregError) and issubclass(R.RefreezeError, R.StageError)
    # frozen without the registry (the call form without registry_path): every stage still refuses
    R.freeze_prereg(1, pre)
    assert "another pre-registration hash" in refused(R.RefreezeError, R.evaluate_dev, "T_ZERO", **c.kw)
    assert "another pre-registration hash" in refused(R.RefreezeError, R.evaluate_diagnostic, "T_DIAG", **c.kw)
    with pytest.raises(R.PreregError, match="test-only"):
        R.freeze_prereg(1, registry_path=c.registry)                    # the real file always goes with the real registry


def test_a_path_override_cannot_point_at_the_real_registry_or_results(tmp_path):
    w = frozen(tmp_path)
    real = R.ROOT / "research" / "trials.jsonl"
    size = real.stat().st_size if real.exists() else None
    with pytest.raises(R.PreregError, match="real registry or results"):
        R.evaluate_dev("T_ZERO", **{**w.kw, "registry_path": real})
    with pytest.raises(R.PreregError, match="real registry or results"):
        R.evaluate_dev("T_ZERO", **{**w.kw, "results_dir": R.ROOT / "research" / "round1" / "results"})
    assert (real.stat().st_size if real.exists() else None) == size and not w.registry.exists()


def test_summary_shows_an_edited_result_as_broken_never_as_a_verdict(ws, failures, edge, tmp_path):
    c = _clone(ws, tmp_path)
    pre = c.dir / "prereg_test.json"
    p = c.results / "T_ZERO.dev.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    doc["gate1"]["passed"] = True
    p.write_text(json.dumps(R._seal(doc)), encoding="utf-8")            # flipped by hand AND hashed again
    st = R.stage_reached("T_ZERO", c.results)
    assert st["stage"] == "dev" and st["broken"] == ["dev"] and st["dev"]["broken"] is True
    assert any("its criteria give False" in x for x in st["dev"]["problems"])
    table = R.summary_table(1, prereg_path=pre, results_dir=c.results, registry_path=c.registry).set_index("id")
    assert table.loc["T_ZERO", "broken"] == "dev" and pd.isna(table.loc["T_ZERO", "g1"]) and pd.isna(table.loc["T_ZERO", "n_trades_dev"])
    assert pd.isna(table.loc["T_EDGE", "broken"]) and bool(table.loc["T_EDGE", "g1"]) is True
    md = R.summary_markdown(1, prereg_path=pre, results_dir=c.results, registry_path=c.registry)
    assert "ملف نتيجة تالف أو معدَّل: dev" in md and "تنبيه: 1 تجربة" in md
    # the criteria flipped as well: each one is derived again from its own stored value
    for c1 in doc["gate1"]["criteria"]:
        if c1["applies"]:
            c1["passed"] = True
    p.write_text(json.dumps(R._seal(doc)), encoding="utf-8")
    assert any("but its value gives False" in x for x in R.stage_reached("T_ZERO", c.results)["dev"]["problems"])
    # without the edit the registry agrees with every result of the shared workspace
    clean = R.summary_table(1, prereg_path=ws.prereg, results_dir=ws.results, registry_path=ws.registry)
    assert clean["broken"].isna().all()


def test_selfcheck_logs_as_diagnostic_by_default_and_says_when_it_does_not(tmp_path, monkeypatch):
    """The machinery self-check, here on SYNTHETIC bars: the data provider and the registry path
    are swapped, so no market file is read and nothing is written into the repository."""
    bars = make_market(seed=31, planted=False, end="2021-12-31 23:00")
    splits = {"dev": ("2021-01-01", "2021-12-31"), "val": ("2022-01-01", "2022-06-30"), "holdout": ("2022-07-01", None)}
    canon, decoy, other = tmp_path / "canonical.jsonl", tmp_path / "decoy.jsonl", tmp_path / "other.jsonl"
    monkeypatch.setattr(R, "RealData", lambda: R.SyntheticData(bars, splits=splits))
    monkeypatch.setattr(R, "_canonical_registry", lambda: canon)
    monkeypatch.setenv("BTCPRO_TRIALS_PATH", str(decoy))
    rules = {"bootstrap_runs": 200, "lookahead_signal_cuts": 5, "lookahead_random_cuts": 5}
    out = R.selfcheck(rules=rules)                                      # the default: logged
    assert out["logged"] is True and out["selfcheck"]["logged_as_diagnostic"] is True
    assert out["selfcheck"]["config_equals_pine_port"] is True and out["selfcheck"]["registry_lines_total"] == 6
    assert kinds(canon) == {("harness_selfcheck_pine_mode5_1h", "dev", "diagnostic"): 6} and not decoy.exists()
    lines = registry.load_trials(canon)
    assert [r["machinery_kind"] for r in lines] == ["primary"] + ["stress"] * 5 and "gate" in lines[0]
    quiet = R.selfcheck(log=False, rules=rules)                         # the one explicit opt-out, and it says so
    assert quiet["logged"] is False and quiet["selfcheck"]["logged_as_diagnostic"] is False
    assert registry.count_trials(canon) == 6
    R.selfcheck(registry_path=other, rules=rules)
    assert registry.count_trials(other) == 6 and registry.count_trials(canon) == 6 and not decoy.exists()
