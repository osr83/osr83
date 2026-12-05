"""اختبارات الإحصاء (دخول عشوائي، Bootstrap، Sharpe المُعدَّل، Holm، Walk-Forward) وسجل التجارب.

Tests for btcpro.quant.stats and btcpro.quant.registry. Synthetic data only; the registry tests
write to pytest's tmp_path, never to research/trials.jsonl.
"""
import json
import math
import subprocess
import sys
import threading
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from btcpro.quant import registry, stats
from btcpro.quant.engine import BTConfig, CostModel, make_signals, run_backtest

ROOT = Path(__file__).resolve().parent.parent


def walk(n, seed, vol=0.004, freq="1h"):
    rng = np.random.default_rng(seed)
    close = 30000 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    open_ = np.concatenate(([30000.0], close[:-1]))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    idx = pd.date_range("2022-01-01", periods=n, freq=freq, tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


# =========================================================================== (a) random-entry benchmark

CFG = BTConfig(costs=CostModel(), time_stop_bars=12)


def test_random_entry_benchmark_flags_real_foresight():
    df = walk(3000, seed=1)
    dist = 0.006 * df["close"]
    future = df["close"].shift(-12) / df["close"] - 1                 # deliberately peeks: a "perfect" entry
    sig = make_signals(df, long=(future > 0.012).fillna(False), short=(future < -0.012).fillna(False),
                       stop_dist=dist, tp_dist=2 * dist)
    out = stats.random_entry_benchmark(df, sig, CFG, n_runs=300, seed=0)
    assert out.n_trades > 30 and out.observed_mean_r > 0.3
    assert out.p_value == pytest.approx(1 / 301)                      # no random run comes close
    assert out.p_value_mean_r == pytest.approx(1 / 301)
    assert out.null_net_r.shape == (300,)
    s = out.summary()
    assert s["n_runs"] == 300 and s["null_net_r_p05"] <= s["null_net_r_p50"] <= s["null_net_r_p95"]
    assert s["observed_net_r"] > s["null_net_r_p95"]


def test_random_entry_benchmark_is_calibrated_for_strategies_without_skill():
    # 24 "strategies" whose entries are coin flips: their p-values must look uniform, not small
    pvals, ratio = [], []
    for seed in range(24):
        df = walk(2500, seed=100 + seed)
        rng = np.random.default_rng(seed)
        n = len(df)
        dist = 0.006 * df["close"]
        sig = make_signals(df, long=rng.random(n) < 0.03, short=rng.random(n) < 0.03, stop_dist=dist, tp_dist=2 * dist)
        out = stats.random_entry_benchmark(df, sig, CFG, n_runs=150, seed=seed)
        pvals.append(out.p_value)
        ratio.append(out.null_n_trades.mean() / out.n_trades)
    pvals = np.array(pvals)
    assert 0.3 < pvals.mean() < 0.7                                   # uniform has mean 0.5
    assert (pvals < 0.05).sum() <= 4                                   # expected 1.2 of 24
    assert (pvals > 0.95).sum() <= 4
    assert 0.9 < np.mean(ratio) < 1.1                                  # random runs place about as many trades


def test_random_entry_benchmark_same_exits_and_determinism():
    df = walk(1500, seed=3)
    rng = np.random.default_rng(3)
    n = len(df)
    dist = 0.005 * df["close"]
    sig = make_signals(df, long=rng.random(n) < 0.04, stop_dist=dist, tp_dist=1.5 * dist)
    res = run_backtest(df, sig, CFG)
    a = stats.random_entry_benchmark(df, sig, CFG, n_runs=80, seed=42, result=res)
    b = stats.random_entry_benchmark(df, sig, CFG, n_runs=80, seed=42)
    np.testing.assert_array_equal(a.null_net_r, b.null_net_r)
    assert a.p_value == b.p_value and a.observed_net_r == pytest.approx(res.trades.r_multiple.sum())
    assert a.n_long == len(res.trades) and a.n_short == 0
    c = stats.random_entry_benchmark(df, sig, CFG, n_runs=80, seed=43)
    assert not np.array_equal(a.null_net_r, c.null_net_r)
    # same exit logic: with a 1.5R target and a stop no random trade can beat +1.5R or lose much more than -1R
    per_trade = a.null_net_r / a.null_n_trades
    assert per_trade.max() <= 1.5 + 1e-9 and per_trade.min() > -2.0
    assert 1 / 81 <= a.p_value <= 1.0


def test_random_entry_benchmark_costs_make_random_entries_lose():
    df = walk(2000, seed=5)
    rng = np.random.default_rng(5)
    n = len(df)
    dist = 0.004 * df["close"]
    sig = make_signals(df, long=rng.random(n) < 0.03, short=rng.random(n) < 0.03, stop_dist=dist, tp_dist=dist)
    free = stats.random_entry_benchmark(df, sig, BTConfig(costs=CostModel(), time_stop_bars=12), n_runs=100, seed=1)
    costly = stats.random_entry_benchmark(df, sig, BTConfig(costs="stress3x", time_stop_bars=12), n_runs=100, seed=1)
    # the same random entries, now paying spread and slippage on every trade
    assert costly.null_mean_r.mean() < free.null_mean_r.mean() - 0.05


def test_random_entry_benchmark_input_errors():
    df = walk(300, seed=2)
    with pytest.raises(ValueError, match="no trades"):
        stats.random_entry_benchmark(df, make_signals(df, stop_dist=100.0), CFG, n_runs=5)
    no_stop = make_signals(df, long=np.arange(len(df)) % 50 == 0)
    with pytest.raises(ValueError, match="stop distance"):
        stats.random_entry_benchmark(df, no_stop, BTConfig(costs=CostModel(), sizing="fixed", time_stop_bars=5,
                                                           max_leverage=None), n_runs=5)
    sig = make_signals(df, long=np.arange(len(df)) % 50 == 0, stop_dist=200.0)
    with pytest.raises(ValueError, match="eligible"):
        stats.random_entry_benchmark(df, sig, CFG, n_runs=5, eligible=np.zeros(len(df), dtype=bool))


def test_random_entries_respect_eligibility_and_never_overlap():
    df = walk(300, seed=2)
    # far stop, no target: every trade lasts exactly the 12-bar time stop (signal s -> free again at s+13)
    sig = make_signals(df, long=np.arange(len(df)) % 13 == 0, stop_dist=0.5 * df["close"])
    res = run_backtest(df, sig, CFG)
    assert len(res.trades) == 23 and (res.trades.exit_reason.iloc[:-1] == "time").all()
    mask = np.zeros(len(df), dtype=bool)
    mask[100:200] = True
    out = stats.random_entry_benchmark(df, sig, CFG, n_runs=30, seed=0, eligible=mask, result=res)
    # only signal bars 100..199 are allowed and one position at a time: 100, 113, ..., 191 = 8 trades at most
    assert out.null_n_trades.max() == 8 and out.null_n_trades.min() >= 1
    everywhere = stats.random_entry_benchmark(df, sig, CFG, n_runs=30, seed=0, result=res)
    assert everywhere.null_n_trades.max() <= 23                        # 300 bars cannot hold more


def test_random_entry_resolution_is_reported_not_hidden():
    """Post-review: a Monte Carlo p-value has a floor of 1 / (n_runs + 1). The result says how many
    random runs reached the strategy and what the floor is, so that a p AT the floor is never
    multiplied by a number of trials and read as "not significant"."""
    df = walk(3000, seed=1)
    dist = 0.006 * df["close"]
    future = df["close"].shift(-12) / df["close"] - 1
    sig = make_signals(df, long=(future > 0.012).fillna(False), short=(future < -0.012).fillna(False),
                       stop_dist=dist, tp_dist=2 * dist)
    out = stats.random_entry_benchmark(df, sig, CFG, n_runs=200, seed=0)
    assert out.n_exceed == 0 and out.p_floor == pytest.approx(1 / 201) and out.p_value == out.p_floor
    s = out.summary()
    assert s["n_exceed"] == 0 and s["p_floor"] == out.p_floor and 0.9 < s["null_trades_share"] <= 1.0
    # with m trials the smallest Holm figure is m * floor: 486 trials need far more than 200 runs
    assert stats.holm_bonferroni([out.p_value], n_tests=486)["adjusted"][0] == 1.0
    assert 486 * out.p_floor > 0.05 > 486 / (40_000 + 1)
    # no skill: the count is large and p = (1 + count) / (n_runs + 1)
    rng = np.random.default_rng(3)
    coin = make_signals(df, long=rng.random(len(df)) < 0.02, stop_dist=dist, tp_dist=2 * dist)
    c = stats.random_entry_benchmark(df, coin, CFG, n_runs=200, seed=0)
    assert c.n_exceed > 5 and c.p_value == pytest.approx((1 + c.n_exceed) / 201)


def test_random_entry_eligibility_can_be_given_per_side():
    """Post-review: a rule that depends on the side (an order is refused when ITS stop is too
    tight) must be mirrored per side. Asking both sides to qualify starves the random histories."""
    df = walk(1200, seed=4)
    n = len(df)
    block = (np.arange(n) // 20) % 2 == 0                               # alternating 20-bar blocks
    sdl = np.where(block, 300.0, 5.0)                                   # long stop wide in even blocks
    sds = np.where(block, 5.0, 300.0)                                   # short stop wide in odd blocks
    long = block & (np.arange(n) % 20 == 3)
    short = ~block & (np.arange(n) % 20 == 3)
    sig = make_signals(df, long=long, short=short, stop_dist_long=sdl, stop_dist_short=sds)
    res = run_backtest(df, sig, CFG)
    assert len(res.trades) >= 50 and set(res.trades.side) == {"long", "short"}
    wide_long, wide_short = sdl >= 100.0, sds >= 100.0
    assert not (wide_long & wide_short).any()                           # never both: the AND mask is empty
    with pytest.raises(ValueError, match="eligible"):
        stats.random_entry_benchmark(df, sig, CFG, n_runs=5, eligible=wide_long & wide_short, result=res)
    out = stats.random_entry_benchmark(df, sig, CFG, n_runs=40, seed=0, result=res,
                                       eligible_long=wide_long, eligible_short=wide_short)
    assert out.null_trades_share > 0.9                                  # the random histories can trade
    # every random trade used its own side's wide stop: R stays small (a 5-point stop would give |R| >> 1)
    assert np.nanmax(np.abs(out.null_mean_r)) < 1.0
    unrestricted = stats.random_entry_benchmark(df, sig, CFG, n_runs=40, seed=0, result=res)
    assert np.nanmax(np.abs(unrestricted.null_mean_r)) > np.nanmax(np.abs(out.null_mean_r))
    # the one-sided masks combine with ``eligible``
    first_half = np.arange(n) < n // 2
    half = stats.random_entry_benchmark(df, sig, CFG, n_runs=20, seed=0, result=res, eligible=first_half,
                                        eligible_long=wide_long, eligible_short=wide_short)
    assert half.null_n_trades.max() < out.null_n_trades.max()


def test_random_entry_null_signals_give_the_random_bars_their_own_exits():
    """Post-review: when the strategy's target is systematically different on its signal bars, the
    literal null trades another payoff. ``null_signals`` supplies the exits of the random entries;
    the strategy's own trades (and so the observed statistic) do not change."""
    df = walk(2500, seed=6)
    n = len(df)
    dist = 0.006 * df["close"].to_numpy()
    is_signal = np.arange(n) % 40 == 7
    tp_literal = np.where(is_signal, 2.0 * dist, dist / 3.0)            # ordinary bars: a tiny target
    sig = make_signals(df, long=is_signal, stop_dist=dist, tp_dist=tp_literal)
    like = make_signals(df, long=is_signal, stop_dist=dist, tp_dist=2.0 * dist)
    res = run_backtest(df, sig, CFG)
    a = stats.random_entry_benchmark(df, sig, CFG, n_runs=150, seed=0, result=res)
    b = stats.random_entry_benchmark(df, sig, CFG, n_runs=150, seed=0, result=res, null_signals=like)
    assert a.observed_net_r == b.observed_net_r == pytest.approx(res.trades["r_multiple"].sum())
    assert a.n_trades == b.n_trades
    # the literal null wins small and often; the like-for-like null has the strategy's payoff shape
    assert np.std(b.null_net_r) > 1.5 * np.std(a.null_net_r)
    # null_signals equal to the strategy's signals changes nothing
    c = stats.random_entry_benchmark(df, sig, CFG, n_runs=150, seed=0, result=res, null_signals=sig)
    assert np.array_equal(c.null_net_r, a.null_net_r)


# =========================================================================== (b) bootstrap

def test_stationary_bootstrap_index_structure():
    rng = np.random.default_rng(0)
    n, b, block = 200, 3000, 10.0
    idx = stats.stationary_bootstrap_indices(n, b, block, rng)
    assert idx.shape == (b, n) and idx.min() >= 0 and idx.max() < n
    cont = (idx[:, 1:] == (idx[:, :-1] + 1) % n).mean()
    # a block continues with probability 1 - 1/10 (plus a 1/200 chance that a new block lands there)
    assert cont == pytest.approx(0.9 + 0.1 / n, abs=0.005)
    # circular wrap: the first and last observations are used as often as the middle ones
    # (a block bootstrap without wrap-around under-samples both ends)
    counts = np.bincount(idx.ravel(), minlength=n) / (b * n) * n         # 1.0 = used exactly on average
    edges = np.concatenate((counts[:8], counts[-8:])).mean()
    assert edges == pytest.approx(1.0, abs=0.03) and counts[60:140].mean() == pytest.approx(1.0, abs=0.03)
    # block lengths are geometric with mean 10
    starts = np.concatenate((np.ones((b, 1), dtype=bool), idx[:, 1:] != (idx[:, :-1] + 1) % n), axis=1)
    assert n / starts.sum(axis=1).mean() == pytest.approx(10.0, rel=0.05)


def test_circular_and_iid_bootstrap_indices():
    rng = np.random.default_rng(1)
    idx = stats.stationary_bootstrap_indices(50, 20, 5, rng, method="circular")
    step_ok = idx[:, 1:] == (idx[:, :-1] + 1) % 50
    inside = np.arange(1, 50) % 5 != 0                                 # positions that continue a block
    assert step_ok[:, inside].all()
    iid = stats.stationary_bootstrap_indices(50, 2000, 1, rng, method="iid")
    assert (iid[:, 1:] == (iid[:, :-1] + 1) % 50).mean() == pytest.approx(1 / 50, abs=0.01)
    with pytest.raises(ValueError):
        stats.stationary_bootstrap_indices(50, 2, 5, rng, method="moving")


def test_bootstrap_ci_iid_matches_normal_theory():
    rng = np.random.default_rng(2)
    x = rng.normal(0.3, 1.0, 400)
    out = stats.bootstrap_expectancy_ci(x, n_boot=20000, method="iid", seed=0)
    se = x.std(ddof=1) / math.sqrt(400)                                # about 0.05
    assert out["mean"] == pytest.approx(x.mean()) and out["n"] == 400
    assert out["se"] == pytest.approx(se, rel=0.03)
    # two-sided 95%: +-1.96 se (a one-sided 1.645 se interval would be 0.016 narrower on each side)
    assert out["ci_low"] == pytest.approx(x.mean() - 1.96 * se, abs=0.006)
    assert out["ci_high"] == pytest.approx(x.mean() + 1.96 * se, abs=0.006)
    assert out["ci_low"] < out["mean"] < out["ci_high"]
    assert out["p_mean_le_zero"] < 0.001                               # mean is 6 standard errors above 0
    again = stats.bootstrap_expectancy_ci(x, n_boot=20000, method="iid", seed=0)
    assert again == out                                                # deterministic for a seed


def test_block_bootstrap_widens_the_interval_for_dependent_data():
    rng = np.random.default_rng(3)
    e = rng.normal(0, 1, 2000)
    x = np.empty(2000)
    x[0] = e[0]
    for i in range(1, 2000):                                           # AR(1), phi = 0.7
        x[i] = 0.7 * x[i - 1] + e[i]
    iid = stats.bootstrap_expectancy_ci(x, n_boot=2000, method="iid", seed=1)
    blk = stats.bootstrap_expectancy_ci(x, n_boot=2000, mean_block=40, seed=1)
    # the true standard error of the mean is sqrt((1+phi)/(1-phi)) = 2.38 times the iid one
    assert blk["se"] / iid["se"] == pytest.approx(2.38, rel=0.25)
    assert blk["method"] == "stationary" and blk["mean_block"] == 40.0
    auto = stats.bootstrap_expectancy_ci(x, n_boot=200, seed=1)
    assert auto["mean_block"] == round(2000 ** (1 / 3))                # documented rule of thumb: 13


def test_bootstrap_ci_edge_cases():
    out = stats.bootstrap_expectancy_ci([0.5] * 30, n_boot=200)
    assert out["ci_low"] == out["ci_high"] == 0.5 and out["p_mean_le_zero"] == 0.0
    sym = stats.bootstrap_expectancy_ci([1.0, -1.0] * 100, n_boot=3000, method="iid", seed=4)
    assert 0.4 < sym["p_mean_le_zero"] < 0.62
    with_nan = stats.bootstrap_expectancy_ci([1.0, np.nan, 2.0, 3.0], n_boot=100)
    assert with_nan["n"] == 3 and with_nan["mean"] == pytest.approx(2.0)
    narrow = stats.bootstrap_expectancy_ci(np.arange(100.0), n_boot=500, ci=0.5, seed=0)
    wide = stats.bootstrap_expectancy_ci(np.arange(100.0), n_boot=500, ci=0.99, seed=0)
    assert wide["ci_high"] - wide["ci_low"] > narrow["ci_high"] - narrow["ci_low"]
    with pytest.raises(ValueError):
        stats.bootstrap_expectancy_ci([1.0])
    with pytest.raises(ValueError):
        stats.bootstrap_expectancy_ci([1.0, 2.0], ci=1.5)


# =========================================================================== (c) PSR / DSR

def test_sharpe_moments_known_values():
    m = stats.sharpe_moments([0.01, -0.01, 0.05, 0.0])
    sd = math.sqrt((0.0025 ** 2 + 0.0225 ** 2 + 0.0375 ** 2 + 0.0125 ** 2) / 3)
    assert m["n"] == 4 and m["sr"] == pytest.approx(0.0125 / sd)
    sym = stats.sharpe_moments([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert sym["skew"] == pytest.approx(0.0) and sym["kurt"] == pytest.approx(34 / 5 / 4)   # m4/m2^2 = 6.8/4 = 1.7
    with pytest.raises(ValueError):
        stats.sharpe_moments([0.01, 0.01, 0.01])


def test_probabilistic_sharpe_ratio_by_hand():
    # sr 0.1, n 101, normal returns: z = 0.1*sqrt(100)/sqrt(1 + 0.5*0.01) = 0.997509 -> Phi = 0.84074
    assert stats.probabilistic_sharpe_ratio(0.1, 101) == pytest.approx(0.84074, abs=1e-4)
    assert stats.probabilistic_sharpe_ratio(0.0, 50) == pytest.approx(0.5)
    assert stats.probabilistic_sharpe_ratio(0.1, 101, sr_benchmark=0.1) == pytest.approx(0.5)
    # negative skew and fat tails make the same Sharpe less certain
    base = stats.probabilistic_sharpe_ratio(0.1, 101)
    assert stats.probabilistic_sharpe_ratio(0.1, 101, skew=-1.0, kurt=8.0) < base
    assert stats.probabilistic_sharpe_ratio(0.1, 1001) > base           # more data, more certainty
    # denominator: 1 - skew*sr + (kurt-1)/4*sr^2 with skew -1, kurt 8: 1 + 0.1 + 0.0175
    z = 0.1 * 10 / math.sqrt(1.1175)
    assert stats.probabilistic_sharpe_ratio(0.1, 101, skew=-1.0, kurt=8.0) == pytest.approx(NormalDist().cdf(z))


def test_expected_max_sharpe_against_simulation():
    assert stats.expected_max_sharpe(1, 0.3) == 0.0
    rng = np.random.default_rng(0)
    for n_trials in (10, 100, 1000):
        simulated = rng.standard_normal((4000, n_trials)).max(axis=1).mean()
        assert stats.expected_max_sharpe(n_trials, 1.0) == pytest.approx(simulated, abs=0.06)
    assert stats.expected_max_sharpe(100, 0.5) == pytest.approx(0.5 * stats.expected_max_sharpe(100, 1.0))
    assert stats.expected_max_sharpe(1000, 1.0) > stats.expected_max_sharpe(100, 1.0)


def test_deflated_sharpe_ratio_penalises_the_number_of_trials():
    rng = np.random.default_rng(1)
    r = rng.normal(0.001, 0.01, 500)                                    # daily Sharpe about 0.1
    one = stats.deflated_sharpe_ratio(r, n_trials=1)
    assert one["dsr"] == pytest.approx(one["psr_zero"]) and one["sr_expected_max"] == 0.0
    assert one["n"] == 500 and one["sr_std_source"] == "null_approx"
    many = [stats.deflated_sharpe_ratio(r, n_trials=k)["dsr"] for k in (1, 5, 50, 500)]
    assert all(a > b for a, b in zip(many, many[1:]))                    # strictly decreasing
    # by hand for 50 trials: SR0 = sqrt(1/499) * ((1-g)*Z(0.98) + g*Z(1 - 1/(50e)))
    g = 0.5772156649015329
    z = NormalDist().inv_cdf
    sr0 = math.sqrt(1 / 499) * ((1 - g) * z(1 - 1 / 50) + g * z(1 - 1 / (50 * math.e)))
    d = stats.deflated_sharpe_ratio(r, n_trials=50)
    assert d["sr_expected_max"] == pytest.approx(sr0)
    assert d["dsr"] == pytest.approx(stats.probabilistic_sharpe_ratio(d["sr"], 500, d["skew"], d["kurt"], sr0))
    # dispersion taken from the trials themselves, or given directly
    t = stats.deflated_sharpe_ratio(r, n_trials=4, trial_sharpes=[0.0, 0.02, -0.02, 0.04])
    assert t["sr_std_source"] == "trial_sharpes" and t["sr_std"] == pytest.approx(np.std([0.0, 0.02, -0.02, 0.04], ddof=1))
    given = stats.deflated_sharpe_ratio(sr=0.1, n=500, n_trials=50, sr_std=0.05)
    assert given["sr_std_source"] == "given" and 0 < given["dsr"] < 1
    with pytest.raises(ValueError):
        stats.deflated_sharpe_ratio(n_trials=3)


def test_pure_noise_rarely_passes_the_deflated_sharpe_gate():
    # the best of 50 unskilled "strategies" must not clear DSR > 0.95 often
    rng = np.random.default_rng(7)
    passed = 0
    for _ in range(40):
        trials = rng.normal(0, 0.01, (50, 365))
        best = trials[np.argmax(trials.mean(axis=1) / trials.std(axis=1, ddof=1))]
        passed += stats.deflated_sharpe_ratio(best, n_trials=50)["dsr"] > 0.95
        assert stats.probabilistic_sharpe_ratio(**{k: stats.sharpe_moments(best)[k] for k in ("sr", "n", "skew", "kurt")}) > 0.9
    assert passed <= 4                                                  # naive PSR says > 0.9 every time


# =========================================================================== (d) Holm / Bonferroni

def test_holm_bonferroni_by_hand():
    out = stats.holm_bonferroni([0.01, 0.04, 0.03, 0.005])
    # sorted 0.005, 0.01, 0.03, 0.04 -> x4, x3, x2, x1 = 0.02, 0.03, 0.06, 0.04 -> running max 0.02, 0.03, 0.06, 0.06
    np.testing.assert_allclose(out["adjusted"], [0.03, 0.06, 0.06, 0.02])
    assert list(out["reject"]) == [True, False, False, True] and out["n_tests"] == 4


def test_holm_with_registered_trial_count():
    out = stats.holm_bonferroni([0.01, 0.04, 0.03, 0.005], n_tests=10)
    # x10, x9, x8, x7 on the sorted values = 0.05, 0.09, 0.24, 0.28
    np.testing.assert_allclose(out["adjusted"], [0.09, 0.28, 0.24, 0.05])
    assert list(out["reject"]) == [False, False, False, True]
    single = stats.holm_bonferroni([0.002], n_tests=40)
    assert single["adjusted"][0] == pytest.approx(0.08) and not single["reject"][0]
    capped = stats.holm_bonferroni([0.5, 0.9])
    np.testing.assert_allclose(capped["adjusted"], [1.0, 1.0])
    assert stats.holm_bonferroni([])["adjusted"].size == 0
    for bad in ([1.2], [-0.1], [float("nan")]):
        with pytest.raises(ValueError):
            stats.holm_bonferroni(bad)
    with pytest.raises(ValueError):
        stats.holm_bonferroni([0.1, 0.2], n_tests=1)


def test_holm_is_never_more_conservative_than_bonferroni():
    rng = np.random.default_rng(0)
    p = rng.random(30) ** 3
    holm = stats.holm_bonferroni(p)["adjusted"]
    bonf = stats.bonferroni(p)
    assert (holm <= bonf + 1e-15).all() and (holm >= p).all()
    np.testing.assert_allclose(stats.bonferroni([0.01, 0.5], n_tests=5), [0.05, 1.0])
    order = np.argsort(p)
    assert (np.diff(holm[order]) >= -1e-15).all()                       # monotone in the raw p-values


# =========================================================================== (e) splits

def test_walk_forward_rolling_by_hand():
    folds = stats.walk_forward_splits(100, train=40, test=10, purge=5)
    # test windows start at 40 + 5 = 45 and move by 10: [45,55) [55,65) [65,75) [75,85) [85,95)
    assert [(f.test[0], f.test[-1]) for f in folds] == [(45, 54), (55, 64), (65, 74), (75, 84), (85, 94)]
    assert [(f.train[0], f.train[-1]) for f in folds] == [(0, 39), (10, 49), (20, 59), (30, 69), (40, 79)]
    assert [f.fold for f in folds] == [0, 1, 2, 3, 4]
    for f in folds:
        assert len(f.train) == 40 and len(f.test) == 10
        assert f.test[0] - f.train[-1] == 6                              # 5 purged bars in between
        assert f.train_end == f.train[-1] and f.test_start == f.test[0]


def test_walk_forward_anchored_embargo_and_step():
    folds = stats.walk_forward_splits(100, train=30, test=20, step=10, purge=3, embargo=2, anchored=True)
    # gap = purge + embargo = 5: first test [35,55), then every 10 bars while the window fits
    assert [(f.test[0], f.test[-1]) for f in folds] == [(35, 54), (45, 64), (55, 74), (65, 84), (75, 94)]
    assert all(f.train[0] == 0 for f in folds)
    assert [f.train[-1] for f in folds] == [29, 39, 49, 59, 69]         # expanding window
    for f in folds:
        assert f.train[-1] < f.test[0] - 5 + 1 and np.intersect1d(f.train, f.test).size == 0
    assert stats.walk_forward_splits(30, train=40, test=10) == []       # not enough data
    assert stats.walk_forward_splits(0, train=1, test=1) == []
    with pytest.raises(ValueError):
        stats.walk_forward_splits(100, train=0, test=10)
    with pytest.raises(ValueError):
        stats.walk_forward_splits(100, train=10, test=10, purge=-1)


def test_walk_forward_by_time_spans():
    idx = pd.date_range("2023-01-01", periods=400 * 24, freq="1h", tz="UTC")
    folds = stats.walk_forward_splits(idx, train="180D", test="30D", purge="2D")
    # test k covers [Jan 1 + 182 days + 30k days, + 30 days): 400 days hold 7 full windows
    assert len(folds) == 7
    f0 = folds[0]
    assert f0.train_start == idx[0]
    assert f0.train_end == pd.Timestamp("2023-06-29 23:00", tz="UTC")   # last bar before day 180
    assert f0.test_start == pd.Timestamp("2023-07-02 00:00", tz="UTC")  # day 182
    assert f0.test_end == pd.Timestamp("2023-07-31 23:00", tz="UTC")
    assert len(f0.train) == 180 * 24 and len(f0.test) == 30 * 24
    assert folds[1].test_start - f0.test_start == pd.Timedelta("30D")
    assert folds[1].train_start == idx[0] + pd.Timedelta("30D")         # rolling
    for f in folds:
        assert idx[f.test[0]] - idx[f.train[-1]] > pd.Timedelta("2D")
    df = pd.DataFrame({"x": 1.0}, index=idx)
    assert len(stats.walk_forward_splits(df, train="180D", test="30D", purge="2D")) == 7
    with pytest.raises(ValueError, match="all be bars or all be time"):
        stats.walk_forward_splits(idx, train="180D", test=100)
    with pytest.raises(TypeError):
        stats.walk_forward_splits(100, train="180D", test="30D")


def test_walk_forward_time_windows_survive_missing_bars():
    idx = pd.date_range("2023-01-01", periods=100 * 24, freq="1h", tz="UTC")
    holes = idx.delete(slice(30 * 24, 33 * 24))                         # a three-day outage
    folds = stats.walk_forward_splits(holes, train="40D", test="10D")
    assert folds[0].test_start == pd.Timestamp("2023-02-10", tz="UTC")  # calendar based, not bar-count based
    assert len(folds[0].train) == 37 * 24


def test_purged_kfold_removes_neighbours_of_the_test_fold():
    folds = stats.purged_kfold_splits(100, 5, purge=3, embargo=4)
    assert [(f.test[0], f.test[-1]) for f in folds] == [(0, 19), (20, 39), (40, 59), (60, 79), (80, 99)]
    mid = folds[2]
    # train = everything except [40-3, 60+3+4) = [37, 67)
    assert set(mid.train) == set(range(0, 37)) | set(range(67, 100))
    assert set(folds[0].train) == set(range(27, 100)) and set(folds[4].train) == set(range(0, 77))
    all_test = np.concatenate([f.test for f in folds])
    assert sorted(all_test) == list(range(100))                          # every bar is tested exactly once
    with pytest.raises(ValueError):
        stats.purged_kfold_splits(100, 1)


# =========================================================================== registry

def test_log_trial_appends_one_json_line_per_trial(tmp_path):
    path = tmp_path / "research" / "trials.jsonl"
    assert registry.count_trials(path) == 0 and registry.load_trials(path) == []
    rec = registry.log_trial("H1_test", {"tf": "1h", "n": np.int64(20), "k": np.float64(1.5)}, "dev", "exness_base",
                             {"net_profit": -12.5, "profit_factor": float("inf"), "sharpe": float("nan"),
                              "per_year": {"2021": {"net": 1.0}}, "when": pd.Timestamp("2024-01-01", tz="UTC")},
                             notes="فشلت: لا أفضلية", path=path)
    registry.log_trial("H1_test", {"tf": "4h"}, "val", CostModel.preset("stress2x"), {"net_profit": 3.0}, path=path)
    registry.log_trial("H2_other", None, "dev", {"spread_usd": 6.4}, None, path=path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and registry.count_trials(path) == 3
    first = json.loads(lines[0])
    assert first == rec and set(first) == {"id", "ts", "name", "params", "split", "costs", "metrics", "notes"}
    assert first["params"] == {"tf": "1h", "n": 20, "k": 1.5}
    assert first["metrics"]["profit_factor"] is None and first["metrics"]["sharpe"] is None   # strict JSON
    assert first["metrics"]["per_year"] == {"2021": {"net": 1.0}} and first["metrics"]["when"].startswith("2024-01-01")
    assert first["notes"] == "فشلت: لا أفضلية" and first["ts"].endswith("Z")
    second = json.loads(lines[1])
    assert second["costs"]["name"] == "stress2x" and second["costs"]["spread_usd"] == 12.8
    assert registry.count_trials(path, name="H1_test") == 2
    assert registry.count_trials(path, split="dev") == 2
    assert registry.count_trials(path, name="H1_test", split="val") == 1
    assert [r["name"] for r in registry.load_trials(path)] == ["H1_test", "H1_test", "H2_other"]
    assert len({r["id"] for r in registry.load_trials(path)}) == 3
    for bad in ("", "  "):
        with pytest.raises(ValueError):
            registry.log_trial(bad, {}, "dev", "zero", {}, path=path)
        with pytest.raises(ValueError):
            registry.log_trial("x", {}, bad, "zero", {}, path=path)
    with pytest.raises(ValueError):
        registry.log_trial("x", {}, "dev", "zero", {}, path=path, extra={"name": "clash"})
    assert registry.count_trials(path) == 3                              # refused calls wrote nothing


def test_registry_never_deletes_and_has_no_delete_api(tmp_path):
    path = tmp_path / "trials.jsonl"
    registry.log_trial("a", {}, "dev", "zero", {"x": 1}, path=path)
    before = path.read_bytes()
    registry.log_trial("b", {}, "dev", "zero", {"x": 2}, path=path)
    assert path.read_bytes().startswith(before)                         # append only: old bytes untouched
    public = [n for n in dir(registry) if not n.startswith("_")]
    assert not [n for n in public if any(w in n.lower() for w in ("delete", "remove", "clear", "truncate", "reset"))]
    src = (ROOT / "btcpro" / "quant" / "registry.py").read_text(encoding="utf-8")
    assert "O_TRUNC" not in src and 'open("w"' not in src and "unlink" not in src and "os.remove" not in src


def test_registry_repairs_a_torn_last_line_and_counts_damaged_lines(tmp_path):
    path = tmp_path / "trials.jsonl"
    registry.log_trial("a", {}, "dev", "zero", {}, path=path)
    with path.open("ab") as fh:
        fh.write(b'{"name": "torn-by-a-crash"')                         # no closing brace, no newline
    registry.log_trial("b", {}, "dev", "zero", {}, path=path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and json.loads(lines[2])["name"] == "b"
    assert registry.count_trials(path) == 3                              # the damaged line still counts
    assert [r["name"] for r in registry.load_trials(path)] == ["a", "b"]
    assert registry.count_trials(path, name="a") == 1


def test_registry_env_override(tmp_path, monkeypatch):
    target = tmp_path / "elsewhere.jsonl"
    monkeypatch.setenv("BTCPRO_TRIALS_PATH", str(target))
    assert registry.trials_path() == target
    registry.log_trial("env", {}, "dev", "zero", {})
    assert registry.count_trials() == 1 and target.exists()
    monkeypatch.delenv("BTCPRO_TRIALS_PATH")
    assert registry.trials_path() == ROOT / "research" / "trials.jsonl"


def test_registry_is_thread_safe(tmp_path):
    path = tmp_path / "trials.jsonl"
    payload = {"blob": "x" * 3000}                                       # longer than a pipe buffer page

    def worker(k):
        for i in range(40):
            registry.log_trial(f"t{k}", {"i": i, **payload}, "dev", "zero", {"v": i}, path=path)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 320
    recs = [json.loads(line) for line in lines]                          # every line is complete JSON
    assert sorted((r["name"], r["params"]["i"]) for r in recs) == sorted((f"t{k}", i) for k in range(8) for i in range(40))


def test_registry_is_process_safe(tmp_path):
    path = tmp_path / "trials.jsonl"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "from btcpro.quant import registry\n"
        "for i in range(60):\n"
        "    registry.log_trial('p' + sys.argv[3], {'i': i, 'pad': 'y' * 5000}, 'dev', 'zero', {'v': i}, path=sys.argv[2])\n"
    )
    procs = [subprocess.Popen([sys.executable, "-c", code, str(ROOT), str(path), str(k)]) for k in range(4)]
    for p in procs:
        assert p.wait(timeout=120) == 0
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 240 and registry.count_trials(path) == 240
    recs = [json.loads(line) for line in lines]
    assert sorted((r["name"], r["params"]["i"]) for r in recs) == sorted((f"p{k}", i) for k in range(4) for i in range(60))


def test_log_backtest_records_costs_engine_and_headline_metrics(tmp_path):
    path = tmp_path / "trials.jsonl"
    df = walk(400, seed=9)
    rng = np.random.default_rng(9)
    sig = make_signals(df, long=rng.random(len(df)) < 0.05, stop_dist=0.005 * df["close"], tp_dist=0.01 * df["close"])
    res = run_backtest(df, sig, BTConfig(costs="stress2x", time_stop_bars=10))
    rec = registry.log_backtest("H0_random", {"tf": "1h", "p": 0.05}, "dev", res, notes="unit test", path=path)
    stored = registry.load_trials(path)[0]
    assert stored == rec
    assert stored["costs"] == "stress2x" and stored["engine"]["costs"]["spread_usd"] == 12.8
    assert stored["engine"]["time_stop_bars"] == 10 and stored["n_bars"] == 400
    assert stored["metrics"]["n_trades"] == len(res.trades)
    assert stored["metrics"]["net_profit"] == pytest.approx(res.metrics["net_profit"])
    assert "per_year" in stored["metrics"] and stored["period"][0].startswith("2022-01-01")
