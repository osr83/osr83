"""اختبارات المتانة الإحصائية للبحث الكمي (تحليل فقط).

Statistical robustness tools for docs/RESEARCH_PROTOCOL.md gate 4:

  (a) random_entry_benchmark   same exits, random entry times -> empirical p-value of net R
  (b) bootstrap_expectancy_ci  stationary / circular block bootstrap CI of the mean
  (c) probabilistic_sharpe_ratio, expected_max_sharpe, deflated_sharpe_ratio
                               (Bailey & Lopez de Prado 2012, 2014)
  (d) holm_bonferroni, bonferroni   multiple-testing adjustment
  (e) walk_forward_splits, purged_kfold_splits   time-ordered splits with purge / embargo

Only numpy/pandas and the standard library are used (no scipy needed).
None of these turns a losing strategy into a winning one: they only measure how surprising a
result is. A small p-value on data that was also used to choose the strategy is not evidence.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import engine as _engine

__all__ = [
    "RandomEntryResult", "random_entry_benchmark",
    "stationary_bootstrap_indices", "bootstrap_expectancy_ci",
    "sharpe_moments", "probabilistic_sharpe_ratio", "expected_max_sharpe", "deflated_sharpe_ratio",
    "holm_bonferroni", "bonferroni",
    "Split", "walk_forward_splits", "purged_kfold_splits",
]

_NORMAL = NormalDist()
_EULER_GAMMA = 0.5772156649015329


# =========================================================================== (a) random entries

@dataclass
class RandomEntryResult:
    """Outcome of ``random_entry_benchmark``.

    p_value          share of random runs whose net R is >= the strategy's net R, with the +1
                     correction: (1 + count) / (n_runs + 1). One-sided, smaller = more surprising.
                     It can never be smaller than ``p_floor`` = 1 / (n_runs + 1): a p-value AT the
                     floor (``n_exceed`` == 0) is a bound, not a measurement.
    p_value_mean_r   same for the mean R per trade (insensitive to the number of trades).
    null_*           one value per random run.
    n_exceed         number of random runs whose net R reached the strategy's (the count above).
                     With a single-digit count the p-value moves with the seed by a factor of
                     two or more: use more runs before comparing it with a threshold.
    null_trades_share  mean number of trades of a random run / the strategy's. Well below 1 the
                     random histories could not place the strategy's trades (too few eligible
                     bars) and the net-R comparison is not like for like.
    """
    observed_net_r: float
    observed_mean_r: float
    n_trades: int
    n_long: int
    n_short: int
    n_runs: int
    p_value: float
    p_value_mean_r: float
    null_net_r: np.ndarray = field(repr=False)
    null_mean_r: np.ndarray = field(repr=False)
    null_n_trades: np.ndarray = field(repr=False)

    @property
    def n_exceed(self) -> int:
        return int(np.sum(self.null_net_r >= self.observed_net_r))

    @property
    def p_floor(self) -> float:
        return 1.0 / (self.n_runs + 1.0)

    @property
    def null_trades_share(self) -> float:
        return float(self.null_n_trades.mean() / self.n_trades) if self.null_n_trades.size and self.n_trades else math.nan

    def summary(self) -> dict:
        q = np.percentile(self.null_net_r, [5, 50, 95]) if self.null_net_r.size else [math.nan] * 3
        return {
            "observed_net_r": self.observed_net_r, "observed_mean_r": self.observed_mean_r,
            "n_trades": self.n_trades, "n_long": self.n_long, "n_short": self.n_short,
            "n_runs": self.n_runs, "p_value": self.p_value, "p_value_mean_r": self.p_value_mean_r,
            "n_exceed": self.n_exceed, "p_floor": self.p_floor, "null_trades_share": self.null_trades_share,
            "null_net_r_mean": float(self.null_net_r.mean()) if self.null_net_r.size else math.nan,
            "null_net_r_p05": float(q[0]), "null_net_r_p50": float(q[1]), "null_net_r_p95": float(q[2]),
            "null_mean_r_mean": float(np.nanmean(self.null_mean_r)) if self.null_mean_r.size else math.nan,
            "null_trades_mean": float(self.null_n_trades.mean()) if self.null_n_trades.size else math.nan,
        }


def _next_true(mask: np.ndarray) -> np.ndarray:
    """next_true[i] = smallest j >= i with mask[j], or len(mask) if none."""
    n = mask.size
    idx = np.where(mask, np.arange(n), n)
    return np.minimum.accumulate(idx[::-1])[::-1]


def random_entry_benchmark(df: pd.DataFrame, strategy_or_signals, cfg: "_engine.BTConfig | None" = None, *,
                           n_runs: int = 1000, seed: int = 0, eligible=None,
                           eligible_long=None, eligible_short=None, null_signals=None,
                           ltf: pd.DataFrame | None = None, funding: pd.Series | None = None,
                           result: "_engine.BacktestResult | None" = None) -> RandomEntryResult:
    """Is the entry timing better than chance, given the same exits?

    The strategy is run once (or ``result`` is reused). Then ``n_runs`` random histories are
    built with the SAME exit logic, costs and holding constraints (stop/target distances of the
    random signal bar, time stop, trailing, exit signals, one position at a time), the same
    number of long and short trades in shuffled order, and entry times spread at random over
    the sample:

      before each random trade, with r trades still to place and B bars of expected flat time
      left, the waiting time is drawn as B * Beta(1, r) (the first spacing of r uniform points),
      so trades cover the whole sample and the count matches the strategy's unless the data
      runs out. The draw uses only the past, never the outcome of the trade it places.

    The statistic is the net R (sum of R multiples after costs); R per trade does not depend on
    position size, so no equity path is needed. ``p_value`` is one-sided.

    Requirements and caveats
    * Stop distances must exist on (nearly) every bar, e.g. ATR based: a random entry needs the
      exit parameters of its own bar. Bars without a finite stop distance are not eligible.
    * ``eligible`` (bool array/Series) restricts random entries, e.g. to the regime or session
      filter of the strategy. This changes the question that is asked: state it when reporting.
      ``eligible_long`` / ``eligible_short`` restrict one side only (combined with ``eligible``).
      A rule that depends on the side (an order is refused when ITS stop is too tight) must be
      given per side: asking both stops to qualify removes bars a real order could have used
      and starves the random histories of trades (2026-12 review: 131 of 241 trades placed,
      which moved a p-value from 0.72 to 0.48). Check ``null_trades_share`` in the result.
    * "The same exits" means the exit parameters of the random bar. When the strategy's target
      or stop is systematically different on its signal bars than on ordinary bars (a target
      measured from a band the price has just left), the random histories trade another payoff.
      ``null_signals`` gives the random entries their own exit parameters (same columns as the
      strategy's signals; its entry columns are ignored) so that a like-for-like null can be
      reported next to the literal one. Say which one a p-value belongs to.
    * Trades refused by min-lot sizing are absent from the strategy's side and cannot be
      mirrored (R ignores size). With many refusals the comparison is not like for like.
    * Resolution: the p-value cannot go below 1 / (n_runs + 1). To compare it with a
      Holm/Bonferroni threshold over m tests, n_runs must be well above m / alpha (about
      10,000 for 486 trials at 5 %; ten times that for a stable figure), otherwise "does not
      pass" is true by construction. ``n_exceed`` and ``p_floor`` are in the result.
    * This p-value is per strategy variant. Correct it for the number of registered trials
      (``holm_bonferroni`` with ``n_tests=count_trials()``) before quoting it.
    """
    cfg = cfg or _engine.BTConfig()
    signals = _engine.as_signals(strategy_or_signals, df)          # the strategy is evaluated once
    P = _engine.prepare(df, signals if null_signals is None else _engine.as_signals(null_signals, df),
                        cfg, ltf=ltf, funding=funding)
    if result is None:
        result = _engine.run_backtest(df, signals, cfg, ltf=ltf, funding=funding)
    trades = result.trades
    r_obs = trades["r_multiple"].to_numpy(dtype="float64") if len(trades) else np.array([])
    if len(trades) == 0:
        raise ValueError("the strategy made no trades: nothing to benchmark")
    if np.isnan(r_obs).any():
        raise ValueError("every trade needs a stop distance (R multiple) for the random-entry benchmark")
    dirs = np.where(trades["side"].to_numpy() == "long", 1, -1)
    k = int(dirs.size)
    n = P.n

    sdl, sds = np.asarray(P.sdl, dtype="float64"), np.asarray(P.sds, dtype="float64")
    ok_long = np.isfinite(sdl) & (sdl > 0)
    ok_short = np.isfinite(sds) & (sds > 0)
    if eligible is not None:
        mask = _engine._col(eligible, df, "bool")
        ok_long &= mask
        ok_short &= mask
    if eligible_long is not None:
        ok_long &= _engine._col(eligible_long, df, "bool")
    if eligible_short is not None:
        ok_short &= _engine._col(eligible_short, df, "bool")
    last_signal = n - 2                                  # a signal needs at least one later bar
    ok_long[last_signal + 1:] = False
    ok_short[last_signal + 1:] = False
    next_long, next_short = _next_true(ok_long).tolist(), _next_true(ok_short).tolist()
    if (dirs > 0).any() and not ok_long.any() or (dirs < 0).any() and not ok_short.any():
        raise ValueError("no eligible bars with a finite stop distance for random entries")

    # expected length of one blocked stretch (signal bar to the bar that can take the next signal)
    span = (trades["exit_idx"].to_numpy() - trades["signal_idx"].to_numpy()).astype("float64")
    mean_span = float(span.mean())

    cache: dict[tuple[int, int], tuple[int, float]] = {}
    simulate, economics = _engine.simulate_trade, _engine.unit_economics
    rng = np.random.default_rng(seed)
    null_net = np.empty(n_runs)
    null_mean = np.empty(n_runs)
    null_n = np.empty(n_runs, dtype=np.int64)
    for run in range(n_runs):
        order = rng.permutation(dirs).tolist()
        u = rng.random(k).tolist()
        pos = 0
        total = 0.0
        done = 0
        for i in range(k):
            remaining = k - i
            budget = (n - 1 - pos) - remaining * mean_span
            wait = int(budget * (1.0 - u[i] ** (1.0 / remaining))) if budget > 0 else 0
            s = pos + wait
            if s > last_signal:
                break
            d = order[i]
            s = next_long[s] if d > 0 else next_short[s]
            if s > last_signal:
                break
            hit = cache.get((s, d))
            if hit is None:
                tp = simulate(P, s, d)
                if tp is None:
                    break
                hit = (max(tp.free_idx, s + 1), economics(P, tp)[7] / tp.stop_dist)
                cache[(s, d)] = hit
            pos = hit[0]
            total += hit[1]
            done += 1
        null_net[run] = total
        null_mean[run] = total / done if done else math.nan
        null_n[run] = done

    obs_net, obs_mean = float(r_obs.sum()), float(r_obs.mean())
    p_net = (1.0 + float(np.sum(null_net >= obs_net))) / (n_runs + 1.0)
    p_mean = (1.0 + float(np.sum(null_mean[~np.isnan(null_mean)] >= obs_mean))) / (n_runs + 1.0)
    return RandomEntryResult(
        observed_net_r=obs_net, observed_mean_r=obs_mean, n_trades=k,
        n_long=int((dirs > 0).sum()), n_short=int((dirs < 0).sum()), n_runs=int(n_runs),
        p_value=p_net, p_value_mean_r=p_mean,
        null_net_r=null_net, null_mean_r=null_mean, null_n_trades=null_n)


# =========================================================================== (b) bootstrap

def stationary_bootstrap_indices(n: int, n_boot: int, mean_block: float,
                                 rng: np.random.Generator, method: str = "stationary") -> np.ndarray:
    """Index matrix (n_boot, n) of a circular block bootstrap.

    "stationary": block lengths are geometric with mean ``mean_block`` (Politis & Romano 1994).
    "circular":   fixed block length round(mean_block).
    "iid":        ordinary bootstrap (block length 1).
    Blocks wrap around the end of the sample.
    """
    if n < 1:
        raise ValueError("need at least one observation")
    if method == "iid" or mean_block <= 1:
        return rng.integers(0, n, size=(n_boot, n))
    t = np.arange(n)
    if method == "stationary":
        new_block = rng.random((n_boot, n)) < 1.0 / mean_block
    elif method == "circular":
        new_block = np.broadcast_to(t % int(round(mean_block)) == 0, (n_boot, n)).copy()
    else:
        raise ValueError("method must be 'stationary', 'circular' or 'iid'")
    new_block[:, 0] = True
    starts = rng.integers(0, n, size=(n_boot, n))
    block_pos = np.maximum.accumulate(np.where(new_block, t, 0), axis=1)     # column where the block began
    start_here = np.take_along_axis(starts, block_pos, axis=1)
    return (start_here + (t - block_pos)) % n


def bootstrap_expectancy_ci(values, *, n_boot: int = 10_000, mean_block: float | None = None,
                            method: str = "stationary", ci: float = 0.95, seed: int = 0) -> dict:
    """Bootstrap confidence interval of the mean of a sequence (e.g. R multiples in trade order,
    or daily returns).

    mean_block  expected block length; None -> max(1, round(n ** (1/3))), a common rule of thumb
                (not the Politis-White automatic choice). Use 1 / method="iid" only when the
                observations are independent.
    Returns {n, mean, ci_low, ci_high, se, p_mean_le_zero, mean_block, method, n_boot, ci}:
    percentile interval; p_mean_le_zero is the share of bootstrap means <= 0.
    """
    x = np.asarray(values, dtype="float64")
    x = x[~np.isnan(x)]
    n = int(x.size)
    if n < 2:
        raise ValueError("need at least two observations")
    if not 0 < ci < 1:
        raise ValueError("ci must be between 0 and 1")
    block = float(max(1, round(n ** (1.0 / 3.0)))) if mean_block is None else float(mean_block)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    chunk = max(1, 2_000_000 // n)                      # bound memory to ~16 MB of indices
    for lo in range(0, n_boot, chunk):
        m = min(chunk, n_boot - lo)
        idx = stationary_bootstrap_indices(n, m, block, rng, method)
        means[lo:lo + m] = x[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    lo_q, hi_q = np.quantile(means, [alpha, 1.0 - alpha])
    return {"n": n, "mean": float(x.mean()), "ci_low": float(lo_q), "ci_high": float(hi_q),
            "se": float(means.std(ddof=1)), "p_mean_le_zero": float(np.mean(means <= 0.0)),
            "mean_block": block, "method": method, "n_boot": int(n_boot), "ci": ci}


# =========================================================================== (c) Sharpe inference

def sharpe_moments(returns) -> dict:
    """Per-period Sharpe ratio (NOT annualised) and the moments PSR needs.

    Returns {sr, n, skew, kurt}; kurt is the Pearson kurtosis (normal = 3); moments use the
    population (biased) formulas, sr uses std with ddof=1.
    """
    r = np.asarray(returns, dtype="float64")
    r = r[np.isfinite(r)]
    n = int(r.size)
    if n < 3:
        raise ValueError("need at least three returns")
    mean = r.mean()
    dev = r - mean
    m2 = float(np.mean(dev ** 2))
    if m2 <= 0:
        raise ValueError("returns have zero variance")
    return {"sr": float(mean / r.std(ddof=1)), "n": n,
            "skew": float(np.mean(dev ** 3) / m2 ** 1.5), "kurt": float(np.mean(dev ** 4) / m2 ** 2)}


def probabilistic_sharpe_ratio(sr: float, n: int, skew: float = 0.0, kurt: float = 3.0,
                               sr_benchmark: float = 0.0) -> float:
    """PSR: probability that the true Sharpe exceeds ``sr_benchmark`` (Bailey & Lopez de Prado 2012).

    PSR = Phi( (sr - sr*) * sqrt(n - 1) / sqrt(1 - skew*sr + (kurt - 1)/4 * sr^2) )
    ``sr`` and ``sr_benchmark`` are per-period (same frequency as the n returns), not annualised.
    """
    if n < 2:
        raise ValueError("n must be >= 2")
    var = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if var <= 0:
        return math.nan
    return _NORMAL.cdf((sr - sr_benchmark) * math.sqrt(n - 1.0) / math.sqrt(var))


def expected_max_sharpe(n_trials: int, sr_std: float, sr_mean: float = 0.0) -> float:
    """Expected maximum Sharpe among ``n_trials`` unskilled trials (Bailey & Lopez de Prado 2014):

    SR0 = sr_mean + sr_std * ((1 - g) * Z(1 - 1/N) + g * Z(1 - 1/(N*e))),  g = Euler-Mascheroni.
    ``sr_std`` is the standard deviation of the trials' per-period Sharpe estimates.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return float(sr_mean)
    z1 = _NORMAL.inv_cdf(1.0 - 1.0 / n_trials)
    z2 = _NORMAL.inv_cdf(1.0 - 1.0 / (n_trials * math.e))
    return float(sr_mean + sr_std * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2))


def deflated_sharpe_ratio(returns=None, *, n_trials: int, sr: float | None = None, n: int | None = None,
                          skew: float = 0.0, kurt: float = 3.0, sr_std: float | None = None,
                          trial_sharpes=None) -> dict:
    """Deflated Sharpe Ratio: PSR against the Sharpe expected from the best of ``n_trials`` tries.

    Give either ``returns`` (periodic simple returns, e.g. daily) or sr/n/skew/kurt directly
    (per-period sr). The dispersion of the trials' Sharpe estimates comes from, in this order:
    ``sr_std``; ``trial_sharpes`` (per-period Sharpe of every trial, same frequency);
    otherwise the null approximation sqrt(1/(n-1)) (independent unskilled trials), reported as
    ``sr_std_source="null_approx"``.
    Returns {dsr, psr_zero, sr, sr_expected_max, sr_std, sr_std_source, n, n_trials, skew, kurt}.
    Protocol gate 4 asks for dsr > 0.95 with n_trials = number of registered trials.
    """
    if returns is not None:
        mom = sharpe_moments(returns)
        sr, n, skew, kurt = mom["sr"], mom["n"], mom["skew"], mom["kurt"]
    if sr is None or n is None:
        raise ValueError("give returns, or sr and n")
    if sr_std is not None:
        source = "given"
    elif trial_sharpes is not None and len(trial_sharpes) >= 2:
        ts = np.asarray(trial_sharpes, dtype="float64")
        sr_std, source = float(ts[np.isfinite(ts)].std(ddof=1)), "trial_sharpes"
    else:
        sr_std, source = math.sqrt(1.0 / (n - 1.0)), "null_approx"
    sr0 = expected_max_sharpe(n_trials, sr_std)
    return {"dsr": probabilistic_sharpe_ratio(sr, n, skew, kurt, sr0),
            "psr_zero": probabilistic_sharpe_ratio(sr, n, skew, kurt, 0.0),
            "sr": float(sr), "sr_expected_max": sr0, "sr_std": float(sr_std), "sr_std_source": source,
            "n": int(n), "n_trials": int(n_trials), "skew": float(skew), "kurt": float(kurt)}


# =========================================================================== (d) multiple testing

def holm_bonferroni(pvalues, alpha: float = 0.05, n_tests: int | None = None) -> dict:
    """Holm step-down adjustment.

    n_tests  total number of hypotheses tried (e.g. ``registry.count_trials()``). When larger
             than len(pvalues) the missing tests are assumed to have larger p-values than the
             reported ones, which is the conservative reading.
    Monte Carlo p-values have a floor of 1 / (n_runs + 1): the smallest adjusted value they can
    give is n_tests / (n_runs + 1). If that is not far below alpha, nothing can be rejected
    whatever the data say; raise n_runs before reading the result as "not significant".
    Returns {"adjusted": array in the input order, "reject": bool array, "n_tests": m}.
    adjusted_(i) = max_{j<=i} min(1, (m - j + 1) * p_(j)) over the sorted p-values.
    """
    p = np.asarray(pvalues, dtype="float64")
    if p.ndim != 1:
        raise ValueError("pvalues must be one-dimensional")
    if np.isnan(p).any() or (p < 0).any() or (p > 1).any():
        raise ValueError("p-values must lie in [0, 1]")
    m = int(p.size if n_tests is None else n_tests)
    if m < p.size:
        raise ValueError("n_tests cannot be smaller than the number of p-values")
    order = np.argsort(p, kind="stable")
    factors = m - np.arange(p.size)
    adj_sorted = np.minimum(1.0, np.maximum.accumulate(factors * p[order])) if p.size else p
    adjusted = np.empty_like(p)
    adjusted[order] = adj_sorted
    return {"adjusted": adjusted, "reject": adjusted <= alpha, "n_tests": m}


def bonferroni(pvalues, n_tests: int | None = None) -> np.ndarray:
    """Bonferroni adjustment: min(1, p * n_tests)."""
    p = np.asarray(pvalues, dtype="float64")
    m = p.size if n_tests is None else n_tests
    return np.minimum(1.0, p * m)


# =========================================================================== (e) splits

@dataclass(frozen=True)
class Split:
    """One fold. ``train`` and ``test`` are integer positions into the index (sorted)."""
    fold: int
    train: np.ndarray = field(repr=False)
    test: np.ndarray = field(repr=False)
    train_start: object = None
    train_end: object = None        # label of the last train bar
    test_start: object = None
    test_end: object = None         # label of the last test bar


def _coords(index):
    """(coordinates, labels, is_time). Integer n -> positions; DatetimeIndex -> ns timestamps."""
    if isinstance(index, (int, np.integer)):
        n = int(index)
        return np.arange(n, dtype=np.int64), np.arange(n), False
    idx = pd.Index(index.index if isinstance(index, (pd.Series, pd.DataFrame)) else index)
    if not idx.is_monotonic_increasing or idx.has_duplicates:
        raise ValueError("index must be strictly increasing")
    if isinstance(idx, pd.DatetimeIndex):
        return idx.as_unit("ns").asi8, idx, True
    return np.arange(len(idx), dtype=np.int64), idx, False


def _span(value, is_time: bool, name: str):
    """Convert a window size to (kind, amount): bars -> ("bars", int), time -> ("time", ns)."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if value < 0:
            raise ValueError(f"{name} must be >= 0")
        return "bars", int(value)
    if not is_time:
        raise TypeError(f"{name}: time spans need a DatetimeIndex")
    ns = pd.Timedelta(value).value
    if ns < 0:
        raise ValueError(f"{name} must be >= 0")
    return "time", int(ns)


def _fold(fold, train, test, labels) -> Split:
    return Split(fold=fold, train=train, test=test,
                 train_start=labels[train[0]] if train.size else None,
                 train_end=labels[train[-1]] if train.size else None,
                 test_start=labels[test[0]], test_end=labels[test[-1]])


def walk_forward_splits(index, *, train, test, step=None, purge=0, embargo=0,
                        anchored: bool = False) -> list[Split]:
    """Walk-forward folds: train strictly before test, with a gap between them.

    index     DatetimeIndex / Series / DataFrame (bar open times), or an int (number of bars).
    train, test, step, purge, embargo
              ints = number of bars, or time spans ("180D", pd.Timedelta) with a DatetimeIndex.
              All must be of the same kind. step defaults to test (non-overlapping test windows).
    purge     bars removed from the end of the train window because their labels/exits reach
              into the test window (set it to the longest holding period or label horizon).
    embargo   extra safety gap on top of purge (serial correlation, indicator warm-up).
              In walk-forward both act as one gap: train ends purge + embargo before the test.
    anchored  True: train always starts at the first bar (expanding window); False: rolling.

    Fold k tests [start_k, start_k + test) with start_k = train + purge + embargo + k*step from
    the first bar. A last partial test window is dropped. Folds with an empty train are dropped.
    """
    coords, labels, is_time = _coords(index)
    n = coords.size
    step = test if step is None else step
    spans = {name: _span(v, is_time, name) for name, v in
             (("train", train), ("test", test), ("step", step), ("purge", purge), ("embargo", embargo))}
    # a zero gap has no unit: it is compatible with bars and with time spans
    kinds = {k for name, (k, amount) in spans.items() if not (name in ("purge", "embargo") and amount == 0)}
    if len(kinds) != 1:
        raise ValueError("train, test, step, purge and embargo must all be bars or all be time spans")
    tr, te, st, pu, em = (spans[k][1] for k in ("train", "test", "step", "purge", "embargo"))
    if tr <= 0 or te <= 0 or st <= 0:
        raise ValueError("train, test and step must be > 0")
    out: list[Split] = []
    if n == 0:
        return out
    if kinds == {"time"}:
        axis = coords                                    # ns timestamps of the bar opens
        bar = int(np.median(np.diff(axis))) if n > 1 else 1
        end = int(axis[-1]) + bar                        # the data ends when the last bar closes
    else:
        axis = np.arange(n, dtype=np.int64)
        end = n
    origin = int(axis[0])
    k = 0
    while True:
        test_lo = origin + tr + pu + em + k * st
        test_hi = test_lo + te
        if test_hi > end:
            break
        train_hi = test_lo - pu - em
        train_lo = origin if anchored else train_hi - tr
        a, b = np.searchsorted(axis, [train_lo, train_hi], side="left")
        c, d = np.searchsorted(axis, [test_lo, test_hi], side="left")
        if d > c and b > a:
            out.append(_fold(len(out), np.arange(a, b), np.arange(c, d), labels))
        k += 1
    return out


def purged_kfold_splits(index, n_splits: int, *, purge: int = 0, embargo: int = 0) -> list[Split]:
    """Purged K-fold (Lopez de Prado): contiguous test folds; the train set is everything else
    minus ``purge`` bars before the test fold and ``purge + embargo`` bars after it.

    purge/embargo are numbers of bars. Use it for model selection only; the final judgement of
    a strategy uses walk-forward and the sealed holdout.
    """
    coords, labels, _ = _coords(index)
    n = coords.size
    if n_splits < 2 or n_splits > n:
        raise ValueError("n_splits must be between 2 and the number of bars")
    if purge < 0 or embargo < 0:
        raise ValueError("purge and embargo must be >= 0")
    bounds = np.linspace(0, n, n_splits + 1).astype(int)
    out = []
    for f in range(n_splits):
        lo, hi = int(bounds[f]), int(bounds[f + 1])
        keep = np.ones(n, dtype=bool)
        keep[max(0, lo - purge):min(n, hi + purge + embargo)] = False
        out.append(_fold(f, np.flatnonzero(keep), np.arange(lo, hi), labels))
    return out
