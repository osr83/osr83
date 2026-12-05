"""اختبارات المراجع المستقل (عدسة: حساب المال). تحليل فقط، لا تنفيذ أوامر.

Tests written by the independent accounting reviewer (research/review/accounting/).
They do not belong to the engine's own test-suite; each one pins something the review measured.

Naming:
  test_defect_*   a CONFIRMED defect. The scenario is checked with ordinary assertions, then the
                  test asserts the CORRECT behaviour. The one defect found (leverage cap with
                  compounding=False) was FIXED in the post-review pass: the xfail branch was
                  removed and the test is now an ordinary regression test.
  test_finding_*  a number the review measured that contradicts or qualifies a statement in
                  docs/FORENSICS.md. The test asserts the measured fact (it passes).
  test_audit_*    no defect: the independent recomputation agrees with the engine. Kept so the
                  agreement cannot silently rot.

Data-dependent tests use DEV and VAL only (the HOLDOUT split is never loaded) and skip themselves
when data/market is absent. No test writes to research/trials.jsonl: every real-data run here is a
reproduction of a variant the forensic lead already logged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "research" / "review" / "accounting"
if str(REVIEW) not in sys.path:
    sys.path.insert(0, str(REVIEW))

import indep_sim as ind  # noqa: E402  (the reviewer's independent simulator)
from btcpro.quant import data, engine  # noqa: E402
from btcpro.quant import pine_port as pp  # noqa: E402

TV_RAW = ROOT / "research" / "forensics" / "tv_raw"
HAVE_DATA = (Path(data.DATA_DIR) / data.FILES["spot_5m"]).exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="data/market is missing: run scripts/fetch_data.py")


# =========================================================================== helpers

def _bars(rows, start="2024-03-01 00:00"):
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=len(rows), freq="1h")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).astype("float64")


def _hourly_from_5m(m5: pd.DataFrame) -> pd.DataFrame:
    """1h bars rebuilt with a plain groupby (not data.resample_ohlcv)."""
    g = m5.groupby(m5.index.floor("h"))
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "volume": g["volume"].sum()})
    out.index.name = "open_time"
    return out


@pytest.fixture(scope="module")
def frames():
    dev = _hourly_from_5m(data.load_klines("5m", "dev"))
    val = _hourly_from_5m(data.load_klines("5m", "val"))
    return {"dev": (dev, dev), "val": (val, pd.concat([dev, val]))}


def _engine_run(mode: int, df: pd.DataFrame, src: pd.DataFrame, costs: str = "exness_base"):
    p = pp.PineParams(mode=mode)
    f = pp.signal_frame(src, p).loc[df.index]
    sig = engine.make_signals(df, long=f["long"], short=f["short"], stop_dist_long=f["stop_dist_long"],
                              stop_dist_short=f["stop_dist_short"], tp_dist_long=f["tp_dist_long"],
                              tp_dist_short=f["tp_dist_short"])
    return engine.run_backtest(df, sig, pp.engine_config("research", p, costs=costs)), f


# =========================================================================== confirmed defect

def _two_trades_after_a_halving_loss(compounding: bool):
    """Capital 10,000, max_leverage 5. Trade 1 is sized at the cap (500 units at 100); a gap fills
    its stop 10 points lower, so the balance falls to exactly 5,000. Trade 2 follows at 90."""
    rows = [
        (100.0, 100.2, 99.95, 100.0),  # 0  signal (long)
        (100.0, 100.2, 99.95, 100.0),  # 1  entry at 100; stop 99.9 is not touched
        (90.0, 90.2, 89.8, 90.0),      # 2  opens below the stop: fills at the open 90 -> -10 per unit
        (90.0, 90.2, 89.95, 90.0),     # 3  signal (long)
        (90.0, 90.2, 89.95, 90.1),     # 4  entry at 90; stop 89.9 is not touched
        (90.1, 90.3, 89.95, 90.2),     # 5
        (90.2, 90.4, 90.0, 90.3),      # 6  closed at the end of the data
    ]
    df = _bars(rows)
    long = np.array([True, False, False, True, False, False, False])
    sig = engine.make_signals(df, long=long, stop_dist=0.1, tp_dist=50.0)
    cfg = engine.BTConfig(initial_capital=10_000.0, costs=engine.CostModel(name="zero"), risk_pct=1.0,
                          max_leverage=5.0, on_leverage_cap="cap", compounding=compounding, anchor="fill",
                          exit_active_from="entry_bar", intrabar="worst")
    t = engine.run_backtest(df, sig, cfg).trades
    # the scenario itself (ordinary assertions: a broken scenario must fail, never "xfail")
    assert len(t) == 2
    assert t["qty"].iloc[0] == pytest.approx(500.0) and t["exit_price"].iloc[0] == 90.0 and bool(t["gap"].iloc[0])
    assert t["equity_before"].iloc[1] == pytest.approx(5_000.0)
    return cfg, (t["qty"] * t["entry_price"] / t["equity_before"]).to_numpy()


def test_defect_leverage_cap_ignores_the_real_equity_when_compounding_is_off():
    """DEFECT (minor, edge case: no forensic run uses compounding=False). FIXED: engine._size now
    takes the cap from the realised balance (``cap_equity``) whatever the risk base is.

    Before the fix: ``BTConfig.max_leverage`` is documented as "cap on notional/equity". With
    ``compounding=False`` run_backtest handed ``initial_capital`` to ``_size`` for BOTH the risk
    amount and the leverage cap, so after a loss the cap no longer limited the account's real
    leverage: here the second trade carried 50,000 of notional on 5,000 of equity = 10x with
    max_leverage=5. A margin rule works on the real equity.
    """
    cfg, leverage = _two_trades_after_a_halving_loss(compounding=False)
    assert leverage[0] == pytest.approx(5.0)
    assert leverage[1] == pytest.approx(cfg.max_leverage), \
        f"real leverage {leverage[1]:.2f}x with max_leverage={cfg.max_leverage:g}"


def test_defect_control_the_same_scenario_respects_the_cap_when_compounding_is_on():
    """Control for the defect above: with compounding=True the same bars never exceed 5x."""
    cfg, leverage = _two_trades_after_a_halving_loss(compounding=True)
    assert leverage == pytest.approx([5.0, 5.0])


# =========================================================================== audit: no defect found

def test_audit_engine_equals_the_independent_simulator_on_hostile_synthetic_paths():
    """AUDIT (no defect). Engine vs the reviewer's own state machine on synthetic bars with opening
    gaps through the stop/target, stop and target in one bar, the leverage cap binding, the 1x
    "reject at the fill" rule, lot step 0.01 / min lot 0.01, and every cost component at once.
    Trade lists, rejections, P&L and the equity curve must agree."""
    rng = np.random.default_rng(11)
    compared = 0
    for case in range(24):
        n = 400
        prev = 30_000.0
        rows = []
        for _ in range(n):
            o = prev * np.exp(rng.normal(0, 0.012) if rng.random() < 0.08 else 0.0)
            c = o * np.exp(rng.normal(0, 0.006))
            rows.append((o, max(o, c) * np.exp(abs(rng.normal(0, 0.004))), min(o, c) * np.exp(-abs(rng.normal(0, 0.004))), c))
            prev = c
        df = _bars(rows)
        close = df["close"].to_numpy()
        long = rng.random(n) < 0.06
        short = (rng.random(n) < 0.06) & ~long
        sd = close * np.exp(rng.uniform(np.log(0.0005), np.log(0.02), size=n))
        td = sd * rng.choice([0.5, 1.0, 2.0, 3.0], size=n)
        reject = bool(case % 2)
        lots = (0.0, 0.0) if reject else [(0.0, 0.0), (0.01, 0.01)][(case // 2) % 2]
        anchor = ["fill", "signal_close"][(case // 4) % 2]
        bracket = ["entry_bar", "next_bar"][(case // 8) % 2]
        intrabar = ["worst", "tv"][case % 3 == 0]
        cm = engine.CostModel(name="all", commission_pct=0.03, spread_usd=6.4, spread_bps=1.5, slippage_bps=1.0)
        cfg = engine.BTConfig(initial_capital=10_000.0, costs=cm, risk_pct=1.0, max_leverage=1.0 if reject else 5.0,
                              on_leverage_cap="reject" if reject else "cap", leverage_price="fill" if reject else "signal_close",
                              min_lot=lots[0], lot_step=lots[1], anchor=anchor, intrabar=intrabar, exit_active_from=bracket,
                              time_stop_bars=12, time_stop_fill="next_open", close_at_end=True)
        res = engine.run_backtest(df, engine.make_signals(df, long=long, short=short, stop_dist=sd, tp_dist=td), cfg)
        rules = ind.Rules(max_lev=cfg.max_leverage, lev_mode="reject" if reject else "cap", anchor=anchor, bracket_from=bracket,
                          intrabar=intrabar, time_stop=12, spread_usd=6.4, spread_bps=1.5, slippage_bps=1.0,
                          commission_pct=0.03, min_lot=lots[0], lot_step=lots[1])
        o, h, l, c = (df[k].to_numpy().tolist() for k in ("open", "high", "low", "close"))
        trades, rejected, eq, _ = ind.simulate(o, h, l, c, long.tolist(), short.tolist(), sd.tolist(), sd.tolist(),
                                               td.tolist(), td.tolist(), rules)
        it = pd.DataFrame(trades)
        assert len(it) == len(res.trades) and len(rejected) == len(res.rejected), f"case {case}"
        assert np.allclose(it["pnl"], res.trades["pnl"], rtol=0, atol=1e-7), f"case {case}"
        assert np.allclose(it["qty"], res.trades["qty"], rtol=0, atol=1e-10), f"case {case}"
        assert (it["exit_idx"].to_numpy() == res.trades["exit_idx"].to_numpy()).all(), f"case {case}"
        assert np.allclose(np.asarray(eq), res.equity.to_numpy(), rtol=0, atol=1e-7), f"case {case}"
        compared += len(it)
    assert compared > 500


@needs_data
def test_audit_val_trades_recomputed_from_raw_bars_to_the_cent(frames):
    """AUDIT (no defect). The forensic headline run (mode 5, VAL, protocol rules, exness_base; the
    +1,769 USD / PF 1.08 row of docs/FORENSICS.md) rebuilt from raw 5m bars with independent code:
    entry, exit, size, spread, slippage, compounding, equity curve, drawdown, profit factor,
    Sharpe and Sortino. Every one of the 320 trades (not only a sample of 30) agrees to 1e-6 USD."""
    val, src = frames["val"]
    res, f = _engine_run(5, val, src)
    rules = ind.Rules(spread_usd=6.4, spread_bps=1.5, slippage_bps=1.0)
    o, h, l, c = (val[k].to_numpy().tolist() for k in ("open", "high", "low", "close"))
    trades, rejected, eq, _ = ind.simulate(
        o, h, l, c, f["long"].tolist(), f["short"].tolist(), f["stop_dist_long"].tolist(), f["stop_dist_short"].tolist(),
        f["tp_dist_long"].tolist(), f["tp_dist_short"].tolist(), rules)
    it, et = pd.DataFrame(trades), res.trades
    assert len(et) == len(it) == 320 and not rejected and len(res.rejected) == 0
    for a, b in (("entry_price", "entry_price"), ("exit_price", "exit_price"), ("qty", "qty"), ("pnl", "pnl"),
                 ("cost_spread", "spread_cost"), ("cost_slippage", "slippage_cost"), ("equity_after", "equity_after")):
        assert np.abs(et[a].to_numpy() - it[b].to_numpy()).max() < 1e-6, a
    assert et["pnl"].sum() == pytest.approx(1768.5536, abs=1e-3)
    m = res.metrics
    assert m["profit_factor"] == pytest.approx(ind.profit_factor(it["pnl"].tolist()), rel=1e-9)
    dd_usd, dd_pct = ind.max_drawdown(eq, 10_000.0)
    assert m["max_drawdown_usd"] == pytest.approx(dd_usd, abs=1e-6) and m["max_drawdown_pct"] == pytest.approx(dd_pct, abs=1e-9)
    sharpe, sortino, n_days = ind.daily_sharpe_sortino(list(val.index), eq, 10_000.0)
    assert n_days == m["n_days"] == 547
    assert m["sharpe"] == pytest.approx(sharpe, rel=1e-9) and m["sortino"] == pytest.approx(sortino, rel=1e-9)
    # compounding identity: equity = capital * prod(1 + risk_i * R_i), risk_i = 1 % (no trade at the cap here)
    r = et["r_multiple"].to_numpy()
    assert 10_000.0 * np.prod(1.0 + 0.01 * r) == pytest.approx(m["final_equity"], abs=1e-6)


# =========================================================================== findings about docs/FORENSICS.md

@needs_data
def test_finding_margin_rule_changed_the_basket_net_by_15_percent_not_37(frames):
    """FINDING. docs/FORENSICS.md section 11 splits the as-run loss of 8,053 USD into commission 44 %,
    "margin flaw (modes 2 and 5)" 37 % and "no edge (modes 1, 3, 4)" 19 %. The 37 % is simply the
    as-run pre-commission loss of modes 2 and 5 (a partition by label). The MEASURED effect of the
    margin rule (same emulator, margin 20 % instead of 100 %) is:
        modes 1, 2, 5 look better once fixed (+412, +2,558, +2,518 USD),
        modes 3, 4 look WORSE once fixed (-1,186, -3,082 USD): the rule was hiding their losses,
        the basket changes by +1,220 USD = 15 % of the as-run loss.
    """
    bars = pp.tv_phase2_bars(frames["val"][0])
    a = {m: pp.emulate_tv(bars, m).summary for m in (1, 2, 3, 4, 5)}
    b = {m: pp.emulate_tv(bars, m, margin_long=20.0, margin_short=20.0).summary for m in (1, 2, 3, 4, 5)}
    loss = -sum(s["net"] for s in a.values())
    assert loss == pytest.approx(8053.32, abs=0.01)
    # the document's partition (reproduced, the arithmetic is right)
    commission = sum(s["commission_paid"] for s in a.values())
    label_flaw = -(a[2]["gross_before_commission"] + a[5]["gross_before_commission"])
    label_no_edge = -(a[1]["gross_before_commission"] + a[3]["gross_before_commission"] + a[4]["gross_before_commission"])
    assert commission / loss == pytest.approx(0.443, abs=0.001)
    assert label_flaw / loss == pytest.approx(0.366, abs=0.001)
    assert label_no_edge / loss == pytest.approx(0.190, abs=0.001)
    # the measured counterfactual
    delta = {m: b[m]["net"] - a[m]["net"] for m in a}
    assert delta[1] == pytest.approx(411.99, abs=0.05) and delta[2] == pytest.approx(2557.59, abs=0.05)
    assert delta[5] == pytest.approx(2518.42, abs=0.05)
    assert delta[3] == pytest.approx(-1186.13, abs=0.05) and delta[4] == pytest.approx(-3081.65, abs=0.05)
    assert sum(delta.values()) / loss == pytest.approx(0.152, abs=0.001)
    # and the commission bill of the fixed test is 2.6 times the as-run one
    assert sum(s["commission_paid"] for s in b.values()) == pytest.approx(9379.67, abs=0.05)


@needs_data
def test_finding_one_order_does_sit_at_the_5x_cap_under_the_intended_design(frames):
    """FINDING. docs/FORENSICS.md section 2 says that with the intended 20 % margin "not a single
    trade reaches the cap" (results/details.md: "% trades at the 5x cap = 0.000", max leverage 4.8).
    One mode-4 order does (signal 2025-03-23 09:00, stop 0.177 % of price, risk size wanted 5.66x):
    qtyFor capped it at 5x, and it is the order behind the two margin calls of that run. The 0.000
    is an artefact: the leverage was measured per closed LOT after the margin calls had split it."""
    bars = pp.tv_phase2_bars(frames["val"][0])
    whole = pp.emulate_tv(bars, 4, margin_long=20.0, margin_short=20.0, margin_calls=False).trades
    lev = whole["qty"] * whole["entry_price"] / whole["equity_before"]
    assert lev.max() == pytest.approx(5.0, abs=1e-3)
    assert int((lev > 4.99).sum()) == 1
    assert str(whole.loc[lev.idxmax(), "signal_time"]) == "2025-03-23 09:00:00+00:00"
    lots = pp.emulate_tv(bars, 4, margin_long=20.0, margin_short=20.0).trades          # what 07_details.py measured
    lev_lots = lots["qty"] * lots["entry_price"] / lots["equity_before"]
    assert int((lots["comment"] == "Margin call").sum()) == 2
    assert lev_lots.max() < 4.99


@needs_data
def test_finding_half_of_the_dev_cost_is_the_usd_spread_floor(frames):
    """FINDING (cost model, not code). The protocol spread is max(6.4 USD, 1.5 bps). 6.4 USD was read
    once at a price near 43,500 (1.47 bps); on DEV prices (2019-2023) the floor is the binding term.
    For modes 2 and 5 (the two with a positive gross edge) about half of the DEV cost in R is the
    floor, and the "negative in stress2x on DEV" verdict of docs/FORENSICS.md section 5 flips sign
    when the spread is 1.5 bps of price only. Same trades, re-costed per trade in R; no new variant."""
    dev, src = frames["dev"]
    for mode, stress_doc in ((2, -0.020), (5, -0.015)):
        t = _engine_run(mode, dev, src)[0].trades
        e, x, sd = t["entry_price"].to_numpy(), t["exit_price"].to_numpy(), t["stop_dist"].to_numpy()
        slip = e * 1e-4 + np.where(t["exit_reason"] == "target", 0.0, x * 1e-4)
        cost_floor = ((np.maximum(6.4, e * 1.5e-4) + np.maximum(6.4, x * 1.5e-4)) / 2.0 + slip) / sd
        cost_rel = ((e + x) * 1.5e-4 / 2.0 + slip) / sd
        assert np.abs(cost_floor - (t["r_gross"] - t["r_multiple"]).to_numpy()).max() < 1e-9     # = the engine's own cost
        share = (cost_floor.sum() - cost_rel.sum()) / cost_floor.sum()
        assert 0.45 < share < 0.55
        gross = t["r_gross"].to_numpy()
        assert (gross - 2.0 * cost_floor).mean() == pytest.approx(stress_doc, abs=0.001)          # as documented: negative
        assert (gross - 2.0 * cost_rel).mean() > 0.025                                            # without the floor: positive
        # 2019 exits pay about 11 bps per round trip against about 3 bps without the floor
        y2019 = pd.DatetimeIndex(t["exit_time"]).year == 2019
        bps = (cost_floor * sd / e * 1e4)[y2019].mean()
        assert 10.0 < bps < 12.0


@needs_data
def test_finding_min_lot_makes_the_results_untransferable_to_a_small_account(frames):
    """FINDING (disclosed as a limit in docs/FORENSICS.md section 12, quantified here). All forensic
    runs size in fractions of a BTC on 10,000 USD. With Exness' minimum lot 0.01 BTC (unconfirmed)
    and 1 % risk, the trades of the mode-5 VAL run could be placed on: 0 % at 100 USD equity,
    about 12 % at 500 USD, about 69 % at 1,000 USD, every trade only from about 2,630 USD.
    The refusals hit the WIDE stops (the opposite selection of TradingView's margin rule)."""
    val, src = frames["val"]
    t = _engine_run(5, val, src)[0].trades
    per_usd = (t["qty"] / t["equity_before"]).to_numpy()            # BTC per USD of equity at 1 % risk
    placeable = {k: float((per_usd * k >= 0.01).mean()) for k in (100.0, 500.0, 1_000.0, 5_000.0)}
    assert placeable[100.0] == 0.0
    assert placeable[500.0] == pytest.approx(0.119, abs=0.005)
    assert placeable[1_000.0] == pytest.approx(0.688, abs=0.005)
    assert placeable[5_000.0] == 1.0
    assert t["stop_dist"].max() == pytest.approx(2628.0, abs=1.0)   # USD of equity needed for the widest stop
    refused = per_usd * 1_000.0 < 0.01
    assert t["stop_dist"][refused].median() > t["stop_dist"][~refused].median()


@needs_data
@pytest.mark.skipif(not (TV_RAW / "tv_mode1_1h_2024-01-01_2025-06-30.json").exists(), reason="TradingView raw response missing")
def test_finding_close_based_drawdown_is_slightly_below_tradingviews(frames):
    """INFO. The engine measures max drawdown on bar closes (stated in its docstring). On the two
    as-run TradingView responses it is 0.13 and 0.15 percentage point below TradingView's figure,
    and the trade-level arithmetic of TradingView's own rows is commission = 0.0003*(entry+exit)*qty."""
    bars = pp.tv_phase2_bars(frames["val"][0])
    for mode, name, engine_dd in ((1, "tv_mode1_1h_2024-01-01_2025-06-30.json", 16.89),
                                  (4, "tv_mode4_1h_2024-01-01_2025-06-30.json", 18.40)):
        raw = json.loads((TV_RAW / name).read_text(encoding="utf-8"))
        tv_dd = raw["report"]["performance"]["all"]["max_drawdown_percent"] * 100.0
        p = pp.PineParams(mode=mode)
        res = engine.run_backtest(bars, pp.signals(bars, p), pp.engine_config("tv_as_run", p))
        assert res.metrics["max_drawdown_pct"] == pytest.approx(engine_dd, abs=0.01)
        assert 0.10 < tv_dd - res.metrics["max_drawdown_pct"] < 0.20
        for row in raw["report"]["trades"]:
            side = 1.0 if row["entry"]["type"] == "le" else -1.0
            e, x, q = float(row["entry"]["price"]), float(row["exit"]["price"]), float(row["qty"])
            comm = 0.0003 * (e + x) * q
            assert comm == pytest.approx(float(row["commission"]), abs=1e-6)
            assert side * (x - e) * q - comm == pytest.approx(float(row["profit"]), abs=1e-4)
