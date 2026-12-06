"""مراجعة هجومية مستقلة (عدسة: صحة مسار القرار الحي والمحاسبة الورقية). تحليل فقط، لا تنفيذ أوامر.

Independent adversarial CORRECTNESS review of the live decision path and the paper accounting:
btcpro/risk.py, engine.py, monitor.py, paper.py, ledger.py, reports.py, data_sources/*, scripts/run.py.
Everything here runs on SyntheticProvider bars or hand-built bars: no network, no real account,
no research data, nothing read from config/account.json.

Naming
  test_DEFECT_*   a CONFIRMED defect. The test asserts the CORRECT behaviour, so it FAILS today
                  (a plain failure, not xfail). Each one carries a "# DEFECT [severity]" comment and
                  a docstring saying what is wrong, where, and what was measured. When the code is
                  fixed the test passes unchanged and becomes a regression test.
  test_ok_*       a property the review tried to break and could not. These PASS today.

The names of the failing tests are also listed in DEFECT_TESTS at the bottom of the file.
"""
from __future__ import annotations

import json
import math
import random
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import run as runner  # noqa: E402  (scripts/run.py)
from btcpro import reports  # noqa: E402
from btcpro.config import Account, save_account  # noqa: E402
from btcpro.data_sources import BinancePublicProvider, MT5Provider, SyntheticProvider  # noqa: E402
from btcpro.data_sources.providers import build_frames  # noqa: E402
from btcpro.data_sources.reconcile import PriceGate  # noqa: E402
from btcpro.engine import analyze, sizing_code  # noqa: E402
from btcpro.indicators import resample  # noqa: E402
from btcpro.ledger import Ledger  # noqa: E402
from btcpro.monitor import Assistant, Monitor  # noqa: E402
from btcpro.paper import (ISSUED, PRICE_GATE, REJECTED, SUPPRESSED_COOLDOWN, SUPPRESSED_OPEN, WAIT,  # noqa: E402
                          PaperAccount)
from btcpro.recommendation import (NO_SETUP_CODES, REFUSAL_CODES, VETO_CODES, Recommendation, format_ar,  # noqa: E402
                                   source_notice)
from btcpro.risk import RiskGuard, loss_per_lot, lot_size  # noqa: E402
from btcpro.telegram_bot import HELP, Telegram, handle  # noqa: E402

# One synthetic feed for the whole file. Known window (also used by the builders' tests):
# 4h/1h down on 2026-08-20; a SELL setup exists at 18:00 UTC and again at 18:30 UTC.
P110 = SyntheticProvider(days=110, seed=7)
T0 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
NOTICE = "وليست أسعار Exness"
VIRTUAL_WORDS = ("افتراض", "ورقي", "محاكاة", "تجريب")
TF_MIN = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1D": 1440}


def ts(s: str) -> datetime:
    return pd.Timestamp(s, tz="UTC").to_pydatetime()


def M(n: float) -> timedelta:
    return timedelta(minutes=n)


# =========================================================================== helpers

def mk(tmp, prov=None, acct=None, *, start="2026-08-20 17:00", mode="paper", ledger=None, **kw):
    """Monitor + file ledger + paper account + dry Telegram, all inside tmp."""
    acct = acct or Account()
    led = ledger or Ledger(tmp / "ledger.db")
    paper = PaperAccount(led, acct, mode=mode, now=ts(start))
    tg = Telegram(token="", chat_id="", outbox=tmp / "o.jsonl")
    mon = Monitor(prov or P110, acct, led, tg, state_path=tmp / "s.json", paper=paper, **kw)
    return mon, led, paper


def run(mon, start="2026-08-20 17:30", end="2026-08-20 18:45", step=15.0):
    t = ts(start)
    while t <= ts(end):
        mon.step(t)
        t += M(step)


def records(tmp) -> list:
    p = tmp / "o.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def texts(tmp) -> list:
    return [r["text"] for r in records(tmp) if "text" in r]


def rows(led, where="1=1") -> list:
    return [dict(r) for r in led.db.execute(f"select * from decisions where {where} order by seq")]


def cycles(led) -> list:
    return rows(led, "kind='CYCLE'")


def events(led) -> list:
    return [dict(r) for r in led.db.execute("select id, rec_id, ts, type, price, pnl from events order by id")]


def buy(rid="b", when=T0, **kw) -> Recommendation:
    """Hand-built BUY: entry zone 99-101, stop 95, targets 105/110/115, 10 USD per point, 6.4 USD cost.
    Planned loss as the engine computes it (from the middle of the zone): (100-95)*10 + 6.4 = 56.4."""
    d = dict(id=rid, ts=when, decision="BUY", price=100.0, entry_lo=99.0, entry_hi=101.0, sl=95.0, tps=[105.0, 110.0, 115.0],
             lot=10.0, loss_usd=56.4, usd_per_point=10.0, cost_usd=6.4, valid_until=when + timedelta(hours=1))
    d.update(kw)
    return Recommendation(**d)


def sell(rid="s", when=T0, **kw) -> Recommendation:
    d = dict(id=rid, ts=when, decision="SELL", price=100.0, entry_lo=99.0, entry_hi=101.0, sl=105.0, tps=[95.0, 90.0, 85.0],
             lot=10.0, loss_usd=56.4, usd_per_point=10.0, cost_usd=6.4, valid_until=when + timedelta(hours=1))
    d.update(kw)
    return Recommendation(**d)


def closed_trade(led, rid, opened, pnl, closed=None):
    """A journaled BUY that is entered at 100.00 and then closed with EXACTLY this net P&L:
    a loss through the stop at 95 (pnl < 0) or a win at TP3 = 115 (pnl > 0). No spread cost."""
    closed = closed or opened + M(10)
    upp = (-pnl / 5.0) if pnl < 0 else (pnl / 15.0)
    r = Recommendation(id=rid, ts=opened, decision="BUY", price=100.0, entry_lo=99.0, entry_hi=101.0, sl=95.0,
                       tps=[105.0, 110.0, 115.0], lot=upp, loss_usd=5.0 * upp, usd_per_point=upp, cost_usd=0.0,
                       valid_until=opened + timedelta(hours=1))
    led.record_decision(opened, decision="BUY", outcome=ISSUED, rec_id=rid, commit=False)
    led.add(r)
    led.update(100.0, 100.0, opened + M(5))
    if pnl < 0:
        led.update(100.0, 94.0, closed)
    else:
        led.update(116.0, 100.0, closed)
    got = led.db.execute("select pnl, status from recs where id=?", (rid,)).fetchone()
    assert got["status"].startswith("CLOSED") and abs(got["pnl"] - pnl) < 1e-9
    return r


class Named:
    """The synthetic bars under another provider name (to exercise the source notice of a real source)."""

    def __init__(self, name="binance-public", base=P110):
        self.name, self.base = name, base

    def frames(self, now):
        return self.base.frames(now)

    def last_price(self, now):
        return self.base.last_price(now)


class Flaky(Named):
    """Same bars; frames() fails while down is True (a data outage)."""
    down = False

    def frames(self, now):
        if self.down:
            raise ConnectionError("HTTPSConnectionPool: proxy 403")
        return self.base.frames(now)


class FakeExness:
    """A provider named like Exness on the synthetic bars: tick age, price shift and spread are adjustable."""
    name = "exness-mt5"

    def __init__(self, age=1.0, shift=0.0, sp=6.4):
        self.age, self.shift, self.sp, self.now = age, shift, sp, None

    def frames(self, now):
        self.now = pd.Timestamp(now)
        return P110.frames(now)

    def ref(self):
        m = P110.last_price(self.now)
        return {"bid": m - 0.005, "ask": m + 0.005, "latency_ms": 5.0}

    def tick(self):
        m = P110.last_price(self.now) + self.shift
        return {"bid": m - self.sp / 2, "ask": m + self.sp / 2, "time": self.now - pd.Timedelta(seconds=self.age)}

    def last_price(self, now):
        t = self.tick()
        return (t["bid"] + t["ask"]) / 2

    def spread(self, now):
        return self.sp


def gated(tmp, prov, ref=None, tick=None):
    acct = Account()
    led = Ledger(tmp / "ledger.db")
    paper = PaperAccount(led, acct, now=ts("2026-08-20 17:00"))
    gate = PriceGate(tick or prov.tick, ref or prov.ref, max_tick_age_s=acct.max_tick_age_s,
                     max_diff_bps=acct.max_price_diff_bps, csv_path=tmp / "price_diff.csv", symbol="BTCUSDm")
    tg = Telegram(token="", chat_id="", outbox=tmp / "o.jsonl")
    mon = Monitor(prov, acct, led, tg, state_path=tmp / "s.json", paper=paper, gate=gate)
    return mon, led


class Bars:
    """Hand-built 5m bars. The 15m frame is too short for the engine (it answers WAIT / DATA_INSUFFICIENT),
    so only the follow-up of an existing recommendation is exercised."""
    name = "synthetic"

    def __init__(self, df):
        self.df = df

    def frames(self, now):
        now = pd.Timestamp(now)
        f5 = self.df[self.df.index + pd.Timedelta(minutes=5) <= now]
        f15 = f5[f5.index.minute % 15 == 0]
        f15 = f15[f15.index + pd.Timedelta(minutes=15) <= now]
        return {"5m": f5, "15m": f15, "1h": f5.iloc[:0], "4h": f5.iloc[:0], "1D": f5.iloc[:0]}

    def last_price(self, now):
        return float(self.frames(now)["5m"]["close"].iloc[-1])


def flat(start: str, n: int, px: float = 100.0) -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq="5min", tz="UTC")
    return pd.DataFrame({"open": px, "high": px + 0.5, "low": px - 0.5, "close": px, "volume": 1.0}, index=idx)


class Clock:
    """Fake clock for scripts/run.py Runner: waiting moves time forward at once."""

    def __init__(self, start):
        self.t0, self.t, self.stopped = ts(start), 0.0, False

    def __call__(self):
        return self.t

    def now(self):
        return self.t0 + timedelta(seconds=self.t)

    def is_set(self):
        return self.stopped

    def set(self):
        self.stopped = True

    def wait(self, s):
        self.t += s
        return self.stopped


class _Resp:
    def __init__(self, j, status=200):
        self.j, self.status = j, status

    def json(self):
        return self.j

    def raise_for_status(self):
        if self.status != 200:
            raise RuntimeError(f"HTTP {self.status}")


class FakeExchange:
    """A Binance-like HTTP session. Exchange clock = device clock + skew. Like the real API, /klines
    always ends with the bar that is still forming BY THE EXCHANGE CLOCK."""

    def __init__(self, clock, skew=0.0, time_ok=True):
        self.clock, self.skew, self.time_ok = clock, skew, time_ok

    def get(self, url, params=None, timeout=None):
        path = url.split("/api/v3/")[1]
        ex = self.clock.t + self.skew
        if path == "time":
            return _Resp({"serverTime": int(ex * 1000)}) if self.time_ok else _Resp({}, 503)
        if path == "ticker/bookTicker":
            return _Resp({"bidPrice": "100.0", "askPrice": "100.1"})
        step = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}[params["interval"]] * 60
        last = (int(ex) // step) * step
        return _Resp([[(last - i * step) * 1000, "100.0", "101.0", "99.0", "100.5", "3.0", 0, "0", 0, "0", "0", "0"]
                      for i in range(params["limit"] - 1, -1, -1)])


class DeviceClock:
    def __init__(self, t):
        self.t = float(t)

    def __call__(self):
        return self.t


# =========================================================================== 1. RISK RULES (verified)

def test_ok_lot_size_never_breaks_a_rule_over_20000_random_accounts():
    """VERIFIED. btcpro.risk.lot_size over random balances, prices, stops, contract sizes (cent
    contract 0.01 included), lot steps, spreads and commissions:
      loss at the stop INCLUDING spread and commission <= risk budget (0.5-1 %),
      the lot is a whole number of steps, never above max_lot, never below min_lot,
      notional / balance <= max_effective_leverage, margin <= 50 % of the balance,
      the lot is maximal (one more step would break a rule) and never rounded up,
      and every refusal maps to a structured code."""
    rng = random.Random(5)
    n_ok, codes = 0, {}
    for _ in range(20_000):
        bal = 10 ** rng.uniform(1, 6)
        px = rng.uniform(5_000, 150_000)
        dist = px * 10 ** rng.uniform(-4, -1.3)
        stop = px - rng.choice((1, -1)) * dist
        min_lot = rng.choice((0.01, 0.1, 0.001))
        a = Account(balance=bal, leverage=rng.choice((50, 100, 200, 400, 2000)), contract_size=rng.choice((1.0, 0.01, 0.1)),
                    min_lot=min_lot, lot_step=rng.choice([x for x in (0.1, 0.01, 0.001) if x <= min_lot]), max_lot=rng.choice((0.5, 20, 100)),
                    spread=rng.uniform(0, 40), commission_per_lot=rng.choice((0, 0, 7.0)),
                    risk_pct=rng.choice((0.005, 0.0075, 0.01)), max_effective_leverage=rng.choice((2.0, 5.0, 10.0)))
        s = lot_size(a, px, stop)
        risk = a.balance * a.risk_pct
        lpl = loss_per_lot(a, px, stop)
        assert lpl == pytest.approx((dist + a.spread) * a.contract_size + a.commission_per_lot)
        if not s.ok:
            code = sizing_code(s)
            assert code in REFUSAL_CODES and s.lot == 0.0 and s.reason
            if code == "RISK_MIN_LOT":
                assert a.min_lot * lpl > risk * (1 - 1e-6) and s.loss_at_sl == pytest.approx(a.min_lot * lpl)
            codes[code] = codes.get(code, 0) + 1
            continue
        n_ok += 1
        k = s.lot / a.lot_step
        assert s.lot * lpl <= risk * (1 + 1e-9), "loss at the stop above the risk budget"
        assert s.loss_at_sl == pytest.approx(s.lot * lpl) and s.actual_risk_pct <= a.risk_pct * (1 + 1e-9)
        assert abs(k - round(k)) < 1e-6 and a.min_lot - 1e-12 <= s.lot <= a.max_lot + 1e-12
        assert s.notional / a.balance <= a.max_effective_leverage * (1 + 1e-9)
        assert s.margin <= 0.5 * a.balance * (1 + 1e-9)
        nxt = s.lot + a.lot_step                                   # the next step up must break at least one rule
        assert (nxt * lpl > risk * (1 - 1e-9) or nxt > a.max_lot + 1e-12
                or nxt * a.contract_size * px / a.balance > a.max_effective_leverage * (1 - 1e-9))
    assert n_ok > 10_000 and codes.get("RISK_MIN_LOT", 0) > 1_000 and codes.get("RISK_LEVERAGE", 0) > 100


def test_ok_cent_account_values_in_usd_give_the_same_usd_risk():
    """VERIFIED. A cent account stored as the bridge stores it (balance in USD, contract value 0.01 USD
    per 1 USD move per lot) risks the same USD amount as the equivalent USD account, with a lot 100x larger."""
    usd = Account(balance=1000.0, contract_size=1.0, min_lot=0.01, lot_step=0.01)
    cent = Account(balance=1000.0, contract_size=0.01, min_lot=0.01, lot_step=0.01)
    a, b = lot_size(usd, 60_000.0, 59_400.0), lot_size(cent, 60_000.0, 59_400.0)
    assert a.ok and b.ok and a.lot == pytest.approx(0.01) and b.lot == pytest.approx(1.64)
    for s, acct in ((a, usd), (b, cent)):
        assert s.loss_at_sl <= 10.0 + 1e-9 and s.notional == pytest.approx(s.lot * acct.contract_size * 60_000.0)
    assert b.loss_at_sl == pytest.approx(1.64 * 606.4 * 0.01)       # distance + spread, in USD
    tiny = lot_size(cent.with_(balance=12.3456), 60_000.0, 59_400.0)   # 1234.56 USC: risk 0.12 USD, one min lot loses 0.06
    assert tiny.ok and tiny.lot == pytest.approx(0.02) and tiny.loss_at_sl <= 0.123456 + 1e-9


def test_ok_engine_refuses_when_the_minimum_lot_breaks_the_rule_with_code_and_candidate(tmp_path):
    """VERIFIED. 100 USD of paper balance at the known SELL setup: one minimum lot would lose 1.06 USD
    against a 1.00 USD budget. The engine answers WAIT with the structured code RISK_MIN_LOT and keeps the
    setup it refused; the monitor journals it as REJECTED (rejected=1), records nothing in recs and sends
    no entry zone to the user."""
    now = ts("2026-08-20 18:00")
    rec = analyze(P110.frames(pd.Timestamp(now)), Account(balance=100.0), now, P110.last_price(now))
    c = rec.candidate
    assert rec.decision == "WAIT" and rec.veto_codes == ["RISK_MIN_LOT"] and len(rec.vetoes) == 1 and rec.lot == 0.0
    assert c["side"] == "SELL" and c["lot"] == 0.0 and c["min_lot"] == 0.01 and c["refused_by"] == ["RISK_MIN_LOT"]
    assert c["risk_target_usd"] == pytest.approx(1.0) and c["min_lot_loss_usd"] == pytest.approx(0.01 * (c["stop_dist"] + 6.4))
    assert c["min_lot_loss_usd"] > c["risk_target_usd"] and 0 < c["lot_needed"] < 0.01 and c["min_lot_risk_pct"] > 0.01
    assert c["sl"] > c["px"] > c["tps"][0] > c["tps"][1] > c["tps"][2] and c["hypothetical"] is True
    mon, led, _ = mk(tmp_path, acct=Account(paper_balance=100.0))
    run(mon, end="2026-08-20 18:00")
    last = cycles(led)[-1]
    setup, extra = json.loads(last["setup"]), json.loads(last["extra"])
    assert last["outcome"] == REJECTED and last["decision"] == "WAIT" and last["rejected"] == 1 and last["rec_id"] is None
    assert extra["veto_codes"] == ["RISK_MIN_LOT"] and setup["refused_by"] == ["RISK_MIN_LOT"] and setup["lot"] == 0.0
    assert setup["side"] == "SELL" and len(setup["tps"]) == 3 and setup["min_lot_loss_usd"] > setup["risk_target_usd"]
    assert led.stats()["total"] == 0 and not any("منطقة الدخول" in x for x in texts(tmp_path))
    assert led.verify_chain()["ok"]


@pytest.mark.parametrize("acct, code, lot", [
    (Account(balance=1000.0, max_effective_leverage=0.5), None, 0.04),      # capped: 0.5 x 1000 / 10,472 -> 0.04
    (Account(balance=1000.0, max_effective_leverage=0.05), "RISK_LEVERAGE", 0.0),
    (Account(balance=1000.0, leverage=1), "RISK_MARGIN", 0.0),             # margin 942 USD > 50 % of the balance
])
def test_ok_effective_leverage_and_margin_limits_reach_the_engine_as_codes(acct, code, lot):
    """VERIFIED. The effective-leverage cap lowers the lot (never raises it); when even the minimum lot
    breaks the cap, or the margin would exceed half the balance, the engine refuses with its own code."""
    now = ts("2026-08-20 18:00")
    rec = analyze(P110.frames(pd.Timestamp(now)), acct, now, P110.last_price(now))
    if code is None:
        px = (rec.entry_lo + rec.entry_hi) / 2
        assert rec.decision == "SELL" and rec.lot == pytest.approx(lot) and rec.veto_codes == []
        assert rec.lot * px / acct.balance <= acct.max_effective_leverage and rec.loss_usd < 0.01 * acct.balance
    else:
        assert rec.decision == "WAIT" and rec.veto_codes == [code] and rec.candidate["lot"] == 0.0
        assert rec.candidate["refused_by"] == [code] and rec.candidate["side"] == "SELL"


@pytest.mark.parametrize("losses, day, word", [
    ([("2026-08-20 10:00", -1.0), ("2026-08-20 11:00", -1.0), ("2026-08-20 12:00", -1.0)], "2026-08-20", "خسائر متتالية"),
    ([("2026-08-20 10:00", -31.0)], "2026-08-20", "الخسارة اليومية"),
    ([("2026-08-17 10:00", -60.0), ("2026-08-18 10:00", -45.0)], "2026-08-20", "التراجع من القمة"),
])
def test_ok_loss_guards_block_issuance_in_the_live_path_and_survive_a_restart(tmp_path, losses, day, word):
    """VERIFIED. Three consecutive losses, a 3 % daily loss, or a 10 % drawdown: the valid SELL setup at
    18:00 is NOT issued. The cycle is journaled REJECTED with code RISK_GUARD and the setup that was
    refused. Restarting the program (new Ledger + PaperAccount + Monitor on the same file) keeps the halt."""
    acct = Account()
    led = Ledger(tmp_path / "ledger.db")
    PaperAccount(led, acct, now=ts("2026-08-17 00:00"))
    for i, (when, pnl) in enumerate(losses):
        closed_trade(led, f"l{i}", ts(when), pnl)
    n = len(losses)
    mon, led, paper = mk(tmp_path, acct=acct, ledger=led, start="2026-08-20 17:00")
    assert not paper.new_epoch and paper.halted(ts(f"{day} 17:59"))[0] and word in paper.halted(ts(f"{day} 17:59"))[1]
    run(mon, end="2026-08-20 18:00")
    last = cycles(led)[-1]
    assert last["outcome"] == REJECTED and last["rejected"] == 1 and last["rec_id"] is None
    assert json.loads(last["extra"])["veto_codes"] == ["RISK_GUARD"] and word in last["vetoes"]
    setup = json.loads(last["setup"])
    assert setup["side"] == "SELL" and setup["refused_by"] == ["RISK_GUARD"] and setup["lot"] > 0     # a lot existed; the guard refused
    assert led.stats()["total"] == n and not any("منطقة الدخول" in x for x in texts(tmp_path))
    led.db.close()
    mon2, led2, paper2 = mk(tmp_path, acct=acct, start="2026-08-20 18:10")                            # restart
    assert not paper2.new_epoch and paper2.halted(ts("2026-08-20 18:10"))[0]
    run(mon2, start="2026-08-20 18:15", end="2026-08-20 18:30")
    assert led2.stats()["total"] == n and cycles(led2)[-1]["outcome"] == REJECTED
    assert led2.verify_chain()["ok"]


def test_ok_consecutive_loss_halt_needs_a_journaled_ack_and_daily_halt_lifts_next_day(tmp_path):
    """VERIFIED. The 3-loss halt is lifted only by an explicit, journaled acknowledgement; the daily-loss
    halt lifts on the next UTC day; the drawdown halt is not lifted by an acknowledgement."""
    led = Ledger(tmp_path / "ledger.db")
    acct = Account()
    paper = PaperAccount(led, acct, now=ts("2026-08-20 00:00"))
    for i in range(3):
        closed_trade(led, f"l{i}", ts("2026-08-20 10:00") + timedelta(hours=i), -1.0)
    paper.restore()
    assert paper.halted(ts("2026-08-21 09:00"))[0], "a consecutive-loss halt must not expire by itself"
    assert paper.ack_halt(ts("2026-08-21 09:00"), "reviewed") is True and not paper.halted(ts("2026-08-21 09:01"))[0]
    assert len(rows(led, "outcome='RISK_HALT_ACK'")) == 1
    g = RiskGuard(Account(balance=1000.0))
    g.record(-31.0, "2026-08-20")
    assert not g.allowed("2026-08-20")[0] and g.allowed("2026-08-21")[0]
    led2 = Ledger()
    p2 = PaperAccount(led2, acct, now=ts("2026-08-17 00:00"))
    closed_trade(led2, "a", ts("2026-08-17 10:00"), -60.0)
    closed_trade(led2, "b", ts("2026-08-18 10:00"), -45.0)
    p2.restore()
    assert p2.halted(ts("2026-08-25 10:00"))[0] and p2.ack_halt(ts("2026-08-25 10:00")) is False


def test_ok_no_martingale_the_lot_never_grows_after_a_loss(tmp_path):
    """VERIFIED. The lot is a function of the CURRENT paper equity and the fixed risk percentage:
    for the identical setup it never increases as equity falls, and the planned loss stays <= 1 % of
    the reduced equity. There is no code path that raises risk_pct or the lot after a loss."""
    now = ts("2026-08-20 18:00")
    fr = P110.frames(pd.Timestamp(now))
    led = Ledger()
    acct = Account(max_consecutive_losses=99, max_drawdown_pct=0.99, daily_loss_limit_pct=0.99)
    paper = PaperAccount(led, acct, now=ts("2026-08-01 00:00"))
    seen = []
    for i in range(6):
        sz = paper.sizing_account()
        rec = analyze(fr, sz, now, P110.last_price(now), guard=paper.guard)
        assert sz.risk_pct == 0.01 and sz.balance == pytest.approx(paper.equity)
        if rec.decision == "SELL":
            assert rec.loss_usd <= 0.01 * paper.equity + 1e-9
        seen.append((paper.equity, rec.lot if rec.decision == "SELL" else 0.0))
        closed_trade(led, f"l{i}", ts("2026-08-02 10:00") + timedelta(days=i), -60.0)
        paper.restore()
    equities, lots = [e for e, _ in seen], [x for _, x in seen]
    assert equities == sorted(equities, reverse=True) and lots == sorted(lots, reverse=True) and lots[0] > lots[-1]
    assert equities[-1] == pytest.approx(700.0)


# =========================================================================== 1b. RISK RULES (defects)

# DEFECT [major] — FAILS until fixed
def test_DEFECT_realised_loss_at_the_stop_exceeds_the_one_percent_rule():
    """DEFECT (major). engine.analyze sizes the lot from the MIDDLE of the entry zone
    (lot_size(acct, px, stop)) but publishes an entry zone px +/- 0.25 ATR, and ledger.update fills at the
    WORST edge of that zone. The loss at the stop is therefore (stop distance + 0.25 ATR + spread) x lot,
    not the (stop distance + spread) x lot that was sized and printed.

    Measured on the known SELL setup (paper balance 1000 USD, risk 1 % = 10.00 USD): lot 0.09, printed
    "potential loss at the stop" 9.56 USD, loss booked by the ledger when price trades through the zone
    and then the stop: 10.44 USD = 1.044 % of the balance (R = -1.09). In scripts/simulate.py (40 synthetic
    days, seed 7) the three losing trades lost 1.134 %, 0.970 % and 1.060 % of the equity at issuance.
    Upper bound: +19 % over the budget (stop distance 1.3 ATR, edge 0.25 ATR).
    Standing rule: risk 0.5-1 % per trade INCLUDING spread."""
    now = ts("2026-08-20 18:00")
    acct = Account(balance=1000.0)
    rec = analyze(P110.frames(pd.Timestamp(now)), acct, now, P110.last_price(now))
    assert rec.decision == "SELL" and rec.loss_usd <= acct.balance * acct.risk_pct     # the PLANNED loss respects the rule
    led = Ledger()
    led.add(rec)
    led.update(rec.entry_hi, rec.entry_lo, now + M(5))        # price trades through the whole advertised entry zone
    led.update(rec.sl + 1.0, rec.entry_lo, now + M(10))       # then the stop is hit
    row = led.db.execute("select status, pnl, r_mult from recs").fetchone()
    assert row["status"] == "CLOSED_SL"
    budget = acct.balance * acct.risk_pct
    assert -row["pnl"] <= budget + 1e-6, (
        f"loss booked at the stop {-row['pnl']:.2f} USD = {-row['pnl'] / acct.balance:.3%} of the balance; "
        f"budget {budget:.2f} USD (1 %); message said {rec.loss_usd:.2f} USD; R = {row['r_mult']:.2f}")
    assert -row["pnl"] <= rec.loss_usd + 1e-6, "the loss printed in the recommendation must be the worst case inside its own entry zone"


# DEFECT [major] — FAILS until fixed
@pytest.mark.parametrize("risk_pct", [0.02, 0.05, 1.0])
def test_DEFECT_risk_per_trade_is_not_bounded_to_one_percent(risk_pct):
    """DEFECT (major). Nothing bounds the risk percentage: Account.risk_pct (config/account.json), the
    risk_pct argument of Monitor/analyze and `simulate.py --risk` are used as given. risk_pct = 1.0 (a
    natural way to write "1 %" in a field called risk_pct) sizes for 100 % of the balance: with a 1000 USD
    balance and a 500 USD stop the lot loses 81 USD (8.1 %) after the leverage cap. load_account does not
    validate the value either. Standing rule: 0.5-1 % per trade, no exceptions."""
    acct = Account(balance=1000.0, risk_pct=risk_pct)
    s = lot_size(acct, 60_000.0, 59_500.0)
    assert (not s.ok) or s.actual_risk_pct <= 0.01 + 1e-9, (
        f"risk_pct={risk_pct:g} accepted: lot {s.lot:g} loses {s.loss_at_sl:.2f} USD = {s.actual_risk_pct:.2%} of the balance")


# DEFECT [major] — FAILS until fixed
def test_DEFECT_account_mode_sizes_on_a_non_usd_balance_as_if_it_were_usd(tmp_path, monkeypatch):
    """DEFECT (major). scripts/run.py build_source('mt5') calls MT5Bridge.sync_account_config for ANY
    account currency. For a currency outside CCY_TO_USD (USD, USC) the raw balance number is written to
    config/account.json and returned as if it were USD (verified=False, one console warning, the run goes
    on). With --no-paper the lot is then sized on that number.

    Measured with the builders' fake terminal and an AED account (3.6725 AED per USD): balance 1234.56 AED
    = 336.16 USD is used as 1234.56 USD, so every lot is 3.67x too large (3.67 % risk instead of 1 %); a JPY
    account would be about 150x. scripts/exness_verify.py refuses to write the config for such an account
    ("لم يُكتب الإعداد"); the runner writes it. Correct: fail closed (refuse to start in account mode, or
    never return a balance that is not in USD)."""
    tv = pytest.importorskip("test_exness_verify")               # the builders' MetaTrader 5 simulator (tests/)
    for k in ("MT5_LOGIN", "MT5_INVESTOR_PASSWORD", "MT5_SERVER", "MT5_TERMINAL_PATH", "BTCPRO_ALLOW_TRADING_SESSION",
              "MT5_SERVER_UTC_OFFSET_HOURS"):
        monkeypatch.delenv(k, raising=False)
    aed_per_usd = 3.6725

    class AEDTerminal(tv.FakeTerminal):
        def _to_account(self, usd):
            return usd * aed_per_usd

    term = AEDTerminal(currency="AED", symbols=[tv.sym("BTCUSDm", spread=640)])
    cfg = tmp_path / "config" / "account.json"
    cfg.parent.mkdir()
    save_account(Account(), cfg)
    said = []
    try:
        prov, acct, gate, bridge = runner.build_source("mt5", said.append, config_path=cfg, mt5_module=term, ref=tv.Ref(term),
                                                       clock=term.clock, sleep=term.sleep, csv_path=tmp_path / "pd.csv")
    except RuntimeError:
        return                                                    # refusing to start is a correct fix
    real_usd = term.acct.balance / aed_per_usd                    # the simulator's balance, not a real one
    sized_on = PaperAccount(Ledger(), acct, mode="account", now=T0).sizing_account().balance
    assert sized_on <= real_usd * 1.01, (
        f"account mode sizes on {sized_on:,.2f} 'USD' while the account holds {term.acct.balance:,.2f} AED = {real_usd:,.2f} USD "
        f"({sized_on / real_usd:.2f}x too large); verified={acct.verified}")


# =========================================================================== 2. LOOK-AHEAD IN THE LIVE PATH (verified)

def test_ok_frames_hold_closed_bars_only_and_ignore_everything_not_yet_closed():
    """VERIFIED. build_frames (Synthetic/CSV providers): at any instant, aligned or not, the last bar of
    every timeframe has ended, and poisoning every 5m bar that has not closed yet changes nothing in any
    frame - so no forming 5m bar and no unfinished 15m/1h/4h/1D bar can reach the engine."""
    base = P110.base
    for stamp in ("2026-08-20 18:00:00", "2026-08-20 18:00:37", "2026-08-20 18:14:59", "2026-08-20 19:59:59",
                  "2026-08-21 00:00:01", "2026-08-21 03:59:59", "2026-08-21 04:00:00"):
        now = pd.Timestamp(stamp, tz="UTC")
        fr = P110.frames(now)
        for k, mins in TF_MIN.items():
            assert fr[k].index[-1] + pd.Timedelta(minutes=mins) <= now, (stamp, k)
            assert fr[k].index[-1] + 2 * pd.Timedelta(minutes=mins) > now, (stamp, k)       # and the newest closed bar is there
        poisoned = base.copy()
        future = poisoned.index + pd.Timedelta(minutes=5) > now
        poisoned.loc[future, ["open", "high", "low", "close"]] *= 1.5
        poisoned.loc[future, "volume"] *= 50.0
        fr2 = build_frames(poisoned, now)
        for k in fr:
            pd.testing.assert_frame_equal(fr[k], fr2[k], check_freq=False)


def test_ok_engine_decision_is_unchanged_when_the_future_is_removed():
    """VERIFIED. analyze() on frames built from data truncated at `now` equals analyze() on the full feed,
    at the issuing instant and at an unaligned instant."""
    for stamp in ("2026-08-20 18:00:00", "2026-08-20 18:07:21", "2026-08-20 18:30:00"):
        now = pd.Timestamp(stamp, tz="UTC")
        cut = P110.base[P110.base.index <= now]
        # INPUT CHANGED BY THE FIX (assertions untouched): the live price was the dummy 1.0. The fix required by
        # test_DEFECT_engine_ignores_the_live_price_when_it_builds_the_levels makes the engine refuse a live price
        # beyond the stop or the first target, and 1.0 is far beyond TP3 of this SELL. The price passed now is the
        # newest price known at `now` (close of the last closed 5m bar), the same for both calls, no future data.
        live = P110.last_price(now.to_pydatetime())
        a = analyze(build_frames(cut, now), Account(balance=1000.0), now.to_pydatetime(), live, rec_id="x")
        b = analyze(P110.frames(now), Account(balance=1000.0), now.to_pydatetime(), live, rec_id="x")
        assert a.to_dict() == b.to_dict()
    assert b.decision == "SELL"


@pytest.mark.parametrize("skew", [-40.0, -3.0, 0.0, 3.0, 40.0])
def test_ok_binance_frames_follow_the_exchange_clock_when_the_skew_is_known(skew):
    """VERIFIED. With the exchange clock measured (/time reachable), no frame of BinancePublicProvider
    contains a bar still forming on the exchange, whatever the device clock says, at instants just before
    and just after a 5m / 15m / 1h boundary."""
    hour = 1_800_000_000 - 1_800_000_000 % 3600
    for off in (-1.0, 0.5, 1.9, 2.5, 37.0, 299.0, 301.0, 899.5, 902.5):
        clk = DeviceClock(hour + 3600 + off - skew)               # exchange time = boundary + off
        p = BinancePublicProvider(session=FakeExchange(clk, skew=skew), clock=clk)
        fr = p.frames(pd.Timestamp(clk.t, unit="s", tz="UTC"))
        ex_now = pd.Timestamp(clk.t + skew, unit="s", tz="UTC")
        for k, mins in p.MIN.items():
            assert fr[k].index[-1] + pd.Timedelta(minutes=mins) <= ex_now, (skew, off, k)


# =========================================================================== 2b. LOOK-AHEAD (defects)

# DEFECT [major] — FAILS until fixed
def test_DEFECT_followup_counts_the_5m_bar_that_was_already_forming_at_issuance(tmp_path):
    """DEFECT (major). Monitor.step feeds ledger.update with the whole high/low of every 5m bar newer than
    the last processed one. The first bar it feeds after issuing a recommendation is the bar that OPENED
    BEFORE the recommendation existed, so price action that happened before issuance can enter, stop or
    hit a target. The ledger stamps the event with that bar's open time.

    Measured on the live timing (the runner wakes every 60 s, never exactly on a boundary; here 37 s
    after it): recommendation issued at 18:00:37, ENTRY event stamped 18:00:00 - an entry 37 seconds BEFORE
    the recommendation was issued. The first analysis after a (re)start runs at once, wherever the clock is
    inside the bar, so up to 5 minutes of pre-issuance prices can be counted. Correct: follow a
    recommendation only on bars that opened at or after its issuance (or on finer data for the rest of the
    forming bar), and never stamp an event earlier than the ISSUED event."""
    mon, led, _ = mk(tmp_path)
    for stamp in ("2026-08-20 17:45:37", "2026-08-20 18:00:37", "2026-08-20 18:05:37", "2026-08-20 18:10:37"):
        mon.step(ts(stamp))
    ev = events(led)
    issued = {e["rec_id"]: datetime.fromisoformat(e["ts"]) for e in ev if e["type"] == "ISSUED"}
    assert list(issued.values()) == [ts("2026-08-20 18:00:37")]
    early = [(e["type"], e["ts"]) for e in ev if e["type"] != "ISSUED" and datetime.fromisoformat(e["ts"]) < issued[e["rec_id"]]]
    assert not early, f"lifecycle events dated before the recommendation was issued at 18:00:37: {early}"


# DEFECT [minor] — FAILS until fixed
@pytest.mark.parametrize("where", ["beyond_stop", "beyond_tp3"])
def test_DEFECT_engine_ignores_the_live_price_when_it_builds_the_levels(where):
    """DEFECT (minor). engine.analyze builds the entry zone, stop and targets from the close of the last
    CLOSED 15m bar and uses the live price only as a label in the message. Nothing checks that the live
    price is still inside (or even near) the zone, or that the stop has not already been broken.

    Measured: with the live price 50 USD ABOVE the stop of the SELL setup, and with the live price already
    beyond TP3, the engine still issues SELL with the same zone. In the live monitor the two differ whenever
    analysis is not run right at a 15m close: trigger-driven analyses ("abnormal volatility" fires exactly
    when price has run away), the first analysis after a restart, and data up to 30 minutes old (the
    staleness veto only starts after two missed bars). The paper ledger then cancels or expires such a
    recommendation, so the cost is a misleading message, a used cooldown and up to an hour in which the
    dead recommendation blocks new ones (SUPPRESSED_OPEN). Correct: WAIT with a veto code when the live
    price is beyond the stop or the first target (or outside a tolerance around the entry zone)."""
    now = ts("2026-08-20 18:00")
    fr = P110.frames(pd.Timestamp(now))
    base = analyze(fr, Account(balance=1000.0), now, P110.last_price(now))
    assert base.decision == "SELL"
    live = base.sl + 50.0 if where == "beyond_stop" else base.tps[2] - 10.0
    rec = analyze(fr, Account(balance=1000.0), now, live)
    assert rec.decision == "WAIT", (
        f"SELL issued with live price {live:,.2f} while the zone is {rec.entry_lo:,.2f}-{rec.entry_hi:,.2f}, "
        f"stop {rec.sl:,.2f}, TP3 {rec.tps[2] if rec.tps else float('nan'):,.2f}")


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_binance_forming_bar_is_used_when_the_clock_skew_is_unknown():
    """DEFECT (minor, needs two faults at once). BinancePublicProvider decides "closed" from the DEVICE
    clock plus a measured skew. When /time cannot be read the skew silently becomes 0 (fail-open), so a
    device clock that runs ahead makes the bar still forming on the exchange look closed.

    Measured: device 40 s ahead, /time failing, device time 08:05:10 (exchange 08:04:30): the 08:00 5m bar,
    with 30 s still to run, is returned as the last closed bar and would feed both the follow-up and the
    engine. Correct: without a measured skew do not trust the device clock - e.g. always drop the last
    kline of the reply (the exchange itself marks it as the forming one), or refuse the data."""
    base = 1_800_000_000 - 1_800_000_000 % 300
    clk = DeviceClock(base + 310.0)
    p = BinancePublicProvider(session=FakeExchange(clk, skew=-40.0, time_ok=False), clock=clk)
    fr = p.frames(pd.Timestamp(clk.t, unit="s", tz="UTC"))
    ex_now = pd.Timestamp(clk.t - 40.0, unit="s", tz="UTC")
    assert p.skew_s is None                                        # the skew really is unknown
    end = fr["5m"].index[-1] + pd.Timedelta(minutes=5)
    assert end <= ex_now, f"5m bar ending {end} is treated as closed while the exchange clock reads {ex_now}"


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_mt5_frames_trust_the_device_clock_with_no_margin():
    """DEFECT (minor). MT5Provider.frames filters "closed" with the device clock and no safety margin
    (the Binance provider has a 2 s margin and a skew measurement; this one has neither), while
    calibrate_clock accepts a device clock up to 5 s ahead of the tick time as "verified".

    Measured: server time 17:59:58, device clock 3 s fast: the 17:55 5m bar, the 17:45 15m bar and the 17:00
    1h bar - all still forming - are returned as closed. The follow-up then reads an incomplete high/low
    and never re-reads that bar. copy_rates_from_pos(…, 0, n) always ends with the forming bar, so dropping
    the last row is a clock-free rule."""
    server_now = pd.Timestamp("2026-08-20 17:59:58", tz="UTC")

    class Bridge:
        def rates(self, tf, n=500):
            src = P110.base[P110.base.index <= server_now]         # like MT5: the bar still forming is the last row
            rule = {"5m": None, "15m": "15min", "1h": "1h", "4h": "4h", "1D": "1D"}[tf]
            return (src if rule is None else resample(src, rule)).tail(n)

    fr = MT5Provider(Bridge()).frames(server_now + pd.Timedelta(seconds=3))
    forming = [k for k in ("5m", "15m", "1h") if fr[k].index[-1] + pd.Timedelta(minutes=TF_MIN[k]) > server_now]
    assert not forming, f"frames that end with a bar still forming on the server: {forming}"


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_no_staleness_check_on_the_4h_frame():
    """DEFECT (minor). engine.analyze checks age and length for the 15m and 1h frames only. The 4h frame
    decides the trade direction and the exhaustion veto, yet it may be arbitrarily old (or shorter than the
    EMA-50 it feeds; an empty 4h frame raises IndexError and no decision row is journaled).

    Measured: with the 4h data ending 26 hours before `now` (six 4h bars missing) the engine issues SELL
    with no veto. Correct: DATA_STALE / DATA_INSUFFICIENT for every frame the decision uses."""
    now = ts("2026-08-20 18:00")
    fr = dict(P110.frames(pd.Timestamp(now)))
    fr["4h"] = fr["4h"].iloc[:-6]
    assert fr["4h"].index[-1] + pd.Timedelta(hours=4) == pd.Timestamp("2026-08-19 16:00", tz="UTC")
    rec = analyze(fr, Account(balance=1000.0), now, P110.last_price(now))
    assert rec.decision == "WAIT" and "DATA_STALE" in rec.veto_codes, (
        f"decision {rec.decision} with 4h data that ended 26 h ago; codes {rec.veto_codes}")


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_synthetic_last_price_is_the_close_of_the_bar_still_forming():
    """DEFECT (minor, simulation and CSV replay only). SyntheticProvider.last_price / CSVProvider.last_price
    return the close of the 5m bar that OPENS at `now` - a price up to five minutes in the future. It is the
    price printed in every simulated recommendation and journal row, and the price at which the assistant's
    "cancel" closes an active trade in a simulation. It does not move the entry/stop/target accounting."""
    now = ts("2026-08-20 18:00")
    last_closed = float(P110.frames(pd.Timestamp(now))["5m"]["close"].iloc[-1])
    forming_close = float(P110.base.loc[pd.Timestamp(now), "close"])
    assert forming_close != last_closed
    assert P110.last_price(now) == pytest.approx(last_closed), (
        f"last_price(18:00) = {P110.last_price(now):,.2f} is the close of the 18:00-18:05 bar ({forming_close:,.2f}); "
        f"the newest price known at 18:00 is {last_closed:,.2f}")


# =========================================================================== 3. PAPER LEDGER (verified)

def test_ok_ledger_arithmetic_spread_once_usd_and_r():
    """VERIFIED. Net P&L = price move x USD-per-point - cost, the cost (spread + commission) deducted
    exactly once on a win and on a loss; R = P&L / planned loss; fills at the WORST edge of the zone;
    the stop wins over a target inside one bar after entry; TP1/TP2 are events, not closes; a trade that
    reached TP1 and then its stop is a FULL loss (no partial close is assumed)."""
    led = Ledger()
    led.add(buy("w"))
    assert [e["type"] for e in led.update(101.5, 100.5, T0 + M(5))] == ["ENTRY"]
    assert [e["type"] for e in led.update(106.0, 100.5, T0 + M(10))] == ["TP1"]
    assert [e["type"] for e in led.update(111.0, 104.0, T0 + M(15))] == ["TP2"]
    mid = led.db.execute("select status, pnl, exit_price, closed_ts, entry_price from recs").fetchone()
    assert tuple(mid) == ("TP2", None, None, None, 101.0)                       # worst edge for a BUY; nothing booked yet
    assert [e["type"] for e in led.update(115.5, 109.0, T0 + M(20))] == ["CLOSED_TP3"]
    w = led.db.execute("select pnl, r_mult, exit_price from recs").fetchone()
    assert w["pnl"] == pytest.approx((115.0 - 101.0) * 10.0 - 6.4) and w["r_mult"] == pytest.approx(w["pnl"] / 56.4)
    led.add(sell("l", when=T0 + M(30)))
    led.update(100.5, 98.5, T0 + M(35))
    assert led.db.execute("select entry_price from recs where id='l'").fetchone()[0] == 99.0     # worst edge for a SELL
    assert [e["type"] for e in led.update(100.0, 94.5, T0 + M(40))] == ["TP1"]
    out = led.update(106.0, 84.0, T0 + M(45))                                    # stop AND every target in one bar
    assert [e["type"] for e in out] == ["CLOSED_SL"]
    lo = led.db.execute("select pnl, r_mult from recs where id='l'").fetchone()
    assert lo["pnl"] == pytest.approx(-(105.0 - 99.0) * 10.0 - 6.4) and lo["r_mult"] < -1.0
    s = led.stats()
    assert s["closed"] == 2 and s["wins"] == 1 and s["net_pnl"] == pytest.approx(w["pnl"] + lo["pnl"])
    assert led.verify_chain()["ok"]


def test_ok_expiry_cancel_and_finality_rules():
    """VERIFIED. A pending recommendation expires after valid_until and is cancelled when the stop breaks
    without the zone being touched; both stay in the table with no P&L. A user cancel works only before
    entry; an active trade can only be CLOSED at a price, with its result booked. A final row is final."""
    led = Ledger()
    led.record_decision(T0, decision="WAIT", outcome=WAIT)
    led.add(buy("e"))
    assert led.update(110.0, 108.0, T0 + M(55)) == []
    assert [e["type"] for e in led.update(110.0, 108.0, T0 + M(65))] == ["EXPIRED"]
    assert led.update(100.0, 99.5, T0 + M(70)) == []                              # nothing after expiry
    led.add(buy("c", when=T0 + M(100)))
    assert [e["type"] for e in led.update(98.0, 94.0, T0 + M(105))] == ["CANCELLED"]     # never traded inside 99-101
    led.add(buy("u", when=T0 + M(200)))
    led.cancel("u", T0 + M(201))
    led.add(buy("a", when=T0 + M(300)))
    led.update(100.5, 99.5, T0 + M(305))
    with pytest.raises(Exception, match="لا تُلغى إلا توصية لم تتفعّل"):
        led.cancel("a", T0 + M(306))
    ev = led.close_manual("a", 98.0, T0 + M(310))
    got = {r["id"]: dict(r) for r in led.db.execute("select id, status, pnl, entry_price from recs")}
    assert [got[k]["status"] for k in "ecua"] == ["EXPIRED", "CANCELLED", "CANCELLED", "CLOSED_MANUAL"]
    assert all(got[k]["pnl"] is None and got[k]["entry_price"] is None for k in "ecu")
    assert ev["type"] == "CLOSED_MANUAL" and got["a"]["pnl"] == pytest.approx((98.0 - 100.5) * 10.0 - 6.4)
    for sql in ("update recs set status='PENDING' where id='a'", "update recs set pnl=5 where id='a'",
                "update recs set sl=1 where id='e'", "delete from recs where id='a'", "delete from events",
                "update decisions set outcome='x'", "update events set pnl=1"):
        with pytest.raises(sqlite3.IntegrityError):
            led.db.execute(sql)
        led.db.rollback()
    assert led.stats()["total"] == 4 and led.verify_chain()["ok"]


def test_ok_every_engine_run_is_journaled_with_codes_inside_the_hash_chain(tmp_path):
    """VERIFIED. One decisions row per engine run (issued, wait, refused, suppressed), each with one
    structured code per Arabic reason; a refusal carries the setup that was refused; an issued row points
    at an existing recommendation. The codes live in the hashed `extra` column: changing one behind the
    triggers is detected by verify_chain, and with the triggers in place it cannot be changed at all."""
    mon, led, _ = mk(tmp_path, acct=Account(paper_balance=100.0))
    run(mon, start="2026-08-20 17:30", end="2026-08-20 19:30", step=5)
    (tmp_path / "b").mkdir()
    mon2, led2, _ = mk(tmp_path / "b")
    run(mon2, start="2026-08-20 17:30", end="2026-08-20 19:30", step=5)
    seen = set()
    for m, L in ((mon, led), (mon2, led2)):
        cyc = cycles(L)
        assert len(cyc) == m.analyses > 10
        ids = {r["id"] for r in L.db.execute("select id from recs")}
        for c in cyc:
            codes, why = json.loads(c["extra"])["veto_codes"], json.loads(c["vetoes"])
            seen.add(c["outcome"])
            assert len(codes) == len(why) and set(codes) <= VETO_CODES and c["price"] > 0 and len(c["hash"]) == 64
            if c["outcome"] == ISSUED:
                assert c["rec_id"] in ids and c["decision"] in ("BUY", "SELL") and codes == [] and c["rejected"] == 0
            elif c["outcome"] == REJECTED:
                s = json.loads(c["setup"])
                assert c["rejected"] == 1 and c["decision"] == "WAIT" and c["rec_id"] is None
                assert set(codes) <= REFUSAL_CODES and s["refused_by"] == list(dict.fromkeys(codes)) and s["side"] in ("BUY", "SELL")
            elif c["outcome"] == WAIT:
                assert c["rejected"] == 0 and c["setup"] is None and codes and set(codes) & NO_SETUP_CODES
            else:
                assert c["outcome"] == SUPPRESSED_OPEN and c["rec_id"] is None and json.loads(c["setup"])["side"] in ("BUY", "SELL")
        assert L.verify_chain()["ok"]
    assert seen == {ISSUED, REJECTED, WAIT, SUPPRESSED_OPEN}
    seq = [c["seq"] for c in cycles(led) if c["outcome"] == REJECTED][0]
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        led.db.execute("update decisions set extra=replace(extra, 'RISK_MIN_LOT', 'LOW_CONFLUENCE') where seq=?", (seq,))
    led.db.rollback()
    anchor = led.chain_head()["anchor"]
    led.db.close()
    raw = sqlite3.connect(str(tmp_path / "ledger.db"))                          # tampering from outside the program
    raw.execute("drop trigger decisions_no_update")
    raw.execute("update decisions set extra=replace(extra, 'RISK_MIN_LOT', 'LOW_CONFLUENCE') where seq=?", (seq,))
    raw.commit()
    raw.close()
    v = Ledger(tmp_path / "ledger.db").verify_chain(anchor)
    assert not v["ok"] and any(f"seq={seq}" in e for e in v["errors"])


# =========================================================================== 3b. PAPER LEDGER (defects)

# DEFECT [major] — FAILS until fixed
@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_DEFECT_entry_and_stop_inside_one_bar_is_booked_as_cancelled_not_as_a_loss(side):
    """DEFECT (major). Ledger.update, PENDING branch: the stop is tested BEFORE the entry, with no check
    that the same bar also traded inside the entry zone. A bar that trades in the zone and through the
    stop is booked CANCELLED ("stop broken before entry"): no entry, no P&L.

    The entry zone is centred on the price at issuance, so the first bar after issuance practically always
    opens INSIDE the zone (7 of 7 entries in two 40-day simulations were filled in the first bar). A fast
    move through the stop in that bar is therefore a certain entry followed by a certain stop - the
    fastest full losses are the ones that vanish from the record. The same ledger credits a TARGET hit in
    the entry bar (see the next test), so the ambiguity is resolved in favour of the results both ways.
    Correct under the stated convention ("worst first"): entry, then stop, booked as a loss.
    Standing rule: losing trades are never removed from the record."""
    led = Ledger()
    if side == "BUY":
        led.add(buy("x"))
        ev = led.update(100.5, 94.0, T0 + M(5))       # trades inside the zone 99-101 and through the stop 95
    else:
        led.add(sell("x"))
        ev = led.update(106.0, 99.5, T0 + M(5))       # trades inside the zone 99-101 and through the stop 105
    row = led.db.execute("select status, entry_price, pnl from recs").fetchone()
    assert row["status"] == "CLOSED_SL" and row["pnl"] is not None and row["pnl"] < 0, (
        f"booked as {row['status']} with P&L {row['pnl']} (events {[e['type'] for e in ev]}); "
        "the bar traded inside the entry zone and through the stop: a full loss")


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_targets_are_credited_in_the_entry_bar_from_the_whole_bar_range():
    """DEFECT (minor). In the bar that activates a recommendation the ledger tests the targets against the
    WHOLE bar range, including the part of the bar that came before the entry. One bar with a high at 116
    and a low at 100 (a fall from above TP3 into the BUY zone) is booked ENTRY + TP1 + TP2 + CLOSED_TP3,
    a +2.37 R win, although the high can only have come before the fill. With the previous test this is an
    asymmetry: unfavourable ambiguity -> no trade, favourable ambiguity -> full win.
    Correct (conservative): in the entry bar only the stop can be hit."""
    led = Ledger()
    led.add(buy("x"))
    ev = led.update(116.0, 100.0, T0 + M(5))
    row = led.db.execute("select status, pnl, r_mult from recs").fetchone()
    assert [e["type"] for e in ev] == ["ENTRY"] and row["status"] == "ACTIVE", (
        f"entry bar booked {[e['type'] for e in ev]} -> {row['status']}, P&L {row['pnl']}, R {row['r_mult']}")


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_a_gap_through_the_stop_is_filled_at_the_stop_price():
    """DEFECT (minor). Ledger._close always exits at the stop price. When the whole bar lies beyond the
    stop (a gap: a data hole after an outage longer than the bar window, an exchange pause) the market
    never traded at the stop in that bar; the real exit is at best the bar's most favourable price.
    Measured: BUY entered at 100.5, stop 95, next bar 88-90: booked exit 95.00 (-61.4 USD); the best
    possible exit was 90.00 (-111.4 USD). Monitor logs DATA_GAP but keeps following the trade."""
    led = Ledger()
    led.add(buy("x"))
    led.update(100.5, 99.5, T0 + M(5))
    led.update(90.0, 88.0, T0 + M(10))
    row = led.db.execute("select status, exit_price, pnl from recs").fetchone()
    assert row["status"] == "CLOSED_SL"
    assert row["exit_price"] <= 90.0, f"exit booked at {row['exit_price']:.2f} in a bar whose high was 90.00"


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_entry_is_accepted_from_a_bar_that_lies_entirely_after_expiry():
    """DEFECT (minor). The follow-up passes the bar's OPEN time as "now" and the ledger expires with
    `now > valid_until`. A bar that opens exactly at valid_until covers only time after the validity
    ended, yet an entry in it is accepted; with live timing (valid_until = issuance + 60 min, e.g.
    19:00:37) the 19:00-19:05 bar is accepted although 4 min 23 s of it are after expiry."""
    led = Ledger()
    led.add(buy("x"))                                              # valid until T0 + 60 min
    assert led.update(110.0, 108.0, T0 + M(55)) == []
    ev = led.update(100.5, 99.5, T0 + M(60))                       # the bar [T0+60, T0+65): every tick is at or after expiry
    row = led.db.execute("select status from recs").fetchone()
    assert row["status"] == "EXPIRED", f"status {row['status']} after {[e['type'] for e in ev]} in a bar that opened at valid_until"


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_cancel_rules_printed_in_the_message_are_not_applied_by_the_followup(tmp_path):
    """DEFECT (minor). Every recommendation prints four cancel conditions; the paper follow-up applies
    two (stop broken before entry, one hour without activation). "A high-impact event is approaching" and
    "15m structure reversal (CHoCH)" are never checked, and the printed confirmation ("a 5m close in the
    trade direction inside the zone") is not required either: the ledger fills on first touch. The paper
    record is therefore not the record of the advice as written. (In scripts/run.py the monitor is built
    without any event list, so the news veto and this cancel rule cannot fire in a live run at all.)

    Measured: BUY pending since 12:00, FOMC at 13:30. At 12:40 - fifty minutes before the event, when the
    engine itself refuses any new entry - price dips into the zone and the ledger books ENTRY."""
    df = flat("2026-08-20 11:30", 30, px=103.0)
    df.loc[pd.Timestamp("2026-08-20 12:40", tz="UTC"), ["low", "close"]] = [100.5, 100.8]
    news = [{"title": "FOMC", "time": ts("2026-08-20 13:30")}]
    mon, led, _ = mk(tmp_path, prov=Bars(df), start="2026-08-20 11:55", events=news)
    mon.step(ts("2026-08-20 12:00:10"))
    r = buy("x", when=ts("2026-08-20 12:00:20"), price=103.0,
            cancel=["كسر 95.00 قبل الدخول", "اقتراب حدث اقتصادي عالي التأثير", "مرور ساعة دون تفعيل", "انعكاس بنية 15m (CHoCH)"])
    led.record_decision(r.ts, decision="BUY", outcome=ISSUED, rec_id="x", commit=False)
    led.add(r)
    run(mon, start="2026-08-20 12:05:10", end="2026-08-20 12:50:10", step=5)
    types = [e["type"] for e in events(led)]
    assert "ENTRY" not in types, f"entered 50 minutes before a high-impact event that the message lists as a cancel condition: {types}"


# =========================================================================== 4. REPORTS AND ASSISTANT (verified)

def _random_ledger(seed=11, n=40):
    """Closed trades at random times over ten days, many of them right around the UAE midnight (20:00 UTC)."""
    rng = random.Random(seed)
    led = Ledger()
    PaperAccount(led, Account(), now=ts("2026-08-09 00:00"))
    stamps = set()
    while len(stamps) < n:
        day = rng.randrange(10, 20)
        minute = rng.choice((rng.randrange(0, 1380), 1200 + rng.randrange(-12, 12) * 5))     # 1200 min = 20:00 UTC = UAE midnight
        stamps.add(ts(f"2026-08-{day:02d} 00:00") + M(minute - minute % 5))
    truth = []
    for i, closed in enumerate(sorted(stamps)):
        pnl = round(rng.uniform(1.0, 30.0), 2) * rng.choice((1, -1, -1))
        closed_trade(led, f"t{i}", closed - M(10), pnl, closed=closed)
        truth.append((closed, pnl))
    return led, truth


def test_ok_report_numbers_equal_ledger_truth_for_uae_days_and_weeks():
    """VERIFIED. Daily and weekly figures recomputed independently (UAE day = UTC+4, no library call into
    btcpro.reports for the bucketing) equal reports.period_stats and the printed text, including trades
    closed minutes before and after the UAE midnight; small samples carry the warning and every report is
    labelled virtual/experimental and "not proof of profitability"."""
    led, truth = _random_ledger()
    assert led.stats()["closed"] == len(truth) == 40

    def uae_day(t):
        return (t + timedelta(hours=4)).date()

    days = sorted({uae_day(t) for t, _ in truth})
    assert len(days) >= 9
    for d in days:
        mine = [p for t, p in truth if uae_day(t) == d]
        start = datetime(d.year, d.month, d.day, tzinfo=timezone.utc) - timedelta(hours=4)
        s = reports.period_stats(led, start, start + timedelta(days=1))
        wins, losses = sum(p > 0 for p in mine), sum(p < 0 for p in mine)
        assert (s["closed"], s["wins"], s["losses"]) == (len(mine), wins, losses), d
        assert s["net_pnl"] == pytest.approx(sum(mine)) and s["win_rate"] == pytest.approx(wins / len(mine))
        assert s["best"] == pytest.approx(max(mine)) and s["worst"] == pytest.approx(min(mine))
        text = reports.daily_report(led, start + timedelta(hours=23, minutes=59), day=d)
        assert f"الصفقات المغلقة: {len(mine)} — رابحة {wins} | خاسرة {losses}" in text and d.isoformat() in text
        assert f"صافي الربح/الخسارة: {sum(mine):+,.2f}$" in text
        assert "افتراضية/تجريبية" in text and "ليست دليل ربحية" in text and "ليست صفقات منفّذة" in text
        assert f"عينة صغيرة ({len(mine)} صفقة مغلقة)" in text
    last = days[-1]
    now = datetime(last.year, last.month, last.day, 12, 0, tzinfo=timezone.utc)
    week = [p for t, p in truth if last - timedelta(days=6) <= uae_day(t) <= last]
    w = reports.weekly_report(led, now)
    assert f"الصفقات المغلقة: {len(week)} — رابحة {sum(p > 0 for p in week)} | خاسرة {sum(p < 0 for p in week)}" in w
    assert f"صافي الربح/الخسارة: {sum(week):+,.2f}$" in w and "افتراضية/تجريبية" in w
    assert f"من {(last - timedelta(days=6)).isoformat()} إلى {last.isoformat()}" in w
    by_day = re.findall(r"• \S+ (\d{4}-\d{2}-\d{2}): (\d+) صفقة \| صافي ([+-][\d,]+\.\d\d)\$", w)
    assert sum(int(c) for _, c, _ in by_day) == len(week)
    assert sum(float(p.replace(",", "")) for _, _, p in by_day) == pytest.approx(sum(week), abs=0.01 * len(by_day))
    assert ("عينة صغيرة" in w) == (len(week) < 30)


def test_ok_assistant_today_and_week_answers_are_the_ledger_numbers(tmp_path):
    """VERIFIED. "نتائج اليوم" / "نتائج الأسبوع" answer with the report text of the same UAE calendar
    period, labelled virtual, with the paper balance line equal to start + net closed P&L of the epoch."""
    led = Ledger(tmp_path / "ledger.db")
    PaperAccount(led, Account(), now=ts("2026-08-13 00:00"))
    closed_trade(led, "a", ts("2026-08-20 19:20"), +12.0, closed=ts("2026-08-20 19:55"))     # 23:55 UAE on the 20th
    closed_trade(led, "b", ts("2026-08-20 19:40"), -7.0, closed=ts("2026-08-20 20:00"))      # 00:00 UAE on the 21st
    closed_trade(led, "c", ts("2026-08-21 03:00"), -5.0)                                     # 07:10 UAE on the 21st
    mon, led, paper = mk(tmp_path, ledger=led, start="2026-08-21 05:00")
    now = ts("2026-08-21 05:00")
    a = Assistant(mon, lambda: now)
    today, week = handle("نتائج اليوم", a), handle("أعطني نتائج الأسبوع", a)
    assert "الصفقات المغلقة: 2 — رابحة 0 | خاسرة 2" in today and "صافي الربح/الخسارة: -12.00$" in today
    assert "الصفقات المغلقة: 3 — رابحة 1 | خاسرة 2" in week and "صافي الربح/الخسارة: +0.00$" in week
    for x in (today, week):
        assert "(افتراضية)" in x and "افتراضية/تجريبية" in x and "ليست دليل ربحية" in x and "عينة صغيرة" in x
        assert "الرصيد الورقي: بداية 1,000.00$ | الآن 1,000.00$ (+0.00$)" in x and x.count(NOTICE) == 1
    assert paper.equity == pytest.approx(1000.0 + 12.0 - 7.0 - 5.0)


def test_ok_no_message_claims_profit_certainty_or_round_the_clock_operation(tmp_path):
    """VERIFIED. Recommendation text, WAIT text, reports, assistant answers, the help text and the
    runner's start/stop lines contain no wording of guaranteed profit, success probability or 24/7
    operation; a recommendation says the quality score is not a success probability and the strategy
    is experimental."""
    mon, led, _ = mk(tmp_path, prov=Named())
    run(mon, start="2026-08-20 17:30", end="2026-08-20 19:15")
    a = Assistant(mon, lambda: ts("2026-08-20 19:20"))
    said = texts(tmp_path) + [handle(q, a) for q in (
        "/start", "/help", "حلل البيتكوين الآن", "هل توجد فرصة دخول؟", "أعطني ملخص السوق", "نتائج اليوم", "نتائج الأسبوع",
        "ما حجم اللوت المناسب لرصيدي؟", "أين أضع وقف الخسارة؟", "ما الأهداف؟", "ما الأخبار المؤثرة؟", "لماذا هبط البيتكوين؟")]
    said += [HELP, reports.daily_report(led, ts("2026-08-20 19:20")), reports.weekly_report(led, ts("2026-08-20 19:20"))]
    banned = re.compile(r"مضمون|ضمان|ربح مؤكد|أرباح مؤكدة|بلا مخاطر|بدون مخاطر|بدون خسار|24/7|٢٤/٧|على مدار الساعة|طوال اليوم"
                        r"|نسبة نجاح|احتمال النجاح|احتمال نجاح \d|دقة \d")
    for x in said:
        hit = banned.search(x)
        assert hit is None, (hit.group(0), x[:120])
    rec_msgs = [x for x in said if "منطقة الدخول" in x]
    assert rec_msgs and all("ليست احتمال نجاح" in x and "تجريبية" in x and "افتراضية (محاكاة)" in x
                            and "تحليل فقط وليس تنفيذًا" in x and "لم تثبت ربحيتها" in x for x in rec_msgs)
    assert "تحليل فقط" in HELP and "لا ينفّذ أي صفقة" in HELP


# =========================================================================== 4b. REPORTS AND ASSISTANT (defects)

# DEFECT [major] — FAILS until fixed
def test_DEFECT_assistant_shows_a_suppressed_duplicate_as_a_live_recommendation(tmp_path):
    """DEFECT (major). Monitor.step stores the engine result in last_rec even when the cycle's outcome is
    SUPPRESSED_OPEN / SUPPRESSED_COOLDOWN (only a PRICE_GATE block is replaced by a WAIT object). The
    assistant (analyze / opportunity / sl / tp / lot / market summary) and the exported state print
    last_rec as it is.

    Measured: a SELL (lot 0.09) is open since 18:00; at 18:30 the engine produces a second SELL (new id,
    new zone, new stop, lot 0.12) which the monitor journals as SUPPRESSED_OPEN. Asked "is there an entry
    opportunity?", the assistant answers with the complete second recommendation - entry zone, stop,
    targets and lot - with no word that it was suppressed. It is not in the ledger, so its outcome is never
    recorded, and taken together with the open trade it doubles the risk (about 2 % instead of 1 %)."""
    mon, led, _ = mk(tmp_path)
    run(mon, end="2026-08-20 18:30")
    assert [c["outcome"] for c in cycles(led)] == [WAIT, WAIT, ISSUED, WAIT, SUPPRESSED_OPEN]
    open_rec = led.open_recs()
    assert len(open_rec) == 1 and led.stats()["total"] == 1
    zone_open = f"{open_rec[0]['entry_lo']:,.2f} – {open_rec[0]['entry_hi']:,.2f}"
    a = Assistant(mon, lambda: ts("2026-08-20 18:31"))
    ans = handle("هل توجد فرصة دخول؟", a)
    assert "منطقة الدخول" not in ans or zone_open in ans, (
        "the assistant presents a recommendation that the monitor suppressed and the ledger does not hold:\n"
        + "\n".join(x for x in ans.splitlines() if any(k in x for k in ("SELL", "BUY", "منطقة الدخول", "وقف الخسارة", "اللوت"))))


# DEFECT [major] — FAILS until fixed (same root cause as the test above)
def test_DEFECT_assistant_repeats_a_cancelled_recommendation_as_a_current_opportunity(tmp_path):
    """DEFECT (major, same root cause). The assistant never consults the ledger: a recommendation that was
    issued at 18:00 and cancelled at 18:01 is still returned in full at 18:02 as the answer to "is there an
    entry opportunity?", with no status. The same happens after a stop-out or an expiry, until the next
    15m analysis replaces last_rec."""
    mon, led, _ = mk(tmp_path)
    run(mon, start="2026-08-20 17:45", end="2026-08-20 18:00")
    rid = led.db.execute("select id from recs").fetchone()[0]
    led.cancel(rid, ts("2026-08-20 18:01"))
    a = Assistant(mon, lambda: ts("2026-08-20 18:02"))
    ans = handle("هل توجد فرصة دخول؟", a)
    assert led.db.execute("select status from recs").fetchone()[0] == "CANCELLED"
    assert "منطقة الدخول" not in ans or "ملغ" in ans or "أُلغيت" in ans, "a cancelled recommendation is shown as a current opportunity"


# DEFECT [major] — FAILS until fixed (same root cause as the two tests above)
def test_DEFECT_assistant_presents_old_analysis_as_current_during_a_data_outage(tmp_path):
    """DEFECT (major, same root cause). During a data outage Monitor.step returns early and last_rec keeps
    the last analysis. The assistant then answers "current decision" and a price that are hours old, with
    no mention that the data connection is down (Monitor.stale is True and is ignored by Assistant._rec,
    market_summary and analyze). Measured: outage since 17:50, question at 20:00: "السعر 10,469.78 ...
    القرار الحالي: WAIT" from 17:45."""
    prov = Flaky("synthetic")
    mon, led, _ = mk(tmp_path, prov=prov)
    mon.step(ts("2026-08-20 17:45"))
    prov.down = True
    a = Assistant(mon, lambda: ts("2026-08-20 20:00"))
    ans = handle("أعطني ملخص السوق", a)
    assert mon.stale is True
    assert any(w in ans for w in ("متوقف", "توقف", "انقطاع", "لا توجد بيانات", "قديم")), (
        "2 h 15 min into a data outage the summary still reads as current:\n" + ans.split("\n\n")[0])


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_daily_reports_never_show_a_trade_closed_in_the_last_hour_of_the_uae_day():
    """DEFECT (minor). The daily report for UAE day D is sent once, at 23:00 UAE, while D still has an hour
    to run, and is never corrected; the next report covers D+1 only. A trade closed between 23:00 and
    24:00 UAE (19:00-20:00 UTC; one hour in twenty-four of a 24/7 market) appears in NO daily report - it
    is only in the weekly one and in the ledger.

    Measured: a winner at 15:00 UAE and a loser at 23:30 UAE on Thursday 2026-08-20. The only daily report
    for the 20th says "closed: 1 - won 1 | lost 0"; Friday's and Saturday's say 0. Ledger truth for the
    20th: 2 closed, 1 lost."""
    led = Ledger()
    PaperAccount(led, Account(), now=ts("2026-08-20 00:00"))
    closed_trade(led, "winner", ts("2026-08-20 10:50"), +15.0, closed=ts("2026-08-20 11:00"))
    sent, state = [], {}
    t = ts("2026-08-20 18:00")
    while t <= ts("2026-08-23 02:00"):                               # past the end of UAE day 2026-08-22, whenever reports are sent
        if t == ts("2026-08-20 19:30"):                              # 23:30 UAE: after the 23:00 report went out
            closed_trade(led, "late-loser", ts("2026-08-20 19:20"), -9.0, closed=ts("2026-08-20 19:30"))
        reports.send_due_reports(led, lambda x: sent.append(x) or True, t, state=state, keys=("d", "w"))
        t += M(15)
    truth = reports.period_stats(led, ts("2026-08-19 20:00"), ts("2026-08-20 20:00"))       # UAE day 2026-08-20
    assert (truth["closed"], truth["losses"]) == (2, 1) and led.stats()["closed"] == 2
    per_day = {}                                                      # UAE day -> closed count in the LAST daily report sent for it
    for x in sent:
        if "التقرير اليومي" in x:
            day = re.search(r"اليوم: \S+ (\d{4}-\d{2}-\d{2})", x).group(1)
            per_day[day] = int(re.search(r"الصفقات المغلقة: (\d+)", x).group(1))
    assert {"2026-08-20", "2026-08-21"} <= set(per_day) and per_day["2026-08-20"] >= 1
    assert sum(per_day.values()) == 2, (
        f"closed trades per daily report {per_day}: together they count {sum(per_day.values())} closed trade(s); "
        "the ledger holds 2 (the loser closed at 23:30 UAE on 2026-08-20 is in none of them)")


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_weekly_report_is_never_sent_when_the_program_was_down_at_its_hour():
    """DEFECT (minor). A DAILY report missed because the program was not running at 23:00 UAE is sent late
    the next day; a missed WEEKLY report is not. If the program is down on Sunday at 23:00 UAE, no weekly
    report is sent for that week at all, and the next one (a week later) covers the following seven days:
    the trades of the missed week never appear in any weekly report.

    Measured: running Thursday-Saturday, down all Sunday 2026-08-23, back Monday 10:00 UAE. Sent after the
    return: the late daily report for Sunday, then Monday's and Tuesday's daily reports. No weekly report."""
    led = Ledger()
    PaperAccount(led, Account(), now=ts("2026-08-10 00:00"))
    closed_trade(led, "w", ts("2026-08-19 10:00"), -9.0)
    sent, state = [], {}

    def drive(a, b):
        t = ts(a)
        while t <= ts(b):
            reports.send_due_reports(led, lambda x: sent.append(x) or True, t, state=state, keys=("d", "w"))
            t += M(15)

    drive("2026-08-20 18:00", "2026-08-22 19:30")                    # Thursday ... Saturday 23:30 UAE: running
    n = len(sent)
    drive("2026-08-24 06:00", "2026-08-25 19:30")                    # down all Sunday; back on Monday 10:00 UAE
    late = sent[n:]
    assert any("التقرير اليومي" in x and "2026-08-23" in x for x in late)       # control: the missed DAILY report does come late
    assert any("التقرير الأسبوعي" in x for x in late), (
        "no weekly report after the program missed Sunday 23:00 UAE; sent instead: "
        + " / ".join(next(l for l in x.splitlines() if "اليوم:" in l)[:32] for x in late))


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_lifecycle_messages_carry_no_virtual_label(tmp_path):
    """DEFECT (minor). The follow-up messages ("entry activated at ...", "TP1 reached", "closed: SL | R=-1.09")
    carry prices and an R figure but no word that the trade is virtual / paper. With an Exness source they
    carry no source notice either, so "🔔 توصية …: تفعّل الدخول عند 10,462.05" reads like an executed entry.
    Rule: every figure is labelled experimental/virtual."""
    mon, led = gated(tmp_path, FakeExness())
    run(mon, start="2026-08-20 17:30", end="2026-08-20 20:00", step=5)
    life = [x for x in texts(tmp_path) if "منطقة الدخول" not in x and re.search(r"توصية \d{8}-\d{6}:", x)]
    assert any("تفعّل الدخول" in x for x in life) and any("TP1" in x for x in life)
    unlabelled = [x for x in life if not any(w in x for w in VIRTUAL_WORDS)]
    assert not unlabelled, f"{len(unlabelled)} of {len(life)} lifecycle messages have no virtual/paper label, e.g. {unlabelled[0]!r}"


# =========================================================================== 5. SOURCE NOTICE AND PRICE GATE

def test_ok_every_text_message_carries_the_not_exness_notice_once_when_the_source_is_binance(tmp_path):
    """VERIFIED. With a provider named binance-public every TEXT message says once that the prices are
    Binance (BTCUSDT) prices and not Exness prices: recommendation, entry/target events, outage and
    recovery, the runner's own lines, every assistant answer sent through the runner, the daily and the
    weekly report. With an Exness-named provider the notice is absent."""
    prov = Flaky()
    clock = Clock("2026-08-23 17:30")                                # Sunday 21:30 UAE: daily + weekly are due at 23:00
    led = Ledger(tmp_path / "ledger.db")
    tg = Telegram(token="", chat_id="", outbox=tmp_path / "o.jsonl")
    mon = Monitor(prov, Account(), led, tg, state_path=tmp_path / "s.json", paper=PaperAccount(led, Account(), now=clock.now()))
    r = runner.Runner(mon, tg, interval=900, state_path=tmp_path / "st.json", now_fn=clock.now, clock=clock, stop=clock, out=lambda *_: None)
    r.send("▶️ بدأ المراقب.")
    for i in range(10):                                              # 17:30 … 19:45 UTC
        prov.down = i in (3, 4)
        r.step_once()
        clock.wait(900)
    for q in ("حلل البيتكوين الآن", "أعطني ملخص السوق", "نتائج اليوم", "نتائج الأسبوع", "ما حجم اللوت المناسب لرصيدي؟",
              "ما الأخبار المؤثرة؟", "لماذا هبط البيتكوين؟", "هل ألغي التوصية السابقة؟", "أوقف التنبيهات", "استأنف المراقبة", "كلام غير مفهوم"):
        r.send(tg.answer(q, r.assistant))
    out = texts(tmp_path)
    assert any("التقرير اليومي" in x for x in out) and any("التقرير الأسبوعي" in x for x in out)
    assert any("توقف الاتصال" in x for x in out) and any("عاد الاتصال" in x for x in out) and len(out) >= 16
    for x in out:
        assert x.count(NOTICE) == 1 and "Binance (BTCUSDT)" in x, x[:80]
    assert source_notice("exness-mt5") == "" and NOTICE in source_notice("binance-public") and NOTICE in source_notice("")
    (tmp_path / "x").mkdir()
    mon2, _ = gated(tmp_path / "x", FakeExness())
    run(mon2, start="2026-08-20 17:45", end="2026-08-20 18:05", step=5)
    ex = texts(tmp_path / "x")
    assert any("منطقة الدخول" in x for x in ex) and not any(NOTICE in x for x in ex)


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_the_chart_photo_goes_out_without_the_not_exness_notice(tmp_path):
    """DEFECT (minor). Every issued recommendation is followed by a second Telegram message: the chart
    photo (Monitor.deliver -> tg.send_photo(photo) with no caption). The image is titled "BTCUSD SELL | price"
    and draws the entry zone, stop and targets from Binance candles, with no notice in the caption and
    none in the picture. scripts/run.py promises "كل رسالة ستحمل هذا التنبيه" (every message)."""
    mon, led, _ = mk(tmp_path, prov=Named())
    run(mon, start="2026-08-20 17:45", end="2026-08-20 18:00")
    photos = [r for r in records(tmp_path) if r.get("kind") == "photo"]
    assert len(photos) == 1 and led.stats()["total"] == 1
    assert NOTICE in (photos[0].get("caption") or ""), f"chart photo sent with caption {photos[0].get('caption')!r}"


@pytest.mark.parametrize("kw, word", [
    (dict(age=120.0), "تيك Exness قديم"),
    (dict(age=30.5), "تيك Exness قديم"),
    (dict(age=-60.0), "يسبق ساعة الجهاز"),
    (dict(shift=30.0), "يتجاوز الحد 10"),
    (dict(shift=-30.0), "يتجاوز الحد 10"),
    ("ref_down", "تعذر جلب السعر المرجعي"),
    ("ref_garbage", "تعذر جلب السعر المرجعي"),
    ("tick_down", "تعذر قراءة تيك Exness صالح"),
])
def test_ok_price_gate_blocks_and_journals_every_untrusted_price(tmp_path, kw, word):
    """VERIFIED. Exness source: a stale tick, a tick from the future, a difference above 10 bps either
    way, an unreachable or malformed reference, an unreadable tick - each blocks the actionable SELL at
    18:00 (fail closed). The cycle is journaled PRICE_GATE with rejected=1, PRICE_GATE codes and the setup
    that was blocked; nothing reaches recs and no entry zone is sent."""
    def boom():
        raise ConnectionError("proxy 403")
    prov = FakeExness(**kw) if isinstance(kw, dict) else FakeExness()
    ref = {"ref_down": boom, "ref_garbage": lambda: {"bid": float("nan"), "ask": 1.0}}.get(kw) if isinstance(kw, str) else None
    mon, led = gated(tmp_path, prov, ref=ref, tick=boom if kw == "tick_down" else None)
    run(mon, start="2026-08-20 17:45", end="2026-08-20 18:00")
    last = cycles(led)[-1]
    why, codes, setup = json.loads(last["vetoes"]), json.loads(last["extra"])["veto_codes"], json.loads(last["setup"])
    assert last["outcome"] == PRICE_GATE and last["decision"] == "WAIT" and last["rejected"] == 1 and last["rec_id"] is None
    assert any(word in x for x in why) and codes == ["PRICE_GATE"] * len(why) and json.loads(last["extra"])["price_gate"]["ok"] is False
    assert setup["side"] == "SELL" and setup["lot"] > 0 and len(setup["tps"]) == 3
    assert led.stats()["total"] == 0 and not any("منطقة الدخول" in x for x in texts(tmp_path))
    assert mon.last_rec.decision == "WAIT" and mon.last_rec.candidate["refused_by"] == ["PRICE_GATE"]
    assert mon.last_rec.lot == 0.0 and led.verify_chain()["ok"]


def test_ok_price_gate_lets_a_fresh_matching_price_through(tmp_path):
    """VERIFIED (control). Tick 1 s old, 2 USD (1.9 bps) away from the reference: the SELL is issued and
    its text carries the reconciliation line."""
    mon, led = gated(tmp_path, FakeExness(age=1.0, shift=2.0))
    run(mon, start="2026-08-20 17:45", end="2026-08-20 18:00")
    last = cycles(led)[-1]
    assert last["outcome"] == ISSUED and json.loads(last["extra"])["price_gate"]["ok"] is True and led.stats()["total"] == 1
    assert any("مطابقة السعر: Exness" in x and "منطقة الدخول" in x for x in texts(tmp_path))


# =========================================================================== 6. DUPLICATES, COOLDOWN, OUTAGES, RESTARTS

def test_ok_no_second_recommendation_while_one_is_open_and_cooldown_survives_a_restart(tmp_path):
    """VERIFIED. While a recommendation is open a new setup is journaled SUPPRESSED_OPEN and nothing is
    recorded or sent. After the open trade is closed, the same direction stays blocked until 45 minutes
    after the last issuance (SUPPRESSED_COOLDOWN), also for a freshly started process, and is issued again
    once the cooldown has passed."""
    mon, led, _ = mk(tmp_path)
    run(mon, end="2026-08-20 18:30")
    assert [c["outcome"] for c in cycles(led)] == [WAIT, WAIT, ISSUED, WAIT, SUPPRESSED_OPEN]
    assert led.stats()["total"] == 1 and sum("منطقة الدخول" in x for x in texts(tmp_path)) == 1
    sup = cycles(led)[-1]
    assert sup["decision"] == "SELL" and sup["rec_id"] is None and json.loads(sup["setup"])["side"] == "SELL"
    (tmp_path / "b").mkdir()
    mon2, led2, _ = mk(tmp_path / "b")
    run(mon2, end="2026-08-20 18:15")
    rid = led2.db.execute("select id from recs").fetchone()[0]
    led2.close_manual(rid, 10_470.0, ts("2026-08-20 18:20"))          # the open trade is closed 20 minutes after issuance
    led2.db.close()
    mon3, led3, _ = mk(tmp_path / "b", start="2026-08-20 18:25")       # a new process on the same ledger
    assert mon3.last_sent["SELL"] == ts("2026-08-20 18:00")
    mon3.step(ts("2026-08-20 18:30"))
    last = cycles(led3)[-1]
    assert last["outcome"] == SUPPRESSED_COOLDOWN and last["decision"] == "SELL" and led3.stats()["total"] == 1
    assert sum("منطقة الدخول" in x for x in texts(tmp_path / "b")) == 1
    acct = Account()
    mon4, led4, _ = mk(tmp_path / "b", acct=acct, start="2026-08-20 18:25", cooldown_min=30)
    mon4.step(ts("2026-08-20 18:30"))                                  # 30 minutes after issuance with a 30-minute cooldown
    assert cycles(led4)[-1]["outcome"] == ISSUED and led4.stats()["total"] == 2 and led4.verify_chain()["ok"]


def test_ok_outage_and_restart_replay_the_missed_bars_in_order(tmp_path):
    """VERIFIED. A data outage (and, separately, a full restart on the same ledger file) while a trade is
    active: when data returns every missed 5m bar is replayed in time order, so the events and results
    equal those of an uninterrupted run; the outage is journaled DATA_DOWN / DATA_UP with one alert each;
    nothing is issued twice and the paper equity is the same."""
    def life(L):
        return [(e["rec_id"], e["ts"], e["type"], e["price"], e["pnl"]) for e in events(L)]

    (tmp_path / "ref").mkdir()
    ref, led_ref, paper_ref = mk(tmp_path / "ref")
    run(ref, start="2026-08-20 17:30", end="2026-08-21 09:00", step=5)
    assert [e[2] for e in life(led_ref)] == ["ISSUED", "ENTRY", "TP1", "TP2", "CLOSED_TP3"]

    (tmp_path / "out").mkdir()
    prov = Flaky("synthetic")
    mon, led, paper = mk(tmp_path / "out", prov=prov)
    run(mon, start="2026-08-20 17:30", end="2026-08-20 18:05", step=5)
    prov.down = True
    run(mon, start="2026-08-20 18:10", end="2026-08-21 08:30", step=5)
    assert led.db.execute("select status from recs").fetchone()[0] == "ACTIVE" and mon.stale
    prov.down = False
    run(mon, start="2026-08-21 08:35", end="2026-08-21 09:00", step=5)
    assert life(led) == life(led_ref) and paper.equity == pytest.approx(paper_ref.equity)
    assert [r["outcome"] for r in rows(led, "kind='SYSTEM'")] == ["DATA_DOWN", "DATA_UP"]
    msgs = texts(tmp_path / "out")
    assert sum("توقف الاتصال" in x for x in msgs) == 1 and sum("عاد الاتصال" in x for x in msgs) == 1
    assert led.verify_chain()["ok"]

    (tmp_path / "re").mkdir()
    mon1, led1, _ = mk(tmp_path / "re")
    run(mon1, start="2026-08-20 17:30", end="2026-08-20 18:05", step=5)
    led1.db.close()
    mon2, led2, paper2 = mk(tmp_path / "re", start="2026-08-21 08:30")          # process restarted 14 hours later
    assert not paper2.new_epoch and str(mon2.last_bar_ts) == "2026-08-20 18:00:00+00:00"
    run(mon2, start="2026-08-21 08:35", end="2026-08-21 09:00", step=5)
    assert life(led2) == life(led_ref) and led2.stats()["total"] == 1 and paper2.equity == pytest.approx(paper_ref.equity)
    restored = PaperAccount(led2, Account(), now=ts("2026-08-21 09:05"))
    assert restored.equity == pytest.approx(paper_ref.equity) and restored.guard.consec_losses == 0
    assert len(rows(led2, "outcome='ISSUED'")) == 1 and led2.verify_chain()["ok"]


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_daily_loss_halt_depends_on_whether_the_program_was_restarted(tmp_path):
    """DEFECT (minor). The running monitor books a closed trade into the risk guard under the day of the
    STEP that noticed it (Monitor._on_event uses `now`); PaperAccount.restore books the same trade under
    the day of its closed_ts (the bar's open time). For a trade closed in the last bar of the UTC day - or
    replayed after an outage that spans midnight - the two differ, so the daily-loss halt is on or off
    depending on whether the program was restarted.

    Measured: a 3.3 % loss in the 23:55 bar of 2026-08-20, noticed by the step at 00:00:10 on the 21st.
    Running monitor: halted for the whole of the 21st ("بلغت حد الخسارة اليومية 3%"). Same ledger after a
    restart: not halted on the 21st."""
    df = flat("2026-08-20 23:30", 12, px=100.0)
    df.loc[pd.Timestamp("2026-08-20 23:55", tz="UTC"), "low"] = 90.0
    acct = Account(daily_loss_limit_pct=0.03, max_consecutive_losses=99, max_drawdown_pct=0.9)
    mon, led, paper = mk(tmp_path, prov=Bars(df), acct=acct, start="2026-08-20 23:00")
    mon.step(ts("2026-08-20 23:35:10"))
    r = buy("x", when=ts("2026-08-20 23:35:20"), lot=6.0, usd_per_point=6.0, cost_usd=0.0, loss_usd=30.0,
            valid_until=ts("2026-08-21 00:35:20"))
    led.record_decision(r.ts, decision="BUY", outcome=ISSUED, rec_id="x", commit=False)
    led.add(r)
    for stamp in ("2026-08-20 23:40:10", "2026-08-20 23:45:10", "2026-08-20 23:50:10", "2026-08-20 23:55:10", "2026-08-21 00:00:10"):
        mon.step(ts(stamp))
    row = led.db.execute("select status, pnl, closed_ts from recs").fetchone()
    assert row["status"] == "CLOSED_SL" and row["pnl"] == pytest.approx(-33.0) and row["closed_ts"].startswith("2026-08-20T23:55")
    live = paper.guard.allowed("2026-08-21")
    restored = PaperAccount(led, acct, now=ts("2026-08-21 00:01")).guard.allowed("2026-08-21")
    assert live == restored, f"running monitor: allowed={live}; same ledger after a restart: allowed={restored}"


# DEFECT [minor] — FAILS until fixed
def test_DEFECT_trade_open_across_a_paper_reset_counts_live_but_vanishes_on_restart(tmp_path):
    """DEFECT (minor). A trade issued in one paper epoch and closed in the next (the program is restarted
    with --paper-reset or a new --paper-balance while a trade is open): the running monitor books its
    result into the NEW epoch's guard, but PaperAccount.restore only counts trades ISSUED in the current
    epoch. After the next restart the same ledger gives another balance and another loss streak, with no
    journaled event in between.

    Measured: loss -5.50 USD closed after the reset. Running: paper balance 994.50, 1 consecutive loss.
    After a plain restart: 1000.00, 0 consecutive losses."""
    df = flat("2026-08-20 11:30", 40, px=100.0)
    df.loc[pd.Timestamp("2026-08-20 12:40", tz="UTC"), "low"] = 90.0
    acct = Account(max_consecutive_losses=99)
    mon, led, _ = mk(tmp_path, prov=Bars(df), acct=acct, start="2026-08-20 11:55")
    mon.step(ts("2026-08-20 12:00:10"))
    r = buy("y", when=ts("2026-08-20 12:00:20"), lot=1.0, usd_per_point=1.0, cost_usd=0.0, loss_usd=5.0)
    led.record_decision(r.ts, decision="BUY", outcome=ISSUED, rec_id="y", commit=False)
    led.add(r)
    mon.step(ts("2026-08-20 12:10:10"))
    assert led.db.execute("select status from recs").fetchone()[0] == "ACTIVE"
    p2 = PaperAccount(led, acct, now=ts("2026-08-20 12:12"), reset=True)        # restart with --paper-reset while the trade is open
    tg = Telegram(token="", chat_id="", outbox=tmp_path / "o.jsonl")
    mon2 = Monitor(Bars(df), acct, led, tg, state_path=tmp_path / "s.json", paper=p2)
    run(mon2, start="2026-08-20 12:15:10", end="2026-08-20 12:50:10", step=5)
    assert led.db.execute("select status, pnl from recs").fetchone()[:] == ("CLOSED_SL", -5.5)
    p3 = PaperAccount(led, acct, now=ts("2026-08-20 12:55"))                    # a plain restart, same epoch
    assert not p3.new_epoch
    assert (p2.equity, p2.guard.consec_losses) == (p3.equity, p3.guard.consec_losses), (
        f"running monitor: balance {p2.equity:.2f}, streak {p2.guard.consec_losses}; "
        f"after a restart: balance {p3.equity:.2f}, streak {p3.guard.consec_losses}")


# =========================================================================== index of the failing tests

DEFECT_TESTS = (
    "test_DEFECT_realised_loss_at_the_stop_exceeds_the_one_percent_rule",                       # major
    "test_DEFECT_risk_per_trade_is_not_bounded_to_one_percent",                                 # major
    "test_DEFECT_account_mode_sizes_on_a_non_usd_balance_as_if_it_were_usd",                    # major
    "test_DEFECT_followup_counts_the_5m_bar_that_was_already_forming_at_issuance",              # major
    "test_DEFECT_engine_ignores_the_live_price_when_it_builds_the_levels",                      # minor
    "test_DEFECT_entry_and_stop_inside_one_bar_is_booked_as_cancelled_not_as_a_loss",           # major
    "test_DEFECT_assistant_shows_a_suppressed_duplicate_as_a_live_recommendation",              # major
    "test_DEFECT_assistant_repeats_a_cancelled_recommendation_as_a_current_opportunity",        # major (same root cause)
    "test_DEFECT_assistant_presents_old_analysis_as_current_during_a_data_outage",              # major (same root cause)
    "test_DEFECT_binance_forming_bar_is_used_when_the_clock_skew_is_unknown",                   # minor
    "test_DEFECT_mt5_frames_trust_the_device_clock_with_no_margin",                             # minor
    "test_DEFECT_no_staleness_check_on_the_4h_frame",                                           # minor
    "test_DEFECT_synthetic_last_price_is_the_close_of_the_bar_still_forming",                   # minor
    "test_DEFECT_targets_are_credited_in_the_entry_bar_from_the_whole_bar_range",               # minor
    "test_DEFECT_a_gap_through_the_stop_is_filled_at_the_stop_price",                           # minor
    "test_DEFECT_entry_is_accepted_from_a_bar_that_lies_entirely_after_expiry",                 # minor
    "test_DEFECT_cancel_rules_printed_in_the_message_are_not_applied_by_the_followup",          # minor
    "test_DEFECT_daily_reports_never_show_a_trade_closed_in_the_last_hour_of_the_uae_day",      # minor
    "test_DEFECT_weekly_report_is_never_sent_when_the_program_was_down_at_its_hour",            # minor
    "test_DEFECT_lifecycle_messages_carry_no_virtual_label",                                    # minor
    "test_DEFECT_the_chart_photo_goes_out_without_the_not_exness_notice",                       # minor
    "test_DEFECT_daily_loss_halt_depends_on_whether_the_program_was_restarted",                 # minor
    "test_DEFECT_trade_open_across_a_paper_reset_counts_live_but_vanishes_on_restart",          # minor
)


def test_ok_the_defect_index_matches_the_tests_in_this_file():
    """Bookkeeping: DEFECT_TESTS lists exactly the test_DEFECT_* functions defined above."""
    defined = {k for k, v in globals().items() if k.startswith("test_DEFECT_") and callable(v)}
    assert defined == set(DEFECT_TESTS) and len(DEFECT_TESTS) == len(set(DEFECT_TESTS))
