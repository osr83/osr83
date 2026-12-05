import json
from datetime import timedelta
from pathlib import Path
import pandas as pd
from btcpro.config import Account
from btcpro.data_sources import SyntheticProvider
from btcpro.ledger import Ledger
from btcpro.monitor import Monitor, Assistant
from btcpro.telegram_bot import Telegram, handle

class Flaky(SyntheticProvider):
    down = False
    def frames(self, now):
        if self.down: raise ConnectionError("proxy 403")
        return super().frames(now)

def mk(tmp, prov, acct=None, **kw):
    tg = Telegram(token="", chat_id="", outbox=tmp / "o.jsonl")
    return Monitor(prov, acct or Account(balance=5000), Ledger(), tg, state_path=tmp / "s.json", **kw), tg

def test_disconnect_and_recovery_alerts_once(tmp_path):
    p = Flaky(days=100, seed=7); m, tg = mk(tmp_path, p); t = p.base.index[85 * 288].to_pydatetime()
    m.step(t); p.down = True
    for i in range(1, 4): m.step(t + timedelta(minutes=15 * i))
    p.down = False; m.step(t + timedelta(minutes=60))
    texts = [json.loads(l)["text"] for l in (tmp_path / "o.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum("توقف الاتصال" in x for x in texts) == 1 and sum("عاد الاتصال" in x for x in texts) == 1

def test_alerts_pause_suppresses_telegram_but_state_exports(tmp_path):
    p = SyntheticProvider(days=140, seed=7); m, tg = mk(tmp_path, p); m.alerts_on = False
    t = p.base.index[85 * 288]
    for i in range(0, 96 * 20, 1): m.step((t + timedelta(minutes=15 * i)).to_pydatetime())
    assert m.sent == 0 and not (tmp_path / "o.jsonl").exists()
    st = json.loads((tmp_path / "s.json").read_text(encoding="utf-8")); assert "stats" in st and "connections" in st and st["price"] > 0

def test_ai_hook_only_on_recommendations_not_every_step(tmp_path):
    calls = []
    p = SyntheticProvider(days=140, seed=7); m, tg = mk(tmp_path, p, ai_hook=lambda r, t: calls.append(r.id) or "ok")
    t = p.base.index[80 * 288]
    for i in range(0, 96 * 25): m.step((t + timedelta(minutes=15 * i)).to_pydatetime())
    assert m.analyses > 1000 and len(calls) == m.ai_calls and len(calls) < m.analyses / 20

def test_assistant_answers_from_current_state(tmp_path):
    p = SyntheticProvider(days=100, seed=7); m, tg = mk(tmp_path, p); t = p.base.index[85 * 288].to_pydatetime()
    a = Assistant(m, lambda: t)
    assert "WAIT" in handle("هل توجد فرصة دخول؟", a) or "BUY" in handle("هل توجد فرصة دخول؟", a) or "SELL" in handle("هل توجد فرصة دخول؟", a)
    assert "أوقفت" in handle("أوقف التنبيهات", a) and not m.alerts_on
    assert "استأنفت" in handle("استأنف المراقبة", a) and m.alerts_on
    assert "نتائج" in handle("نتائج اليوم", a)


# ====================================================================== تنبيه المصدر، بوابة السعر، والمشغّل
import csv, sqlite3, sys
from datetime import datetime, timezone
import pytest
from btcpro.data_sources.reconcile import FIELDS, PriceGate, append_csv, compare
from btcpro.paper import ISSUED, PRICE_GATE, REJECTED, PaperAccount
from btcpro.recommendation import source_notice
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import run as runner  # noqa: E402

P110 = SyntheticProvider(days=110, seed=7)           # إعداد بيع معروف عند 2026-08-20 18:00 (انظر tests/test_paper.py)
ts = lambda s: pd.Timestamp(s, tz="UTC").to_pydatetime()
NOTICE = "وليست أسعار Exness"


def lines(tmp):
    p = tmp / "o.jsonl"
    return [json.loads(l)["text"] for l in p.read_text(encoding="utf-8").splitlines() if "text" in json.loads(l)] if p.exists() else []


class FakeExness:
    """مزوّد باسم Exness فوق البيانات الاصطناعية: تيك بعمر وفرق سعر قابلين للضبط."""
    name = "exness-mt5"
    def __init__(self, age=1.0, shift=0.0, sp=6.4): self.age, self.shift, self.sp, self.now = age, shift, sp, None
    def frames(self, now): self.now = pd.Timestamp(now); return P110.frames(now)
    def ref(self): m = P110.last_price(self.now); return {"bid": m - 0.005, "ask": m + 0.005, "latency_ms": 5.0}
    def tick(self):
        m = P110.last_price(self.now) + self.shift
        return {"bid": m - self.sp / 2, "ask": m + self.sp / 2, "time": self.now - pd.Timedelta(seconds=self.age)}
    def last_price(self, now): t = self.tick(); return (t["bid"] + t["ask"]) / 2
    def spread(self, now): return self.sp


def gated(tmp, prov, ref=None, **gate_kw):
    led = Ledger(tmp / "ledger.db"); acct = Account()
    paper = PaperAccount(led, acct, now=ts("2026-08-20 17:00"))
    gate = PriceGate(prov.tick, ref or prov.ref, max_tick_age_s=acct.max_tick_age_s, max_diff_bps=acct.max_price_diff_bps,
                     csv_path=tmp / "price_diff.csv", symbol="BTCUSDm", **gate_kw)
    tg = Telegram(token="", chat_id="", outbox=tmp / "o.jsonl")
    m = Monitor(prov, acct, led, tg, state_path=tmp / "s.json", paper=paper, gate=gate)
    for t in ("2026-08-20 17:45", "2026-08-20 18:00"): m.step(ts(t))
    last = dict(led.db.execute("select * from decisions where kind='CYCLE' order by seq desc limit 1").fetchone())
    return m, led, last


def test_every_message_says_prices_are_not_exness_when_source_is_not_exness(tmp_path):
    led = Ledger(); tg = Telegram(token="", chat_id="", outbox=tmp_path / "o.jsonl")
    m = Monitor(P110, Account(), led, tg, state_path=tmp_path / "s.json", paper=PaperAccount(led, Account(), now=ts("2026-08-20 17:00")))
    t = ts("2026-08-20 17:30")
    while t <= ts("2026-08-20 19:15"): m.step(t); t += timedelta(minutes=15)
    out = lines(tmp_path)
    assert len(out) >= 3 and any("SELL" in x for x in out) and any("تفعّل الدخول" in x for x in out) and any("TP1" in x for x in out)
    assert all(NOTICE in x for x in out) and all(x.count(NOTICE) == 1 for x in out)
    a = Assistant(m, lambda: ts("2026-08-20 19:20"))
    for q in ("حلل البيتكوين الآن", "أعطني ملخص السوق", "نتائج اليوم", "أين أضع وقف الخسارة؟", "ما حجم اللوت المناسب لرصيدي؟", "هل ألغي التوصية السابقة؟"):
        assert NOTICE in handle(q, a), q
    assert "Binance" in source_notice("binance-public") and "اصطناعية" in source_notice("synthetic") and source_notice("exness-mt5") == ""


def test_connection_alerts_carry_the_notice_too(tmp_path):
    p = Flaky(days=100, seed=7); m, tg = mk(tmp_path, p); t = p.base.index[85 * 288].to_pydatetime()
    m.step(t); p.down = True; m.step(t + timedelta(minutes=15)); p.down = False; m.step(t + timedelta(minutes=30))
    out = lines(tmp_path)
    assert [("توقف الاتصال" in x, "عاد الاتصال" in x) for x in out[-2:]] == [(True, False), (False, True)] and all(NOTICE in x for x in out)
    sysrows = [r[0] for r in m.led.db.execute("select outcome from decisions where kind='SYSTEM' order by seq")]
    assert sysrows == ["DATA_DOWN", "DATA_UP"]


def test_exness_source_with_fresh_matching_price_issues_without_notice(tmp_path):
    m, led, last = gated(tmp_path, FakeExness(age=1.0, shift=2.0))
    assert last["outcome"] == ISSUED and led.stats()["total"] == 1
    msg = next(x for x in lines(tmp_path) if "SELL" in x)
    assert NOTICE not in msg and "exness-mt5" in msg and "مطابقة السعر: Exness" in msg and "عمر التيك 1 ث" in msg
    rows = list(csv.DictReader(open(tmp_path / "price_diff.csv", encoding="utf-8")))
    assert len(rows) == 2 and list(rows[0].keys()) == FIELDS and all(r["ok"] == "1" and r["reasons"] == "" for r in rows)
    r = rows[-1]
    assert r["exness_symbol"] == "BTCUSDm" and abs(float(r["diff_usd"]) - 2.0) < 1e-6 and 1.8 < float(r["diff_bps"]) < 2.0
    assert float(r["tick_age_s"]) == 1.0 and abs(float(r["exness_spread"]) - 6.4) < 1e-6 and float(r["ref_ask"]) > float(r["ref_bid"]) > 0
    assert r["time_utc"].startswith("2026-08-20T18:00:00") and r["tick_time_utc"].startswith("2026-08-20T17:59:59")
    assert json.loads(last["extra"])["price_gate"]["ok"] is True


@pytest.mark.parametrize("kw, expect", [
    (dict(age=120.0), "تيك Exness قديم: عمره 120 ث (الحد 30 ث)"),
    (dict(age=31.0), "تيك Exness قديم"),
    (dict(shift=30.0), "يتجاوز الحد 10"),
    (dict(shift=-30.0), "فرق سعر Exness عن المرجع -28."),
    (dict(age=-60.0), "يسبق ساعة الجهاز"),
])
def test_price_gate_vetoes_actionable_recommendation(tmp_path, kw, expect):
    m, led, last = gated(tmp_path, FakeExness(**kw))
    assert last["outcome"] == PRICE_GATE and last["decision"] == "WAIT" and last["rejected"] == 1 and last["rec_id"] is None
    assert expect in last["vetoes"] and "بوابة السعر حجبت التوصية" in last["vetoes"]
    assert json.loads(last["setup"])["side"] == "SELL" and json.loads(last["setup"])["lot"] > 0        # الإعداد المحجوب مسجَّل
    assert led.stats()["total"] == 0 and not any("SELL" in x for x in lines(tmp_path))
    assert m.last_rec.decision == "WAIT" and "بوابة السعر" in m.last_rec.vetoes[0] and m.last_rec.maturity == "تجريبية — غير مثبتة"
    row = list(csv.DictReader(open(tmp_path / "price_diff.csv", encoding="utf-8")))[-1]
    assert row["ok"] == "0" and row["reasons"]


def test_price_gate_is_fail_closed_when_reference_is_unreachable(tmp_path):
    def dead(): raise ConnectionError("proxy 403")
    m, led, last = gated(tmp_path, FakeExness(), ref=dead)
    assert last["outcome"] == PRICE_GATE and "تعذر جلب السعر المرجعي" in last["vetoes"] and led.stats()["total"] == 0
    row = list(csv.DictReader(open(tmp_path / "price_diff.csv", encoding="utf-8")))[-1]
    assert row["ref_bid"] == "" and row["diff_bps"] == "" and row["ok"] == "0" and float(row["exness_bid"]) > 0


def test_thresholds_are_configurable_and_boundary_is_inclusive():
    now = ts("2026-08-20 18:00"); tick = {"bid": 99.95, "ask": 100.05, "time": now - timedelta(seconds=30)}
    ref = {"bid": 99.9, "ask": 99.9}                                     # منتصف 100.00 مقابل 99.90 => +10.01 نقطة أساس
    assert compare(now, tick, ref, max_tick_age_s=30, max_diff_bps=10.1)["ok"] is True
    assert compare(now, tick, ref, max_tick_age_s=29.9, max_diff_bps=10.1)["ok"] is False
    r = compare(now, tick, ref, max_tick_age_s=30, max_diff_bps=10.0); assert r["ok"] is False and abs(r["diff_bps"] - 10.01) < 0.01
    assert compare(now, tick, ref, max_tick_age_s=30, max_diff_bps=50)["diff_usd"] == 0.1
    assert Account().max_tick_age_s == 30.0 and Account().max_price_diff_bps == 10.0
    for bad in (None, {}, {"bid": 0, "ask": 1}, {"bid": 2, "ask": 1}, {"bid": float("nan"), "ask": 1}, {"bid": "x", "ask": 1}):
        assert compare(now, bad, ref)["ok"] is False and compare(now, tick, bad)["ok"] is False
    assert compare(now, {"bid": 1, "ask": 1}, {"bid": 1, "ask": 1})["ok"] is False          # تيك بلا وقت
    assert compare(now, tick, None, max_diff_bps=50, require_reference=False)["ok"] is True


def test_live_spread_from_exness_feeds_the_risk_checks(tmp_path):
    m, led, last = gated(tmp_path, FakeExness(sp=20.0))
    assert last["outcome"] == REJECTED and "السبريد 20.0 يتجاوز 10% من مسافة الوقف" in last["vetoes"] and json.loads(last["setup"])["side"] == "SELL"


# ---------------------------------------------------------------------- المشغّل (scripts/run.py)
class Clock:
    """ساعة وهمية: الانتظار يقدّم الوقت فورًا بلا نوم حقيقي."""
    def __init__(self, start="2026-08-20 17:30"): self.t0, self.t, self.stopped, self.stop_after = ts(start), 0.0, False, None
    def __call__(self): return self.t
    def now(self): return self.t0 + timedelta(seconds=self.t)
    def is_set(self): return self.stopped
    def set(self): self.stopped = True
    def wait(self, s):
        self.t += s
        if self.stop_after is not None and self.t >= self.stop_after: self.stopped = True
        return self.stopped


class Outage(SyntheticProvider):
    fail_calls: set = set(); calls = 0
    def frames(self, now):
        self.calls += 1
        if self.calls in self.fail_calls: raise ConnectionError("HTTPSConnectionPool: proxy 403")
        return super().frames(now)


def mk_runner(tmp, prov=None, clock=None, **kw):
    clock = clock or Clock(); prov = prov or P110
    led = Ledger(tmp / "ledger.db"); tg = Telegram(token="", chat_id="", outbox=tmp / "o.jsonl")
    m = Monitor(prov, Account(), led, tg, state_path=tmp / "s.json", paper=PaperAccount(led, Account(), now=clock.now()))
    out = []
    r = runner.Runner(m, tg, state_path=tmp / "runner_state.json", now_fn=clock.now, clock=clock, stop=clock, out=out.append, **kw)
    return r, m, led, out, clock


def test_backoff_is_exponential_and_capped():
    assert [runner.backoff_delay(20, n) for n in range(0, 7)] == [20, 20, 40, 80, 160, 320, 640]
    assert runner.backoff_delay(20, 7) == 900 and runner.backoff_delay(60, 50, cap=300) == 300 and runner.backoff_delay(60, 3, cap=100) == 100


def test_runner_is_bounded_backs_off_on_outage_and_alerts_once(tmp_path):
    p = Outage(days=110, seed=7); p.fail_calls = {2, 3, 4, 5}
    r, m, led, out, clock = mk_runner(tmp_path, prov=p, interval=20, max_steps=8)
    s = r.run()
    assert s["steps"] == 8 == r.steps and p.calls == 8 and not s["stopped_by_signal"]
    assert r.delays == [20, 20, 40, 80, 160, 20, 20]                     # عادي، ثم تراجع تصاعدي أثناء الانقطاع، ثم عادي
    msgs = lines(tmp_path)
    assert sum("توقف الاتصال" in x for x in msgs) == 1 and sum("عاد الاتصال" in x for x in msgs) == 1
    assert [x["outcome"] for x in s["decision_rows"] if x["kind"] == "SYSTEM"] == ["DATA_DOWN", "DATA_UP"]
    assert sum("لا بيانات" in x for x in out) == 4 and s["ledger_ok"] and s["anchor"].startswith("D")
    assert json.loads((tmp_path / "runner_state.json").read_text(encoding="utf-8"))["alerts_on"] is True


def test_runner_reports_real_decision_rows_for_each_cycle(tmp_path):
    r, m, led, out, clock = mk_runner(tmp_path, interval=900, max_steps=4)        # 17:30, 17:45, 18:00, 18:15
    s = r.run()
    cyc = [x for x in s["decision_rows"] if x["kind"] == "CYCLE"]
    assert [x["outcome"] for x in cyc] == ["WAIT", "WAIT", "ISSUED", "WAIT"] and s["analyses"] == 4 and s["outcomes"]["ISSUED"] == 1
    assert "قرار: SELL | النتيجة: ISSUED | سجل القرارات #4" in out[2] and "قرار: WAIT | النتيجة: WAIT" in out[0] and "(synthetic)" in out[0]
    assert all(x["price"] > 0 and json.loads(x["vetoes"]) for x in cyc if x["outcome"] == "WAIT")


def test_runner_stops_gracefully_on_signal_and_saves_state(tmp_path):
    r, m, led, out, clock = mk_runner(tmp_path, interval=60)
    clock.stop_after = 150                                               # "إشارة إيقاف" أثناء الانتظار الثالث
    s = r.run()
    assert s["stopped_by_signal"] and s["steps"] == 3 and s["ledger_ok"] and (tmp_path / "runner_state.json").exists()


def test_alert_pause_and_last_report_date_survive_restart(tmp_path):
    r, m, led, out, clock = mk_runner(tmp_path)
    assert m.alerts_on is True
    r.assistant.set_alerts(False); r._sync_alerts(); r.state["last_daily"] = "2026-08-19"; r.save_state(); led.db.close()
    r2, m2, led2, out2, clock2 = mk_runner(tmp_path)                     # عملية جديدة
    assert m2.alerts_on is False and r2.state["last_daily"] == "2026-08-19"
    r2.assistant.set_alerts(True); r2._sync_alerts(); led2.db.close()
    r3, m3, *_ = mk_runner(tmp_path); assert m3.alerts_on is True
    d = tmp_path / "x"; d.mkdir(); (d / "runner_state.json").write_text("{corrupt", encoding="utf-8")
    r4, m4, *_ = mk_runner(d)                                             # ملف حالة تالف: يُتجاهل ولا يوقف التشغيل
    assert m4.alerts_on is True and r4.state["last_daily"] is None


def test_daily_report_is_sent_once_at_23_uae_with_ledger_fingerprint(tmp_path):
    r, m, led, out, clock = mk_runner(tmp_path, clock=Clock("2026-08-20 18:45"), interval=900)   # 22:45 الإمارات
    r.step_once(); assert not any("التقرير اليومي" in x for x in lines(tmp_path)) and r.state["last_daily"] is None
    clock.wait(1200); r.step_once()                                                             # 23:05 الإمارات
    rep = [x for x in lines(tmp_path) if "التقرير اليومي" in x]
    assert len(rep) == 1 and r.state["last_daily"] == "2026-08-20" and r.reports_sent == ["daily"]
    assert "سلامة السجل: سليم" in rep[0] and "بصمة الرأس: D" in rep[0] and "الرصيد الورقي" in rep[0] and NOTICE in rep[0]
    assert "الفرص المرفوضة (سجل القرارات)" in rep[0]
    anchor = rep[0].split("بصمة الرأس: ")[1].split()[0]; assert led.verify_chain(anchor)["ok"]
    clock.wait(900); r.step_once(); led.db.close()
    r2, m2, led2, *_ = mk_runner(tmp_path, clock=Clock("2026-08-20 19:40")); r2.step_once()       # إعادة تشغيل في الليلة نفسها
    assert sum("التقرير اليومي" in x for x in lines(tmp_path)) == 1
    clock3 = Clock("2026-08-21 19:10"); led2.db.close()
    r3, m3, *_ = mk_runner(tmp_path, clock=clock3); m3.alerts_on = False; r3.step_once()         # التنبيهات موقوفة: لا تقرير ولا تعليم
    assert sum("التقرير اليومي" in x for x in lines(tmp_path)) == 1 and r3.state["last_daily"] == "2026-08-20"
    m3.alerts_on = True; clock3.wait(60); r3.step_once()
    assert sum("التقرير اليومي" in x for x in lines(tmp_path)) == 2 and r3.state["last_daily"] == "2026-08-21"
    # المشغّل متوقف طوال ليلة 22 أغسطس: عند العودة صباح 23 يُرسل تقرير 22 متأخرًا مرة واحدة، ثم تقرير 23 في موعده
    m3.led.db.close(); clock5 = Clock("2026-08-23 05:00")                                        # 09:00 الإمارات
    r5, m5, *_ = mk_runner(tmp_path, clock=clock5); r5.step_once(); clock5.wait(900); r5.step_once()
    reps = [x for x in lines(tmp_path) if "التقرير اليومي" in x]
    assert len(reps) == 3 and "تقرير متأخر" in reps[-1] and "2026-08-22" in reps[-1] and "بصمة الرأس: D" in reps[-1]
    assert r5.state["last_daily"] == "2026-08-22" and "تقرير متأخر" not in reps[0]
    clock5.wait(14 * 3600); r5.step_once()                                                       # 23:15 الإمارات يوم 23
    reps = [x for x in lines(tmp_path) if "التقرير اليومي" in x]
    assert len(reps) == 4 and "تقرير متأخر" not in reps[-1] and r5.state["last_daily"] == "2026-08-23"


def test_internal_error_does_not_kill_the_loop_and_alerts_once(tmp_path):
    r, m, led, out, clock = mk_runner(tmp_path, interval=30, max_steps=5)
    real, n = m.step, {"i": 0}
    def flaky(now):
        n["i"] += 1
        if n["i"] in (2, 3): raise sqlite3.OperationalError("database is locked")
        return real(now)
    m.step = flaky
    s = r.run()
    assert s["steps"] == 5 and r.delays == [30, 30, 60, 30]
    msgs = lines(tmp_path)
    assert sum("خطأ داخلي في المراقب (OperationalError)" in x for x in msgs) == 1 and sum("زال الخطأ الداخلي" in x for x in msgs) == 1
    assert sum("خطأ داخلي" in x and "database is locked" in x for x in out) == 2 and s["ledger_ok"]


class FakeTG:
    """Telegram حي وهمي: طابور رسائل واردة، وتسجيل الصادر."""
    dry = False
    def __init__(self, incoming, fail_first=0): self.incoming, self.sent, self.polls, self.fail_first = list(incoming), [], [], fail_first
    def send(self, text, *a, **k): self.sent.append(text); return True
    def send_photo(self, *a, **k): return True
    def answer(self, text, ctx): return handle(text, ctx)
    def poll(self, offset=0, timeout=20):
        self.polls.append(timeout)
        if len(self.polls) <= self.fail_first: raise RuntimeError("secret-should-not-print")
        if self.incoming: return [{"text": self.incoming.pop(0)}], offset + 1
        self.clock.wait(timeout); return [], offset


def test_runner_answers_telegram_while_waiting_and_persists_pause(tmp_path):
    clock = Clock(); led = Ledger(tmp_path / "ledger.db"); tg = FakeTG(["أعطني ملخص السوق", "أوقف التنبيهات"], fail_first=1); tg.clock = clock
    m = Monitor(P110, Account(), led, tg, state_path=tmp_path / "s.json", paper=PaperAccount(led, Account(), now=clock.now()))
    out = []
    r = runner.Runner(m, tg, interval=60, state_path=tmp_path / "st.json", now_fn=clock.now, clock=clock, stop=clock, out=out.append)
    r.step_once(); r.wait(60)
    assert "القرار الحالي" in tg.sent[0] and NOTICE in tg.sent[0] and "أوقفت التنبيهات" in tg.sent[1] and NOTICE in tg.sent[1]
    assert m.alerts_on is False and json.loads((tmp_path / "st.json").read_text(encoding="utf-8"))["alerts_on"] is False
    assert r.offset == 2 and max(tg.polls) <= 10 and clock.t >= 60
    assert any(x.startswith("telegram (1): RuntimeError") for x in out) and not any("secret-should-not-print" in x for x in out)


def test_verify_ledger_command_and_single_instance_lock(tmp_path, capsys):
    r, m, led, out, clock = mk_runner(tmp_path, interval=900, max_steps=3); r.run(); led.db.close()
    db = tmp_path / "ledger.db"
    assert runner.main(["--verify-ledger", "--ledger", str(db)]) == 0 and "سليم" in capsys.readouterr().out
    con = sqlite3.connect(str(db)); con.execute("drop trigger decisions_no_update"); con.execute("update decisions set vetoes='[]' where seq=2")
    con.commit(); con.close()
    assert runner.main(["--verify-ledger", "--ledger", str(db)]) == 1 and "عُدّل" in capsys.readouterr().out
    assert runner.main(["--verify-ledger", "--ledger", str(tmp_path / "none.db")]) == 2
    a = runner.acquire_lock(tmp_path / "runner_lock.log"); assert a is not None
    assert runner.acquire_lock(tmp_path / "runner_lock.log") is None      # نسخة ثانية على السجل نفسه تُرفض
    a.close(); b = runner.acquire_lock(tmp_path / "runner_lock.log"); assert b is not None; b.close()
