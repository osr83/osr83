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


# ====================================================================== عدّ التسليم الفعلي، الرموز في الحالة، وتعريف واحد للتقارير
from btcpro import reports
from btcpro.paper import WAIT
from btcpro.recommendation import VETO_AR, Recommendation


class DeadTG:
    """عميل حي يفشل كما يفشل العميل الحقيقي: send يعيد False ولا يرفع، والسبب في last_error."""
    dry = False; last_error = "HTTP 403 Forbidden: bot was blocked by the user"
    def __init__(self, ok=False, photo_ok=True): self.ok, self.photo_ok, self.texts, self.photos, self.tagger = ok, photo_ok, [], [], None
    def send(self, text, *a, **k): self.texts.append(text); return self.ok
    def send_photo(self, path, *a, **k): self.photos.append(path); return self.photo_ok
    def answer(self, text, ctx): return handle(text, ctx)
    def poll(self, offset=0, timeout=20): self.clock.wait(timeout); return [], offset


def mk_live(tmp, tg, acct=None, start="2026-08-20 17:30"):
    led = Ledger(tmp / "ledger.db"); con = []; acct = acct or Account()
    m = Monitor(P110, acct, led, tg, state_path=tmp / "s.json", paper=PaperAccount(led, acct, now=ts(start)), console=con.append)
    return m, led, con


def steps(m, start="2026-08-20 17:30", end="2026-08-20 18:45"):
    t = ts(start)
    while t <= ts(end): m.step(t); t += timedelta(minutes=15)


def state(tmp): return json.loads((tmp / "s.json").read_text(encoding="utf-8"))


def test_failed_delivery_is_counted_as_failed_not_sent_and_announced_once(tmp_path):
    tg = DeadTG(); m, led, con = mk_live(tmp_path, tg); steps(m)
    assert m.outcomes[ISSUED] == 1 and len(tg.texts) >= 1 and any("SELL" in x for x in tg.texts)
    assert m.sent == 0 and m.send_failed == len(tg.texts) and m.delivery_down is True and tg.photos == []
    assert len(con) == 1 and "تعذر تسليم رسالة إلى Telegram" in con[0] and "403" in con[0]        # إشعار واحد مهما تكرر الفشل
    rid = led.db.execute("select id from recs").fetchone()[0]
    sysrows = [dict(r) for r in led.db.execute("select * from decisions where kind='SYSTEM' and outcome='DELIVERY_FAILED'")]
    assert len(sysrows) == 1 and sysrows[0]["rec_id"] == rid and led.stats()["total"] == 1          # التوصية باقية في السجل ومعلَّمة "لم تُسلَّم"
    st = state(tmp_path)
    assert st["telegram"] == {"dry": False, "sent": 0, "failed": m.send_failed, "photo_failed": 0, "delivery_down": True}
    assert st["connections"]["Telegram"] == "delivery failing"
    n = m.send_failed; tg.ok = True
    assert m._say("رسالة بعد العودة") is True and m.sent == 1 and m.send_failed == n and m.delivery_down is False
    assert len(con) == 2 and "عاد تسليم رسائل Telegram" in con[1] and f"{n} رسالة" in con[1]
    assert m._say("ثانية") is True and len(con) == 2 and m.sent == 2
    tg.ok = False
    assert m._say("أ") is False and m._say("ب") is False and m.send_failed == n + 2 and len(con) == 3   # إشعار واحد لكل انقطاع
    assert led.verify_chain()["ok"]


def test_delivery_accounting_photo_raising_client_and_paused_alerts(tmp_path):
    tg = DeadTG(ok=True, photo_ok=False); m, led, con = mk_live(tmp_path, tg)
    assert m.deliver("نص", photo="chart.png") is True and (m.sent, m.send_failed, m.photo_failed) == (1, 0, 1) and con == []
    assert m.deliver("نص بلا صورة") is True and tg.photos == ["chart.png"] and m.photo_failed == 1
    class Boom(DeadTG):
        def send(self, text, *a, **k): raise RuntimeError("boom")
    (tmp_path / "b").mkdir(); m2, led2, con2 = mk_live(tmp_path / "b", Boom())
    assert m2.deliver("x") is False and (m2.sent, m2.send_failed) == (0, 1) and len(con2) == 1      # عميل يرفع: فشل تسليم لا خطأ داخلي
    (tmp_path / "c").mkdir(); dead = DeadTG(); m3, led3, con3 = mk_live(tmp_path / "c", dead); m3.alerts_on = False
    steps(m3)                                                                                       # التنبيهات موقوفة: لا محاولة ولا "فشل"
    assert m3.outcomes[ISSUED] == 1 and dead.texts == [] and (m3.sent, m3.send_failed) == (0, 0) and con3 == []
    assert led3.db.execute("select count(*) from decisions where outcome='DELIVERY_FAILED'").fetchone()[0] == 0
    assert m3._say("x") is False
    m4, tg4 = mk(tmp_path, P110); steps(m4)                                                          # dry-run: يُعدّ مرسلًا (مكتوب في outbox)
    assert m4.sent == len(lines(tmp_path)) >= 1 and m4.send_failed == 0 and state(tmp_path)["connections"]["Telegram"] == "dry-run"


def test_runner_retries_report_until_delivered_and_summary_counts_failures(tmp_path):
    clock = Clock("2026-08-20 19:05"); tg = DeadTG(); tg.clock = clock                               # 23:05 الإمارات، الخميس
    led = Ledger(tmp_path / "ledger.db")
    m = Monitor(P110, Account(), led, tg, state_path=tmp_path / "s.json", paper=PaperAccount(led, Account(), now=clock.now()))
    out = []
    r = runner.Runner(m, tg, interval=900, state_path=tmp_path / "st.json", now_fn=clock.now, clock=clock, stop=clock, out=out.append)
    r.step_once()
    assert any("التقرير اليومي" in x for x in tg.texts) and r.state["last_daily"] is None and r.reports_sent == []
    assert sum("تعذر تسليم رسالة إلى Telegram" in x for x in out) == 1
    clock.wait(900); r.step_once()                                                                   # ما زال فاشلًا: يُعاد، ولا إشعار ثانٍ
    assert r.state["last_daily"] is None and sum("تعذر تسليم" in x for x in out) == 1 and m.sent == 0
    failed = m.send_failed; assert failed == len(tg.texts) >= 2
    tg.ok = True; clock.wait(900); r.step_once()
    assert r.state["last_daily"] == "2026-08-20" and r.reports_sent == ["daily"] and sum("عاد تسليم" in x for x in out) == 1
    clock.wait(900); r.step_once(); assert r.reports_sent == ["daily"]                               # مرة واحدة بعد الوصول
    s = r.finish()
    assert s["telegram"] == {"sent": m.sent, "failed": failed, "photo_failed": 0, "poll_errors": 0} and m.sent >= 1 and s["ledger_ok"]


def test_runner_lines_and_summary_carry_veto_codes(tmp_path):
    r, m, led, out, clock = mk_runner(tmp_path, interval=900, max_steps=4)                           # 17:30 … 18:15
    s = r.run()
    cyc = [x for x in s["decision_rows"] if x["kind"] == "CYCLE"]
    assert [x["veto_codes"] for x in cyc] == [["TREND_DISAGREE"], ["TREND_DISAGREE"], [], ["LOW_CONFLUENCE"]]
    assert "| [TREND_DISAGREE] اتجاه 4h و1h غير متفقين" in out[0] and "[" not in out[2].split("سجل القرارات")[1]
    assert s["veto_codes"] == dict(m.veto_counts) == {"TREND_DISAGREE": 2, "LOW_CONFLUENCE": 1}
    assert s["telegram"]["failed"] == 0 and s["telegram"]["sent"] == m.sent == len(lines(tmp_path))


def test_weekly_report_goes_through_send_due_reports_with_fingerprint_once(tmp_path):
    r, m, led, out, clock = mk_runner(tmp_path, clock=Clock("2026-08-23 18:45"), interval=900)       # الأحد 22:45 الإمارات
    r.step_once(); assert r.reports_sent == [] and r.state["last_weekly"] is None
    clock.wait(1200); r.step_once()                                                                  # 23:05
    assert r.reports_sent == ["daily", "weekly"] and r.state["last_weekly"] == "2026-08-23" == r.state["last_daily"]
    wk = [x for x in lines(tmp_path) if "التقرير الأسبوعي" in x]
    assert len(wk) == 1 and "من 2026-08-17 إلى 2026-08-23" in wk[0] and NOTICE in wk[0]
    assert "سلامة السجل: سليم" in wk[0] and "بصمة الرأس: D" in wk[0] and "الرصيد الورقي" in wk[0]
    assert reports.weekly_report(led, clock.now()) in wk[0]                                          # النص هو نص reports نفسه
    assert led.verify_chain(wk[0].split("بصمة الرأس: ")[1].split()[0])["ok"]
    assert json.loads((tmp_path / "runner_state.json").read_text(encoding="utf-8"))["last_weekly"] == "2026-08-23"
    clock.wait(900); r.step_once(); led.db.close()
    r2, m2, led2, *_ = mk_runner(tmp_path, clock=Clock("2026-08-23 19:50")); r2.step_once()           # إعادة تشغيل في الليلة نفسها
    assert sum("التقرير الأسبوعي" in x for x in lines(tmp_path)) == 1 and r2.reports_sent == []
    led2.db.close(); r3, m3, *_ = mk_runner(tmp_path, clock=Clock("2026-08-24 19:10")); r3.step_once()   # الاثنين: يومي فقط
    assert r3.reports_sent == ["daily"] and sum("التقرير الأسبوعي" in x for x in lines(tmp_path)) == 1


def closed_trade(led, rid, opened, closed, win=True):
    """توصية شراء صادرة عبر سجل القرارات ثم مغلقة في وقت محدد: ربح (TP3) أو خسارة (SL)."""
    r = Recommendation(id=rid, ts=opened, decision="BUY", price=100.0, entry_lo=99, entry_hi=101, sl=95, tps=[105, 110, 115],
                       lot=0.01, loss_usd=0.05, usd_per_point=0.01, cost_usd=0.0, valid_until=opened + timedelta(hours=1))
    led.record_decision(opened, decision="BUY", outcome=ISSUED, rec_id=rid, commit=False); led.add(r)
    led.update(100, 100, opened + timedelta(minutes=5))
    led.update(116, 100, closed) if win else led.update(100, 94, closed)


def test_today_and_week_answers_are_the_report_texts_on_uae_calendar_days(tmp_path):
    led = Ledger(tmp_path / "ledger.db"); PaperAccount(led, Account(), now=ts("2026-08-13 00:00"))
    closed_trade(led, "c", ts("2026-08-14 09:00"), ts("2026-08-14 10:00"))               # 14:00 الإمارات يوم 14: خارج أسبوع 15–21
    closed_trade(led, "d", ts("2026-08-14 20:00"), ts("2026-08-14 21:00"), win=False)    # 01:00 الإمارات يوم 15: داخل الأسبوع
    closed_trade(led, "a", ts("2026-08-20 18:30"), ts("2026-08-20 19:30"))               # 23:30 الإمارات يوم 20: أمس
    closed_trade(led, "b", ts("2026-08-20 20:00"), ts("2026-08-20 20:30"))               # 00:30 الإمارات يوم 21: اليوم
    tg = Telegram(token="", chat_id="", outbox=tmp_path / "o.jsonl")
    m = Monitor(P110, Account(), led, tg, state_path=tmp_path / "s.json", paper=PaperAccount(led, Account(), now=ts("2026-08-21 05:00")))
    now = ts("2026-08-21 05:00"); a = Assistant(m, lambda: now)                           # 09:00 الإمارات، الجمعة 21
    today = handle("نتائج اليوم", a)
    assert reports.daily_report(led, now) in today and today.startswith("نتائج اليوم (افتراضية)")
    assert "اليوم: الجمعة 2026-08-21 بتوقيت الإمارات" in today and "الصفقات المغلقة: 1 —" in today      # نافذة 24 ساعة كانت ستعدّ 2
    assert "الرصيد الورقي" in today and today.count(NOTICE) == 1 and "ليست دليل ربحية" in today
    week = handle("أعطني نتائج الأسبوع", a)
    assert reports.weekly_report(led, now) in week and week.startswith("نتائج الأسبوع (افتراضية)")
    assert "من 2026-08-15 إلى 2026-08-21" in week and "الصفقات المغلقة: 3 —" in week                    # 7 أيام × 24 ساعة كانت ستعدّ 4
    assert "خاسرة 1" in week and week.count(NOTICE) == 1 and "عينة صغيرة" in week
    s = reports.period_stats(led, ts("2026-08-20 20:00"), ts("2026-08-21 20:00"))         # يوم الإمارات 21 = [20:00 UTC, 20:00 UTC)
    assert s["closed"] == 1 and reports.period_stats(led, now - timedelta(hours=24), now)["closed"] == 2
    assert handle("أعطني نتائج توصيات اليوم", a) == today


def test_exported_state_has_mode_codes_rejections_and_ledger_fingerprint(tmp_path):
    acct = Account(min_lot=1.0, lot_step=1.0)                                             # أقل لوت يتجاوز 1% من 1000: رفضان
    tg = Telegram(token="", chat_id="", outbox=tmp_path / "o.jsonl"); m, led, con = mk_live(tmp_path, tg, acct); steps(m)
    st = state(tmp_path)
    assert st["mode"] == "paper" and NOTICE in st["price_notice"] and st["price_gate"] is None and st["source"] == "synthetic"
    assert st["outcomes"] == dict(m.outcomes) == {WAIT: 4, REJECTED: 2} == st["outcomes_total"]
    assert st["veto_codes"] == dict(m.veto_counts) and st["veto_codes"]["RISK_MIN_LOT"] == 2
    assert st["veto_labels"] == {c: VETO_AR[c] for c in st["veto_codes"]}
    assert st["strategy"] == {"id": "mtf_confluence_v1", "maturity": "تجريبية — غير مثبتة"}
    head = led.chain_head()
    assert st["ledger"] == {"anchor": head["anchor"], "decisions": head["decisions"], "events": head["events"]}
    assert st["ledger_anchor"] == head["anchor"] and led.verify_chain(st["ledger"]["anchor"])["ok"]
    assert st["risk"]["halted"] is False and st["risk"]["consecutive_losses"] == 0 and st["balance0"] == 1000.0
    assert st["telegram"] == {"dry": True, "sent": m.sent, "failed": 0, "photo_failed": 0, "delivery_down": False}
    rej = st["rejected"]
    assert len(rej) == 2 and rej[0]["seq"] > rej[1]["seq"] and all(r["outcome"] == REJECTED and r["codes"] == ["RISK_MIN_LOT"] for r in rej)
    for r in rej:
        s = r["setup"]
        assert any("الحد الأدنى للوت" in x for x in r["reasons"]) and s["side"] == "SELL" and s["lot"] == 0.0 and s["min_lot"] == 1.0
        assert 0 < s["lot_needed"] < 1.0 and s["min_lot_loss_usd"] > s["risk_target_usd"] == 10.0 and len(s["tps"]) == 3
    assert st["decision"]["decision"] == "WAIT" and st["decision"]["veto_codes"] and "candidate" in st["decision"]
    led.db.close()
    led2 = Ledger(tmp_path / "ledger.db")                                                 # جلسة جديدة: عدّاد الجلسة يبدأ من صفر، وإجمالي السجل يبقى
    m2 = Monitor(P110, acct, led2, tg, state_path=tmp_path / "s.json", paper=PaperAccount(led2, acct, now=ts("2026-08-20 19:00")))
    m2.step(ts("2026-08-20 19:00")); st2 = state(tmp_path)
    assert sum(st2["outcomes"].values()) == 1 and st2["outcomes_total"][REJECTED] == 2 and sum(st2["outcomes_total"].values()) == 7
    assert len(st2["rejected"]) == 2 and st2["ledger"]["decisions"] > st["ledger"]["decisions"]


def test_price_gate_block_is_coded_and_keeps_the_candidate(tmp_path):
    m, led, row = gated(tmp_path, FakeExness(age=95.0))                                   # تيك Exness عمره 95 ثانية: البوابة تحجب
    assert row["outcome"] == PRICE_GATE and row["rejected"] == 1 and json.loads(row["vetoes"])
    assert json.loads(row["extra"])["veto_codes"] == ["PRICE_GATE"] * len(json.loads(row["vetoes"]))
    rec = m.last_rec
    assert rec.decision == "WAIT" and set(rec.veto_codes) == {"PRICE_GATE"} and rec.candidate["refused_by"] == ["PRICE_GATE"]
    assert rec.candidate["side"] == "SELL" and rec.candidate["hypothetical"] is True and m.veto_counts["PRICE_GATE"] == 1
    st = state(tmp_path); assert st["price_gate"]["ok"] is False and st["rejected"][0]["codes"] == ["PRICE_GATE"]


class Frozen:
    """مزوّد ثابت للاختبار: يعيد شموع لحظة معروفة مهما كانت ساعة الجهاز."""
    name = "synthetic"
    def frames(self, now): return P110.frames(pd.Timestamp("2026-08-20 17:30", tz="UTC"))
    def last_price(self, now): return P110.last_price(ts("2026-08-20 17:30"))


def test_data_dir_option_keeps_all_runtime_files_in_one_folder(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "build_source", lambda source, **kw: (Frozen(), Account(), None, None))
    monkeypatch.setattr(runner.signal, "signal", lambda *a, **k: None)                    # لا نغيّر معالجات إشارات pytest
    d = tmp_path / "run"
    assert runner.main(["--source", "binance", "--once", "--dry-telegram", "--data-dir", str(d), "--paper-balance", "1000"]) == 0
    out = capsys.readouterr().out
    for name in ("ledger.db", "runner_state.json", "outbox.jsonl", "state.json", "dashboard.html", "runner_lock.log"):
        assert (d / name).exists(), name
    assert "رموز الفيتو في هذه الجلسة" in out and "رسائل Telegram: وصلت 2 (محاكاة: كُتبت في outbox) | لم تصل 0" in out
    assert "سلامة السجل: سليم" in out and "الرصيد الورقي: بداية 1,000.00$" in out and str(d / "outbox.jsonl") in out
    box = [json.loads(l)["text"] for l in (d / "outbox.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "بدأ المراقب" in box[0] and "توقف المراقب" in box[-1] and all(NOTICE in x for x in box)
    st = json.loads((d / "state.json").read_text(encoding="utf-8")); html = (d / "dashboard.html").read_text(encoding="utf-8")
    assert st["mode"] == "paper" and st["decision"]["veto_codes"] and 'dir="rtl"' in html
    assert runner.main(["--verify-ledger", "--data-dir", str(d)]) == 0 and "سليم" in capsys.readouterr().out
