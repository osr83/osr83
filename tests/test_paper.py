"""التداول الورقي: رصيد افتراضي مستقل، سجل قرارات كامل (انتظار/رفض/إصدار)، نضج الاستراتيجية، واستعادة الحواجز.
البيانات اصطناعية (SyntheticProvider): تثبت أن الآلية تعمل، ولا تقول شيئًا عن ربحية أي استراتيجية."""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
import pytest
from btcpro.config import Account, load_account, EXAMPLE_PATH
from btcpro.data_sources import SyntheticProvider
from btcpro.engine import analyze
from btcpro.ledger import Ledger
from btcpro.monitor import Assistant, Monitor
from btcpro.paper import (HALT_ACK, ISSUED, PAPER_START, REGISTRY_PATH, REJECTED, SUPPRESSED_OPEN, WAIT, PaperAccount,
                          load_registry, maturity_of, setup_of, stamp, would_be_setup)
from btcpro.recommendation import APPROVED, DEFAULT_STRATEGY_ID, EXPERIMENTAL, Recommendation, format_ar
from btcpro.telegram_bot import Telegram, handle

PROV = SyntheticProvider(days=110, seed=7)          # نافذة معروفة: إعداد بيع عند 18:00 و18:30 يوم 2026-08-20
T0 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
M = lambda n: timedelta(minutes=n)
ts = lambda s: pd.Timestamp(s, tz="UTC").to_pydatetime()


def mk(tmp, acct=None, *, balance=None, mode="paper", ledger=None, **kw):
    acct = acct or Account()
    led = ledger or Ledger(tmp / "ledger.db")
    paper = PaperAccount(led, acct, mode=mode, balance=balance, now=ts("2026-08-20 17:00"))
    tg = Telegram(token="", chat_id="", outbox=tmp / "o.jsonl")
    return Monitor(PROV, acct, led, tg, state_path=tmp / "s.json", paper=paper, **kw), led, paper


def run(mon, start="2026-08-20 17:30", end="2026-08-20 18:45", step=15):
    t = ts(start)
    while t <= ts(end):
        mon.step(t); t += M(step)


def texts(tmp):
    p = tmp / "o.jsonl"
    return [json.loads(l)["text"] for l in p.read_text(encoding="utf-8").splitlines() if "text" in json.loads(l)] if p.exists() else []


def rows(led, where="1=1"):
    return [dict(r) for r in led.db.execute(f"select * from decisions where {where} order by seq")]


def trade(led, rid, when, win: bool):
    """توصية شراء صادرة عبر سجل القرارات ثم مغلقة: ربح (TP3) أو خسارة (SL)."""
    r = Recommendation(id=rid, ts=when, decision="BUY", price=100.0, entry_lo=99, entry_hi=101, sl=95, tps=[105, 110, 115],
                       lot=1.0, loss_usd=50.0, usd_per_point=10.0, cost_usd=0.0, valid_until=when + timedelta(hours=1))
    led.record_decision(when, decision="BUY", outcome=ISSUED, rec_id=rid, commit=False); led.add(r)
    led.update(100, 100, when + M(5))
    led.update(116, 100, when + M(10)) if win else led.update(100, 94, when + M(10))


# ------------------------------------------------------------------ سجل الاعتماد والوسم
def test_registry_starts_empty_so_everything_is_experimental():
    assert load_registry(REGISTRY_PATH) == {}, "السجل المرفوع يجب أن يبقى فارغًا حتى تجتاز استراتيجية كل البوابات"
    assert json.loads(Path(REGISTRY_PATH).read_text(encoding="utf-8"))["approved"] == []
    assert maturity_of(DEFAULT_STRATEGY_ID) == EXPERIMENTAL == "تجريبية — غير مثبتة"
    assert Recommendation(id="x", ts=T0, decision="WAIT").maturity == EXPERIMENTAL


@pytest.mark.parametrize("content", [
    None, "not json", "[]", '{"approved": "mtf_confluence_v1"}', '{"approved": ["mtf_confluence_v1"]}',
    '{"approved": [{"strategy_id": "mtf_confluence_v1"}]}',
    '{"approved": [{"strategy_id": "mtf_confluence_v1", "approved_on": "2027-01-01", "evidence": "x", "gates_passed": [1,2,3,4,5,6]}]}',
    '{"approved": [{"strategy_id": "mtf_confluence_v1", "approved_on": "", "evidence": "x", "gates_passed": [1,2,3,4,5,6,7]}]}',
    '{"approved": [{"strategy_id": "other", "approved_on": "2027-01-01", "evidence": "x", "gates_passed": [1,2,3,4,5,6,7]}]}',
])
def test_broken_or_incomplete_registry_never_approves(tmp_path, content):
    p = tmp_path / "reg.json"
    if content is not None: p.write_text(content, encoding="utf-8")
    assert maturity_of("mtf_confluence_v1", p) == EXPERIMENTAL


def test_complete_registry_entry_approves_only_that_strategy(tmp_path):
    p = tmp_path / "reg.json"
    p.write_text(json.dumps({"approved": [{"strategy_id": "s1", "approved_on": "2027-01-01", "evidence": "research/x.md",
                                           "gates_passed": [7, 6, 5, 4, 3, 2, 1]}]}), encoding="utf-8")
    assert maturity_of("s1", p) == APPROVED and maturity_of("s2", p) == EXPERIMENTAL
    r = stamp(Recommendation(id="x", ts=T0, decision="WAIT"), "s1", p); assert (r.strategy_id, r.maturity) == ("s1", APPROVED)


def test_label_and_strategy_appear_in_every_arabic_message():
    buy = Recommendation(id="x", ts=T0, decision="BUY", price=100, price_source="exness-mt5", entry_lo=99, entry_hi=101, sl=95,
                         tps=[105, 110, 115], lot=0.01, loss_usd=1.2, profit_usd=[0.5, 1, 1.5], rr=[1, 2, 3], valid_until=T0 + M(60))
    wait = Recommendation(id="w", ts=T0, decision="WAIT", vetoes=["سبب"], price_source="exness-mt5")
    for r in (buy, wait):
        s = format_ar(r)
        assert "تجريبية — غير مثبتة" in s and DEFAULT_STRATEGY_ID in s and "الاستراتيجية:" in s
    assert "لم تثبت ربحيتها" in format_ar(buy)
    buy.maturity = APPROVED; s = format_ar(buy)
    assert "معتمدة" in s and "تجريبية" not in s


# ------------------------------------------------------------------ الرصيد الورقي
def test_paper_balance_defaults_to_1000_and_is_independent_of_real_balance(tmp_path):
    assert Account().paper_balance == 1000.0 and load_account(EXAMPLE_PATH).paper_balance == 1000.0
    for real in (100.0, 37.5, 250000.0):
        p = PaperAccount(Ledger(), Account(balance=real), now=T0)
        assert p.start_balance == 1000.0 and p.equity == 1000.0 and p.sizing_account().balance == 1000.0
    p = PaperAccount(Ledger(), Account(balance=100.0, paper_balance=2500.0), now=T0); assert p.sizing_account().balance == 2500.0
    p = PaperAccount(Ledger(), Account(balance=100.0), balance=400.0, now=T0); assert p.sizing_account().balance == 400.0
    p = PaperAccount(Ledger(), Account(balance=100.0), mode="account", now=T0); assert p.sizing_account().balance == 100.0
    for bad in (0, -5, float("nan"), float("inf")):
        with pytest.raises(ValueError): PaperAccount(Ledger(), Account(), balance=bad, now=T0)


def test_balance_changes_are_journaled_as_new_epochs(tmp_path):
    led = Ledger(tmp_path / "l.db")
    a = PaperAccount(led, Account(), now=T0); assert a.new_epoch
    b = PaperAccount(led, Account(), now=T0 + M(1)); assert not b.new_epoch and b.epoch_seq == a.epoch_seq
    c = PaperAccount(led, Account(paper_balance=5000.0), now=T0 + M(2)); assert c.new_epoch
    d = PaperAccount(led, Account(paper_balance=5000.0), now=T0 + M(3), reset=True); assert d.new_epoch
    e = PaperAccount(led, Account(paper_balance=5000.0), mode="account", now=T0 + M(4)); assert e.new_epoch and e.start_balance == 100.0
    r = rows(led, f"outcome='{PAPER_START}'")
    assert [(x["kind"], x["mode"], x["balance"]) for x in r] == [("ACCOUNT", "paper", 1000.0), ("ACCOUNT", "paper", 5000.0),
                                                                  ("ACCOUNT", "paper", 5000.0), ("ACCOUNT", "account", 100.0)]
    assert json.loads(r[1]["extra"])["previous_balance"] == 1000.0 and json.loads(r[2]["extra"])["reset"] is True
    assert led.verify_chain()["ok"]


def test_sizing_uses_current_paper_equity_and_live_spread(tmp_path):
    led = Ledger(); p = PaperAccount(led, Account(), now=T0)
    trade(led, "l1", T0, win=False); p.restore()
    assert p.equity == 950.0 and p.sizing_account().balance == 950.0 and p.sizing_account().spread == 6.4
    assert p.sizing_account(spread=11.5).spread == 11.5 and p.sizing_account(spread=0).spread == 6.4
    assert "950.00$" in p.summary_ar() and "الرصيد الورقي" in p.summary_ar()


def test_guards_survive_restart_and_halt_needs_a_journaled_ack(tmp_path):
    led = Ledger(tmp_path / "l.db"); acct = Account(max_consecutive_losses=3, max_drawdown_pct=0.5, daily_loss_limit_pct=0.9)
    p = PaperAccount(led, acct, now=T0)
    trade(led, "w1", T0, win=True)
    for i in range(3): trade(led, f"l{i}", T0 + timedelta(hours=1 + i), win=False)
    led.db.close()
    led = Ledger(tmp_path / "l.db"); p = PaperAccount(led, acct, now=T0 + timedelta(hours=6))      # إعادة تشغيل
    assert not p.new_epoch and p.equity == 1000.0 + 150.0 - 150.0 and p.guard.consec_losses == 3 and p.guard.peak == 1150.0
    halted, why = p.halted(T0 + timedelta(hours=6)); assert halted and "خسائر متتالية" in why
    assert p.ack_halt(T0 + timedelta(hours=7)) is True and not p.halted(T0 + timedelta(hours=7))[0]
    assert p.ack_halt(T0 + timedelta(hours=7)) is False                                            # لا إقرار بلا توقف
    led.db.close()
    led = Ledger(tmp_path / "l.db"); p = PaperAccount(led, acct, now=T0 + timedelta(hours=8))      # الإقرار يبقى بعد إعادة التشغيل
    assert p.guard.consec_losses == 0 and not p.halted(T0 + timedelta(hours=8))[0]
    assert len(rows(led, f"outcome='{HALT_ACK}'")) == 1 and led.verify_chain()["ok"]
    trade(led, "l9", T0 + timedelta(hours=9), win=False); p.restore(); assert p.guard.consec_losses == 1


def test_drawdown_halt_persists_until_a_new_paper_epoch(tmp_path):
    led = Ledger(tmp_path / "l.db"); acct = Account(max_consecutive_losses=99, max_drawdown_pct=0.10, daily_loss_limit_pct=0.99)
    PaperAccount(led, acct, now=T0)
    for i in range(2): trade(led, f"l{i}", T0 + timedelta(days=i), win=False)                      # -100$ = 10% من 1000
    p = PaperAccount(led, acct, now=T0 + timedelta(days=3))
    assert p.halted(T0 + timedelta(days=3)) == (True, "بلغ التراجع من القمة حد 10%")
    assert p.ack_halt(T0 + timedelta(days=3)) is False and p.halted(T0 + timedelta(days=3))[0]     # الإقرار لا يرفع توقف التراجع
    fresh = PaperAccount(led, acct, now=T0 + timedelta(days=4), reset=True)
    assert fresh.equity == 1000.0 and not fresh.halted(T0 + timedelta(days=4))[0]
    assert led.stats()["closed"] == 2 and led.stats()["net_pnl"] == -100.0                         # الخسائر السابقة تبقى في السجل


# ------------------------------------------------------------------ كل دورة قرار تُسجَّل
def test_every_decision_cycle_is_recorded_including_wait_with_reasons(tmp_path):
    mon, led, paper = mk(tmp_path); run(mon)
    cyc = rows(led, "kind='CYCLE'")
    assert len(cyc) == mon.analyses == 6
    assert [c["outcome"] for c in cyc] == [WAIT, WAIT, ISSUED, WAIT, SUPPRESSED_OPEN, WAIT]
    for c in cyc:
        assert c["source"] == "synthetic" and c["mode"] == "paper" and c["price"] > 0 and c["balance"] == 1000.0
        assert c["strategy_id"] == DEFAULT_STRATEGY_ID and c["maturity"] == EXPERIMENTAL and len(c["hash"]) == 64
    waits = [c for c in cyc if c["outcome"] == WAIT]
    assert all(json.loads(c["vetoes"]) and c["setup"] is None and c["rejected"] == 0 and c["rec_id"] is None for c in waits)
    assert "غير متفقين" in waits[0]["vetoes"] and "توافق الإشارات غير كافٍ" in waits[2]["vetoes"]
    assert led.verify_chain()["ok"]


def test_issued_recommendation_row_links_to_immutable_rec_with_label(tmp_path):
    mon, led, paper = mk(tmp_path); run(mon)
    d = rows(led, f"outcome='{ISSUED}'"); assert len(d) == 1
    rec = dict(led.db.execute("select * from recs").fetchone()); setup = json.loads(d[0]["setup"])
    assert d[0]["rec_id"] == rec["id"] and d[0]["decision"] == rec["side"] == setup["side"] == "SELL" and d[0]["rejected"] == 0
    assert (setup["sl"], setup["entry_lo"], setup["entry_hi"], setup["tps"][2], setup["lot"]) == (rec["sl"], rec["entry_lo"], rec["entry_hi"], rec["tp3"], rec["lot"])
    assert rec["strategy_id"] == DEFAULT_STRATEGY_ID and rec["maturity"] == EXPERIMENTAL and rec["kind"] == "virtual"
    assert rec["loss_usd"] <= 1000.0 * 0.01 + 1e-9 and rec["lot"] == 0.09                          # اللوت محسوب على 1000 الورقية لا على 100 الحقيقية
    sent = [t for t in texts(tmp_path) if "SELL" in t]
    assert len(sent) == 1 and "تجريبية — غير مثبتة" in sent[0] and DEFAULT_STRATEGY_ID in sent[0] and "افتراضية" in sent[0]
    dup = rows(led, f"outcome='{SUPPRESSED_OPEN}'")[0]                                              # إشارة ثانية أثناء صفقة مفتوحة: تُسجَّل ولا تصدر
    assert dup["decision"] == "SELL" and json.loads(dup["setup"])["side"] == "SELL" and dup["rec_id"] is None and led.stats()["total"] == 1


def test_risk_manager_rejection_is_recorded_with_reason_and_would_be_setup(tmp_path):
    acct = Account(min_lot=1.0, lot_step=1.0)                          # أقل لوت أكبر مما تسمح به مخاطرة 1% من 1000
    mon, led, paper = mk(tmp_path, acct); run(mon)
    rej = rows(led, f"outcome='{REJECTED}'")
    assert len(rej) == 2 and led.stats()["total"] == 0 and not [t for t in texts(tmp_path) if "SELL" in t]
    for r in rej:
        s = json.loads(r["setup"]); v = json.loads(r["vetoes"])
        assert r["decision"] == "WAIT" and r["rejected"] == 1 and r["rec_id"] is None
        assert any("رفض إدارة المخاطر" in x and "الحد الأدنى للوت" in x for x in v)
        assert s["side"] == "SELL" and s["hypothetical"] is True and s["sl"] > s["px"] > s["tps"][0] > s["tps"][1] > s["tps"][2]
        assert s["lot"] == 0.0 and s["risk_target_usd"] == 10.0 and s["min_lot_loss_usd"] > 10.0
    (tmp_path / "b").mkdir(); good, led2, _ = mk(tmp_path / "b", Account()); run(good)
    issued = json.loads(rows(led2, f"outcome='{ISSUED}'")[0]["setup"]); first = json.loads(rej[0]["setup"])
    for k in ("side", "sl", "entry_lo", "entry_hi", "tps"):            # الإعداد المرفوض هو نفسه ما كان سيصدر لو سمح اللوت
        assert first[k] == issued[k], k


def test_account_mode_uses_configured_balance_and_rejects_on_small_account(tmp_path):
    mon, led, paper = mk(tmp_path, Account(balance=100.0), mode="account"); run(mon, end="2026-08-20 18:00")
    last = rows(led, "kind='CYCLE'")[-1]
    assert last["outcome"] == REJECTED and last["mode"] == "account" and last["balance"] == 100.0
    assert "خسارة 1.06$" in last["vetoes"] and json.loads(last["setup"])["side"] == "SELL"


def test_guard_veto_after_halt_still_records_the_would_be_setup(tmp_path):
    led = Ledger(tmp_path / "ledger.db"); PaperAccount(led, Account(), now=ts("2026-08-19 00:00"))
    for i in range(3): trade(led, f"l{i}", ts("2026-08-19 01:00") + timedelta(hours=i), win=False)
    acct = Account(max_drawdown_pct=0.9, daily_loss_limit_pct=0.9)
    mon, led, paper = mk(tmp_path, acct, ledger=led); run(mon, end="2026-08-20 18:00")
    last = rows(led, "kind='CYCLE'")[-1]
    assert last["outcome"] == REJECTED and "خسائر متتالية" in last["vetoes"] and json.loads(last["setup"])["side"] == "SELL"
    assert led.stats()["total"] == 3 and last["equity"] == 850.0


def test_would_be_setup_skips_probe_when_no_setup_existed():
    calls = []
    spy = lambda *a, **k: calls.append(1) or analyze(*a, **k)
    now = ts("2026-08-20 17:30"); fr = PROV.frames(pd.Timestamp(now)); acct = Account(balance=1000)
    r = analyze(fr, acct, now, 1.0); assert r.decision == "WAIT"
    assert would_be_setup(fr, acct, now, 1.0, r, analyze_fn=spy) is None and calls == []
    now = ts("2026-08-20 18:00"); fr = PROV.frames(pd.Timestamp(now))
    r = analyze(fr, acct, now, 1.0, events=[{"title": "CPI", "time": now + M(20)}]); assert r.decision == "WAIT" and r.news
    s = would_be_setup(fr, acct, now, 1.0, r, analyze_fn=spy)
    assert calls == [1] and s["side"] == "SELL" and s["hypothetical"] and s["lot"] > 0             # فيتو الأخبار: الإعداد موجود ومسجَّل
    r2 = analyze(fr, acct, now, 1.0); assert setup_of(r2)["sl"] == s["sl"] and would_be_setup(fr, acct, now, 1.0, r2)["lot"] == r2.lot


# ------------------------------------------------------------------ إعادة التشغيل والإلغاء
def test_restart_resumes_same_ledger_without_duplicates_or_skipped_bars(tmp_path):
    mon, led, paper = mk(tmp_path); run(mon, end="2026-08-20 18:00")
    assert led.stats()["open"] == 1 and led.meta_get("last_bar_ts") == "2026-08-20T17:55:00+00:00"
    assert led.db.execute("select status from recs").fetchone()[0] == "PENDING"
    led.db.close()
    mon2, led2, paper2 = mk(tmp_path)                                   # عملية جديدة على الملف نفسه بعد توقف 15 ساعة
    assert not paper2.new_epoch and str(mon2.last_bar_ts) == "2026-08-20 17:55:00+00:00" and "SELL" in mon2.last_sent
    run(mon2, start="2026-08-21 09:00", end="2026-08-21 09:00")
    events = lambda L: [tuple(e) for e in L.db.execute("select rec_id, ts, type, price, pnl from events order by id")]
    (tmp_path / "ref").mkdir(); ref, ledr, _ = mk(tmp_path / "ref")     # مرجع بلا توقف
    run(ref, end="2026-08-21 09:00")
    assert events(led2) == events(ledr)                                 # شموع فترة التوقف عولجت كلها بالترتيب: الدخول ثم الأهداف
    assert [e[2] for e in events(led2)] == ["ISSUED", "ENTRY", "TP1", "TP2", "CLOSED_TP3"]
    assert led2.db.execute("select closed_ts from recs").fetchone()[0] == "2026-08-21T08:00:00+00:00"
    assert abs(paper2.equity - ref.guard.equity) < 1e-9 and led2.stats()["total"] == 1 and led2.verify_chain()["ok"]


def test_cancel_keeps_the_record_and_books_the_result_of_an_active_trade(tmp_path):
    mon, led, paper = mk(tmp_path); run(mon, end="2026-08-20 18:05", step=5)
    assert led.db.execute("select status from recs").fetchone()[0] == "ACTIVE"
    bot = Assistant(mon, lambda: ts("2026-08-20 18:20"))
    reply = handle("هل ألغي التوصية السابقة؟", bot)
    row = led.db.execute("select status, pnl, exit_price from recs").fetchone()
    assert row["status"] == "CLOSED_MANUAL" and row["pnl"] is not None and "أُغلقت افتراضيًا" in reply and "تبقى في السجل" in reply
    assert led.stats()["total"] == 1 and led.stats()["closed"] == 1 and abs(paper.equity - (1000.0 + row["pnl"])) < 1e-9
    assert handle("هل ألغي التوصية السابقة؟", bot) == "لا توجد توصية مفتوحة لإلغائها." and led.verify_chain()["ok"]


def test_cancel_of_pending_recommendation_marks_it_cancelled(tmp_path):
    mon, led, paper = mk(tmp_path)
    r = Recommendation(id="p1", ts=ts("2026-08-20 18:00"), decision="BUY", price=1.0, entry_lo=1, entry_hi=2, sl=0.5, tps=[3, 4, 5],
                       lot=0.01, loss_usd=1.0, valid_until=ts("2026-08-20 19:00"))
    led.add(r)
    reply = Assistant(mon, lambda: ts("2026-08-20 18:01")).cancel_last()
    assert "أُلغيت قبل الدخول" in reply and led.db.execute("select status from recs").fetchone()[0] == "CANCELLED" and led.stats()["total"] == 1
