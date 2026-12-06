"""اختبارات التقارير اليومية والأسبوعية: أرقام محسوبة يدويًا على سجل حقيقي (Ledger) في ملف، وقراءة فقط."""
import hashlib, json, re, sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import pytest
from btcpro import reports
from btcpro.ledger import Ledger
from btcpro.recommendation import Recommendation
from btcpro.reports import daily_report, due_daily, period_stats, should_send_daily, should_send_weekly, uae_date, weekly_report

UTC = timezone.utc
NOW = datetime(2026, 12, 5, 19, 0, tzinfo=UTC)          # 23:00 بتوقيت الإمارات، السبت 2026-12-05
WIN = 14 / 6                                             # دخول 101، وقف 95، هدف3 115، مخاطرة 1$ => +2.3333$


def rec(rid, ts, side="BUY"):
    b = side == "BUY"
    return Recommendation(id=rid, ts=ts, decision=side, price=100.0, entry_lo=99, entry_hi=101, sl=95 if b else 105,
                          tps=[105, 110, 115] if b else [95, 90, 85], lot=0.01, loss_usd=1.0, valid_until=ts + timedelta(hours=1))


def build(path) -> Ledger:
    """سبع توصيات بنتائج معروفة. يوم الإمارات 2026-12-05 = [12-04 20:00 UTC, 12-05 20:00 UTC)."""
    L = Ledger(path); m = lambda n: timedelta(minutes=n)
    t = datetime(2026, 12, 4, 18, 50, tzinfo=UTC)        # z: أُغلقت 23:00 إماراتي يوم 12-04 => خارج يوم 12-05
    L.add(rec("z", t)); L.update(101, 99, t + m(5)); L.update(100, 94, t + m(10))
    t = datetime(2026, 12, 4, 20, 10, tzinfo=UTC)        # a: 00:10 إماراتي يوم 12-05 (تاريخ UTC ما زال 12-04) — ربح TP3
    L.add(rec("a", t)); L.update(101, 99, t + m(5)); L.update(116, 100, t + m(20))
    t = datetime(2026, 12, 5, 8, 0, tzinfo=UTC)          # b: خسارة
    L.add(rec("b", t)); L.update(101, 99, t + m(5)); L.update(100, 94, t + m(10))
    t = datetime(2026, 12, 5, 9, 0, tzinfo=UTC)          # c: بيع خاسر
    L.add(rec("c", t, "SELL")); L.update(101, 99, t + m(5)); L.update(106, 100, t + m(10))
    t = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)         # d: انتهت صلاحيتها
    L.add(rec("d", t)); L.update(130, 120, t + timedelta(hours=2))
    t = datetime(2026, 12, 5, 13, 0, tzinfo=UTC)         # e: أُلغيت (كُسر الوقف قبل الدخول)
    L.add(rec("e", t)); L.update(98, 94, t + m(5))
    t = datetime(2026, 12, 5, 18, 30, tzinfo=UTC)        # f: ما زالت بانتظار الدخول
    L.add(rec("f", t)); L.db.commit()
    return L


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "ledger.db"
    L = build(path)
    yield path
    L.db.close()


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ الأرقام
def test_daily_numbers_match_hand_calculation(db):
    start = datetime(2026, 12, 4, 20, 0, tzinfo=UTC)
    s = period_stats(db, start, start + timedelta(days=1))
    assert (s["issued"], s["issued_buy"], s["issued_sell"]) == (6, 5, 1)
    assert (s["closed"], s["wins"], s["losses"], s["flat"]) == (3, 1, 2, 0)
    assert s["net_pnl"] == pytest.approx(WIN - 2) and s["expectancy"] == pytest.approx((WIN - 2) / 3)
    assert s["win_rate"] == pytest.approx(1 / 3) and s["profit_factor"] == pytest.approx(WIN / 2)
    assert s["gross_profit"] == pytest.approx(WIN) and s["gross_loss"] == pytest.approx(2.0)
    assert s["max_drawdown"] == pytest.approx(2.0)       # القمة بعد a = +2.33 ثم خسارتان متتاليتان
    assert s["avg_r"] == pytest.approx((WIN - 2) / 3) and s["best"] == pytest.approx(WIN) and s["worst"] == -1.0
    assert (s["expired"], s["cancelled"], s["entries"], s["tp1"], s["tp2"]) == (1, 1, 3, 1, 1)
    assert [r["id"] for r in s["open"]] == ["f"] and s["real_flagged"] == 0
    assert s["rejected"] == {"count": 0, "reasons": [], "note": ""}      # سجل القرارات موجود في Ledger وفارغ هنا


def test_daily_report_text(db):
    txt = daily_report(db, NOW)
    for want in ("التقرير اليومي", "افتراضية/تجريبية", "ليست دليل ربحية", "السبت 2026-12-05", "بتوقيت الإمارات (UTC+4)",
                 "أُعدّ: 2026-12-05 23:00 (الإمارات)", "التوصيات الصادرة: 6 (شراء 5 | بيع 1)",
                 "لم تُفعَّل: 2 (انتهت صلاحيتها 1 | أُلغيت 1)", "الصفقات المغلقة: 3 — رابحة 1 | خاسرة 2 | تعادل 0",
                 "نسبة الربح: 33%", "صافي الربح/الخسارة: +0.33$", "التوقع لكل صفقة: +0.11$ | متوسط R: +0.11", "معامل الربح: 1.17",
                 "أقصى تراجع خلال الفترة: 2.00$", "أفضل صفقة: +2.33$ | أسوأ صفقة: -1.00$", "التوصيات المفتوحة الآن: 1",
                 "• f شراء — بانتظار الدخول | دخول 99.00–101.00 | وقف 95.00", "عينة صغيرة (3 صفقة مغلقة)"):
        assert want in txt, want
    assert "الفرص المرفوضة (سجل القرارات): 0" in txt     # سجل القرارات موجود وفارغ => صفر حقيقي لا رقم مختلق


def test_uae_day_boundary_and_explicit_day(db):
    prev = daily_report(db, NOW, day=date(2026, 12, 4))  # z أُغلقت 23:00 إماراتي يوم 12-04
    assert "الجمعة 2026-12-04" in prev and "الصفقات المغلقة: 1 — رابحة 0 | خاسرة 1" in prev and "صافي الربح/الخسارة: -1.00$" in prev
    assert "التوصيات الصادرة: 1 (شراء 1 | بيع 0)" in prev
    after_midnight = daily_report(db, datetime(2026, 12, 5, 20, 30, tzinfo=UTC))      # 00:30 إماراتي يوم 12-06
    assert "الأحد 2026-12-06" in after_midnight and "الصفقات المغلقة: 0 — لا نتائج اليوم." in after_midnight
    assert "التوصيات المفتوحة الآن: 1" in after_midnight


def test_weekly_report(db):
    txt = weekly_report(db, NOW)
    for want in ("التقرير الأسبوعي", "افتراضية/تجريبية", "من 2026-11-29 إلى 2026-12-05 بتوقيت الإمارات (UTC+4)",
                 "التوصيات الصادرة: 7 (شراء 6 | بيع 1)", "الصفقات المغلقة: 4 — رابحة 1 | خاسرة 3 | تعادل 0", "نسبة الربح: 25%",
                 "صافي الربح/الخسارة: -0.67$", "التوقع لكل صفقة: -0.17$", "معامل الربح: 0.78", "أقصى تراجع خلال الفترة: 2.00$",
                 "حسب يوم الإغلاق:", "• الجمعة 2026-12-04: 1 صفقة | صافي -1.00$", "• السبت 2026-12-05: 3 صفقة | صافي +0.33$"):
        assert want in txt, want
    s = period_stats(db, datetime(2026, 11, 28, 20, 0, tzinfo=UTC), datetime(2026, 12, 5, 20, 0, tzinfo=UTC))
    assert s["net_pnl"] == pytest.approx(WIN - 3) and s["max_drawdown"] == pytest.approx(2.0)
    old = weekly_report(db, NOW + timedelta(days=30))
    assert "الصفقات المغلقة: 0 — لا نتائج هذا الأسبوع." in old and "حسب يوم الإغلاق" not in old


def test_matches_ledger_stats_for_same_window(db):
    L = Ledger(db); since = datetime(2026, 12, 4, 20, 0, tzinfo=UTC); a = L.stats(since)
    b = period_stats(db, since, since + timedelta(days=1))
    for k in ("closed", "wins", "net_pnl", "profit_factor", "expectancy", "max_drawdown", "win_rate"):
        assert a[k] == pytest.approx(b[k]), k
    assert a["open"] == len(b["open"])


# ------------------------------------------------------------------ القراءة فقط والتسامح
def test_reports_never_write_to_the_database(db, tmp_path):
    before = sha(db); mtime = db.stat().st_mtime_ns
    daily_report(db, NOW); weekly_report(db, NOW); daily_report(str(db), NOW)
    assert sha(db) == before and db.stat().st_mtime_ns == mtime
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ledger.db"]                   # لا ملفات journal/wal متروكة
    con = reports.open_readonly(db)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("insert into events(rec_id,ts,type,price,note) values('x','x','x',0,'x')")
    with pytest.raises(sqlite3.OperationalError):
        con.execute("create table t(x)")
    con.close()
    missing = tmp_path / "nope.db"
    with pytest.raises(FileNotFoundError): daily_report(missing, NOW)
    assert not missing.exists()                                                          # لا يُنشأ ملف جديد
    with pytest.raises(ValueError): daily_report(":memory:", NOW)
    src = Path(reports.__file__).read_text(encoding="utf-8")
    assert set(re.findall(r"execute\(\s*f?[\"'](\w+)", src)) == {"select"}               # كل الاستعلامات select


def test_accepts_ledger_object_and_connection(tmp_path):
    L = build(":memory:")
    assert "الصفقات المغلقة: 3" in daily_report(L, NOW) and "الصفقات المغلقة: 3" in daily_report(L.db, NOW)
    assert L.stats()["closed"] == 4                                                      # الاتصال ما زال صالحًا للسجل


def test_tolerates_extra_tables_columns_and_odd_values(db):
    con = sqlite3.connect(db)
    for (name,) in con.execute("select name from sqlite_master where type='trigger'").fetchall():
        con.execute(f"drop trigger {name}")              # ملف عُبث به خارج النظام: التقرير يجب أن يتحمّل القيم الشاذة
    con.execute("alter table recs add column strategy text"); con.execute("alter table events add column extra real")
    con.execute("create table experiments(id integer primary key, name text)"); con.execute("insert into experiments(name) values('x')")
    con.execute("insert into recs(id, ts, status, side, closed_ts, pnl) values('bad1', 'not-a-date', 'CLOSED_SL', 'BUY', 'garbage', -5)")
    con.execute("insert into recs(id, ts, status, side, closed_ts, pnl, r_mult, kind) values('n1', '2026-12-05 14:00:00', 'CLOSED_TP3', 'BUY', '2026-12-05T15:00:00Z', NULL, NULL, 'real')")
    con.commit(); con.close()
    txt = daily_report(db, NOW)
    assert "الصفقات المغلقة: 4 — رابحة 1 | خاسرة 2 | تعادل 1" in txt and "صافي الربح/الخسارة: +0.33$" in txt
    assert "التوصيات الصادرة: 7" in txt and "مُعلَّمة يدويًا «فعلية»" in txt


def test_empty_or_foreign_database(tmp_path):
    p = tmp_path / "empty.db"; sqlite3.connect(p).close(); p.touch()
    txt = daily_report(p, NOW)
    assert "التوصيات الصادرة: 0" in txt and "الصفقات المغلقة: 0" in txt and "التوصيات المفتوحة الآن: 0" in txt and "افتراضية/تجريبية" in txt
    assert "الفرص المرفوضة" not in txt                   # لا جدول قرارات في ملف غريب => لا يُختلق رقم
    assert "التقرير الأسبوعي" in weekly_report(Ledger(), NOW)


@pytest.mark.parametrize("ddl,rows,expect", [
    ("create table decisions(id integer primary key, ts text, decision text, reason text)",
     [("2026-12-05T08:00:00+00:00", "WAIT", "أخبار عالية التأثير: CPI"), ("2026-12-05T09:00:00+00:00", "wait", "أخبار عالية التأثير: FOMC"),
      ("2026-12-05T10:00:00+00:00", "WAIT", "R:R أقل من الحد"), ("2026-12-05T11:00:00+00:00", "BUY", ""), ("2026-12-01T11:00:00+00:00", "WAIT", "قديم")],
     ["الفرص المرفوضة (سجل القرارات): 3", "• أخبار عالية التأثير (2)", "• R:R أقل من الحد (1)"]),
    ("create table decisions(created_at text, rejected integer, vetoes text, score real)",
     [("2026-12-05T08:00:00+00:00", 1, json.dumps(["حد الخسارة اليومي", "سبريد مرتفع"], ensure_ascii=False), 3.0),
      ("2026-12-05T09:00:00+00:00", 0, "[]", 6.0), ("2026-12-05T09:30:00+00:00", 1, json.dumps(["سبريد مرتفع"], ensure_ascii=False), 2.0)],
     ["الفرص المرفوضة (سجل القرارات): 2", "• سبريد مرتفع (2)", "• حد الخسارة اليومي (1)"]),
    ("create table decisions(ts text, accepted integer)", [("2026-12-05T08:00:00+00:00", 0), ("2026-12-05T08:05:00+00:00", 1)],
     ["الفرص المرفوضة (سجل القرارات): 1"]),
    ("create table decisions(foo text, bar text)", [("a", "b")], ["الفرص المرفوضة: جدول القرارات موجود لكن أعمدته غير معروفة"]),
    ("create table decisions(ts text, decision text)", [], ["الفرص المرفوضة (سجل القرارات): 0"]),
])
def test_rejected_opportunities_from_optional_decisions_table(db, ddl, rows, expect):
    con = sqlite3.connect(db); con.execute("drop table decisions"); con.execute(ddl)   # مخططات بديلة/قديمة للجدول
    cols = re.search(r"\((.*)\)", ddl).group(1).split(","); names = [c.split()[0] for c in cols if "primary key" not in c]
    for r in rows: con.execute(f"insert into decisions({','.join(names)}) values({','.join('?' * len(names))})", r)
    con.commit(); con.close()
    txt = daily_report(db, NOW)
    for want in expect: assert want in txt, (want, txt)


def test_rejected_opportunities_from_real_ledger_journal(tmp_path):
    """المخطط الفعلي: Ledger.record_decision. يُعدّ rejected=1 فقط (إعداد وُجد ثم رُفض)، لا دورات WAIT العادية ولا صفوف الحساب."""
    path = tmp_path / "ledger.db"; L = build(path)
    t = datetime(2026, 12, 5, 8, 0, tzinfo=UTC)
    L.record_decision(t, kind="ACCOUNT", decision="PAPER_START", outcome="PAPER_START", balance=1000.0)
    L.record_decision(t + timedelta(minutes=15), outcome="WAIT", vetoes=["إرهاق: RSI(4h)=24 يرفع خطر الارتداد ضد الصفقة"])
    L.record_decision(t + timedelta(minutes=30), decision="WAIT", outcome="REJECTED", rejected=True,
                      vetoes=["المخاطرة: أقل لوت يتجاوز حد المخاطرة (9.0% > 1.0%)"], setup={"side": "BUY"})
    L.record_decision(t + timedelta(minutes=45), decision="WAIT", outcome="PRICE_GATE", rejected=True, vetoes=["بوابة السعر: تيك قديم"])
    L.record_decision(t - timedelta(days=3), decision="WAIT", outcome="REJECTED", rejected=True, vetoes=["قديم: خارج الفترة"])
    L.db.close()
    txt = daily_report(path, NOW)
    assert "الفرص المرفوضة (سجل القرارات): 2" in txt and "• المخاطرة (1)" in txt and "• بوابة السعر (1)" in txt
    assert "إرهاق" not in txt and "قديم" not in txt


# ------------------------------------------------------------------ الجدولة
def test_should_send_daily_at_23_uae_once_per_day():
    assert should_send_daily(datetime(2026, 12, 5, 18, 59, tzinfo=UTC), None) is False       # 22:59 إماراتي
    assert should_send_daily(NOW, None) is True                                              # 23:00 إماراتي
    assert should_send_daily(NOW, "2026-12-04") and should_send_daily(NOW, date(2026, 12, 4))
    assert not should_send_daily(NOW, "2026-12-05") and not should_send_daily(NOW, date(2026, 12, 5))
    assert not should_send_daily(NOW, uae_date(NOW)) and uae_date(NOW) == date(2026, 12, 5)
    assert should_send_daily(NOW + timedelta(minutes=59), "2026-12-04")                      # 23:59
    assert not should_send_daily(NOW + timedelta(minutes=60), "2026-12-04")                  # 00:00 اليوم التالي: الساعة 0 < 23
    assert should_send_daily(NOW + timedelta(days=1), "2026-12-05")                          # غدًا 23:00
    assert should_send_daily(NOW.replace(tzinfo=None), None)                                 # زمن بلا منطقة يُعامل UTC
    uae = timezone(timedelta(hours=4))
    assert should_send_daily(datetime(2026, 12, 5, 23, 0, tzinfo=uae), None) and not should_send_daily(datetime(2026, 12, 5, 22, 0, tzinfo=uae), None)
    assert should_send_daily(datetime(2026, 12, 5, 4, 0, tzinfo=UTC), None, hour_uae=8) and not should_send_daily(datetime(2026, 12, 5, 3, 59, tzinfo=UTC), None, hour_uae=8)
    assert uae_date(datetime(2026, 12, 5, 20, 0, tzinfo=UTC)) == date(2026, 12, 6)           # 20:00 UTC = منتصف ليل الإمارات


def test_due_daily_catches_up_one_missed_day_and_weekly_flag():
    morning = datetime(2026, 12, 6, 5, 0, tzinfo=UTC)                                        # 09:00 إماراتي يوم 12-06
    assert due_daily(morning, "2026-12-04") == date(2026, 12, 5)                             # تقرير أمس فات
    assert due_daily(morning, "2026-12-05") is None and due_daily(morning, None) is None
    assert due_daily(NOW, "2026-12-04") == date(2026, 12, 5) and due_daily(NOW, "2026-12-05") is None
    sunday = datetime(2026, 12, 6, 19, 0, tzinfo=UTC); assert sunday.astimezone(reports.UAE).weekday() == 6
    assert should_send_weekly(sunday, None) and not should_send_weekly(sunday, "2026-12-06")
    assert not should_send_weekly(NOW, None) and not should_send_weekly(sunday - timedelta(hours=2), None)


def test_send_due_reports_once_per_day_survives_restart_and_retries_failures(db, tmp_path):
    state = tmp_path / "state" / "report_state.json"; box = []; ok = [True]
    before = sha(db)
    def send(text): box.append(text); return ok[0]
    run = lambda now: reports.send_due_reports(db, send, now, state_path=state)
    assert run(NOW - timedelta(minutes=1)) == [] and box == [] and not state.exists()        # 22:59
    ok[0] = False
    assert run(NOW) == [] and len(box) == 1 and not state.exists()                           # فشل الإرسال: لا يُعلَّم مرسلًا
    ok[0] = True
    assert run(NOW + timedelta(minutes=1)) == ["daily"] and "السبت 2026-12-05" in box[-1]    # أعيدت المحاولة ونجحت
    assert run(NOW + timedelta(minutes=5)) == [] and len(box) == 2                           # مرة واحدة في اليوم
    assert json.loads(state.read_text(encoding="utf-8")) == {"daily": "2026-12-05"}          # "إعادة تشغيل": الحالة على القرص
    assert sha(db) == before and sorted(p.name for p in state.parent.iterdir()) == ["report_state.json"]
    sunday = NOW + timedelta(days=1)                                                         # الأحد 23:00: يومي + أسبوعي
    assert run(sunday) == ["daily", "weekly"] and "التقرير الأسبوعي" in box[-1] and "الأحد 2026-12-06" in box[-2]
    assert run(sunday + timedelta(minutes=10)) == []
    late = datetime(2026, 12, 9, 6, 0, tzinfo=UTC)                                           # المشغّل توقف أيامًا: يُستدرك أمس فقط
    assert run(late) == ["daily"] and "الثلاثاء 2026-12-08" in box[-1] and run(late) == []
    assert reports.send_due_reports(tmp_path / "missing.db", send, NOW + timedelta(days=9), state_path=state) == []   # سجل مفقود لا يرفع


def test_report_is_delivered_intact_through_telegram_markdown(db, tmp_path, monkeypatch):
    from mock_telegram import OWNER_ID, TOKEN, MockTelegram
    from btcpro.telegram_bot import Telegram
    with MockTelegram() as mk:
        monkeypatch.setenv("TELEGRAM_API_BASE", mk.base_url); monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost"); monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
        tg = Telegram(token=TOKEN, chat_id=OWNER_ID, user_id=OWNER_ID, outbox=tmp_path / "o.jsonl")
        for txt in (daily_report(db, NOW), weekly_report(db, NOW)):
            assert tg.send(txt)
            assert mk.sent[-1]["parse_mode"] == "Markdown" and mk.sent[-1]["rendered"] == txt.replace("*", "")
        assert [s for _, s in mk.calls] == [200, 200]


# ------------------------------------------------------------------ الرموز في التقارير، وحالة المشغّل، والتذييل
def test_rejections_group_by_stable_code_when_rows_carry_codes(tmp_path):
    """صف يحمل extra.veto_codes يُجمَّع برمزه (ويُعرض بوصفه العربي الثابت) مهما اختلفت صياغة النص وأرقامه."""
    path = tmp_path / "ledger.db"; L = build(path); t = datetime(2026, 12, 5, 8, 0, tzinfo=UTC); m = lambda n: timedelta(minutes=n)
    kw = dict(decision="WAIT", outcome="REJECTED", rejected=True, setup={"side": "SELL"})
    L.record_decision(t + m(15), vetoes=["رفض إدارة المخاطر: الحد الأدنى للوت 0.01 يعني خسارة 1.06$"], extra={"veto_codes": ["RISK_MIN_LOT"]}, **kw)
    L.record_decision(t + m(30), vetoes=["صياغة أخرى تمامًا للسبب نفسه (9.0% > 1.0%)"], extra={"veto_codes": ["RISK_MIN_LOT"]}, **kw)
    L.record_decision(t + m(45), vetoes=["خبر", "رفض"], extra={"veto_codes": ["NEWS", "RISK_MIN_LOT", "NEWS"]}, **kw)
    L.record_decision(t + m(50), vetoes=["بوابة السعر: تيك قديم"], extra={"veto_codes": ["PRICE_GATE"]}, decision="WAIT", outcome="PRICE_GATE", rejected=True)
    L.record_decision(t + m(55), vetoes=["المخاطرة: صف قديم بلا رموز"], **kw)                                  # قبل الرموز: يُجمَّع بمطلع النص
    L.record_decision(t + m(58), outcome="WAIT", vetoes=["اتجاه"], extra={"veto_codes": ["TREND_DISAGREE"]})    # انتظار عادي: لا يُعدّ
    L.record_decision(t - timedelta(days=3), vetoes=["قديم"], extra={"veto_codes": ["SPREAD_TOO_WIDE"]}, **kw)  # خارج الفترة
    L.db.close()
    s = period_stats(path, datetime(2026, 12, 4, 20, 0, tzinfo=UTC), datetime(2026, 12, 5, 20, 0, tzinfo=UTC))
    assert s["rejected_codes"] == {"RISK_MIN_LOT": 3, "NEWS": 1, "PRICE_GATE": 1}                              # رمز مكرر في صف واحد يُعدّ مرة
    assert s["rejected"]["count"] == 5 and set(s["rejected"]) == {"count", "reasons", "note"}
    assert s["rejected"]["reasons"][0] == (reports.VETO_AR["RISK_MIN_LOT"], 3) and len(s["rejected"]["reasons"]) == 3
    txt = daily_report(path, NOW)
    assert "الفرص المرفوضة (سجل القرارات): 5" in txt and "• أقل لوت يتجاوز المخاطرة المسموحة (3)" in txt
    assert "TREND_DISAGREE" not in txt and "اتجاه 4h" not in txt and "السبريد واسع" not in txt
    old = period_stats(path, datetime(2026, 12, 1, 20, 0, tzinfo=UTC), datetime(2026, 12, 2, 20, 0, tzinfo=UTC))
    assert old["rejected_codes"] == {"SPREAD_TOO_WIDE": 1} and old["rejected"]["count"] == 1
    assert reports._codes(None) == [] and reports._codes("not json veto_codes") == [] and reports._codes('{"veto_codes": "x"}') == []
    assert reports._codes('{"veto_codes": ["A", "A", "", "B"]}') == ["A", "B"]


def test_send_due_reports_with_callers_state_keys_and_footer(db, tmp_path):
    """نمط المشغّل: الحالة قاموس يملكه المستدعي (لا ملف report_state)، والتذييل يلحق بصمة السجل باليومي والأسبوعي معًا."""
    st = {"alerts_on": True, "last_daily": None, "last_weekly": None}; box = []; ok = [True]; kinds = []
    def send(text): box.append(text); return ok[0]
    def footer(kind): kinds.append(kind); return f"\n\nبصمة الرأس: D7:abc ({kind})"
    missing = tmp_path / "never" / "report_state.json"
    run = lambda now: reports.send_due_reports(db, send, now, state_path=missing, state=st, keys=("last_daily", "last_weekly"), footer=footer)
    before = sha(db)
    assert run(NOW - timedelta(minutes=1)) == [] and box == [] and kinds == []
    ok[0] = False
    assert run(NOW) == [] and st["last_daily"] is None and len(box) == 1                     # لم يصل: لا يُعلَّم
    ok[0] = True
    assert run(NOW) == ["daily"] and st == {"alerts_on": True, "last_daily": "2026-12-05", "last_weekly": None}
    assert box[-1].startswith("📊 *التقرير اليومي*") and box[-1].endswith("بصمة الرأس: D7:abc (daily)")
    assert daily_report(db, NOW) in box[-1] and run(NOW + timedelta(minutes=5)) == []
    sunday = NOW + timedelta(days=1)
    assert run(sunday) == ["daily", "weekly"] and st["last_weekly"] == "2026-12-06" == st["last_daily"]
    assert box[-1].endswith("(weekly)") and weekly_report(db, sunday) in box[-1] and box[-2].endswith("(daily)")
    assert not missing.parent.exists() and sha(db) == before                                 # لا ملف حالة ولا كتابة في السجل
    late = datetime(2026, 12, 9, 6, 0, tzinfo=UTC)                                           # عودة بعد توقف: تقرير أمس موسوم "متأخر"
    assert run(late) == ["daily"] and box[-1].startswith(reports.LATE_NOTE + "\n\n📊 *التقرير اليومي*")
    assert "الثلاثاء 2026-12-08" in box[-1] and box[-1].endswith("(daily)") and st["last_daily"] == "2026-12-08"
    assert reports.LATE_NOTE not in box[0] and "متأخر" in reports.LATE_NOTE
    plain = []                                                                               # بلا تذييل: النص كما هو
    assert reports.send_due_reports(db, lambda t: plain.append(t) or True, NOW, state={}, keys=("d", "w")) == ["daily"]
    assert plain[0] == daily_report(db, NOW)
    bad = []                                                                                 # تذييل يعيد None لا يكسر التقرير
    assert reports.send_due_reports(db, lambda t: bad.append(t) or True, NOW, state={}, footer=lambda kind: None) == ["daily"]
    assert bad[0] == daily_report(db, NOW)
