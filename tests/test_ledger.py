from datetime import datetime, timedelta, timezone
from btcpro.ledger import Ledger
from btcpro.recommendation import Recommendation

T0 = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)

def rec(side="BUY", rid="r1"):
    b = side == "BUY"; p = 100.0
    return Recommendation(id=rid, ts=T0, decision=side, price=p, entry_lo=99, entry_hi=101, sl=95 if b else 105,
                          tps=[105, 110, 115] if b else [95, 90, 85], lot=0.01, loss_usd=1.0, valid_until=T0 + timedelta(hours=1))

def test_full_win_path():
    L = Ledger(); L.add(rec()); t = T0
    ev = L.update(101, 99, t + timedelta(minutes=5)); assert [e["type"] for e in ev] == ["ENTRY"]
    ev = L.update(106, 100, t + timedelta(minutes=10)); assert [e["type"] for e in ev] == ["TP1"]
    ev = L.update(116, 100, t + timedelta(minutes=15)); assert "CLOSED_TP3" in [e["type"] for e in ev]
    s = L.stats(); assert s["closed"] == 1 and s["wins"] == 1 and s["net_pnl"] > 0

def test_sl_before_tp_in_same_bar_is_worst_case():
    L = Ledger(); L.add(rec()); L.update(101, 99, T0 + timedelta(minutes=5))
    ev = L.update(120, 90, T0 + timedelta(minutes=10))
    assert [e["type"] for e in ev] == ["CLOSED_SL"] and L.stats()["net_pnl"] == -1.0

def test_expire_and_cancel_before_entry():
    L = Ledger(); L.add(rec(rid="a")); ev = L.update(130, 120, T0 + timedelta(hours=2))
    assert ev[0]["type"] == "EXPIRED"
    L2 = Ledger(); L2.add(rec(rid="b")); ev = L2.update(98, 94, T0 + timedelta(minutes=5))
    assert ev[0]["type"] == "CANCELLED"

def test_sell_side_and_wait_not_recorded():
    L = Ledger(); L.add(rec("SELL")); L.update(101, 99, T0 + timedelta(minutes=5)); L.update(101, 84, T0 + timedelta(minutes=10))
    assert L.stats()["wins"] == 1
    L.add(Recommendation(id="w", ts=T0, decision="WAIT")); assert L.stats()["total"] == 1

def test_net_pnl_deducts_spread_on_wins_and_losses():
    r = rec(); r.usd_per_point = 0.01; r.cost_usd = 0.064; r.loss_usd = 5 * 0.01 + 0.064
    L = Ledger(); L.add(r); L.update(101, 101, T0 + timedelta(minutes=5))            # دخول عند 101
    L.update(116, 102, T0 + timedelta(minutes=10))
    row = L.db.execute("select pnl, entry_price from recs").fetchone()
    assert abs(row[0] - ((115 - row[1]) * 0.01 - 0.064)) < 1e-9
    r2 = rec(rid="z"); r2.usd_per_point = 0.01; r2.cost_usd = 0.064; r2.loss_usd = 0.114
    L2 = Ledger(); L2.add(r2); L2.update(100, 100, T0 + timedelta(minutes=5)); L2.update(100, 94, T0 + timedelta(minutes=10))
    assert abs(L2.stats()["net_pnl"] - (-(100 - 95) * 0.01 - 0.064)) < 1e-9


# ====================================================================== النزاهة: لا حذف، لا تعديل للإشارة، سلسلة بصمات
import shutil, sqlite3
import pytest
from btcpro.ledger import (FINAL, GENESIS, SIGNAL_COLS, LedgerIntegrityError, canonical, row_hash)

M = lambda n: timedelta(minutes=n)


def closed_loser(L, rid="lose"):
    """توصية شراء تتفعّل ثم يُضرب وقفها: خسارة مغلقة."""
    L.add(rec(rid=rid)); L.update(101, 99, T0 + M(5)); L.update(100, 94, T0 + M(10))
    assert L.db.execute("select status, pnl from recs where id=?", (rid,)).fetchone()[:] == ("CLOSED_SL", -1.0)


def build_file(path):
    """سجل في ملف: قرارات (انتظار/مرفوض/صدرت) + خاسرة مغلقة + رابحة مغلقة + واحدة مفعّلة."""
    L = Ledger(path)
    L.record_decision(T0 - M(30), decision="WAIT", outcome="WAIT", vetoes=["اتجاه 4h و1h غير متفقين أو عرضي"], price=100.0)
    L.record_decision(T0 - M(15), decision="WAIT", outcome="REJECTED", rejected=True, price=100.0,
                      vetoes=["رفض إدارة المخاطر: الحد الأدنى للوت"], setup={"side": "BUY", "sl": 95.0, "tps": [105, 110, 115]})
    for rid, t in (("lose", 0), ("win", 30), ("live", 60)):
        r = rec(rid=rid); r.ts = T0 + M(t); r.valid_until = r.ts + timedelta(hours=1)
        L.record_decision(r.ts, decision="BUY", outcome="ISSUED", rec_id=rid, price=100.0, commit=False); L.add(r)
        L.update(101, 99, r.ts + M(5))
        if rid == "lose": L.update(100, 94, r.ts + M(10))
        if rid == "win": L.update(116, 100, r.ts + M(10))
    L.record_decision(T0 + M(90), decision="WAIT", outcome="WAIT", vetoes=["إرهاق: RSI(4h)=78"], price=101.0)
    assert L.verify_chain()["ok"]
    L.db.close()
    return path


def raw(path):
    """اتصال خام من خارج البرنامج يُسقط المحفزات (محاكاة عبث مباشر بالملف)."""
    con = sqlite3.connect(str(path))
    for (name,) in con.execute("select name from sqlite_master where type='trigger'").fetchall():
        con.execute(f"drop trigger {name}")
    con.commit()
    return con


def test_losing_trade_cannot_be_deleted():
    L = Ledger(); closed_loser(L)
    for sql in ("delete from recs where id='lose'", "delete from recs", "delete from recs where pnl < 0",
                "insert or replace into recs(id, status) values('lose', 'PENDING')",
                "delete from events", "delete from decisions"):
        L.record_decision(T0, decision="WAIT", outcome="WAIT")
        with pytest.raises(sqlite3.IntegrityError): L.db.execute(sql)
        L.db.rollback()
    s = L.stats(); assert s["closed"] == 1 and s["wins"] == 0 and s["net_pnl"] == -1.0 and s["total"] == 1
    assert L.verify_chain()["ok"]


def test_signal_columns_are_immutable_but_outcome_fields_move():
    L = Ledger(); L.add(rec())
    new = {"id": "'x'", "ts": "'2020-01-01'", "decision": "'SELL'", "kind": "'real'", "side": "'SELL'", "entry_lo": "1", "entry_hi": "2",
           "sl": "50", "tp1": "101", "tp2": "102", "tp3": "103", "lot": "5", "loss_usd": "0.01", "valid_until": "'2030-01-01'",
           "payload": "'{}'", "strategy_id": "'other'", "maturity": "'معتمدة'"}
    assert set(new) == set(SIGNAL_COLS)
    for col, val in new.items():
        with pytest.raises(sqlite3.IntegrityError, match="immutable"): L.db.execute(f"update recs set {col}={val} where id='r1'")
    before = L.db.execute("select " + ",".join(SIGNAL_COLS) + " from recs").fetchone()[:]
    L.update(101, 99, T0 + M(5)); L.update(106, 100, T0 + M(10)); L.update(116, 100, T0 + M(15))      # الحالة والنتيجة تتغيران طبيعيًا
    row = L.db.execute("select * from recs").fetchone()
    assert row["status"] == "CLOSED_TP3" and row["pnl"] > 0 and row["exit_price"] == 115
    assert L.db.execute("select " + ",".join(SIGNAL_COLS) + " from recs").fetchone()[:] == before


def test_closed_result_is_final_and_transitions_are_checked():
    L = Ledger(); closed_loser(L)
    for sql in ("update recs set pnl=5 where id='lose'", "update recs set status='CLOSED_TP3' where id='lose'",
                "update recs set status='ACTIVE', closed_ts=null where id='lose'", "update recs set exit_price=200, pnl=9, r_mult=9 where id='lose'",
                "update recs set status='CANCELLED' where id='lose'", "update recs set entry_price=10 where id='lose'"):
        with pytest.raises(sqlite3.IntegrityError): L.db.execute(sql)
    L.add(rec(rid="p"))                                                   # PENDING
    for sql in ("update recs set status='CLOSED_TP3', exit_price=115, pnl=3, r_mult=3, closed_ts='x' where id='p'",   # قفز بلا دخول
                "update recs set pnl=3 where id='p'", "update recs set entry_price=99 where id='p'", "update recs set closed_ts='x' where id='p'"):
        with pytest.raises(sqlite3.IntegrityError): L.db.execute(sql)
    L.update(101, 99, T0 + M(5))                                          # ACTIVE
    for sql in ("update recs set status='CANCELLED', closed_ts='x' where id='p'",        # صفقة مفعّلة لا "تُلغى" فتختفي خسارتها
                "update recs set status='EXPIRED', closed_ts='x' where id='p'", "update recs set status='PENDING' where id='p'",
                "update recs set entry_price=90 where id='p'", "update recs set pnl=3 where id='p'"):
        with pytest.raises(sqlite3.IntegrityError): L.db.execute(sql)
    with pytest.raises(sqlite3.IntegrityError):                            # لا إدراج توصية "مغلقة رابحة" جاهزة
        L.db.execute("insert into recs(id, status, pnl) values('fake', 'CLOSED_TP3', 100)")
    assert L.verify_chain()["ok"]


def test_duplicate_id_is_rejected_not_replaced():
    L = Ledger(); closed_loser(L, "dup")
    with pytest.raises(LedgerIntegrityError): L.add(rec(rid="dup"))
    assert L.db.execute("select status from recs where id='dup'").fetchone()[0] == "CLOSED_SL" and L.stats()["total"] == 1
    assert L.verify_chain()["ok"]


def test_cancel_only_pending_and_manual_close_records_the_loss():
    L = Ledger(); L.add(rec(rid="a")); ev = L.cancel("a", T0 + M(1))
    assert ev["type"] == "CANCELLED" and L.db.execute("select status from recs where id='a'").fetchone()[0] == "CANCELLED"
    r = rec(rid="b"); r.usd_per_point = 0.01; r.cost_usd = 0.064; r.loss_usd = 0.114
    L.add(r); L.update(100, 100, T0 + M(5))
    with pytest.raises(LedgerIntegrityError): L.cancel("b", T0 + M(6))            # مفعّلة: لا إلغاء
    ev = L.close_manual("b", 97.0, T0 + M(7))
    row = L.db.execute("select status, pnl, exit_price from recs where id='b'").fetchone()
    assert ev["type"] == "CLOSED_MANUAL" and row["status"] == "CLOSED_MANUAL" and abs(row["pnl"] - (-(100 - 97) * 0.01 - 0.064)) < 1e-9
    with pytest.raises(LedgerIntegrityError): L.close_manual("b", 120.0, T0 + M(8))  # لا إغلاق ثانٍ بسعر أفضل
    assert L.stats()["closed"] == 1 and L.stats()["net_pnl"] < 0 and L.verify_chain()["ok"]


def test_canonical_form_and_hash_are_stable():
    row = {"seq": 1, "ts": "2026-12-05T12:00:00+00:00", "decision": "WAIT", "price": 43185.835, "vetoes": '["سبب"]', "x": None}
    assert canonical(row) == '{"decision":"WAIT","price":43185.835,"seq":1,"ts":"2026-12-05T12:00:00+00:00","vetoes":"[\\"سبب\\"]","x":null}'
    assert row_hash(GENESIS, row) == "6d2fd79a88348014a885c0c1e79d80396aca90bdb1300151f84939b50c9a0703"
    assert row_hash(GENESIS, {**row, "price": 43185.836}) != row_hash(GENESIS, row) and row_hash("1" * 64, row) != row_hash(GENESIS, row)


def test_chain_links_every_row_and_survives_reopen(tmp_path):
    p = build_file(tmp_path / "l.db"); L = Ledger(p); v = L.verify_chain()
    assert v["ok"] and v["decisions"]["rows"] == 6 and v["decisions"]["hashed"] == 6 and v["recs"] == 3
    rows = L.db.execute("select seq, prev_hash, hash from decisions order by seq").fetchall()
    assert rows[0]["prev_hash"] == GENESIS and all(rows[i]["prev_hash"] == rows[i - 1]["hash"] for i in range(1, len(rows)))
    assert len({r["hash"] for r in rows}) == len(rows) and all(len(r["hash"]) == 64 for r in rows)
    assert L.verify_chain(v["anchor"])["ok"] and v["anchor"].startswith("D6:")
    L.record_decision(T0 + M(120), decision="WAIT", outcome="WAIT")
    assert L.verify_chain(v["anchor"])["ok"]                                # البصمة المنشورة تبقى صالحة بعد إلحاق صفوف جديدة


TAMPER = {
    "edit_decision_reason": ("update decisions set vetoes='[]' where seq=2", "عُدّل"),
    "flip_rejected_flag": ("update decisions set rejected=0 where seq=2", "عُدّل"),
    "delete_wait_decision": ("delete from decisions where seq=1", "فجوة"),
    "delete_rejected_decision": ("delete from decisions where seq=2", "محذوف"),
    "delete_losing_trade": ("delete from recs where id='lose'", "محذوفة من الجدول"),
    "delete_loser_and_its_events": ("delete from recs where id='lose'; delete from events where rec_id='lose'", "فجوة"),
    "turn_loss_into_win": ("update recs set pnl=3.0, status='CLOSED_TP3', exit_price=115 where id='lose'", "lose"),
    "shrink_the_loss": ("update recs set pnl=-0.01 where id='lose'", "نتيجة التوصية lose"),
    "move_stop_after_the_fact": ("update recs set sl=90 where id='lose'", "تختلف عمّا صدر"),
    "change_side": ("update recs set side='SELL', decision='SELL' where id='win'", "تختلف عمّا صدر"),
    "reopen_closed_loser": ("update recs set status='ACTIVE', pnl=null, exit_price=null, closed_ts=null where id='lose'", "أُغلقت في السلسلة"),
    "insert_fake_winner": ("insert into recs(id, ts, decision, side, status, pnl, entry_lo, entry_hi, sl, tp1, tp2, tp3, lot, loss_usd, payload)"
                           " values('fake', '2026-12-05T10:00:00+00:00', 'BUY', 'BUY', 'CLOSED_TP3', 50, 1, 2, 0, 3, 4, 5, 1, 1, '{}')", "بلا حدث إصدار"),
    "edit_close_event": ("update events set pnl=9 where type='CLOSED_SL'", "عُدّل"),
    "edit_payload": ("update recs set payload='{}' where id='live'", "تختلف عمّا صدر"),
    "truncate_tail": ("delete from decisions where seq=6", "من نهاية السجل"),
}


@pytest.mark.parametrize("name", sorted(TAMPER))
def test_tampering_outside_the_program_is_detected(tmp_path, name):
    sql, expect = TAMPER[name]
    p = build_file(tmp_path / "l.db")
    con = raw(p); con.executescript(sql); con.commit(); con.close()
    v = Ledger(p).verify_chain()
    assert not v["ok"] and any(expect in e for e in v["errors"]), v["errors"]


def test_truncation_with_counter_reset_is_caught_by_published_anchor(tmp_path):
    p = build_file(tmp_path / "l.db"); anchor = Ledger(p).chain_head()["anchor"]
    con = raw(p); con.execute("delete from decisions where seq=6"); con.execute("update sqlite_sequence set seq=5 where name='decisions'")
    con.commit(); con.close()
    L = Ledger(p)
    assert L.verify_chain()["ok"]                       # حد صادق: بتر النهاية مع تصفير العدّاد لا يُكشف من داخل الملف وحده
    v = L.verify_chain(anchor)
    assert not v["ok"] and any("بصمة الرأس المنشورة" in e for e in v["errors"])
    assert not L.verify_chain("garbage")["ok"]


def test_reopening_restores_triggers_dropped_from_outside(tmp_path):
    p = build_file(tmp_path / "l.db"); raw(p).close()
    L = Ledger(p)
    with pytest.raises(sqlite3.IntegrityError): L.db.execute("delete from recs where id='lose'")
    with pytest.raises(sqlite3.IntegrityError): L.db.execute("update decisions set vetoes='[]'")


def test_legacy_database_is_migrated_and_then_protected(tmp_path):
    p = tmp_path / "old.db"; con = sqlite3.connect(str(p))
    con.execute("""create table recs(id text primary key, ts text, decision text, kind text, status text, side text,
        entry_lo real, entry_hi real, sl real, tp1 real, tp2 real, tp3 real, lot real, loss_usd real, valid_until text,
        entry_price real, exit_price real, pnl real, r_mult real, closed_ts text, payload text)""")
    con.execute("create table events(id integer primary key autoincrement, rec_id text, ts text, type text, price real, note text)")
    con.execute("insert into recs values('old','2026-12-01T00:00:00+00:00','BUY','virtual','CLOSED_SL','BUY',99,101,95,105,110,115,0.01,1.0,"
                "'2026-12-01T01:00:00+00:00',100,95,-1.0,-1.0,'2026-12-01T00:10:00+00:00','{}')")
    con.execute("insert into events(rec_id, ts, type, price, note) values('old','2026-12-01T00:00:00+00:00','ISSUED',100,'x')")
    con.commit(); con.close()
    L = Ledger(p); L.add(rec(rid="new")); L.update(101, 99, T0 + M(5))
    v = L.verify_chain()
    assert v["ok"] and v["events"]["legacy"] == 1 and v["events"]["hashed"] == 2 and L.stats()["closed"] == 1
    with pytest.raises(sqlite3.IntegrityError): L.db.execute("delete from recs where id='old'")


def test_decisions_table_feeds_the_report_rejection_count(tmp_path):
    from btcpro.reports import daily_report
    p = build_file(tmp_path / "l.db")
    txt = daily_report(p, T0 + timedelta(hours=3))
    assert "الفرص المرفوضة (سجل القرارات): 1" in txt and "رفض إدارة المخاطر (1)" in txt


@pytest.mark.parametrize("sql", [
    "update events set note='تجميل' where id=1", "update events set pnl=5 where type='CLOSED_SL'", "update events set hash='x'",
    "update events set ts='2020-01-01T00:00:00+00:00'", "delete from events where type='CLOSED_SL'",
    "update decisions set vetoes='[]'", "update decisions set outcome='WAIT' where outcome='REJECTED'", "update decisions set hash='x', prev_hash='y'",
    "delete from decisions where rejected=1", "insert or replace into events(id, rec_id, ts, type) values(1, 'lose', 'x', 'ISSUED')",
    "insert or replace into decisions(seq, ts, kind) values(1, 'x', 'CYCLE')",
])
def test_journal_tables_are_append_only_from_inside_the_program_too(sql):
    """السجل والقرارات يُلحق بهما فقط: لا تعديل ولا حذف حتى عبر اتصال البرنامج نفسه (المحفزات قائمة)."""
    L = Ledger(); closed_loser(L)
    L.record_decision(T0, decision="WAIT", outcome="REJECTED", rejected=True, vetoes=["رفض إدارة المخاطر"], setup={"side": "BUY"})
    before = L.chain_head()["anchor"]
    with pytest.raises(sqlite3.IntegrityError): L.db.execute(sql)
    L.db.rollback()
    v = L.verify_chain(before); assert v["ok"] and v["anchor"] == before
