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
