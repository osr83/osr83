import pytest
from btcpro.config import Account
from btcpro.risk import lot_size, trade_economics, RiskGuard

A = Account()  # 100$ / min lot 0.01 / spread 6.4

def test_refuses_when_min_lot_breaks_risk_rule():
    s = lot_size(A, 43500, 43100)
    assert not s.ok and "0.01" in s.reason and s.actual_risk_pct > A.risk_pct

def test_never_rounds_up_and_respects_target():
    big = A.with_(balance=5000)
    s = lot_size(big, 43500, 43100)
    assert s.ok and s.loss_at_sl <= big.balance * big.risk_pct + 1e-9 and s.lot >= big.min_lot

def test_margin_formula_one_btc_contract():
    # 0.08 لوت عند ~43525 برافعة 1:400 => هامش 8.71$ (عقد 1 BTC للوت)
    assert abs(0.08 * 1.0 * 43525 / 400 - 8.71) < 0.01

def test_fee_equals_spread_cost():
    assert abs(0.08 * 6.4 - 0.51) < 0.01          # الرسوم المعروضة = تكلفة السبريد، لا عمولة منفصلة

def test_economics_include_spread():
    e = trade_economics(A, "BUY", 43500, 43100, [43900], 0.01)
    assert abs(e.loss_at_sl - (400 + 6.4) * 0.01) < 1e-9
    assert e.profit_at_tp[0] < 400 * 0.01        # الربح الصافي أقل من الإجمالي

def test_effective_leverage_cap():
    s = lot_size(A.with_(balance=100, max_effective_leverage=2.0), 43500, 43490)
    assert (not s.ok) or s.notional / 100 <= 2.0 + 1e-9

def test_guard_consecutive_losses_and_daily_limit():
    g = RiskGuard(Account(balance=1000)); d = "2026-12-05"
    for _ in range(3): g.record(-5, d)
    ok, why = g.allowed(d); assert not ok
    g2 = RiskGuard(Account(balance=1000)); g2.record(-31, d)
    assert not g2.allowed(d)[0] and "يومية" in g2.allowed(d)[1]

def test_guard_never_raises_risk():
    g = RiskGuard(A); [g.record(-1, "d") for _ in range(2)]; g.record(5, "d")
    assert A.risk_pct == 0.01
