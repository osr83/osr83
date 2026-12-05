import pandas as pd
from datetime import timedelta
from btcpro.config import Account
from btcpro.data_sources import SyntheticProvider, CSVProvider
from btcpro.engine import analyze
from btcpro.structure import swings, liquidity_sweep, fair_value_gaps

P = SyntheticProvider(days=140, seed=7)
NOW = P.base.index[90 * 288 + 100].to_pydatetime()

def test_frames_exclude_unclosed_and_future_bars():
    fr = P.frames(pd.Timestamp(NOW)); mins = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1D": 1440}
    for k, df in fr.items():
        assert (df.index[-1] + pd.Timedelta(minutes=mins[k])) <= pd.Timestamp(NOW), k

def test_no_lookahead_same_decision_when_future_appended():
    short = SyntheticProvider(days=140, seed=7); short.base = short.base[short.base.index <= pd.Timestamp(NOW)]
    from btcpro.indicators import resample
    from btcpro.data_sources.providers import RULES
    short._c = {"5m": short.base, **{k: resample(short.base, r) for k, (r, _) in RULES.items()}}
    a = analyze(short.frames(pd.Timestamp(NOW)), Account(balance=5000), NOW, 1.0)
    b = analyze(P.frames(pd.Timestamp(NOW)), Account(balance=5000), NOW, 1.0)
    assert (a.decision, a.sl, a.tps, a.vetoes) == (b.decision, b.sl, b.tps, b.vetoes)

def test_stale_data_veto():
    fr = P.frames(pd.Timestamp(NOW)); r = analyze(fr, Account(), NOW + timedelta(hours=6), 1.0)
    assert r.decision == "WAIT" and any("قديمة" in v for v in r.vetoes)

def test_news_veto():
    ev = [{"title": "CPI", "time": NOW + timedelta(minutes=20)}]
    r = analyze(P.frames(pd.Timestamp(NOW)), Account(balance=5000), NOW, 1.0, events=ev)
    assert r.decision == "WAIT" and r.news

def test_every_recommendation_obeys_rules_big_and_small_account():
    small, big = Account(), Account(balance=5000)
    recs_small, recs_big = [], []
    t = P.base.index[80 * 288]
    for i in range(0, 60 * 96, 4):                       # كل ساعة تقريبًا
        now = (t + timedelta(minutes=15 * i)).to_pydatetime(); fr = P.frames(pd.Timestamp(now)); px = P.last_price(now)
        recs_small.append(analyze(fr, small, now, px)); recs_big.append(analyze(fr, big, now, px))
    for r in recs_small:          # أي توصية للحساب الصغير يجب ألا تتجاوز 1% حتى بأقل لوت
        if r.decision != "WAIT":
            assert r.lot == small.min_lot and r.loss_usd <= small.balance * small.risk_pct + 1e-9
    assert any("الحد الأدنى للوت" in v for r in recs_small for v in r.vetoes), "يجب أن يظهر رفض الحد الأدنى للوت"
    assert sum(r.decision != "WAIT" for r in recs_small) <= sum(r.decision != "WAIT" for r in recs_big)
    trades = [r for r in recs_big if r.decision != "WAIT"]
    for r in trades:
        assert r.lot >= big.min_lot and r.loss_usd <= big.balance * big.risk_pct + 1e-9
        assert (r.sl < r.price < r.tps[0]) if r.decision == "BUY" else (r.tps[0] < r.price < r.sl)
        assert r.tps == sorted(r.tps) if r.decision == "BUY" else r.tps == sorted(r.tps, reverse=True)
        assert all(x > 0 for x in r.profit_usd) and r.quality in ("عالية", "متوسطة")

def test_structure_on_real_btc_fixture():
    p = CSVProvider("tests/fixtures/btcusdt_5m_real_ohlc_72bars.csv"); d = p.base
    sw = swings(d); assert len(sw) >= 3 and all(s.confirm > s.pos for s in sw)
    assert liquidity_sweep(d, lookback=20) in (-1, 0, 1); assert isinstance(fair_value_gaps(d), list)
