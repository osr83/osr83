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
    px = P.last_price(NOW)                               # سعر حي واقعي: المحرك يرفض سعرًا تجاوز الوقف أو الهدف الأول
    assert short.last_price(NOW) == px
    a = analyze(short.frames(pd.Timestamp(NOW)), Account(balance=5000), NOW, px)
    b = analyze(P.frames(pd.Timestamp(NOW)), Account(balance=5000), NOW, px)
    assert (a.decision, a.sl, a.tps, a.vetoes) == (b.decision, b.sl, b.tps, b.vetoes)

def test_stale_data_veto():
    fr = P.frames(pd.Timestamp(NOW)); r = analyze(fr, Account(), NOW + timedelta(hours=6), 1.0)
    assert r.decision == "WAIT" and any("قديمة" in v for v in r.vetoes)

def test_news_veto():
    ev = [{"title": "CPI", "time": NOW + timedelta(minutes=20)}]
    r = analyze(P.frames(pd.Timestamp(NOW)), Account(balance=5000), NOW, P.last_price(NOW), events=ev)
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


# ====================================================================== رموز الفيتو والإعداد المرشح (بنية لا نص)
import json, math
import pytest
from btcpro import recommendation as C
from btcpro.engine import sizing_code
from btcpro.recommendation import NO_SETUP_CODES, REFUSAL_CODES, VETO_AR, VETO_CODES, Recommendation, format_ar
from btcpro.risk import RiskGuard, lot_size, loss_per_lot

P110 = SyntheticProvider(days=110, seed=7)           # السلسلة نفسها في tests/test_paper.py: إعداد بيع عند 2026-08-20 18:00
at = lambda s: pd.Timestamp(s, tz="UTC").to_pydatetime()
T_SETUP = at("2026-08-20 18:00")


def run_at(when, acct=None, **kw):
    now = at(when) if isinstance(when, str) else when
    return analyze(P110.frames(pd.Timestamp(now)), acct or Account(balance=5000, spread=1.2), now, P110.last_price(now), **kw)


def test_veto_code_names_are_pinned_and_every_code_has_an_arabic_label():
    names = {"DATA_INSUFFICIENT", "DATA_STALE", "TREND_DISAGREE", "DAILY_OPPOSES", "EXHAUSTION", "LOW_CONFLUENCE", "STOP_TOO_WIDE",
             "STOP_INVALID", "NEWS", "RISK_GUARD", "SPREAD_TOO_WIDE", "RISK_MIN_LOT", "RISK_LEVERAGE", "RISK_MARGIN", "PRICE_GATE",
             "LEDGER_ERROR",
             # أضيفت بعد المراجعة: نسبة مخاطرة خارج القاعدة، سعر حي تجاوز الوقف/الهدف الأول، وإعداد حجبه منع التكرار
             "RISK_PCT_INVALID", "PRICE_MOVED", "SUPPRESSED_OPEN", "SUPPRESSED_COOLDOWN"}
    assert set(VETO_CODES) == names and all(getattr(C, n) == n for n in names)        # الرمز هو اسمه: لا يتغير بتغير النص العربي
    assert not (NO_SETUP_CODES & REFUSAL_CODES) and NO_SETUP_CODES | REFUSAL_CODES | {C.LEDGER_ERROR} == VETO_CODES
    assert REFUSAL_CODES == {"NEWS", "RISK_GUARD", "SPREAD_TOO_WIDE", "RISK_MIN_LOT", "RISK_LEVERAGE", "RISK_MARGIN", "PRICE_GATE",
                             "RISK_PCT_INVALID", "PRICE_MOVED", "SUPPRESSED_OPEN", "SUPPRESSED_COOLDOWN"}
    assert set(VETO_AR) == names and all(v and v.isascii() is False for v in VETO_AR.values())


def test_veto_helper_keeps_codes_parallel_to_texts_and_to_dict_carries_both():
    r = Recommendation(id="x", ts=T_SETUP, decision="WAIT")
    r.veto(C.NEWS, "نص أول"); r.veto(C.RISK_MIN_LOT, "نص ثانٍ")
    assert r.vetoes == ["نص أول", "نص ثانٍ"] and r.veto_codes == ["NEWS", "RISK_MIN_LOT"]
    d = json.loads(json.dumps(r.to_dict(), default=str))
    assert d["veto_codes"] == ["NEWS", "RISK_MIN_LOT"] and d["candidate"] is None and d["vetoes"] == r.vetoes
    assert Recommendation(id="y", ts=T_SETUP, decision="WAIT").veto_codes == []         # قائمة مستقلة لكل توصية


@pytest.mark.parametrize("when, code, word", [
    ("2026-08-10 00:00", "EXHAUSTION", "إرهاق"), ("2026-08-11 02:00", "TREND_DISAGREE", "غير متفقين"),
    ("2026-08-16 08:00", "LOW_CONFLUENCE", "توافق الإشارات"), ("2026-08-16 08:30", "STOP_TOO_WIDE", "وقف الخسارة واسع"),
    ("2026-09-13 00:00", "DAILY_OPPOSES", "اليومي يعاكس")])
def test_no_setup_codes_stop_the_engine_without_a_candidate(when, code, word):
    r = run_at(when)
    assert r.decision == "WAIT" and r.veto_codes == [code] and word in r.vetoes[0] and r.candidate is None
    assert code in NO_SETUP_CODES and not r.sl and not r.tps and not r.lot
    ev = [{"title": "CPI", "time": at(when) + timedelta(minutes=20)}]                   # خبر قريب + لا إعداد: الرمزان معًا، ولا مرشح
    r2 = run_at(when, events=ev)
    assert r2.veto_codes == ["NEWS", code] and r2.candidate is None and len(r2.vetoes) == 2 and r.vetoes[0] == r2.vetoes[1]


def test_data_codes():
    r = analyze(P.frames(pd.Timestamp(NOW)), Account(), NOW + timedelta(hours=6), 1.0)
    assert r.veto_codes == ["DATA_STALE"] and r.candidate is None and "قديمة" in r.vetoes[0]
    fr = dict(P.frames(pd.Timestamp(NOW))); fr["15m"] = fr["15m"].tail(20)
    r = analyze(fr, Account(), NOW, 1.0)
    assert r.veto_codes == ["DATA_INSUFFICIENT"] and r.candidate is None and r.decision == "WAIT"
    fr = dict(P.frames(pd.Timestamp(NOW))); fr["1h"] = None
    assert analyze(fr, Account(), NOW, 1.0).veto_codes == ["DATA_INSUFFICIENT"]


def test_issued_recommendation_has_no_codes_and_no_candidate():
    r = run_at(T_SETUP)
    assert r.decision == "SELL" and r.veto_codes == [] and r.vetoes == [] and r.candidate is None and r.lot > 0


def test_min_lot_refusal_records_the_setup_and_the_lot_the_risk_rule_would_need():
    big = run_at(T_SETUP); small_acct = Account(balance=50, spread=1.2)
    r = run_at(T_SETUP, small_acct)
    assert r.decision == "WAIT" and r.veto_codes == ["RISK_MIN_LOT"] and "الحد الأدنى للوت" in r.vetoes[0]
    assert not r.sl and not r.lot and not r.tps                                         # التوصية نفسها بلا مستويات: لم تصدر
    c = r.candidate
    assert c["hypothetical"] is True and c["refused_by"] == ["RISK_MIN_LOT"] and c["side"] == "SELL" == big.decision
    assert (c["sl"], c["tps"], c["entry_lo"], c["entry_hi"]) == (big.sl, big.tps, big.entry_lo, big.entry_hi)   # الإعداد الفني نفسه
    assert c["entry_lo"] < c["px"] < c["entry_hi"] and c["tps"][2] < c["tps"][1] < c["tps"][0] < c["px"] < c["sl"]
    # المخاطرة تُحسب من أسوأ طرف في منطقة الدخول (للبيع: أدناها)، لأن المتابعة الورقية تدخل عنده
    assert c["fill_px"] == c["entry_lo"] < c["px"] and abs(c["stop_dist"] - (c["sl"] - c["fill_px"])) < 1e-9
    assert c["stop_dist"] > c["sl"] - c["px"] and c["score"] == r.score and c["quality"] == r.quality
    lpl = loss_per_lot(small_acct, c["fill_px"], c["sl"])
    assert abs(c["risk_target_usd"] - 0.50) < 1e-12 and abs(c["lot_needed"] - 0.50 / lpl) < 1e-12        # 1% من 50$
    assert c["lot_needed"] < c["min_lot"] == 0.01 and c["lot"] == 0.0                   # اللوت المسموح أصغر من أقل لوت
    assert abs(c["min_lot_loss_usd"] - 0.01 * lpl) < 1e-12 and c["min_lot_loss_usd"] > c["risk_target_usd"]
    assert abs(c["min_lot_risk_pct"] - c["min_lot_loss_usd"] / 50) < 1e-12 and c["min_lot_risk_pct"] > small_acct.risk_pct
    sz = lot_size(small_acct, c["fill_px"], c["sl"])
    assert not sz.ok and sizing_code(sz) == "RISK_MIN_LOT" and abs(sz.loss_at_sl - c["min_lot_loss_usd"]) < 1e-12
    json.dumps(c)                                                                       # بنية قابلة للتسجيل كما هي


def test_refusals_do_not_hide_each_other_and_keep_the_lot_that_would_have_been_used():
    big = run_at(T_SETUP)
    ev = [{"title": "CPI", "time": T_SETUP + timedelta(minutes=20)}]
    r = run_at(T_SETUP, events=ev)                                                       # خبر فقط: اللوت الذي كان سيصدر محفوظ
    assert r.veto_codes == ["NEWS"] and r.news and r.candidate["lot"] == big.lot > 0 and r.candidate["refused_by"] == ["NEWS"]
    g = RiskGuard(Account(balance=5000)); g.consec_losses = 3
    r = run_at(T_SETUP, guard=g)
    assert r.veto_codes == ["RISK_GUARD"] and r.candidate["side"] == "SELL" and r.candidate["lot"] == big.lot
    r = run_at(T_SETUP, Account(balance=5000, spread=60.0))                              # سبريد أوسع من 10% من مسافة الوقف
    assert r.veto_codes == ["SPREAD_TOO_WIDE"] and "السبريد" in r.vetoes[0] and r.candidate["lot"] > 0
    r = run_at(T_SETUP, Account(balance=50, spread=60.0), events=ev, guard=g)            # كل الأسباب معًا، بترتيب الفحص
    assert r.veto_codes == ["NEWS", "RISK_GUARD", "SPREAD_TOO_WIDE", "RISK_MIN_LOT"] == r.candidate["refused_by"]
    assert len(r.vetoes) == 4 and r.candidate["lot"] == 0.0 and r.decision == "WAIT"
    txt = format_ar(r)                                                                   # نص الانتظار لا يعرض مستويات الإعداد المرفوض
    assert "سبب الانتظار" in txt and f"{r.candidate['sl']:,.2f}" not in txt and "منطقة الدخول" not in txt and "وقف الخسارة:" not in txt


def test_sizing_code_is_pinned_to_the_three_refusals_of_lot_size():
    a = Account(balance=50)                                                              # أقل لوت يتجاوز 1%
    sz = lot_size(a, 60000.0, 59900.0); assert not sz.ok and "الحد الأدنى للوت" in sz.reason and sizing_code(sz) == "RISK_MIN_LOT"
    sz = lot_size(Account(balance=50, spread=1.2), 60000.0, 59990.0)                     # اللوت يكفي المخاطرة لكن الرافعة الفعلية تتجاوز 10x
    assert not sz.ok and "الرافعة الفعلية" in sz.reason and sizing_code(sz) == "RISK_LEVERAGE"
    sz = lot_size(Account(balance=10000, leverage=1), 60000.0, 59500.0)                  # الهامش فوق 50% من الرصيد
    assert not sz.ok and "الهامش المطلوب" in sz.reason and sizing_code(sz) == "RISK_MARGIN"
    assert lot_size(Account(balance=5000), 60000.0, 59500.0).ok
    for rp in (0.02, 1.0, 0.0, -0.01, float("nan")):                                     # نسبة مخاطرة خارج (0، 1%]: رفض برمزه الصريح
        sz = lot_size(Account(balance=5000, risk_pct=rp), 60000.0, 59500.0)
        assert not sz.ok and sz.lot == 0.0 and sizing_code(sz) == "RISK_PCT_INVALID" and "risk_pct" in sz.reason
        assert not lot_size(Account(balance=5000), 60000.0, 59500.0, rp).ok
    assert lot_size(Account(balance=5000, risk_pct=0.005), 60000.0, 59500.0).ok


def test_issued_loss_is_the_worst_case_inside_the_entry_zone_and_within_one_percent():
    """اللوت والخسارة المطبوعة محسوبان من أسوأ طرف في منطقة الدخول: دخول عنده ثم الوقف = الخسارة المطبوعة، وهي ≤ 1%."""
    acct = Account(balance=5000, spread=1.2); r = run_at(T_SETUP, acct)
    assert r.decision == "SELL"
    worst = (r.sl - r.entry_lo) * r.usd_per_point + r.cost_usd
    assert abs(worst - r.loss_usd) < 1e-9 and r.loss_usd <= acct.balance * acct.risk_pct + 1e-9
    assert all(0 < x < 3.0 for x in r.rr) and r.rr[0] < 1.0                              # R:R من أسوأ دخول: أقل من الاسمي


def test_live_price_beyond_the_stop_or_the_first_target_is_refused_with_a_code():
    base = run_at(T_SETUP); fr = P110.frames(pd.Timestamp(T_SETUP)); acct = Account(balance=5000, spread=1.2)
    for live in (base.sl, base.sl + 50.0, base.tps[0], base.tps[2] - 10.0, 0.0, float("nan")):
        r = analyze(fr, acct, T_SETUP, live)
        assert r.decision == "WAIT" and r.veto_codes == ["PRICE_MOVED"] and r.candidate["refused_by"] == ["PRICE_MOVED"]
        assert r.candidate["side"] == "SELL" and r.candidate["lot"] == base.lot and not r.sl and not r.tps
    inside = analyze(fr, acct, T_SETUP, (base.entry_lo + base.entry_hi) / 2)
    assert inside.decision == "SELL" and inside.veto_codes == []


def test_stale_or_missing_4h_and_daily_frames_stop_the_engine():
    fr = dict(P110.frames(pd.Timestamp(T_SETUP))); px = P110.last_price(T_SETUP); acct = Account(balance=5000, spread=1.2)
    old = dict(fr); old["4h"] = fr["4h"].iloc[:-6]
    assert analyze(old, acct, T_SETUP, px).veto_codes == ["DATA_STALE"]
    for bad in (fr["4h"].iloc[:0], fr["4h"].tail(20), None):
        cut = dict(fr); cut["4h"] = bad
        r = analyze(cut, acct, T_SETUP, px)
        assert r.decision == "WAIT" and r.veto_codes == ["DATA_INSUFFICIENT"] and r.candidate is None
    cut = {k: v for k, v in fr.items() if k != "4h"}
    assert analyze(cut, acct, T_SETUP, px).veto_codes == ["DATA_INSUFFICIENT"]
    day = dict(fr); day["1D"] = fr["1D"].iloc[:-4]
    assert analyze(day, acct, T_SETUP, px).veto_codes == ["DATA_STALE"]


def test_codes_and_candidate_invariants_hold_on_every_cycle():
    seen, t = set(), P110.base.index[76 * 288]
    for acct in (Account(balance=5000, spread=1.2), Account(balance=60, spread=1.2), Account(balance=5000)):
        for i in range(0, 6 * 96, 2):                                                    # 6 أيام، كل نصف ساعة، ثلاثة حسابات
            now = (t + timedelta(minutes=15 * i)).to_pydatetime()
            r = analyze(P110.frames(pd.Timestamp(now)), acct, now, P110.last_price(now))
            assert len(r.veto_codes) == len(r.vetoes) and set(r.veto_codes) <= VETO_CODES
            seen |= set(r.veto_codes)
            if r.decision != "WAIT":
                assert not r.veto_codes and r.candidate is None and r.lot >= acct.min_lot
                assert r.loss_usd <= acct.balance * acct.risk_pct + 1e-9
                continue
            assert r.veto_codes, "كل انتظار له رمز سبب"
            has_setup = not (set(r.veto_codes) & NO_SETUP_CODES)
            assert (r.candidate is not None) == has_setup
            if has_setup:
                c = r.candidate
                assert set(r.veto_codes) <= REFUSAL_CODES and c["refused_by"] == list(dict.fromkeys(r.veto_codes))
                assert c["side"] in ("BUY", "SELL") and math.isfinite(c["sl"]) and len(c["tps"]) == 3 and c["stop_dist"] > 0
                assert (c["lot"] == 0.0) == any(x.startswith("RISK_") and x != "RISK_GUARD" for x in r.veto_codes)
    assert {"TREND_DISAGREE", "EXHAUSTION", "LOW_CONFLUENCE", "SPREAD_TOO_WIDE", "RISK_MIN_LOT"} <= seen, seen
