import json, pytest
from pathlib import Path
from btcpro.mt5_bridge import MT5Bridge, ReadOnlyMT5
from btcpro.config import Account, save_account, load_account
from btcpro.telegram_bot import Telegram, intent_of, handle
from btcpro.recommendation import Recommendation, format_ar
from datetime import datetime, timezone, timedelta

class FakeMT5:
    TIMEFRAME_M5 = 5
    def __init__(self): self.calls = []
    def initialize(self, **k): self.calls.append("initialize"); return True
    def symbol_select(self, *a): return True
    def symbol_info(self, s):
        class I: trade_contract_size=1.0; volume_min=0.01; volume_step=0.01; volume_max=50.0; spread=640; digits=2; point=0.01; trade_stops_level=0; currency_profit="USD"
        return I
    def account_info(self):
        class A: balance=100.0; leverage=400; currency="USD"; margin_so_call=60; margin_so_so=0
        return A
    def symbol_info_tick(self, s):
        class T: bid=43521.75; ask=43528.15; time=1796496000
        return T
    def last_error(self): return (0, "ok")
    def order_send(self, *a): raise AssertionError("TRADE CALLED")

def test_mt5_bridge_is_read_only():
    ro = ReadOnlyMT5(FakeMT5())
    for bad in ("order_send", "order_check", "positions_get", "orders_get", "history_orders_get", "login"):
        with pytest.raises(PermissionError): getattr(ro, bad)

def test_mt5_spec_and_config_sync(tmp_path, monkeypatch):
    cfg = tmp_path / "config" / "account.json"; cfg.parent.mkdir(); (tmp_path / "data").mkdir()
    save_account(Account(min_lot=0.5), cfg)
    monkeypatch.setenv("MT5_LOGIN", "123"); monkeypatch.setenv("MT5_INVESTOR_PASSWORD", "x"); monkeypatch.setenv("MT5_SERVER", "Exness-MT5Real")
    b = MT5Bridge(FakeMT5()); b.connect(); new = b.sync_account_config(cfg)
    assert new.min_lot == 0.01 and new.verified and abs(new.spread - 6.4) < 1e-6 and load_account(cfg).verified
    assert (tmp_path / "data" / "exness_spec.json").exists()

def test_mt5_requires_env(monkeypatch):
    for k in ("MT5_LOGIN", "MT5_INVESTOR_PASSWORD", "MT5_SERVER"): monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError): MT5Bridge(FakeMT5()).connect()

def test_no_trading_calls_in_source():
    src = (Path("btcpro") / "mt5_bridge.py").read_text(encoding="utf-8")
    assert "order_send(" not in src and "ALLOWED" in src

def test_telegram_dry_run_and_intents(tmp_path):
    tg = Telegram(token="", chat_id="", outbox=tmp_path / "o.jsonl"); assert tg.dry
    tg.send("مرحبا"); tg.send_photo("x.png", "cap")
    lines = (tmp_path / "o.jsonl").read_text(encoding="utf-8").splitlines(); assert len(lines) == 2
    cases = {"حلل البيتكوين الآن": "analyze", "هل توجد فرصة دخول؟": "opportunity", "أين أضع وقف الخسارة؟": "sl", "ما الأهداف المناسبة؟": "tp",
             "ما حجم اللوت المناسب لرصيدي؟": "lot", "ما الأخبار المؤثرة؟": "news", "أعطني ملخص السوق": "market", "أعطني نتائج توصيات اليوم": "today",
             "أعطني نتائج الأسبوع": "week", "أوقف التنبيهات": "pause", "استأنف المراقبة": "resume", "لماذا هبط البيتكوين؟": "why_down",
             "لماذا ارتفع البيتكوين؟": "why_up", "هل ألغي التوصية السابقة؟": "cancel", "هل أخرج من الصفقة؟": "exit", "هل تغير التحليل السابق؟": "changed"}
    for text, want in cases.items(): assert intent_of(text) == want, text

def test_telegram_poll_ignores_foreign_chats(tmp_path):
    class R:
        def __init__(s, j): s.j = j
        def json(s): return s.j
    class S:
        def get(s, *a, **k): return R({"result": [{"update_id": 1, "message": {"chat": {"id": 999}, "text": "hack"}},
                                                   {"update_id": 2, "message": {"chat": {"id": 42}, "text": "حلل"}}]})
    tg = Telegram(token="t", chat_id="42", session=S(), outbox=tmp_path / "o"); msgs, off = tg.poll()
    assert [m["text"] for m in msgs] == ["حلل"] and off == 3

def test_format_contains_all_required_fields():
    t = datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)
    r = Recommendation(id="x", ts=t, decision="BUY", price=100, price_source="Exness", entry_lo=99, entry_hi=101, sl=95, tps=[105, 110, 115],
                       lot=0.01, loss_usd=1.2, profit_usd=[0.5, 1, 1.5], rr=[1, 2, 3], quality="عالية", score=5, reasons=["س"], confirm=["ت"],
                       cancel=["إ"], news=["خبر"], valid_until=t + timedelta(hours=1), trade_type="يومية")
    s = format_ar(r)
    for w in ("منطقة الدخول", "وقف الخسارة", "الهدف 1", "الهدف 3", "اللوت", "الخسارة المحتملة", "الصلاحية", "الأسباب", "شروط التأكيد", "شروط الإلغاء", "الأخبار", "الإمارات", "افتراضية"):
        assert w in s, w
