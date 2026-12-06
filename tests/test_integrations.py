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
        class A: balance=100.0; leverage=400; currency="USD"; margin_so_call=60; margin_so_so=0; trade_allowed=False   # جلسة مستثمر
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


# ====================================================================== جسر القراءة فقط: القائمة البيضاء والحجب
import re, time as _time
import pandas as pd
from btcpro import mt5_bridge
from btcpro.mt5_bridge import ALLOWED, CONST_PREFIXES, mask_login
from btcpro.data_sources import BinancePublicProvider, MT5Provider

# كل دوال مكتبة MetaTrader5 الرسمية (توثيق MQL5 "Python Integration"). ما ليس في القائمة البيضاء يجب أن يُحجب.
MT5_API = ["initialize", "login", "shutdown", "version", "last_error", "account_info", "terminal_info", "symbols_total", "symbols_get",
           "symbol_info", "symbol_info_tick", "symbol_select", "market_book_add", "market_book_get", "market_book_release",
           "copy_rates_from", "copy_rates_from_pos", "copy_rates_range", "copy_ticks_from", "copy_ticks_range", "orders_total",
           "orders_get", "order_calc_margin", "order_calc_profit", "order_check", "order_send", "positions_total", "positions_get",
           "history_orders_total", "history_orders_get", "history_deals_total", "history_deals_get"]
READ_ONLY_14 = {"initialize", "shutdown", "symbol_info", "symbol_info_tick", "symbol_select", "copy_rates_from_pos", "account_info",
                "last_error", "terminal_info", "version", "symbols_get", "symbols_total", "order_calc_margin", "order_calc_profit"}


class Everything:
    """وحدة وهمية فيها كل دوال MT5؛ أي نداء لدالة غير مسموحة يُسجَّل كي يفشل الاختبار إن وصل."""
    TIMEFRAME_M5 = 5; ORDER_TYPE_BUY = 0; ORDER_TYPE_SELL = 1; SYMBOL_TRADE_MODE_FULL = 4; TRADE_ACTION_DEAL = 1
    TIMEFRAME_TRAP = staticmethod(lambda *a, **k: "raw function behind a constant prefix")
    ORDER_TYPE_BUY_TRAP = True
    def __init__(self): self.called = []
    def __getattr__(self, name):
        if name in MT5_API:
            def fn(*a, **k): self.called.append(name); return 12.5 if name.startswith("order_calc") else True
            return fn
        raise AttributeError(name)


def test_whitelist_is_exactly_the_fourteen_read_and_calc_functions():
    assert ALLOWED == READ_ONLY_14
    assert not [n for n in ALLOWED if re.search(r"send|check|login|positions|orders_|history|book|copy_ticks", n)]
    assert all(p.isupper() and p.replace("_", "").isalpha() for p in CONST_PREFIXES)
    assert not [p for p in CONST_PREFIXES if p.startswith(("TRADE_ACTION", "ORDER_FILLING", "ORDER_TIME", "ORDER_STATE", "POSITION", "DEAL"))]


def test_every_other_mt5_function_is_blocked_and_never_reaches_the_module():
    raw = Everything(); ro = ReadOnlyMT5(raw)
    blocked = [n for n in MT5_API if n not in READ_ONLY_14]
    assert len(blocked) == 18 and {"order_send", "order_check", "login", "positions_get", "orders_get", "history_deals_get"} <= set(blocked)
    for name in blocked + ["TRADE_ACTION_DEAL", "_mt5", "mt5", "anything_else"]:
        with pytest.raises(PermissionError): getattr(ro, name)
    for dunder in ("__dict__", "__wrapped__", "__getstate__x__"):         # بروتوكولات بايثون: غير موجودة (ولا تصل إلى الوحدة)
        with pytest.raises(AttributeError): getattr(ro, dunder)
    assert raw.called == []                                   # الحجب قبل الوصول إلى الوحدة لا بعده
    for name in sorted(READ_ONLY_14): getattr(ro, name)()
    assert sorted(raw.called) == sorted(READ_ONLY_14)


def test_allowed_functions_come_back_as_thin_wrappers_not_the_modules_bound_functions():
    """مراجعة الأمان S15: الدالة المسموحة لا تحمل ‎__self__‎ يعيد الوحدة الخام، والنداء يمرّ كما هو بوسائطه وقيمته."""
    class Raw:
        def __init__(self): self.seen = []
        def symbol_info(self, name, *, extra=None): self.seen.append((name, extra)); return {"name": name}
        def order_send(self, *a, **k): raise AssertionError("TRADE CALLED")
    raw = Raw(); ro = ReadOnlyMT5(raw)
    assert raw.symbol_info.__self__ is raw                    # الدالة المرتبطة الأصلية تعيد الوحدة: لهذا لا تُسلَّم كما هي
    fn = ro.symbol_info
    assert fn is not raw.symbol_info and not hasattr(fn, "__self__") and fn.__name__ == "symbol_info"
    assert fn("BTCUSDm", extra=7) == {"name": "BTCUSDm"} and raw.seen == [("BTCUSDm", 7)]
    assert getattr(ro, "version", None) is None               # دالة غير موجودة في الوحدة: AttributeError عند الطلب، كما كان
    with pytest.raises(PermissionError): getattr(ro, "order" + "_send")
    assert raw.seen == [("BTCUSDm", 7)]


def test_calculators_are_reachable_and_constants_must_be_plain_ints():
    raw = Everything(); ro = ReadOnlyMT5(raw)
    assert ro.order_calc_margin(0, "BTCUSDm", 0.01, 60000.0) == 12.5 and ro.order_calc_profit(0, "BTCUSDm", 0.01, 1.0, 2.0) == 12.5
    assert ro.TIMEFRAME_M5 == 5 and ro.ORDER_TYPE_SELL == 1 and ro.SYMBOL_TRADE_MODE_FULL == 4
    for trap in ("TIMEFRAME_TRAP", "ORDER_TYPE_BUY_TRAP"):                # دالة أو bool خلف بادئة ثابت: محجوبة
        with pytest.raises(PermissionError): getattr(ro, trap)
    with pytest.raises(AttributeError): ro.TIMEFRAME_MISSING


def test_wrapper_cannot_be_reconfigured():
    ro = ReadOnlyMT5(Everything())
    for name, val in (("order_send", print), ("_get", lambda n: 1), ("x", 1)):
        with pytest.raises(PermissionError): setattr(ro, name, val)
    assert not hasattr(ro, "__dict__") and ReadOnlyMT5.__slots__ == ("_get",)
    b = MT5Bridge(Everything())
    assert isinstance(b.m, ReadOnlyMT5) and not [k for k, v in vars(b).items() if isinstance(v, Everything)]


def test_no_trading_or_position_calls_anywhere_in_project_source():
    root = Path(__file__).resolve().parent.parent
    bad = re.compile(r"order_send|order_check|positions_get|positions_total|orders_get|orders_total|history_deals|history_orders|"
                     r"TRADE_ACTION|ORDER_FILLING|market_book|\.login\(")
    files = [p for d in ("btcpro", "scripts", "dashboard") for p in (root / d).rglob("*.py")]
    assert len(files) > 15
    hits = [f"{p.relative_to(root)}:{i}" for p in files for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if bad.search(line)]
    assert hits == []


def test_mask_login_keeps_only_last_two_digits():
    assert mask_login(123456789) == "*******89" and mask_login("40012345") == "******45" and "400123" not in mask_login(40012345)
    assert mask_login(7) == "**" and mask_login(42) == "**" and mask_login(None) == "**" and mask_login("") == "**" and mask_login(123) == "**23"


# ---------------------------------------------------------------------- الاتصال: كلمة المستثمر، الالتصاق، رفض جلسة تداول
class Acct:
    login = 40012345; name = "Private Holder Name"; company = "Exness Technologies Ltd"; server = "Exness-MT5Trial9"
    trade_mode = 0; margin_mode = 2; currency = "USD"; leverage = 400; balance = 100.0; equity = 100.0; credit = 0.0; margin = 0.0
    margin_free = 100.0; margin_level = 0.0; margin_so_mode = 0; margin_so_call = 60.0; margin_so_so = 0.0
    trade_allowed = False; trade_expert = True; limit_orders = 1024


class ConnMT5(FakeMT5):
    def __init__(self, trade_allowed=False, ok=True, account=True):
        super().__init__(); self.init_args = None; self.ok = ok; self.account = account; self.shut = 0
        self.acct = type("A", (Acct,), {"trade_allowed": trade_allowed})
    def initialize(self, *a, **k): self.init_args = (a, k); return self.ok
    def account_info(self): return self.acct if self.account else None
    def shutdown(self): self.shut += 1; return True
    def last_error(self): return (-6, "Terminal: Authorization failed")


def env(monkeypatch, **kw):
    for k in ("MT5_LOGIN", "MT5_INVESTOR_PASSWORD", "MT5_SERVER", "MT5_TERMINAL_PATH", "BTCPRO_ALLOW_TRADING_SESSION", "MT5_SERVER_UTC_OFFSET_HOURS"):
        monkeypatch.delenv(k, raising=False)
    for k, v in kw.items(): monkeypatch.setenv(k, v)


def test_connect_with_investor_credentials_passes_them_only_to_initialize(monkeypatch):
    env(monkeypatch, MT5_LOGIN=str(Acct.login), MT5_INVESTOR_PASSWORD="inv-SECRET-pw", MT5_SERVER="Exness-MT5Trial9")
    m = ConnMT5(); b = MT5Bridge(m, symbol="BTCUSDm"); b.connect()
    assert m.init_args == ((), {"login": 40012345, "password": "inv-SECRET-pw", "server": "Exness-MT5Trial9"})
    assert b.readonly_session is True and b.attached is False
    assert "inv-SECRET-pw" not in json.dumps({k: str(v) for k, v in vars(b).items()})          # لا تُخزَّن كلمة المرور في الجسر
    s = b.account_summary()
    assert s["login_masked"] == "******45" and "name" not in s and "Private Holder Name" not in json.dumps(s, default=str)
    assert "40012345" not in json.dumps(s, default=str) and s["trade_mode_name"] == "demo" and s["margin_mode_name"] == "retail_hedging"


def test_attach_mode_needs_no_password_at_all(monkeypatch):
    env(monkeypatch)
    m = ConnMT5(); b = MT5Bridge(m); b.connect(attach=True)
    assert m.init_args == ((), {}) and b.attached is True and b.readonly_session is True
    env(monkeypatch, MT5_TERMINAL_PATH=r"C:\Program Files\MetaTrader 5 EXNESS\terminal64.exe")
    m2 = ConnMT5(); MT5Bridge(m2).connect(attach=True)
    assert m2.init_args == ((r"C:\Program Files\MetaTrader 5 EXNESS\terminal64.exe",), {})


def test_trading_enabled_session_is_refused_by_default(monkeypatch):
    env(monkeypatch)
    m = ConnMT5(trade_allowed=True); b = MT5Bridge(m)
    with pytest.raises(RuntimeError, match="كلمة مرور المستثمر"): b.connect(attach=True)
    assert m.shut == 1 and b.readonly_session is False
    m2 = ConnMT5(trade_allowed=True); b2 = MT5Bridge(m2); b2.connect(attach=True, require_readonly=False)      # وضع التشخيص (exness_verify)
    assert b2.readonly_session is False and m2.shut == 0
    env(monkeypatch, BTCPRO_ALLOW_TRADING_SESSION="1")                                                     # لا تجاوز: المتغير لا يعطّل الرفض
    m3 = ConnMT5(trade_allowed=True)
    with pytest.raises(RuntimeError, match="كلمة مرور المستثمر"): MT5Bridge(m3).connect(attach=True)
    assert m3.shut == 1
    for bad in ("order_send", "order_check", "positions_get"):                                             # الحجب قائم حتى في جلسة تداول
        with pytest.raises(PermissionError): getattr(b2.m, bad)


def test_session_guard_fails_closed_on_truthy_non_bool_and_unknown_values(monkeypatch, tmp_path):
    """trade_allowed قد يعود int أو numpy.bool_ من الطرفية؛ وقد لا يعود أصلًا. لا شيء من ذلك يُعامل كقراءة فقط."""
    import numpy as np
    from btcpro.mt5_bridge import session_is_readonly
    assert session_is_readonly(False) is True and session_is_readonly(0) is True and session_is_readonly(np.bool_(False)) is True
    for v in (True, 1, np.bool_(True), np.int64(1)):
        assert session_is_readonly(v) is False, repr(v)
    for v in (None, "false", 0.0, object()):
        assert session_is_readonly(v) is None, repr(v)
    env(monkeypatch)
    for v in (1, np.bool_(True), None, "false"):
        m = ConnMT5(trade_allowed=v); b = MT5Bridge(m)
        with pytest.raises(RuntimeError, match="كلمة مرور المستثمر"): b.connect(attach=True)
        assert m.shut == 1 and b.readonly_session is not True, repr(v)
    # جلسة غير مؤكدة (وضع التشخيص) لا تكتب config/account.json ولا تضع verified
    cfg = tmp_path / "config" / "account.json"; cfg.parent.mkdir(); save_account(Account(), cfg)
    for v in (True, None):
        b = MT5Bridge(ConnMT5(trade_allowed=v)); b.connect(attach=True, require_readonly=False)
        with pytest.raises(RuntimeError, match="لم يُكتب الإعداد"): b.sync_account_config(cfg)
        assert load_account(cfg) == Account() and not (tmp_path / "data" / "exness_spec.json").exists()


def test_sync_refuses_an_account_currency_it_cannot_convert_and_writes_nothing(monkeypatch, tmp_path):
    """رصيد بعملة غير USD/USC لا يُكتب كأنه دولار: RuntimeError، والإعداد لا يُمس."""
    env(monkeypatch)
    cfg = tmp_path / "config" / "account.json"; cfg.parent.mkdir(); save_account(Account(), cfg)
    m = ConnMT5(); m.acct = type("A", (m.acct,), {"currency": "EUR"})
    b = MT5Bridge(m); b.connect(attach=True)
    with pytest.raises(RuntimeError, match="EUR"): b.sync_account_config(cfg)
    assert load_account(cfg) == Account() and not (tmp_path / "data" / "exness_spec.json").exists()


def test_connect_failures_are_clear_and_never_echo_the_password(monkeypatch):
    env(monkeypatch, MT5_LOGIN=str(Acct.login), MT5_INVESTOR_PASSWORD="inv-SECRET-pw", MT5_SERVER="Exness-MT5Trial9")
    with pytest.raises(RuntimeError) as e: MT5Bridge(ConnMT5(ok=False)).connect()
    assert "Authorization failed" in str(e.value) and "inv-SECRET-pw" not in str(e.value) and "40012345" not in str(e.value)
    with pytest.raises(RuntimeError, match="لا حساب مسجّل"): MT5Bridge(ConnMT5(account=False)).connect()
    env(monkeypatch, MT5_LOGIN="not-a-number", MT5_INVESTOR_PASSWORD="inv-SECRET-pw", MT5_SERVER="x")
    with pytest.raises(RuntimeError) as e2: MT5Bridge(ConnMT5()).connect()
    assert "أرقام فقط" in str(e2.value) and "inv-SECRET-pw" not in str(e2.value) and e2.value.__cause__ is None


# ---------------------------------------------------------------------- وقت الخادم: التيك والشموع تُصحَّح إلى UTC
class ClockMT5(ConnMT5):
    """خادم بتوقيت UTC+offset: وقت التيك والشموع = UTC + offset (كما في MetaTrader). كل قراءة تيك تقدّم الساعة."""
    TIMEFRAME_M5 = 5; TIMEFRAME_M15 = 15; TIMEFRAME_H1 = 60; TIMEFRAME_H4 = 240; TIMEFRAME_D1 = 1440
    def __init__(self, offset_h=0.0, frozen=False, lag=0.4, **kw):
        super().__init__(**kw); self.offset = offset_h * 3600; self.frozen = frozen; self.lag = lag
        self.t = 1_800_000_000.0; self.frozen_at = self.t - 3 * 3600
    def clock(self): return self.t
    def sleep(self, s): self.t += s
    def symbol_info_tick(self, s):
        utc = self.frozen_at if self.frozen else self.t - self.lag
        class T: bid = 60000.0; ask = 60006.4; time = int(utc + self.offset); time_msc = int((utc + self.offset) * 1000)
        return T
    def copy_rates_from_pos(self, sym, tf, pos, n):
        import numpy as np
        step = tf * 60; last = (int(self.t) // step) * step
        opens = np.arange(last - (n - 1) * step, last + 1, step, dtype="int64")
        dt = np.dtype([("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"), ("tick_volume", "u8")])
        a = np.zeros(len(opens), dt); a["time"] = opens + int(self.offset)
        a["open"] = a["close"] = 60000.0; a["high"] = 60010.0; a["low"] = 59990.0; a["tick_volume"] = 7
        return a


@pytest.mark.parametrize("off", [0.0, 2.0, 3.0, 5.5, -5.0])
def test_server_time_offset_is_measured_from_a_live_tick_and_applied(monkeypatch, off):
    env(monkeypatch)
    m = ClockMT5(offset_h=off); b = MT5Bridge(m, symbol="BTCUSDm", clock=m.clock); b.connect(attach=True)
    c = b.calibrate_clock(sleep=m.sleep)
    assert c["verified"] and c["live"] and c["offset_hours"] == off and 0 <= c["tick_age_s"] < 1 and b.clock_verified
    tk = b.tick(); now = pd.Timestamp(m.t, unit="s", tz="UTC")
    assert abs((now - tk["time"]).total_seconds() - 0.4) < 0.01 and abs(tk["spread"] - 6.4) < 1e-9 and tk["symbol"] == "BTCUSDm"
    r = b.rates("5m", 10)
    assert r.index[-1] == now.floor("5min") and list(r.columns) == ["open", "high", "low", "close", "volume"] and r["volume"].iloc[-1] == 7.0
    fr = MT5Provider(b).frames(now)                                         # شموع مغلقة فقط: الشمعة الجارية مستبعدة
    assert fr["5m"].index[-1] == now.floor("5min") - pd.Timedelta(minutes=5) and fr["1h"].index[-1] + pd.Timedelta(hours=1) <= now
    p = MT5Provider(b); assert abs(p.last_price(now) - 60003.2) < 1e-9 and abs(p.spread(now) - 6.4) < 1e-9 and p.last_tick["bid"] == 60000.0


def test_clock_is_not_trusted_when_market_is_not_ticking(monkeypatch):
    env(monkeypatch)
    m = ClockMT5(offset_h=3.0, frozen=True); b = MT5Bridge(m, clock=m.clock); b.connect(attach=True)
    c = b.calibrate_clock(sleep=m.sleep)
    assert c["verified"] is False and c["live"] is False and b.clock_verified is False and b.utc_offset_s == 0.0 and "غير مؤكد" in c["note"]
    env(monkeypatch, MT5_SERVER_UTC_OFFSET_HOURS="3")                       # إدخال يدوي احتياطي
    assert MT5Bridge(ClockMT5()).utc_offset_s == 10800.0
    class NoRates(ClockMT5):
        def copy_rates_from_pos(self, *a): return None
    with pytest.raises(RuntimeError, match="لا شموع"): MT5Bridge(NoRates()).rates("5m")


# ---------------------------------------------------------------------- Binance العام: data-api.binance.vision
class Resp:
    def __init__(self, j, status=200): self.j, self.status = j, status
    def json(self): return self.j
    def raise_for_status(self):
        if self.status != 200: raise RuntimeError(f"HTTP {self.status}")


class FakeBinance:
    """جلسة HTTP وهمية: ساعة Binance = ساعة الجهاز + skew. الشموع تتضمن الشمعة الجارية كما في الواقع."""
    def __init__(self, clock, skew=0.0, fail=()): self.clock, self.skew, self.fail, self.calls = clock, skew, set(fail), []
    def get(self, url, params=None, timeout=None):
        path = url.split("/api/v3/")[1]; self.calls.append((url, dict(params or {}), timeout)); self.clock.t += 0.05
        if path in self.fail: return Resp({}, 403)
        ex = self.clock.t + self.skew
        if path == "time": return Resp({"serverTime": int(ex * 1000)})
        if path == "ticker/bookTicker": return Resp({"symbol": "BTCUSDT", "bidPrice": "43185.83000000", "bidQty": "1.2", "askPrice": "43185.84000000", "askQty": "0.5"})
        mins = {"1m": 1, "5m": 5, "15m": 15, "1h": 60, "4h": 240, "1d": 1440}[params["interval"]]; step = mins * 60
        last = (int(ex) // step) * step
        return Resp([[(last - i * step) * 1000, "100.0", "101.0", "99.0", "100.5", "3.0", 0, "0", 0, "0", "0", "0"] for i in range(params["limit"] - 1, -1, -1)])


class T0:
    def __init__(self, t): self.t = float(t)
    def __call__(self): return self.t


def test_binance_provider_uses_public_data_api_and_parses_book_ticker():
    clk = T0(1_800_000_100); s = FakeBinance(clk); p = BinancePublicProvider(session=s, clock=clk)
    assert BinancePublicProvider.API == "https://data-api.binance.vision/api/v3" and p.name == "binance-public"
    t = p.book_ticker()
    assert s.calls[0][0] == "https://data-api.binance.vision/api/v3/ticker/bookTicker" and s.calls[0][1] == {"symbol": "BTCUSDT"} and s.calls[0][2] == 10
    assert t["bid"] == 43185.83 and t["ask"] == 43185.84 and abs(t["mid"] - 43185.835) < 1e-9 and abs(t["spread"] - 0.01) < 1e-9
    assert abs(t["latency_ms"] - 50.0) < 1e-3 and t["source"] == "binance-public BTCUSDT" and t["time"].tzinfo is not None
    assert abs(p.last_price(None) - 43185.835) < 1e-9 and all("binance.vision" in c[0] for c in s.calls)
    s2 = FakeBinance(clk, fail={"ticker/bookTicker"}); p2 = BinancePublicProvider(session=s2, clock=clk)
    with pytest.raises(RuntimeError, match="HTTP 403"): p2.book_ticker()
    assert p2.last_price(None) == 100.5 and s2.calls[-1][1]["interval"] == "1m"            # بديل: آخر شمعة دقيقة
    class Crossed(FakeBinance):
        def get(self, *a, **k): return Resp({"bidPrice": "10", "askPrice": "9"})
    with pytest.raises(ValueError): BinancePublicProvider(session=Crossed(clk), clock=clk).book_ticker()


def test_binance_frames_are_closed_bars_only_and_cached_between_closes():
    clk = T0(1_800_000_000 + 7 * 60 + 30); s = FakeBinance(clk); p = BinancePublicProvider(session=s, clock=clk)   # 00:07:30 بعد حد 5 دقائق
    now = lambda: pd.Timestamp(clk.t, unit="s", tz="UTC")
    fr = p.frames(now()); n0 = p.requests
    assert set(fr) == {"5m", "15m", "1h", "4h", "1D"} and n0 == 6                           # time + 5 إطارات
    for k, mins in p.MIN.items():
        assert fr[k].index[-1] + pd.Timedelta(minutes=mins) <= now(), k                     # لا شمعة قيد التشكل
        assert fr[k].index[-1] + 2 * pd.Timedelta(minutes=mins) > now(), k                  # وآخر شمعة مغلقة موجودة
    assert len(fr["5m"]) == 499 and list(fr["5m"].columns) == ["open", "high", "low", "close", "volume"] and fr["5m"]["close"].iloc[-1] == 100.5
    clk.t += 20; p.frames(now()); assert p.requests == n0                                    # لا شمعة جديدة: لا طلبات
    last5 = fr["5m"].index[-1]; clk.t = (last5 + pd.Timedelta(minutes=10)).timestamp() + 1.0  # بعد الإغلاق بثانية: هامش الأمان ثانيتان
    assert p.frames(now())["5m"].index[-1] == last5 and p.requests == n0
    clk.t += 1.5; fr2 = p.frames(now())
    assert fr2["5m"].index[-1] == last5 + pd.Timedelta(minutes=5) and p.requests == n0 + 1  # إطار 5m وحده أُعيد جلبه


@pytest.mark.parametrize("skew", [-40.0, 40.0])
def test_closed_bar_rule_follows_exchange_clock_not_device_clock(skew):
    # الجهاز عند 00:05:10. إن كانت ساعته متقدمة 40 ث (skew=-40) فالمنصة عند 00:04:30: شمعة 00:00 لم تُغلق بعد.
    base = 1_800_000_000 - 1_800_000_000 % 300
    clk = T0(base + 310); s = FakeBinance(clk, skew=skew); p = BinancePublicProvider(session=s, clock=clk)
    fr = p.frames(pd.Timestamp(clk.t, unit="s", tz="UTC")); ex_now = pd.Timestamp(clk.t + skew, unit="s", tz="UTC")
    assert abs(p.clock_skew_s() - skew) < 0.1
    assert fr["5m"].index[-1] + pd.Timedelta(minutes=5) <= ex_now < fr["5m"].index[-1] + pd.Timedelta(minutes=10)
    assert fr["5m"].index[-1] == pd.Timestamp(base - (300 if skew < 0 else 0), unit="s", tz="UTC")


def test_clock_skew_failure_does_not_stop_price_fetching():
    clk = T0(1_800_000_400); s = FakeBinance(clk, fail={"time"}); p = BinancePublicProvider(session=s, clock=clk)
    assert p.clock_skew_s() == 0.0 and p.skew_s is None
    assert len(p.frames(pd.Timestamp(clk.t, unit="s", tz="UTC"))["15m"]) > 400
    s.fail = {"klines"}; clk.t += 3600
    with pytest.raises(RuntimeError, match="HTTP 403"): p.frames(pd.Timestamp(clk.t, unit="s", tz="UTC"))


def test_clock_skew_is_remeasured_once_when_the_first_reply_is_slow():
    """أول اتصال يشمل مصافحة TLS قبل إرسال الطلب: التأخير كله في الذهاب، فيميل التقدير بنصف زمن الرد. يُعاد القياس ويُعتمد الأسرع."""
    class ColdStart(FakeBinance):
        def get(self, url, params=None, timeout=None):
            if not self.calls: self.clock.t += 0.9                      # مصافحة قبل وصول الطلب إلى الخادم
            return super().get(url, params, timeout)
    clk = T0(1_800_000_400); s = ColdStart(clk, skew=0.0); p = BinancePublicProvider(session=s, clock=clk)
    assert abs(p.clock_skew_s()) < 0.03 and p.requests == 2 and abs(p.skew_rtt_s - 0.05) < 1e-6        # لا +0.45 ث من القياس البارد
    assert abs(p.clock_skew_s()) < 0.03 and p.requests == 2                                             # محفوظ نصف ساعة
    clk.t += 1801; p.clock_skew_s(); assert p.requests == 3                                             # اتصال دافئ: قياس واحد


# ---------------------------------------------------------------------- فحص الاتصالات: الرصيد مخفي افتراضيًا، و‎.env.example‎
import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import check_connections as cc  # noqa: E402

BALANCE_MARKS = ("98765", "98,765", "87654", "87,654")                 # رصيد وملكية مميّزان لا يشبهان أي رقم آخر في الناتج
PRIVATE_MARKS = ("40012345", "Private Holder Name", "inv-SECRET-pw")


class CheckMT5(ClockMT5):
    """طرفية وهمية حية برمز BTCUSDm ورصيد مميّز."""
    SYMBOL_TRADE_MODE_FULL = 4
    def __init__(self, trade_allowed=False, **kw):
        super().__init__(trade_allowed=trade_allowed, **kw)
        self.acct = type("A", (Acct,), {"balance": 98765.43, "equity": 87654.32, "trade_allowed": trade_allowed})
    def symbols_get(self, group=None):
        class S:
            name = "BTCUSDm"; description = "Bitcoin vs US Dollar"; path = "Crypto\\BTCUSDm"; visible = True; select = True
            trade_mode = 4; currency_base = "BTC"; currency_profit = "USD"; currency_margin = "BTC"
        return [S]


def _mt5_line(monkeypatch, show, **kw):
    env(monkeypatch); monkeypatch.setattr(cc, "load_account", lambda: Account(symbol="BTCUSDm"))
    m = CheckMT5(offset_h=3.0, **kw)
    return cc.mt5(show, mt5_module=m, sleep=m.sleep, clock=m.clock), m


def test_check_connections_masks_balance_by_default(monkeypatch):
    line, m = _mt5_line(monkeypatch, False)
    assert "الرصيد مخفي" in line and "الملكية مخفي" in line and "الحساب ******45" in line and "الرمز BTCUSDm" in line
    assert "قراءة فقط: نعم (مستثمر)" in line and "أقل لوت 0.01" in line and "فرق توقيت الخادم 3.0 س (مقيس)" in line
    for mark in BALANCE_MARKS + PRIVATE_MARKS:
        assert mark not in line, mark
    assert m.shut == 1 and "order_send" not in m.calls                 # الجلسة تُغلق، ولا نداء تداول
    assert cc.mt5.__defaults__[0] is False                             # الافتراضي في الدالة نفسها: إخفاء


def test_check_connections_show_balance_reveals_only_balance_and_equity(monkeypatch):
    line, m = _mt5_line(monkeypatch, True)
    assert "الرصيد 98,765.43 USD" in line and "الملكية 87,654.32 USD" in line and "مخفي" not in line
    for mark in PRIVATE_MARKS:
        assert mark not in line, mark
    flagged, m2 = _mt5_line(monkeypatch, False, trade_allowed=True)    # جلسة بكلمة المرور الرئيسية: تُذكر صراحة، والرصيد يبقى مخفيًا
    assert "قراءة فقط: لا: الجلسة تسمح بالتداول" in flagged and "كلمة مرور المستثمر" in flagged and "الرصيد مخفي" in flagged and m2.shut == 1
    assert cc.money(1234.5, "USC", True) == "1,234.50 USC" and cc.money(None, "USD", True) == "غير متاح" and cc.money(7, None, True) == "7.00"
    assert cc.money(98765.43, "USD", False) == cc.HIDDEN == "مخفي"


def test_check_connections_cli_flag_wiring_footer_and_truthful_docstring(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(cc, "load_env", lambda: seen.append("env") or [])
    monkeypatch.setattr(cc, "binance", lambda: "bid 1 / ask 2 (ليست أسعار Exness)")
    monkeypatch.setattr(cc, "telegram", lambda: (_ for _ in ()).throw(RuntimeError("x" * 400)))
    monkeypatch.setattr(cc, "mt5", lambda show=False: seen.append(show) or f"الرصيد {cc.money(98765.43, 'USD', show)}")
    out = []
    assert cc.main([], out=out.append) == 0 and seen == ["env", False]
    assert out[0].startswith("[OK]   Binance public") and out[1].startswith("[FAIL] Telegram: RuntimeError: x") and len(out[1]) < 200
    assert out[2] == "[OK]   MT5 read-only: الرصيد مخفي" and out[3] == cc.HOW_TO_SHOW and "--show-balance" in out[3]
    assert not any(mark in line for line in out for mark in BALANCE_MARKS)
    out2 = []; seen.clear()
    assert cc.main(["--show-balance"], out=out2.append) == 0 and seen == ["env", True]
    assert out2[2] == "[OK]   MT5 read-only: الرصيد 98,765.43 USD" and "لا تلصق" in out2[3] and "الرصيد ظاهر" in out2[3]
    with pytest.raises(SystemExit) as e: cc.main(["--help"])
    assert e.value.code == 0 and "--show-balance" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e: cc.main(["--balance"])
    assert e.value.code == 2
    doc = cc.__doc__
    assert "--show-balance" in doc and "مخفيان افتراضيًا" in doc and "لا يطبعه أبدًا" in doc and "رسالة اختبار واحدة" in doc
    assert "ولا رصيدًا" not in doc                                      # الوصف القديم لم يعد صحيحًا حرفيًا مع ‎--show-balance‎
    src = (ROOT / "scripts" / "check_connections.py").read_text(encoding="utf-8")
    assert "s['balance']" not in src and "load_env()\n\n\ndef" not in src   # لا طباعة رصيد خارج money()، ولا أثر جانبي عند الاستيراد


def test_env_example_has_every_secret_name_and_no_values():
    lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    kv = dict(l.split("=", 1) for l in lines if l.strip() and not l.startswith("#"))
    assert list(kv) == ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_USER_ID", "MT5_LOGIN", "MT5_INVESTOR_PASSWORD", "MT5_SERVER"]
    assert all(v == "" for v in kv.values()), "ملف المثال لا يحمل أي قيمة"
    from btcpro import secrets_store
    assert set(secrets_store.KEYS) <= set(kv) and secrets_store.USER_ID == "TELEGRAM_USER_ID"
    text = "\n".join(lines)
    assert "كلمة مرور المستثمر" in text and "telegram_setup.py" in text and "MT5_PASSWORD=" not in text
