"""اختبارات scripts/exness_verify.py بمحاكٍ لطرفية MetaTrader 5 (لا طرفية ولا حساب حقيقيان في هذه البيئة).
المحاكي يثبت السلوك البرمجي فقط: الأسماء والقيم هنا افتراضية وليست مواصفات Exness الفعلية."""
import csv, fnmatch, json, sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import exness_verify as ev  # noqa: E402
from btcpro.config import Account, load_account, save_account
from btcpro.data_sources.reconcile import FIELDS
from btcpro.mt5_bridge import ALLOWED, MT5Bridge

SECRET = "inv-SECRET-pw"; LOGIN = 40012345; HOLDER = "Private Holder Name"; WINUSER = "RealWindowsUser"
TRADE_FUNCS = ("order_send", "order_check", "positions_get", "positions_total", "orders_get", "orders_total", "history_deals_get",
               "history_orders_get", "login", "copy_ticks_from", "market_book_add")


class Rec:
    def __init__(self, **kw): self.__dict__.update(kw)


def sym(name, **kw):
    d = dict(name=name, description="Bitcoin vs US Dollar", path=f"Crypto\\{name}", visible=True, select=True, trade_mode=4,
             currency_base="BTC", currency_profit="USD", currency_margin="BTC", trade_contract_size=1.0, volume_min=0.01, volume_step=0.01,
             volume_max=20.0, digits=2, point=0.01, spread=1810, spread_float=True, trade_stops_level=0, trade_freeze_level=0,
             swap_long=-12.5, swap_short=-3.25, swap_mode=1, swap_rollover3days=3, trade_tick_value=0.01, trade_tick_size=0.01)
    d.update(kw); return Rec(**d)


class FakeTerminal:
    """طرفية وهمية: خادم بتوقيت UTC+offset، تيكات حية، حاسبتا الهامش والربح، وأي دالة تداول تُسجَّل وتفشل."""
    TIMEFRAME_M5 = 5; TIMEFRAME_M15 = 15; TIMEFRAME_H1 = 60; TIMEFRAME_H4 = 240; TIMEFRAME_D1 = 1440; ORDER_TYPE_BUY = 0; ORDER_TYPE_SELL = 1
    ACCOUNT_TRADE_MODE_DEMO = 0; ACCOUNT_TRADE_MODE_CONTEST = 1; ACCOUNT_TRADE_MODE_REAL = 2
    ACCOUNT_MARGIN_MODE_RETAIL_NETTING = 0; ACCOUNT_MARGIN_MODE_EXCHANGE = 1; ACCOUNT_MARGIN_MODE_RETAIL_HEDGING = 2
    SYMBOL_TRADE_MODE_DISABLED = 0; SYMBOL_TRADE_MODE_CLOSEONLY = 3; SYMBOL_TRADE_MODE_FULL = 4
    SYMBOL_SWAP_MODE_DISABLED = 0; SYMBOL_SWAP_MODE_POINTS = 1

    def __init__(self, offset_h=2.0, currency="USD", trade_allowed=False, trade_mode=0, frozen=False, ok=True, symbols=None,
                 group_filter=True, calc_scale=1.0):
        self.calls, self.t, self.offset, self.frozen, self.ok = [], 1_800_000_000.0, offset_h * 3600.0, frozen, ok
        self.currency, self.group_filter, self.calc_scale, self.mid = currency, group_filter, calc_scale, 60000.0
        self.frozen_at = self.t - 3 * 3600.0                     # سوق متوقف: آخر تيك ثابت منذ 3 ساعات
        self.feed = None                                         # مزوّد شموع اختياري (SyntheticProvider) لاختبار المشغّل كاملًا
        self.acct = Rec(login=LOGIN, name=HOLDER, company="Exness Technologies Ltd", server="Exness-MT5Trial9", trade_mode=trade_mode,
                        margin_mode=2, currency=currency, leverage=400, balance=1234.56, equity=1230.12, credit=0.0, margin=4.44,
                        margin_free=1200.34, margin_level=27705.4, margin_so_mode=0, margin_so_call=60.0, margin_so_so=0.0,
                        trade_allowed=trade_allowed, trade_expert=True, limit_orders=1024)
        self.syms = symbols if symbols is not None else [
            sym("BTCUSD", visible=False, select=False, trade_mode=0),                        # نوع حساب آخر: معطّل هنا
            sym("BTCUSDm"),
            sym("BTCUSDc", visible=False, select=False, trade_contract_size=0.01),
            sym("BTCJPYm", description="Bitcoin vs Yen", currency_profit="JPY", digits=0, point=1.0, spread=2700),
            sym("BTCXAUm", description="Bitcoin vs Gold", visible=False, select=False, trade_mode=3, currency_profit="XAU"),
            sym("ETHUSDm", description="Ethereum vs US Dollar", currency_base="ETH", currency_margin="ETH")]

    # --- ساعة وهمية
    def clock(self): return self.t
    def sleep(self, s): self.t += s
    def _log(self, name): self.calls.append(name)
    def __getattr__(self, name):                                 # كل ما ليس معرّفًا (دوال التداول): يُسجَّل ثم يفشل
        if name.startswith("__") or name.isupper(): raise AttributeError(name)      # ثابت غير معرّف: الجسر يعود لجدوله
        def trap(*a, **k): self.calls.append(name); raise AssertionError(f"TRADE/UNKNOWN CALL: {name}")
        self.calls.append("ACCESS:" + name); return trap

    # --- دوال القراءة
    def initialize(self, *a, **k): self._log("initialize"); self.init_args = (a, k); return self.ok
    def shutdown(self): self._log("shutdown"); return True
    def last_error(self): self._log("last_error"); return (-10004, "No IPC connection")
    def version(self): self._log("version"); return (500, 4755, "20 Dec 2025")
    def account_info(self): self._log("account_info"); return self.acct
    def terminal_info(self):
        self._log("terminal_info")
        return Rec(connected=True, trade_allowed=False, tradeapi_disabled=False, build=4755, company="Exness Technologies Ltd",
                   name="MetaTrader 5 EXNESS", ping_last=45123, path=f"C:\\Users\\{WINUSER}\\AppData\\Roaming\\MT5",
                   data_path=f"C:\\Users\\{WINUSER}\\AppData\\Roaming\\MetaQuotes\\Terminal\\ABC")
    def symbols_total(self): self._log("symbols_total"); return len(self.syms)
    def symbols_get(self, *a, **k):
        self._log("symbols_get")
        if (a or k) and not self.group_filter: raise TypeError("symbols_get() takes no keyword arguments")
        g = k.get("group") or (a[0] if a else "*")
        return tuple(s for s in self.syms if fnmatch.fnmatchcase(s.name, g))
    def _find(self, name): return next((s for s in self.syms if s.name == name), None)
    def symbol_info(self, name): self._log("symbol_info"); return self._find(name)
    def symbol_select(self, name, enable=True):
        self._log("symbol_select"); s = self._find(name)
        if s is None: return False
        if s.trade_mode != 0: s.visible = s.select = bool(enable)
        return True
    def symbol_info_tick(self, name):
        self._log("symbol_info_tick"); s = self._find(name)
        if s is None or not s.visible: return None
        self.t += 0.01
        utc = self.frozen_at if self.frozen else (self.t - 0.4)
        mid = self.mid * (150.0 if s.currency_profit == "JPY" else 1.0); half = s.spread * s.point / 2
        return Rec(bid=mid - half, ask=mid + half, last=0.0, time=int(utc + self.offset), time_msc=int(round((utc + self.offset) * 1000)))
    def copy_rates_from_pos(self, name, tf, pos, n):
        """كما في MT5: آخر n شمعة ومنها الشمعة الجارية، ووقتها بتوقيت الخادم (UTC + offset) وأسعارها Bid."""
        self._log("copy_rates_from_pos")
        if self.feed is None: return None
        import numpy as np, pandas as pd
        df = self.feed._c[{5: "5m", 15: "15m", 60: "1h", 240: "4h", 1440: "1D"}[tf]]
        df = df[df.index <= pd.Timestamp(self.t, unit="s", tz="UTC")].tail(n)
        a = np.zeros(len(df), np.dtype([("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"), ("tick_volume", "u8")]))
        a["time"] = (df.index.asi8 // 10 ** 9 if df.index.unit == "ns" else df.index.as_unit("s").asi8) + int(self.offset)
        for k in ("open", "high", "low", "close"): a[k] = df[k].to_numpy()
        a["tick_volume"] = df["volume"].to_numpy().astype("u8")
        return a

    # --- حاسبتان خالصتان: النتيجة بعملة الحساب
    def _to_account(self, usd): return usd / {"USD": 1.0, "USC": 0.01, "EUR": 1.08}[self.currency]
    def order_calc_margin(self, action, name, volume, price):
        self._log("order_calc_margin"); s = self._find(name)
        usd = volume * s.trade_contract_size * price / (150.0 if s.currency_profit == "JPY" else 1.0) / self.acct.leverage
        return self._to_account(usd)
    def order_calc_profit(self, action, name, volume, price_open, price_close):
        self._log("order_calc_profit"); s = self._find(name)
        usd = volume * s.trade_contract_size * (price_close - price_open) / (150.0 if s.currency_profit == "JPY" else 1.0)
        return self._to_account(usd) * self.calc_scale


class Ref:
    """مرجع وهمي بشكل BinancePublicProvider: منتصفه = منتصف Exness ناقص diff دولار."""
    name = "binance-public"; symbol = "BTCUSDT"
    def __init__(self, term, diff=3.0, skew=0.2, fail=False): self.term, self.diff, self.skew, self.fail, self.n = term, diff, skew, fail, 0
    def clock_skew_s(self, refresh=False): return self.skew
    def book_ticker(self):
        self.n += 1
        if self.fail: raise ConnectionError("HTTPSConnectionPool: proxy 403")
        m = self.term.mid - self.diff
        return {"bid": m - 0.005, "ask": m + 0.005, "latency_ms": 180.0}


def run(tmp_path, capsys, monkeypatch, term=None, argv=("--samples", "3", "--pause", "1"), ref="default", cfg=None, creds=True):
    for k in ("MT5_LOGIN", "MT5_INVESTOR_PASSWORD", "MT5_SERVER", "MT5_TERMINAL_PATH", "BTCPRO_ALLOW_TRADING_SESSION", "MT5_SERVER_UTC_OFFSET_HOURS"):
        monkeypatch.delenv(k, raising=False)
    if creds:
        monkeypatch.setenv("MT5_LOGIN", str(LOGIN)); monkeypatch.setenv("MT5_INVESTOR_PASSWORD", SECRET); monkeypatch.setenv("MT5_SERVER", "Exness-MT5Trial9")
    term = term or FakeTerminal()
    cpath = tmp_path / "config" / "account.json"; cpath.parent.mkdir(exist_ok=True)
    if not cpath.exists(): save_account(cfg or Account(), cpath)
    data = tmp_path / "data"
    code = ev.main(list(argv), mt5_module=term, data_dir=data, config_path=cpath, ref=Ref(term) if ref == "default" else ref,
                   sleep=term.sleep, clock=term.clock)
    out = capsys.readouterr().out
    files = {p.name: p.read_text(encoding="utf-8-sig") for p in sorted(data.glob("*"))} if data.exists() else {}
    return Rec(code=code, out=out, files=files, term=term, cfg=cpath, data=data,
               spec=json.loads(files["exness_spec.json"]) if "exness_spec.json" in files else None,
               share=json.loads(files["exness_share.json"]) if "exness_share.json" in files else None)


def check(rep, title):
    return next(c for c in rep["checks"] if c["title"].startswith(title))


# ---------------------------------------------------------------------- الأمر الواحد من أوله إلى آخره
def test_single_command_prints_arabic_checklist_and_writes_local_files(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch)
    assert r.code == 0 and set(r.files) == {"exness_spec.json", "exness_share.json", "exness_verify.log", "price_diff.csv"}
    o = r.out
    assert "التحقق من حساب Exness (قراءة فقط، لا تداول)" in o and "لم يُفتح ولم يُعدَّل ولم يُغلق أي أمر" in o
    assert "الشركة: Exness Technologies Ltd | الخادم: Exness-MT5Trial9 | الطرفية متصلة بالخادم | build 4755" in o
    assert "نعم: الحساب في هذه الجلسة لا يسمح بالتداول (trade_allowed=False)." in o
    assert ("الحساب ******45 | تجريبي (Demo) (trade_mode=0) | نظام الهامش: Hedging (مراكز متعددة للرمز) (margin_mode=2) | "
            "العملة: USD | الرافعة 1:400") in o
    assert "رموز BTC (5)" in o and "ETHUSDm" not in o
    assert "BTCUSD: غير قابل للتداول (disabled)، غير معروض في Market Watch" in o and "BTCUSDm: قابل للتداول، معروض في Market Watch" in o
    assert "BTCUSDc: قابل للتداول، غير معروض" in o and "BTCXAUm: غير قابل للتداول (closeonly)" in o
    assert "BTCUSDm — قابل للتداول الكامل ومعروض في Market Watch | تنبيه: الإعداد الحالي يفترض «BTCUSD»" in o
    assert ("حجم العقد 1 BTC للوت | أقل لوت 0.01 | خطوة اللوت 0.01 | أقصى لوت 20 | الخانات 2 | النقطة 0.01 | "
            "Stops level 0 نقطة | Freeze level 0 نقطة") in o
    assert "1810 نقطة = 18.10$ لكل 1 BTC (عائم يتغير) | تكلفته لأقل لوت: 0.18 USD" in o
    assert "شراء -12.5 | بيع -3.25 | الطريقة: بالنقاط (swap_mode=1) | يوم الثلاثة أضعاف: 3" in o
    assert "عملة الهامش BTC | هامش أقل لوت (0.01): 1.50 USD | Margin call 60 | Stop out 0 (نسبة %)" in o
    assert "الرصيد 1,234.56 | Equity 1,230.12 | الهامش الحر 1,200.34 USD" in o and "الرصيد (محلي، لا ترسله)" in o
    assert "Bid 59,990.95 | Ask 60,009.05 | وقته 2027-01-15 08:00:0" in o and "(الحد 30 ث) | فرق توقيت الخادم عن UTC: 2 ساعة (مقيس من تيك حي)" in o
    assert "3 مقارنة: الفرق الوسيط +0.5 نقطة أساس (+3.00$)، المدى +0.5 إلى +0.5" in o and "نجح 3/3 ضمن الحدين (10 نقطة أساس، 30 ث)" in o
    assert "exness_share.json" in o and "ما لا ترسله أبدًا: كلمة المرور" in o
    assert r.files["exness_verify.log"].strip() in o and (r.data / "exness_verify.log").read_bytes().startswith(b"\xef\xbb\xbf")   # BOM لـNotepad
    t = r.spec["tick"]
    assert t["symbol"] == "BTCUSDm" and abs(t["age_s"] - 0.4) < 0.05 and t["clock_verified"] and t["server_utc_offset_hours"] == 2.0
    p = next(s for s in r.spec["symbols"] if s["name"] == "BTCUSDm")
    assert abs(p["margin_min_lot"] - 0.01 * 60009.05 / 400) < 1e-9 and abs(p["spread_cost_min_lot"] - 0.181) < 1e-9
    assert abs(p["value_per_1usd_move_min_lot"] - 0.01) < 1e-9 and p["spread_live_points"] == 1810 and p["tradable"] and p["swap_mode_name"] == "points"
    assert r.spec["usd_terms"] == {"supported": True, "ccy_to_usd": 1.0, "value_per_1usd_move_per_lot_ccy": pytest.approx(1.0),
                                   "contract_size_usd": pytest.approx(1.0), "source": "calculator", "declared_mismatch": False}


def test_only_whitelisted_read_functions_are_ever_called(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, argv=("--samples", "2", "--pause", "1", "--apply"))
    assert r.code == 0 and set(r.term.calls) <= ALLOWED, sorted(set(r.term.calls) - ALLOWED)
    assert {"symbols_get", "order_calc_margin", "order_calc_profit", "symbol_info_tick", "account_info", "terminal_info"} <= set(r.term.calls)
    assert r.term.calls[0] == "initialize" and r.term.calls[-1] == "shutdown" and r.term.calls.count("shutdown") == 1
    b = MT5Bridge(FakeTerminal())
    for name in TRADE_FUNCS:
        with pytest.raises(PermissionError): getattr(b.m, name)


def test_no_password_full_login_holder_name_or_windows_path_anywhere(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, argv=("--samples", "2", "--pause", "1", "--apply"))
    assert r.term.init_args == ((), {"login": LOGIN, "password": SECRET, "server": "Exness-MT5Trial9"})   # تُمرَّر للطرفية فقط
    everything = r.out + "".join(r.files.values()) + r.cfg.read_text(encoding="utf-8")
    for leak in (SECRET, str(LOGIN), str(LOGIN)[:6], HOLDER, WINUSER, "AppData"):
        assert leak not in everything, leak
    assert "******45" in r.out and r.share["account"]["login_masked"] == "******45" and "login" not in r.share["account"]


def test_share_file_has_specs_but_no_balance(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch)
    share_txt = r.files["exness_share.json"]
    for local in ("1234.56", "1,234.56", "1230.12", "1,230.12", "1200.34", "27705.4", "4.44", "1,216.46", "risk_local"):
        assert local not in share_txt, local
    assert not set(ev.LOCAL_ONLY) & set(r.share["account"]) and not [c for c in r.share["checks"] if "محلي" in c["title"]]
    assert r.spec["account"]["balance"] == 1234.56 and "1,234.56" in r.files["exness_verify.log"]            # محليًا فقط
    assert abs(r.spec["risk_local"]["max_stop_distance_usd"] - (1234.56 * 0.01 / 0.01 - 18.10)) < 1e-6
    for key in ("terminal", "session", "account", "primary_symbol", "symbols_found", "symbols", "usd_terms", "clock", "tick", "reconciliation", "config_diffs", "checks"):
        assert key in r.share, key
    assert r.share["account"]["company"] == "Exness Technologies Ltd" and r.share["account"]["leverage"] == 400
    assert r.share["session"] == {"attached": False, "readonly": True} and r.share["primary_symbol"] == "BTCUSDm"
    assert [s["name"] for s in r.share["symbols"]] == ["BTCJPYm", "BTCUSD", "BTCUSDc", "BTCUSDm", "BTCXAUm"]
    assert {d["field"] for d in r.share["config_diffs"]} == {"symbol", "max_lot"}


# ---------------------------------------------------------------------- الرموز
def test_symbol_discovery_reports_tradable_and_visible_and_picks_usable_one(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch)
    found = {c["name"]: c for c in r.spec["symbols_found"]}
    assert found["BTCUSD"]["tradable"] is False and found["BTCUSD"]["visible"] is False and found["BTCUSD"]["trade_mode_name"] == "disabled"
    assert found["BTCUSDm"]["tradable"] and found["BTCUSDm"]["visible"] and found["BTCUSDc"]["tradable"] and not found["BTCUSDc"]["visible"]
    assert found["BTCJPYm"]["currency_profit"] == "JPY" and r.spec["primary_symbol"] == "BTCUSDm"            # الين ليس مرشحًا
    specs = {s["name"]: s for s in r.spec["symbols"]}
    assert "tick_error" not in specs["BTCJPYm"] and specs["BTCJPYm"]["spread_live_points"] == 2700 and "bid" not in specs["BTCUSDc"]
    assert specs["BTCUSD"]["contract_size"] == 1.0 and specs["BTCUSDc"]["contract_size"] == 0.01 and specs["BTCXAUm"]["trade_mode_name"] == "closeonly"


def test_preferred_symbol_from_config_wins_when_tradable_and_hidden_symbol_is_added_for_reading(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, cfg=Account(symbol="BTCUSDc", contract_size=0.01, max_lot=20.0))
    assert r.spec["primary_symbol"] == "BTCUSDc" and "الرمز المضبوط في الإعداد وهو قابل للتداول" in r.out and "يفترض «" not in r.out
    assert r.term._find("BTCUSDc").visible is True and r.spec["tick"]["symbol"] == "BTCUSDc" and r.spec["config_diffs"] == []
    assert "الإعداد يطابق الحساب." in r.out


def test_symbols_get_without_group_support_and_account_without_btc(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, term=FakeTerminal(group_filter=False))
    assert r.code == 0 and r.spec["primary_symbol"] == "BTCUSDm" and len(r.spec["symbols_found"]) == 5
    (tmp_path / "b").mkdir(); (tmp_path / "c").mkdir()
    r2 = run(tmp_path / "b", capsys, monkeypatch, term=FakeTerminal(symbols=[sym("ETHUSDm", currency_base="ETH"), sym("XAUUSDm", currency_base="XAU")]))
    assert r2.code == 1 and "لم يُعثر على أي رمز في اسمه BTC" in r2.out and r2.spec["primary_symbol"] is None and r2.spec["tick"] is None
    assert "price_diff.csv" not in r2.files
    only_disabled = FakeTerminal(symbols=[sym("BTCUSD", visible=False, select=False, trade_mode=0)])
    r3 = run(tmp_path / "c", capsys, monkeypatch, term=only_disabled)
    assert "لا رمز قابلًا للتداول الكامل" in r3.out and check(r3.spec, "الرمز المعتمد")["status"] == "warn" and check(r3.spec, "آخر تيك")["status"] == "fail"


# ---------------------------------------------------------------------- نوع الحساب والجلسة والعملة
@pytest.mark.parametrize("mode, text", [(0, "تجريبي (Demo) (trade_mode=0)"), (1, "مسابقة (Contest) (trade_mode=1)"), (2, "حقيقي (Real) (trade_mode=2)"),
                                        (9, "غير معروف (trade_mode=9)")])
def test_account_type_is_decoded_and_raw_value_shown(tmp_path, capsys, monkeypatch, mode, text):
    r = run(tmp_path, capsys, monkeypatch, term=FakeTerminal(trade_mode=mode), argv=("--no-reference",))
    assert text in r.out and "تُخطّيت" in r.out and "price_diff.csv" not in r.files and r.spec["reconciliation"] is None


def test_master_password_session_is_flagged_as_error_but_still_reads_nothing_else(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, term=FakeTerminal(trade_allowed=True))
    c = check(r.spec, "الجلسة للقراءة فقط")
    assert r.code == 1 and c["status"] == "fail" and "هذه الجلسة تسمح بالتداول" in c["detail"] and "كلمة مرور المستثمر" in c["detail"]
    assert r.share["session"]["readonly"] is False and set(r.term.calls) <= ALLOWED and "الخلاصة:" in r.out and "1 خطأ" in r.out


def test_attach_mode_works_without_any_credentials_in_env(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, creds=False)
    assert r.code == 0 and r.term.init_args == ((), {}) and r.share["session"] == {"attached": True, "readonly": True}


def test_cent_account_is_converted_to_usd_and_apply_writes_usd_values(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, term=FakeTerminal(currency="USC"), cfg=Account(symbol="BTCUSDc", paper_balance=2500.0),
            argv=("--samples", "2", "--pause", "1", "--apply"))
    assert r.code == 0 and "حساب بالسنت (USC): 100 USC = 1 دولار" in r.out and r.spec["primary_symbol"] == "BTCUSDc"
    u = r.spec["usd_terms"]
    assert u["supported"] and u["ccy_to_usd"] == 0.01 and u["source"] == "calculator" and not u["declared_mismatch"]
    assert abs(u["value_per_1usd_move_per_lot_ccy"] - 1.0) < 1e-9 and abs(u["contract_size_usd"] - 0.01) < 1e-12    # 1 سنت لكل 1$ حركة للوت
    new = load_account(r.cfg)
    assert new.verified and new.symbol == "BTCUSDc" and abs(new.contract_size - 0.01) < 1e-12 and abs(new.balance - 12.3456) < 1e-9
    assert new.min_lot == 0.01 and new.max_lot == 20.0 and new.leverage == 400 and abs(new.spread - 18.10) < 1e-6 and new.paper_balance == 2500.0
    assert "هامش أقل لوت (0.01): 1.50 USC" in r.out and "كُتبت المواصفات الفعلية" in r.out and "checks" in r.spec


def test_unsupported_currency_and_calculator_mismatch_are_warned_and_apply_is_refused(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, term=FakeTerminal(currency="EUR"), argv=("--samples", "1", "--apply"))
    assert check(r.spec, "عملة الحساب")["status"] == "warn" and "العملة EUR غير مدعومة" in r.out and "لم يُكتب الإعداد" in r.out
    assert load_account(r.cfg) == Account() and r.spec["risk_local"] is None                    # الإعداد لم يُمس
    (tmp_path / "m").mkdir()
    r2 = run(tmp_path / "m", capsys, monkeypatch, term=FakeTerminal(calc_scale=0.1), argv=("--samples", "1"))
    assert check(r2.spec, "حجم العقد المعلن مقابل الحاسبة")["status"] == "warn" and r2.spec["usd_terms"]["declared_mismatch"]
    assert abs(r2.spec["usd_terms"]["contract_size_usd"] - 0.1) < 1e-9 and any(d["field"].startswith("contract_size") for d in r2.spec["config_diffs"])


def test_share_file_has_no_local_path_and_no_trade_server_while_the_local_report_keeps_them(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch)
    share_txt = r.files["exness_share.json"]
    assert str(tmp_path) not in share_txt and "Exness-MT5Trial9" not in share_txt and "server" not in r.share["account"]
    assert r.share["reconciliation"]["csv"] == "price_diff.csv" and r.share["reconciliation"]["compared"] == 3   # اسم الملف فقط
    assert ev.SERVER_MASK in check(r.share, "الاتصال بالوسيط")["detail"]
    assert r.spec["account"]["server"] == "Exness-MT5Trial9" and "الخادم: Exness-MT5Trial9" in r.files["exness_verify.log"]   # محليًا فقط


def test_apply_writes_nothing_from_a_session_that_is_not_confirmed_read_only(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, term=FakeTerminal(trade_allowed=True), argv=("--samples", "1", "--apply"))
    assert r.code == 1 and "لم يُكتب الإعداد: هذه الجلسة تسمح بالتداول" in r.out and "كُتبت المواصفات الفعلية" not in r.out
    assert load_account(r.cfg) == Account() and set(r.term.calls) <= ALLOWED


def test_apply_is_opt_in(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch)
    assert load_account(r.cfg) == Account() and "--apply" in check(r.spec, "مطابقة الإعداد الحالي")["detail"].replace("\u200e", "")
    r2 = run(tmp_path, capsys, monkeypatch, argv=("--samples", "1", "--apply"))
    new = load_account(r2.cfg)
    assert new.verified and new.symbol == "BTCUSDm" and new.max_lot == 20.0 and abs(new.spread - 18.10) < 1e-6 and new.balance == 1234.56
    assert new.paper_balance == 1000.0 and new.max_tick_age_s == 30.0 and new.risk_pct == Account().risk_pct
    assert "checks" in json.loads((r2.data / "exness_spec.json").read_text(encoding="utf-8"))   # التقرير الكامل بقي بعد sync


# ---------------------------------------------------------------------- وقت الخادم وعمر التيك
@pytest.mark.parametrize("off", [0.0, 2.0, 3.0, -4.0])
def test_server_utc_offset_is_detected_and_tick_age_is_true_age(tmp_path, capsys, monkeypatch, off):
    r = run(tmp_path, capsys, monkeypatch, term=FakeTerminal(offset_h=off), argv=("--samples", "1"))
    assert r.spec["clock"]["verified"] and r.spec["clock"]["offset_hours"] == off and abs(r.spec["tick"]["age_s"] - 0.4) < 0.05
    assert r.spec["tick"]["time_utc"].startswith("2027-01-15T08:00:0") and check(r.spec, "آخر تيك")["status"] == "ok"
    row = list(csv.DictReader(open(r.data / "price_diff.csv", encoding="utf-8")))[0]
    assert row["ok"] == "1" and abs(float(row["tick_age_s"]) - 0.4) < 0.05


def test_stale_market_is_not_reported_as_fresh(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, term=FakeTerminal(offset_h=0.0, frozen=True), argv=("--samples", "2", "--pause", "1"))
    c = check(r.spec, "آخر تيك")
    assert r.spec["clock"]["verified"] is False and c["status"] == "warn" and "غير مؤكد" in c["detail"] and r.spec["tick"]["age_s"] > 10000
    rec = r.spec["reconciliation"]
    assert rec["passed"] == 0 and "تيك Exness قديم" in rec["first_reasons"][0] and check(r.spec, "مطابقة السعر مع Binance")["status"] == "warn"


# ---------------------------------------------------------------------- العمولة ومطابقة السعر
def test_commission_is_stated_as_not_exposed_with_where_to_read_it(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, cfg=Account(commission_per_lot=7.0), argv=("--samples", "1"))
    d = check(r.spec, "العمولة")["detail"]
    assert "symbol_info لا يحمل حقل عمولة" in d and "Contract specifications" in d and "Commission" in d and "History" in d
    assert "commission_per_lot" in d and "المضبوط الآن: 7" in d and check(r.share, "العمولة")["status"] == "info"
    assert not [s for s in r.spec["symbols"] if any("commission" in k.lower() for k in s)]       # لا حقل عمولة مختلقًا


def test_price_reconciliation_rows_are_appended_to_csv(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, argv=("--samples", "4", "--pause", "2"))
    rows = list(csv.DictReader(open(r.data / "price_diff.csv", encoding="utf-8")))
    assert len(rows) == 4 and list(rows[0].keys()) == FIELDS
    for x in rows:
        assert x["exness_symbol"] == "BTCUSDm" and x["ref_source"] == "binance-public BTCUSDT" and x["ok"] == "1" and x["reasons"] == ""
        assert abs(float(x["diff_usd"]) - 3.0) < 1e-6 and abs(float(x["diff_bps"]) - 3.0 / 59997.0 * 1e4) < 1e-3
        assert abs(float(x["exness_spread"]) - 18.10) < 1e-6 and float(x["ref_latency_ms"]) == 180.0 and x["time_utc"].startswith("2027-01-15T08:00")
    assert rows[0]["time_utc"] < rows[1]["time_utc"] < rows[3]["time_utc"]
    rec = r.spec["reconciliation"]
    assert rec["samples"] == 4 and rec["compared"] == 4 and rec["passed"] == 4 and abs(rec["device_clock_minus_binance_s"] + 0.2) < 1e-9
    r2 = run(tmp_path, capsys, monkeypatch, argv=("--samples", "2", "--pause", "1"))                           # تشغيل ثانٍ: إلحاق لا استبدال
    assert len(list(csv.DictReader(open(r2.data / "price_diff.csv", encoding="utf-8")))) == 6


def test_reconciliation_flags_large_difference_bad_clock_and_dead_reference(tmp_path, capsys, monkeypatch):
    t = FakeTerminal(); r = run(tmp_path, capsys, monkeypatch, term=t, ref=Ref(t, diff=90.0, skew=-7.5), argv=("--samples", "2", "--pause", "1"))
    c = check(r.spec, "مطابقة السعر مع Binance")
    assert c["status"] == "warn" and "نجح 0/2" in c["detail"] and "أول سبب" in c["detail"] and "يتجاوز الحد 10" in c["detail"]
    assert "+15.0 نقطة أساس (+90.00$)" in c["detail"] and "ساعة جهازك تختلف عن ساعة Binance بـ+7.5 ث" in r.out
    assert [x["ok"] for x in csv.DictReader(open(r.data / "price_diff.csv", encoding="utf-8"))] == ["0", "0"]
    t2 = FakeTerminal(); d2 = tmp_path / "dead"; d2.mkdir()
    r2 = run(d2, capsys, monkeypatch, term=t2, ref=Ref(t2, fail=True), argv=("--samples", "2", "--pause", "1"))
    c2 = check(r2.spec, "مطابقة السعر مع Binance")
    assert r2.code == 0 and c2["status"] == "warn" and "تعذرت المقارنة" in c2["detail"] and "تعذر جلب السعر المرجعي" in c2["detail"]
    rows = list(csv.DictReader(open(r2.data / "price_diff.csv", encoding="utf-8")))
    assert len(rows) == 2 and rows[0]["ref_bid"] == "" and rows[0]["ok"] == "0" and float(rows[0]["exness_bid"]) == 59990.95


# ---------------------------------------------------------------------- الفشل الواضح
def test_cannot_connect_gives_plain_arabic_instructions_and_exit_code_2(tmp_path, capsys, monkeypatch):
    r = run(tmp_path, capsys, monkeypatch, term=FakeTerminal(ok=False))
    assert r.code == 2 and "تعذر الاتصال بـMetaTrader 5" in r.out and "No IPC connection" in r.out and r.files == {}
    assert SECRET not in r.out and str(LOGIN) not in r.out
    monkeypatch.setitem(sys.modules, "MetaTrader5", None)                         # كما في Linux/Mac: المكتبة غير موجودة
    assert ev.main([], data_dir=tmp_path / "none", config_path=r.cfg) == 2
    out = capsys.readouterr().out
    assert "pip install MetaTrader5" in out and "Windows" in out and not (tmp_path / "none").exists()


def test_share_block_drops_local_fields():
    rep = {"tool": "x", "account": {"login_masked": "****45", "balance": 5.0, "equity": 5.0, "margin_free": 5.0, "leverage": 400},
           "checks": [{"status": "info", "title": "الرصيد (محلي، لا ترسله)", "detail": "5"}, {"status": "ok", "title": "الاتصال", "detail": ""}],
           "risk_local": {"balance_usd": 5.0}}
    s = ev.share_block(rep)
    assert s["account"] == {"login_masked": "****45", "leverage": 400} and [c["title"] for c in s["checks"]] == ["الاتصال"] and "risk_local" not in s


# ---------------------------------------------------------------------- المشغّل على مصدر mt5 من أوله إلى آخره (بمحاكٍ)
def test_runner_mt5_source_end_to_end_reads_exness_prices_through_the_read_only_bridge(tmp_path, capsys, monkeypatch):
    """طرفية وهمية ← ReadOnlyMT5 ← MT5Bridge ← MT5Provider ← بوابة السعر ← Monitor ← السجل. بيانات اصطناعية: إثبات توصيل لا أداء."""
    import pandas as pd
    import run as runner
    from btcpro.data_sources import SyntheticProvider
    from btcpro.ledger import Ledger
    from btcpro.monitor import Monitor
    from btcpro.paper import PaperAccount
    from btcpro.telegram_bot import Telegram
    for k in ("MT5_LOGIN", "MT5_INVESTOR_PASSWORD", "MT5_SERVER", "MT5_TERMINAL_PATH", "BTCPRO_ALLOW_TRADING_SESSION", "MT5_SERVER_UTC_OFFSET_HOURS"):
        monkeypatch.delenv(k, raising=False)
    feed = SyntheticProvider(days=110, seed=7)                                   # إعداد بيع معروف عند 2026-08-20 18:00
    term = FakeTerminal(offset_h=3.0, symbols=[sym("BTCUSD", visible=False, select=False, trade_mode=0), sym("BTCUSDm", spread=640)])
    term.feed = feed
    def at(text):
        now = pd.Timestamp(text, tz="UTC"); term.t = now.timestamp(); term.mid = feed.last_price(now); return now.to_pydatetime()
    at("2026-08-20 17:44:50")
    cfg = tmp_path / "config" / "account.json"; cfg.parent.mkdir(); save_account(Account(), cfg)
    said = []
    prov, acct, gate, bridge = runner.build_source("mt5", said.append, config_path=cfg, mt5_module=term, ref=Ref(term, diff=2.0),
                                                   clock=term.clock, sleep=term.sleep, csv_path=tmp_path / "price_diff.csv")
    assert prov.name == "exness-mt5" and bridge.symbol == "BTCUSDm" and bridge.readonly_session is True and bridge.clock_verified
    assert "الحساب ******45 | الرمز BTCUSDm" in said[0] and "فرق توقيت الخادم 3.0 س (مقيس)" in said[0] and str(LOGIN) not in "".join(said)
    assert acct.verified and acct.symbol == "BTCUSDm" and acct.max_lot == 20.0 and abs(acct.spread - 6.4) < 1e-6 and acct.paper_balance == 1000.0
    assert load_account(cfg) == acct and (tmp_path / "data" / "exness_spec.json").exists()
    led = Ledger(tmp_path / "ledger.db"); tg = Telegram(token="", chat_id="", outbox=tmp_path / "o.jsonl")
    mon = Monitor(prov, acct, led, tg, state_path=tmp_path / "s.json", paper=PaperAccount(led, acct, now=at("2026-08-20 17:44:55")), gate=gate)
    for t in ("2026-08-20 17:45:03", "2026-08-20 18:00:03"): mon.step(at(t))
    last = dict(led.db.execute("select * from decisions where kind='CYCLE' order by seq desc limit 1").fetchone())
    assert last["outcome"] == "ISSUED" and last["decision"] == "SELL" and last["source"] == "exness-mt5" and last["maturity"] == "تجريبية — غير مثبتة"
    assert json.loads(last["extra"])["price_gate"]["ok"] is True and abs(json.loads(last["extra"])["price_gate"]["exness_spread"] - 6.4) < 1e-6
    msg = next(json.loads(l)["text"] for l in (tmp_path / "o.jsonl").read_text(encoding="utf-8").splitlines() if "SELL" in l)
    assert "وليست أسعار Exness" not in msg and "exness-mt5" in msg and "مطابقة السعر: Exness" in msg and "تجريبية — غير مثبتة" in msg
    rows = list(csv.DictReader(open(tmp_path / "price_diff.csv", encoding="utf-8")))
    assert len(rows) == 2 and all(r["ok"] == "1" and r["exness_symbol"] == "BTCUSDm" and abs(float(r["diff_usd"]) - 2.0) < 1e-6 for r in rows)
    assert all(abs(float(r["tick_age_s"]) - 0.4) < 0.1 for r in rows)                      # توقيت الخادم (+3 س) صُحّح إلى UTC
    assert set(term.calls) <= ALLOWED and "copy_rates_from_pos" in term.calls and led.verify_chain()["ok"]
    # جلسة تسمح بالتداول: المشغّل يرفض البدء أصلًا
    bad = FakeTerminal(trade_allowed=True)
    with pytest.raises(RuntimeError, match="كلمة مرور المستثمر"):
        runner.build_source("mt5", said.append, config_path=cfg, mt5_module=bad, ref=Ref(bad), clock=bad.clock, sleep=bad.sleep, csv_path=tmp_path / "x.csv")
    assert "shutdown" in bad.calls and set(bad.calls) <= ALLOWED
    none = FakeTerminal(symbols=[sym("ETHUSDm", currency_base="ETH")])
    with pytest.raises(RuntimeError, match="لا يوجد رمز BTC"):
        runner.build_source("mt5", said.append, config_path=cfg, mt5_module=none, ref=Ref(none), clock=none.clock, sleep=none.sleep, csv_path=tmp_path / "x.csv")
