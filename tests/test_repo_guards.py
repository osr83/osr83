"""حواجز المستودع العام: لا تداول، لا أسرار حرفية، لا نص يشبه رمزًا في ملف مرفوع، و‎.gitignore‎ يغطي الملفات المحلية.

أربعة أقسام:
  (أ) لا نداء تداول في أي ملف بايثون، ولا استيراد MetaTrader5 خارج الجسر وسكربت التحقق (فحص AST: التعليقات والنصوص
      وتعريفات المحاكيات في الاختبارات لا تُحسب).
  (ب) كل سر يُقرأ من البيئة أو من btcpro/secrets_store.py، لا من قيمة حرفية، ولا من وسيط سطر أوامر.
  (ج) الملفات المتتبَّعة والجديدة غير المستثناة خالية من نص يشبه رمزًا (scripts/secret_scan.py)، والفاحص نفسه يُختبر
      بأسرار مصطنعة تُركَّب وقت التشغيل (لا يوجد في هذا الملف حرفيًّا أي نص بصيغة رمز).
  (د) ‎.gitignore‎ يغطي ‎.env‎ وconfig/account.json وdata/*.db وdata/market/ وكل ما تكتبه السكربتات محليًّا.

حدود صادقة: هذه حواجز ضد الخطأ. فحص AST لا يتتبع نداءً مبنيًّا ديناميكيًّا من نص مركَّب وقت التشغيل؛ ذلك يحجبه
ReadOnlyMT5 عند التنفيذ (tests/test_integrations.py). والفاحص يلتقط الصيغ المعروفة والسلاسل العالية العشوائية فقط.
"""
from __future__ import annotations
import ast, base64, functools, hashlib, importlib.metadata, importlib.util, io, json, os, random, re, string, subprocess, sys, time, tokenize
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str):
    """يحمّل scripts/<name>.py كوحدة دون تعديل sys.path."""
    key = f"btcpro_guard_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec); sys.modules[key] = mod; spec.loader.exec_module(mod)
    return mod


scan = _load("secret_scan")
hooks = _load("install_hooks")
HAS_GIT = scan.git_available(ROOT)
needs_git = pytest.mark.skipif(not HAS_GIT, reason="ليست نسخة git (نسخة ZIP مثلًا) أو git غير مثبت")


@functools.lru_cache(maxsize=None)
def _all_files() -> tuple:
    """المتتبَّع + الجديد غير المستثنى: كل ما قد يدخل الـcommit القادم."""
    return tuple(scan.list_all(ROOT))


def _py_files() -> list:
    return [p for p in _all_files() if p.endswith(".py")]


def _is_test(rel: str) -> bool:
    return rel.startswith("tests/")


@functools.lru_cache(maxsize=None)
def _source(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8-sig")


@functools.lru_cache(maxsize=None)
def _tree(rel: str):
    try:
        return ast.parse(_source(rel), filename=rel)
    except SyntaxError:
        return None


def _parents(tree) -> dict:
    return {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}


def _call_name(func) -> str:
    """اسم الدالة المنادى عليها: f(...) => "f"، a.b.f(...) => "f"."""
    return func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""


def _dotted(node) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr); node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


# =====================================================================================================================
# (أ) لا تداول
# =====================================================================================================================
MT5_IMPORT_ALLOWED = {"btcpro/mt5_bridge.py", "scripts/exness_verify.py"}
MT5_WRAPPERS = {"ReadOnlyMT5", "MT5Bridge"}                    # المكانان الوحيدان اللذان تُسلَّم لهما الوحدة الخام
# دوال التداول وقراءة/تعديل المراكز والأوامر في حزمة MetaTrader5 (النواة + المساعدات Buy/Sell/Close/_RawOrder في __init__)،
# ومعها أسماء MQL/CTrade الشائعة احتياطًا. ظهور أي منها اسمًا أو خاصية في كود بايثون (لا في نص أو تعليق) يُفشل الاختبار.
TRADE_NAMES = frozenset({
    "order_send", "order_check", "order_close", "order_modify", "order_delete", "order_cancel",
    "position_open", "position_close", "position_modify", "position_close_by", "positions_get", "positions_total",
    "orders_get", "orders_total", "history_orders_get", "history_orders_total", "history_deals_get", "history_deals_total",
    "market_book_add", "market_book_get", "market_book_release",
    "Buy", "Sell", "Close", "_RawOrder", "BuyLimit", "SellLimit", "BuyStop", "SellStop",
    "OrderSend", "OrderSendAsync", "OrderCheck", "OrderModify", "OrderClose", "OrderDelete",
    "PositionOpen", "PositionClose", "PositionClosePartial", "PositionModify", "PositionCloseBy",
})
# مكتبات تحمل مسارات إرسال أوامر: لا تُستورد في أي ملف (docs/TOOLING_REVIEW_AR.md)
TRADING_LIBS = frozenset({"ccxt", "binance", "freqtrade", "jesse", "mt5linux", "pymt5adapter", "aiomql", "metaapi_cloud_sdk",
                          "ib_insync", "ib_async", "ibapi", "alpaca", "alpaca_trade_api", "oandapyV20", "pybit", "okx", "krakenex",
                          "kucoin", "bitmex", "hummingbot", "nautilus_trader", "backtrader", "vnpy", "MetaTrader4"})
# نقاط REST موقَّعة أو خاصة بالحساب (Binance/Bybit): لا تظهر في نص داخل كود غير اختباري
PRIVATE_ENDPOINT = re.compile(r"/api/v\d+/(?:order|openOrders|allOrders|account|myTrades)|/fapi/v\d+/(?:order|batchOrders|leverage|positionRisk|account)"
                              r"|/sapi/|/v5/order/|(?i:x-mbx-apikey)|(?i:x-bapi-api-key)")
_DYNAMIC_IMPORTERS = {"__import__", "import_module"}
# خصائص الاستبطان التي توصل من دالة مسموحة إلى وحدة MT5 الخام (الدالة المرتبطة، خلية الإغلاق، قاموس الوحدة).
# لا تظهر خاصيةً ولا اسمًا في getattr في كود غير اختباري.
INTROSPECTION = frozenset({"__self__", "__closure__", "cell_contents", "__globals__"})
# استيراد ديناميكي باسم محسوب: لا يمكن التحقق مما يُستورد، فيُرفض في الكود غير الاختباري.
# الاستثناء الوحيد مسمّى: منفّذ التجارب المسجّلة مسبقًا يقرأ اسم وحدة الاستراتيجية من ملف التسجيل (بحث فقط، لا مسار حي).
COMPUTED_IMPORT_ALLOWED = frozenset({"btcpro/quant/research.py"})
# كل دوال حزمة MetaTrader5 الرسمية (توثيق MQL5 "Python Integration"). ما ليس في قائمة الجسر البيضاء لا يظهر خاصيةً في كود غير اختباري.
MT5_API = frozenset({
    "initialize", "login", "shutdown", "version", "last_error", "account_info", "terminal_info", "symbols_total", "symbols_get",
    "symbol_info", "symbol_info_tick", "symbol_select", "market_book_add", "market_book_get", "market_book_release",
    "copy_rates_from", "copy_rates_from_pos", "copy_rates_range", "copy_ticks_from", "copy_ticks_range", "orders_total", "orders_get",
    "order_calc_margin", "order_calc_profit", "order_check", "order_send", "positions_total", "positions_get",
    "history_orders_total", "history_orders_get", "history_deals_total", "history_deals_get"})
BRIDGE = "btcpro/mt5_bridge.py"


def _imported_roots(node) -> list:
    if isinstance(node, ast.Import):
        return [a.name.split(".")[0] for a in node.names]
    if isinstance(node, ast.ImportFrom) and node.level == 0:
        return [(node.module or "").split(".")[0]]
    if isinstance(node, ast.Call) and _call_name(node.func) in _DYNAMIC_IMPORTERS and node.args \
            and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        return [node.args[0].value.split(".")[0]]
    return []


def trading_violations(src: str, rel: str, allowed: frozenset, const_prefixes: tuple) -> list:
    """مخالفات قاعدة «لا تداول» في ملف واحد. rel يحدد هل الملف اختبار وهل يُسمح له باستيراد MetaTrader5."""
    out, is_test = [], _is_test(rel)
    try:
        tree = ast.parse(src, filename=rel)
    except SyntaxError:
        return _token_violations(src, rel)
    parents = _parents(tree)
    aliases = set()
    for n in ast.walk(tree):
        for root in _imported_roots(n):
            if root == "MetaTrader5":
                if rel not in MT5_IMPORT_ALLOWED:
                    out.append(f"{rel}:{n.lineno}: استيراد MetaTrader5 خارج الجسر")
                elif isinstance(n, ast.Import):
                    aliases.update(a.asname or a.name.split(".")[0] for a in n.names if a.name.split(".")[0] == "MetaTrader5")
                else:
                    out.append(f"{rel}:{n.lineno}: MetaTrader5 يُستورد بصيغة import … as … فقط (لا from ولا استيراد ديناميكي)")
            elif root in TRADING_LIBS:
                out.append(f"{rel}:{n.lineno}: استيراد مكتبة تداول ({root})")
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in TRADE_NAMES:
            out.append(f"{rel}:{n.lineno}: خاصية تداول .{n.attr}")
        elif isinstance(n, ast.Name) and n.id in TRADE_NAMES and isinstance(n.ctx, ast.Load):
            out.append(f"{rel}:{n.lineno}: اسم تداول {n.id}")
        elif isinstance(n, ast.alias) and n.name in TRADE_NAMES:
            out.append(f"{rel}:{getattr(n, 'lineno', 0)}: استيراد اسم تداول {n.name}")
        if is_test:
            continue                                            # ما بعده يخص الكود غير الاختباري
        if isinstance(n, ast.Call):
            name = _call_name(n.func)
            if isinstance(n.func, ast.Attribute) and name == "login":
                out.append(f"{rel}:{n.lineno}: نداء .login( (تبديل الحساب محجوب)")
            const0 = n.args[0].value if n.args and isinstance(n.args[0], ast.Constant) else None
            const1 = n.args[1].value if len(n.args) > 1 and isinstance(n.args[1], ast.Constant) else None
            if name in _DYNAMIC_IMPORTERS and not isinstance(const0, str) and rel not in COMPUTED_IMPORT_ALLOWED:
                out.append(f"{rel}:{n.lineno}: استيراد ديناميكي باسم محسوب (لا يمكن التحقق مما يُستورد)")
            if name == "getattr" and isinstance(const1, str) and const1 in INTROSPECTION:
                out.append(f"{rel}:{n.lineno}: getattr بخاصية استبطان {const1} (طريق إلى الوحدة الخام)")
            if name == "getattr" and isinstance(const1, str):
                if const1 in TRADE_NAMES:
                    out.append(f"{rel}:{n.lineno}: getattr باسم تداول")
                elif rel == BRIDGE and _dotted(n.args[0]) == "self.m" and const1 not in allowed and not const1.startswith(const_prefixes):
                    out.append(f"{rel}:{n.lineno}: getattr(self.m, {const1!r}) خارج القائمة البيضاء")
            if rel == BRIDGE and name == "_calc" and isinstance(const0, str) and const0 not in allowed:
                out.append(f"{rel}:{n.lineno}: _calc({const0!r}) خارج القائمة البيضاء")
        if isinstance(n, ast.Attribute) and n.attr in INTROSPECTION:
            out.append(f"{rel}:{n.lineno}: خاصية استبطان .{n.attr} (طريق إلى الوحدة الخام)")
        if isinstance(n, ast.Attribute):
            # دالة MT5 خارج القائمة البيضاء (login حقل بيانات أيضًا، فيُحسب نداءً فقط أعلاه)
            if n.attr in MT5_API and n.attr not in allowed and n.attr != "login" and n.attr not in TRADE_NAMES:
                out.append(f"{rel}:{n.lineno}: دالة MT5 خارج القائمة البيضاء .{n.attr}")
            # داخل الجسر: كل ما يُطلب من self.m (الغلاف) اسم مسموح أو ثابت رقمي
            if rel == BRIDGE and _dotted(n.value) == "self.m" and n.attr not in allowed and not n.attr.startswith(const_prefixes):
                out.append(f"{rel}:{n.lineno}: self.m.{n.attr} خارج القائمة البيضاء للجسر")
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and PRIVATE_ENDPOINT.search(n.value):
            out.append(f"{rel}:{n.lineno}: نقطة REST خاصة بالحساب أو موقَّعة")
    # الوحدة الخام لا تُستعمل إلا مقارنةً بـNone أو وسيطًا لـReadOnlyMT5/MT5Bridge (فلا يصل أحد إلى دوالها مباشرة)
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in aliases and isinstance(n.ctx, ast.Load):
            par = parents.get(n)
            if isinstance(par, ast.keyword):
                par = parents.get(par)
            ok = isinstance(par, ast.Compare) or (isinstance(par, ast.Call) and par.func is not n and _call_name(par.func) in MT5_WRAPPERS)
            if not ok:
                out.append(f"{rel}:{n.lineno}: الوحدة الخام {n.id} تُستعمل خارج ReadOnlyMT5/MT5Bridge")
    return out


def _token_violations(src: str, rel: str) -> list:
    """بديل لملف لا يُحلَّل نحويًّا (نصف مكتوب): أسماء بايثون فقط عبر tokenize، فالتعليقات والنصوص لا تُحسب."""
    out, names = [], []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.NAME:
                names.append((tok.string, tok.start[0]))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass                                                    # ما جُمع قبل الخطأ يُفحص
    if not names and src.strip():
        return [f"{rel}: ملف بايثون لا يُحلَّل ولا يُقطَّع: تعذر التحقق منه"]
    prev = ""
    for name, line in names:
        if name in TRADE_NAMES and prev != "def":
            out.append(f"{rel}:{line}: اسم تداول {name} (ملف لا يُحلَّل نحويًّا)")
        if name == "MetaTrader5" and prev in ("import", "from") and rel not in MT5_IMPORT_ALLOWED:
            out.append(f"{rel}:{line}: استيراد MetaTrader5 خارج الجسر (ملف لا يُحلَّل نحويًّا)")
        if name in TRADING_LIBS and prev in ("import", "from"):
            out.append(f"{rel}:{line}: استيراد مكتبة تداول ({name})")
        prev = name
    return out


@functools.lru_cache(maxsize=None)
def _bridge_whitelist() -> tuple:
    """ALLOWED وCONST_PREFIXES كما هما مكتوبان في btcpro/mt5_bridge.py (قراءة AST، بلا استيراد)."""
    vals = {}
    for n in _tree("btcpro/mt5_bridge.py").body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) \
                and n.targets[0].id in ("ALLOWED", "CONST_PREFIXES"):
            vals[n.targets[0].id] = ast.literal_eval(n.value)
    return frozenset(vals["ALLOWED"]), tuple(vals["CONST_PREFIXES"])


def test_guard_sees_the_whole_repo():
    files = _py_files()
    assert len(files) >= 80, len(files)
    for must in ("btcpro/mt5_bridge.py", "scripts/exness_verify.py", "scripts/run.py", "scripts/secret_scan.py",
                 "scripts/install_hooks.py", "tests/test_repo_guards.py", "dashboard/build.py", "research/forensics/common.py"):
        assert must in files, must
    assert not [p for p in files if p.startswith(("data/", ".git/"))]


def test_no_trading_call_and_no_metatrader5_import_outside_the_bridge():
    allowed, prefixes = _bridge_whitelist()
    hits = []
    for rel in _py_files():
        hits += trading_violations(_source(rel), rel, allowed, prefixes)
    assert hits == []


def test_the_two_files_that_import_metatrader5_hand_it_straight_to_the_wrapper():
    """ما يفعله الملفان فعلًا: استيراد متأخر داخل دالة (import MetaTrader5 as mt5_module) ثم تمريره إلى ReadOnlyMT5 أو
    MT5Bridge فقط. لا خاصية ولا نداء على الوحدة الخام في أي منهما."""
    importers = sorted(rel for rel in _py_files() if _tree(rel) is not None
                       and any("MetaTrader5" in _imported_roots(n) for n in ast.walk(_tree(rel))))
    assert importers == sorted(MT5_IMPORT_ALLOWED)
    for rel in importers:
        tree = _tree(rel)
        imports = [n for n in ast.walk(tree) if isinstance(n, ast.Import) and "MetaTrader5" in _imported_roots(n)]
        assert len(imports) == 1 and imports[0].col_offset > 0, rel              # استيراد واحد، داخل دالة لا عند رأس الملف
        alias = imports[0].names[0].asname
        assert alias == "mt5_module", rel
        assert not [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == alias], rel
        wrapped = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and _call_name(n.func) in MT5_WRAPPERS
                   and any(isinstance(a, ast.Name) and a.id == alias for a in n.args)]
        assert wrapped, rel


def test_bridge_whitelist_is_read_and_calculate_only():
    allowed, prefixes = _bridge_whitelist()
    from btcpro import mt5_bridge
    assert allowed == frozenset(mt5_bridge.ALLOWED) and prefixes == tuple(mt5_bridge.CONST_PREFIXES)   # القائمة المفحوصة هي الفعلية
    assert 10 <= len(allowed) <= 14
    assert not (allowed & TRADE_NAMES)
    assert not [n for n in allowed if re.search(r"(?i)send|check|close|modify|delete|cancel|login|position|orders_|history|book|copy_ticks", n)]
    assert {n for n in allowed if n.startswith("order_")} == {"order_calc_margin", "order_calc_profit"}     # حاسبتان خالصتان
    assert not [p for p in prefixes if p.startswith(("TRADE_ACTION", "ORDER_FILLING", "ORDER_TIME", "ORDER_STATE", "POSITION", "DEAL"))]


@pytest.mark.parametrize("code, rel", [
    ("import MetaTrader5 as mt5\n", "scripts/x.py"),
    ("import MetaTrader5\n", "btcpro/monitor.py"),
    ("from MetaTrader5 import order_send\n", "scripts/x.py"),
    ("from MetaTrader5 import *\n", "btcpro/mt5_bridge.py"),                     # حتى في الجسر: الصيغة النجمية تجلب دوال التداول
    ("import importlib\nm = importlib.import_module('MetaTrader5')\n", "scripts/x.py"),
    ("m = __import__('MetaTrader5')\n", "tests/test_x.py"),
    ("def f(mt5, req):\n    return mt5.order_send(req)\n", "btcpro/x.py"),
    ("def f(mt5, req):\n    fn = mt5.order_send\n    return fn(req)\n", "btcpro/x.py"),        # بلا نداء مباشر
    ("def f(mt5, req):\n    return mt5.order_check(req)\n", "research/x.py"),
    ("def f(mt5):\n    return mt5.positions_get()\n", "scripts/x.py"),
    ("def f(mt5):\n    return mt5.Buy('BTCUSD', 0.01)\n", "scripts/x.py"),
    ("def f(mt5):\n    return mt5.Sell('BTCUSD', 0.01)\n", "dashboard/x.py"),
    ("def f(mt5):\n    return mt5.Close('BTCUSD')\n", "scripts/x.py"),
    ("def f(ro):\n    ro.order_send({})\n", "tests/test_x.py"),                   # الاختبارات أيضًا: تُفحص بـgetattr(ro, name)
    ("def f(mt5):\n    return getattr(mt5, 'order_send')\n", "btcpro/x.py"),
    ("def f(b):\n    return b.m.copy_ticks_from('BTCUSD', 0, 10, 0)\n", "scripts/x.py"),       # خارج القائمة البيضاء
    ("def f(b):\n    return b.m.login(1, 'p', 's')\n", "scripts/x.py"),
    ("def f(self):\n    return self._calc('copy_ticks_range', 1)\n", "btcpro/mt5_bridge.py"),
    ("def f(self):\n    return self.m.account_extra()\n", "btcpro/mt5_bridge.py"),                # الغلاف: أسماء القائمة فقط
    ("def f(self):\n    return getattr(self.m, 'TRADE_ACTION_DEAL')\n", "btcpro/mt5_bridge.py"),
    ("def f(x):\n    return x.copy_rates_range('BTCUSD', 5, a, b)\n", "research/x.py"),
    ("import MetaTrader5 as mt5_module\nmt5_module.initialize()\n", "scripts/exness_verify.py"),    # الوحدة الخام بلا غلاف
    ("import MetaTrader5 as mt5_module\nx = [mt5_module]\n", "btcpro/mt5_bridge.py"),
    ("import ccxt\n", "scripts/x.py"),
    ("from binance.client import Client\n", "research/x.py"),
    ("URL = 'https://api.binance.com/api/v3/order'\n", "btcpro/x.py"),
    ("H = {'X-MBX-APIKEY': k}\n", "scripts/x.py"),
    ("def f(mt5, req)\n    return mt5.order_send(req)\n", "btcpro/broken.py"),     # ملف مكسور نحويًّا: يُفحص بالتقطيع
    # طرق الاستبطان إلى الوحدة الخام من خلف الغلاف (مراجعة الأمان S15)
    ("def f(b):\n    return b.m.initialize.__self__\n", "scripts/x.py"),
    ("def f(b):\n    return b.m.initialize.__closure__[0].cell_contents\n", "btcpro/x.py"),
    ("def f(b):\n    return b.m.initialize.__globals__\n", "dashboard/x.py"),
    ("def f(b):\n    return getattr(b.m.initialize, '__self__')\n", "scripts/x.py"),
    ("def f(c):\n    return c.cell_contents\n", "research/x.py"),
    ("import importlib\ndef f():\n    return importlib.import_module('Meta' + 'Trader5')\n", "scripts/x.py"),
    ("def f(name):\n    return __import__(name)\n", "btcpro/x.py"),
    ("import importlib\ndef f(name):\n    return importlib.import_module(name)\n", "btcpro/quant/engine.py"),   # الاستثناء لملف واحد مسمّى فقط
])
def test_guard_catches_synthetic_trading_code(code, rel):
    allowed, prefixes = _bridge_whitelist()
    assert trading_violations(code, rel, allowed, prefixes), (rel, code)


@pytest.mark.parametrize("code, rel", [
    ("# order_send( مذكور في تعليق فقط\nx = 1\n", "btcpro/x.py"),
    ('"""الجسر يحجب order_send وorder_check وBuy( وSell( وClose(."""\n', "btcpro/x.py"),
    ("BLOCKED = ('order_send', 'order_check', 'positions_get', 'Buy', 'Sell', 'Close')\n", "tests/test_x.py"),
    ("class Fake:\n    def order_send(self, *a):\n        raise AssertionError('TRADE CALLED')\n", "tests/test_x.py"),
    ("import pytest\ndef t(ro):\n    for bad in ('order_send', 'login'):\n        with pytest.raises(PermissionError):\n            getattr(ro, bad)\n", "tests/test_x.py"),
    ("def f(ro):\n    return getattr(ro, 'order_send')\n", "tests/test_x.py"),
    ("import sys\ndef t(monkeypatch):\n    monkeypatch.setitem(sys.modules, 'MetaTrader5', None)\n", "tests/test_x.py"),
    ("def f(mt5_module=None):\n    if mt5_module is None:\n        import MetaTrader5 as mt5_module\n    return MT5Bridge(mt5_module, symbol='BTCUSD')\n",
     "scripts/exness_verify.py"),
    ("def f(self, mt5_module=None):\n    if mt5_module is None:\n        import MetaTrader5 as mt5_module\n    self.m = ReadOnlyMT5(mt5_module)\n",
     "btcpro/mt5_bridge.py"),
    ("def f(b, name):\n    b.m.symbol_select(name, True)\n    b.m.shutdown()\n    return b.m.TIMEFRAME_M5, b.m.order_calc_margin(0, name, 0.01, 1.0)\n", "scripts/x.py"),
    ("def f(acc):\n    login = getattr(acc, 'login', None)\n    return {'login': login}\n", "btcpro/x.py"),        # حقل رقم الحساب، لا دالة
    ("close = df['close']\nd = {'Close': 1}\nrec.decision = 'BUY'\n", "btcpro/x.py"),
    ("URL = 'https://data-api.binance.vision/api/v3/klines'\n", "btcpro/x.py"),
    ("BANNED = ('/api/v3/order', 'x-mbx-apikey')\n", "tests/test_x.py"),
    ('"""الغلاف لا يعيد دالة تحمل __self__ ولا يُقرأ __closure__ في أي ملف."""\nNAMES = ("__self__", "__globals__")\n', "btcpro/x.py"),
    ("def t(w):\n    return w.initialize.__closure__\n", "tests/test_x.py"),          # الاختبارات تفحص الغلاف نفسه
    ("import importlib\nm = importlib.import_module('json')\n", "scripts/x.py"),        # اسم ثابت معروف
    ("import importlib\ndef f(trial):\n    return importlib.import_module(trial['module'])\n", "btcpro/quant/research.py"),
])
def test_guard_ignores_comments_strings_fakes_and_allowed_use(code, rel):
    allowed, prefixes = _bridge_whitelist()
    assert trading_violations(code, rel, allowed, prefixes) == [], (rel, code)


def test_runner_is_single_threaded():
    """الوثائق تقول إن المشغّل بخيط واحد (اتصال SQLite مقيّد بخيطه). threading.Event للإيقاف فقط؛ لا خيوط ولا asyncio."""
    tree = _tree("scripts/run.py")
    used = {_dotted(n) for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    threading_attrs = {u for u in used if u.startswith("threading.")}
    assert threading_attrs == {"threading.Event"}, threading_attrs
    banned = {"Thread", "ThreadPoolExecutor", "ProcessPoolExecutor", "Timer", "serve_forever", "asyncio", "multiprocessing", "concurrent", "_thread"}
    assert not {u for u in used if set(u.split(".")) & banned}
    roots = {r for n in ast.walk(tree) for r in _imported_roots(n)}
    assert not (roots & {"asyncio", "multiprocessing", "concurrent", "_thread"})


# =====================================================================================================================
# (ب) الأسرار من البيئة أو secrets_store، لا من قيمة حرفية
# =====================================================================================================================
SECRET_NAME = re.compile(r"(?i)(?:^|_)(?:token|password|passwd|pwd|pw|secret|api_?key|apikey|private_?key|auth_?key)s?(?:_|$)")
SECRET_ENV_NAME = re.compile(r"^[A-Z0-9_]*(?:TOKEN|PASSWORD|PASSWD|SECRET|API_?KEY|PRIVATE_?KEY)[A-Z0-9_]*$")
_ENV_NAME_LIKE = re.compile(r"^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$")          # اسم مفتاح (TELEGRAM_BOT_TOKEN) لا قيمة
ENV_FILE_READERS = {"btcpro/config.py", "btcpro/secrets_store.py"}
SECRET_STORE = "btcpro/secrets_store.py"


def _secret_literal(node) -> bool:
    """قيمة حرفية غير فارغة ليست اسم مفتاح: نص، بايتات، أو رقم (غير منطقي)."""
    if not isinstance(node, ast.Constant) or isinstance(node.value, bool) or node.value is None:
        return False
    v = node.value
    if isinstance(v, (bytes, str)):
        s = v.decode("utf-8", "replace") if isinstance(v, bytes) else v
        return bool(s.strip()) and not _ENV_NAME_LIKE.match(s)
    return isinstance(v, (int, float)) and v != 0


def _target_name(t) -> str:
    if isinstance(t, ast.Name):
        return t.id
    if isinstance(t, ast.Attribute):
        return t.attr
    if isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant) and isinstance(t.slice.value, str):
        return t.slice.value
    return ""


def secret_literal_violations(src: str, rel: str) -> list:
    """كل موضع يُسنَد فيه لاسم يدل على سر (token/password/secret/api_key…) قيمة حرفية: إسناد، وسيط مسمّى، قيمة افتراضية
    لمعامل، زوج في قاموس، أو مقارنة."""
    out, tree = [], ast.parse(src, filename=rel)

    def flag(name: str, value, line: int, how: str) -> None:
        if name and SECRET_NAME.search(name) and _secret_literal(value):
            out.append(f"{rel}:{line}: {how} «{name}» بقيمة حرفية")

    for n in ast.walk(tree):
        if isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, (ast.Tuple, ast.List)) and isinstance(n.value, (ast.Tuple, ast.List)):
                    for a, b in zip(t.elts, n.value.elts):
                        flag(_target_name(a), b, n.lineno, "إسناد")
                else:
                    flag(_target_name(t), n.value, n.lineno, "إسناد")
        elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and n.value is not None:
            flag(_target_name(n.target), n.value, n.lineno, "إسناد")
        elif isinstance(n, ast.NamedExpr):
            flag(_target_name(n.target), n.value, n.lineno, "إسناد")
        elif isinstance(n, ast.keyword) and n.arg:
            flag(n.arg, n.value, n.value.lineno, "وسيط")
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            pos = n.args.posonlyargs + n.args.args
            for a, d in zip(pos[len(pos) - len(n.args.defaults):], n.args.defaults):
                flag(a.arg, d, n.lineno, "قيمة افتراضية للمعامل")
            for a, d in zip(n.args.kwonlyargs, n.args.kw_defaults):
                if d is not None:
                    flag(a.arg, d, n.lineno, "قيمة افتراضية للمعامل")
        elif isinstance(n, ast.Dict):
            for k, v in zip(n.keys, n.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    flag(k.value, v, n.lineno, "مفتاح قاموس")
        elif isinstance(n, ast.Compare) and len(n.comparators) == 1:
            for a, b in ((n.left, n.comparators[0]), (n.comparators[0], n.left)):
                if isinstance(a, ast.Constant) and isinstance(a.value, (str, bytes)):
                    flag(_target_name(b), a, n.lineno, "مقارنة")
    return out


def _is_env_read(node, parents) -> bool:
    """الثابت النصي هو المفتاح في os.getenv(K) أو os.environ.get(K) أو os.environ[K] (قراءة) أو K in os.environ."""
    par = parents.get(node)
    if isinstance(par, ast.Call) and par.args and par.args[0] is node:
        return _dotted(par.func) in ("os.getenv", "os.environ.get", "environ.get", "getenv")
    if isinstance(par, ast.Subscript) and par.slice is node and isinstance(par.ctx, ast.Load):
        return _dotted(par.value) in ("os.environ", "environ")
    if isinstance(par, ast.Compare) and par.left is node and len(par.ops) == 1 and isinstance(par.ops[0], (ast.In, ast.NotIn)):
        return _dotted(par.comparators[0]) in ("os.environ", "environ")
    return False


def secret_source_violations(src: str, rel: str) -> list:
    """اسم متغير بيئة سري يظهر نصًّا كاملًا خارج قراءة من البيئة (وخارج تعريف المفاتيح في secrets_store)، أو ملف ‎.env‎
    يُفتح خارج الملفين المخوَّلين، أو سر يُقبل وسيطَ سطر أوامر، أو يُقرأ بـinput() الظاهر."""
    out, tree = [], ast.parse(src, filename=rel)
    parents = _parents(tree)
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            if SECRET_ENV_NAME.match(n.value) and rel != SECRET_STORE and not _is_env_read(n, parents):
                out.append(f"{rel}:{n.lineno}: اسم سر «{n.value}» خارج قراءة من البيئة")
            if n.value == ".env" and rel not in ENV_FILE_READERS:
                out.append(f"{rel}:{n.lineno}: ملف ‎.env‎ يُفتح خارج config.py وsecrets_store.py")
        if isinstance(n, ast.Call):
            name = _call_name(n.func)
            if name == "add_argument":
                for a in n.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str) and re.search(r"(?i)token|passw|pwd|secret|api-?_?key", a.value):
                        out.append(f"{rel}:{n.lineno}: سر يُقبل وسيطَ سطر أوامر ({a.value})")
            if isinstance(n.func, ast.Name) and name in ("input", "raw_input"):
                out.append(f"{rel}:{n.lineno}: input() ظاهر؛ الأسرار تُقرأ بـgetpass فقط")
    return out


def _non_test_py() -> list:
    return [rel for rel in _py_files() if not _is_test(rel) and _tree(rel) is not None]


def test_no_secret_is_assigned_from_a_literal_in_non_test_code():
    files = _non_test_py()
    assert {"btcpro/telegram_bot.py", "btcpro/mt5_bridge.py", "btcpro/secrets_store.py", "scripts/telegram_setup.py",
            "scripts/run.py", "scripts/exness_verify.py", "scripts/check_connections.py"} <= set(files)
    hits = [v for rel in files for v in secret_literal_violations(_source(rel), rel)]
    assert hits == []


def test_secrets_come_from_environment_or_secrets_store_only():
    hits = [v for rel in _non_test_py() for v in secret_source_violations(_source(rel), rel)]
    assert hits == []


def test_where_each_secret_is_actually_read():
    """الخريطة الفعلية، كي يُرى أي تغيير فيها: رمز Telegram عبر secrets_store.load()، وكلمة مرور المستثمر عبر os.getenv
    في الجسر وحده، والإدخال التفاعلي عبر getpass في سكربت الإعداد وحده."""
    readers = {}
    for rel in _non_test_py():
        tree = _tree(rel); parents = _parents(tree)
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and SECRET_ENV_NAME.match(n.value) \
                    and "BACKEND" not in n.value and (rel == SECRET_STORE or _is_env_read(n, parents)):
                readers.setdefault(n.value, set()).add(rel)
    assert readers == {"TELEGRAM_BOT_TOKEN": {SECRET_STORE}, "MT5_INVESTOR_PASSWORD": {"btcpro/mt5_bridge.py"}}
    # قارئ ثالث للمقارنة فقط: فاحص الأسرار يحمّل القيم المحلية عبر secrets_store نفسه (لا يفتح ملف الأسرار بنفسه ولا يطبع قيمة)
    scan_src = _source("scripts/secret_scan.py")
    assert "store.read_env_file(" in scan_src and "store.load(" in scan_src and '"secrets_store.py"' in scan_src
    tg = _tree("btcpro/telegram_bot.py")
    assert any(isinstance(n, ast.Call) and _dotted(n.func) == "secrets_store.load" for n in ast.walk(tg))
    getpass_users = sorted(rel for rel in _non_test_py() if any("getpass" in _imported_roots(n) for n in ast.walk(_tree(rel))))
    assert getpass_users == ["scripts/telegram_setup.py"]


@pytest.mark.parametrize("code", [
    'TOKEN = "abc123"\n',
    'self_token: str = "abc"\n',
    'class T:\n    def __init__(self):\n        self.password = "hunter2"\n',
    'def connect(login, password="pw-x"):\n    pass\n',
    'tg = Telegram(token="abc", chat_id="1")\n',
    'kw = {"login": 1, "password": "pw", "server": "s"}\n',
    'cfg["api_key"] = "k-1"\n',
    'if password == "letmein":\n    pass\n',
    'TOKEN, CHAT = "abc", "1"\n',
    'API_KEY = b"raw-bytes"\n',
    'mt5_password = 12345678\n',
])
def test_literal_detector_catches_synthetic_secret_literals(code):
    assert secret_literal_violations(code, "btcpro/x.py"), code


@pytest.mark.parametrize("code", [
    'import os\ntoken = os.getenv("TELEGRAM_BOT_TOKEN")\n',
    'TOKEN, CHAT_ID = "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"\n',                 # أسماء مفاتيح لا قيم
    'tg = Telegram(token="", chat_id="")\n',                                      # محاكاة صريحة بلا رمز
    'import re\nTOKEN_RX = re.compile(r"^\\d{5,}:[A-Za-z0-9_-]{30,}$")\n',
    'def f(token=None, password: str | None = None):\n    pass\n',
    'kw = {"login": int(login), "password": pw, "server": server}\n',
    'import getpass\ntok = getpass.getpass("Bot token (hidden): ")\n',
    'out("الرمز يُحفظ على هذا الجهاز فقط")\n',
])
def test_literal_detector_accepts_env_reads_key_names_and_empty_values(code):
    assert secret_literal_violations(code, "btcpro/x.py") == [], code


@pytest.mark.parametrize("code", [
    'NAME = "MT5_INVESTOR_PASSWORD"\n',                                           # اسم السر خارج قراءة من البيئة
    'import os\nos.environ["TELEGRAM_BOT_TOKEN"] = value\n',                      # كتابة لا قراءة
    'from pathlib import Path\ntext = Path(".env").read_text()\n',
    'ap.add_argument("--token")\n',
    'ap.add_argument("-p", "--password", default=None)\n',
    'tok = input("token: ")\n',
])
def test_source_detector_catches_synthetic_misuse(code):
    assert secret_source_violations(code, "scripts/x.py"), code


@pytest.mark.parametrize("code", [
    'import os\npw = os.getenv("MT5_INVESTOR_PASSWORD")\n',
    'import os\ntok = os.environ.get("TELEGRAM_BOT_TOKEN", "")\n',
    'import os\nif "TELEGRAM_BOT_TOKEN" in os.environ:\n    pass\n',
    'raise RuntimeError("اضبط MT5_LOGIN وMT5_INVESTOR_PASSWORD وMT5_SERVER في متغيرات البيئة")\n',
    'ap.add_argument("--env-file", default=None)\nap.add_argument("--backend", choices=["auto", "keyring", "dotenv"])\n',
])
def test_source_detector_accepts_environment_reads(code):
    assert secret_source_violations(code, "scripts/x.py") == [], code


# =====================================================================================================================
# (ج) لا نص يشبه رمزًا في ملف مرفوع + اختبار الفاحص نفسه بأسرار مصطنعة مركَّبة وقت التشغيل
# =====================================================================================================================
def _rand(seed: int, n: int, alphabet: str = string.ascii_letters + string.digits) -> str:
    r = random.Random(seed)
    return "".join(r.choice(alphabet) for _ in range(n))


def _b64url(obj) -> str:
    return base64.urlsafe_b64encode(json.dumps(obj).encode()).decode().rstrip("=")


def _canaries() -> dict:
    """سر مصطنع لكل قاعدة: {القاعدة: [(المسار، نص الملف، السر)]}. كل قيمة تُركَّب هنا وقت التشغيل من أجزاء."""
    tg = "".join(str((7 * i + 3) % 10) for i in range(9)) + ":" + _rand(11, 35, string.ascii_letters + string.digits + "_-")
    dash = "-" * 5
    pem = dash + "BEGIN " + "RSA PRIVATE KEY" + dash
    aws = "AK" + "IA" + _rand(12, 16, string.ascii_uppercase + string.digits)
    gh = "gh" + "p_" + _rand(13, 36)
    slack = "xox" + "b-" + _rand(14, 12, string.digits) + "-" + _rand(15, 24)
    goog = "AI" + "za" + _rand(16, 35)
    sk = "sk" + "-ant-" + _rand(17, 40)
    jwt = ".".join([_b64url({"alg": "HS256", "typ": "JWT"}), _b64url({"sub": "1234567890", "name": "canary"}), _rand(18, 43)])
    pw = "Inv" + _rand(19, 6) + "!" + _rand(20, 3, string.digits)
    login = "4" + _rand(21, 7, string.digits)
    key = _rand(22, 24)
    hexkey = hashlib.sha256(b"btcpro-canary-1").hexdigest()
    b64key = base64.b64encode(random.Random(23).randbytes(48)).decode()
    return {
        "telegram-bot-token": [("notes/todo.txt", f"my bot: {tg}\n", tg),
                               ("btcpro/x.py", f'URL = "https://api.telegram.org/bot{tg}/getMe"\n', tg),
                               ("research/out.json", json.dumps({"note": tg}), tg)],                 # مسار research لا يُسكت قاعدة صيغة
        "private-key": [("deploy/id_rsa.txt", pem + "\nMIIEow" + _rand(1, 40) + "\n", None)],
        "aws-access-key-id": [("scripts/x.py", f'KEY_ID = "{aws}"\n', aws)],
        "github-token": [("notes.md", f"token is {gh} ok\n", gh)],
        "slack-token": [("notes.md", f"hook {slack}\n", slack)],
        "google-api-key": [("web/app.js", f'const k = "{goog}";\n', goog)],
        "sk-api-key": [("scripts/x.py", f'client = Client("{sk}")\n', sk)],
        "jwt": [("notes.md", f"Authorization: Bearer {jwt}\n", jwt)],
        "url-credentials": [("scripts/x.py", f'DB = "postgres://admin:{pw}@db.example.invalid/x"\n', pw)],
        "mt5-credentials": [("leak.env.txt", f"MT5_LOGIN={login}\nMT5_INVESTOR_PASSWORD={pw}\nMT5_SERVER=Demo-Server\n", pw),
                            ("scripts/x.py", f'ok = mt5.initialize(login={login}, password="{pw}", server="Demo-Server")\n', pw),
                            ("notes/account.json", json.dumps({"login": int(login), "password": pw}), pw),
                            ("tests/test_x.py", f'monkeypatch.setenv("MT5_INVESTOR_PASSWORD", "{pw}")\n', pw)],
        "account-identifier": [(".env.example", f"MT5_LOGIN={login}\nMT5_INVESTOR_PASSWORD=\nMT5_SERVER=\n", login),
                               ("docs/X_AR.md", f"TELEGRAM_CHAT_ID={login}\n", login),
                               ("notes/ids.json", json.dumps({"TELEGRAM_USER_ID": int(login)}), login),
                               ("scripts/x.py", f'os.environ["MT5_LOGIN"] = "{login}"\n', login)],
        "secret-assignment": [("scripts/x.py", f'api_key = "{key}"\n', key),
                              ("deploy/prod.env.txt", f"SERVICE_API_KEY={key}\n", key),
                              ("deploy/app.yml", f'  password: "{key}"\n', key)],
        "hex-entropy": [("btcpro/x.py", f'K = "{hexkey}"\n', hexkey), ("notes.md", f"key {hexkey[:32]}\n", hexkey[:32])],
        "base64-entropy": [("scripts/x.py", f'BLOB = "{b64key}"\n', b64key)],
    }


@functools.lru_cache(maxsize=None)
def _repo_scan() -> dict:
    return scan.scan_paths(_all_files(), ROOT)


def test_tracked_and_new_files_contain_no_token_shaped_strings():
    res = _repo_scan()
    assert [f.format() for f in res["findings"]] == []            # format() مقنّع: لا يطبع السر
    assert res["too_large"] == [] and res["unreadable"] == []
    assert res["scanned"] >= 150 and len(res["binary"]) <= 10, (res["scanned"], res["binary"])
    assert all(p.endswith((".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".ttf", ".woff", ".woff2")) for p in res["binary"]), res["binary"]


@needs_git
def test_scan_covers_exactly_what_git_would_commit():
    tracked = set(scan.list_tracked(ROOT))
    assert tracked <= set(_all_files()) and len(tracked) >= 150
    for mine in ("scripts/secret_scan.py", "scripts/install_hooks.py", "tests/test_repo_guards.py"):
        assert mine in _all_files()
    assert not [p for p in _all_files() if p.startswith(("data/market/", ".git/")) or p in (".env", "config/account.json")]


def test_allowlists_are_narrow_and_every_entry_is_still_needed():
    assert all(set(rules) <= set(scan.ENTROPY_RULES) and reason for _, rules, reason in scan.PATH_ALLOW)   # المسار يُسكت قاعدتي العشوائية فقط
    assert all(pat not in ("*", "*.py", "*.md", "tests/*", "docs/*", "btcpro/*", "scripts/*") for pat, _, _ in scan.PATH_ALLOW)
    assert all(re.fullmatch(r"[a-z0-9-]+:[0-9a-f]{16}", k) and v for k, v in scan.BASELINE.items())
    assert not [k for k in scan.BASELINE if k.split(":")[0] in ("telegram-bot-token", "private-key")]      # لا استثناء لهاتين أبدًا
    raw = {}
    for rel in _all_files():
        found, _ = scan.scan_bytes((ROOT / rel).read_bytes(), rel)
        for f in found:
            raw.setdefault(f.key, set()).add(rel)
    for key in scan.BASELINE:
        assert raw.get(key), f"بند BASELINE لم يعد لازمًا: {key}"
        assert all(_is_test(p) for p in raw[key]), f"بند BASELINE يطابق ملفًا غير اختباري: {key}"


def test_scanner_catches_every_synthetic_canary_and_never_prints_it():
    canaries = _canaries()
    assert set(canaries) == {name for name, _, _ in scan.FORMAT_RULES} | {"url-credentials", "mt5-credentials", "secret-assignment",
                                                                         "account-identifier", "hex-entropy", "base64-entropy"}
    for rule, cases in canaries.items():
        for path, text, secret in cases:
            found = scan.filter_findings(scan.scan_text(text, path))
            assert rule in {f.rule for f in found}, (rule, path)
            for f in found:
                assert re.fullmatch(r"[0-9a-f]{16}", f.fingerprint)
                if secret:
                    assert secret not in f.format() and secret[:8] not in f.format(), (rule, path)


def test_path_allowlist_silences_only_entropy_rules_in_known_paths():
    c = _canaries()
    hexkey, b64key = c["hex-entropy"][0][2], c["base64-entropy"][0][2]
    quiet = lambda path, text: scan.filter_findings(scan.scan_text(text, path)) == []
    assert quiet("research/prereg/h1.json", json.dumps({"data": hexkey}))                # بصمة في سجل بحث
    assert quiet("research/trials.jsonl", json.dumps({"config": hexkey, "blob": b64key}))
    assert quiet("poetry.lock", f'content = "{b64key}"\n') and quiet("requirements.txt", f"pandas==3.0.5 --hash={hexkey}\n")
    assert quiet("btcpro/ledger.py", f'GENESIS_SHA256 = "{hexkey}"\n')                    # سياق بصمة على السطر نفسه
    assert quiet("docs/NOTES.md", f"commit {hexkey[:40]} أصلح الخلل\n")
    assert not quiet("btcpro/x.py", f'K = "{hexkey}"\n') and not quiet("docs/NOTES.md", f"المفتاح {hexkey}\n")
    assert not quiet("tests/test_x.py", f'BLOB = "{b64key}"\n')
    for rule in ("telegram-bot-token", "private-key", "github-token", "mt5-credentials", "secret-assignment"):
        _, text, _ = c[rule][0]
        for path in ("research/prereg/h1.json", "research/notes.md", "poetry.lock", "requirements.txt"):
            assert rule in {f.rule for f in scan.filter_findings(scan.scan_text(text, path))}, (rule, path)


def test_baseline_allows_only_the_exact_fingerprinted_value():
    _, text, secret = _canaries()["mt5-credentials"][0]
    found = scan.scan_text(text, "leak.env.txt")
    assert found and scan.filter_findings(found, baseline={}) == found
    assert {f.rule for f in found} == {"mt5-credentials", "account-identifier"}        # كلمة المرور، ورقم الحساب في السطر المجاور
    left = scan.filter_findings(found, baseline={f"mt5-credentials:{scan.fingerprint(secret)}": "test"})
    assert [f.rule for f in left] == ["account-identifier"]                            # بصمة واحدة تُسكت قيمة واحدة لا الملف كله
    assert scan.filter_findings(found, baseline={f"mt5-credentials:{scan.fingerprint(secret + 'x')}": "test"}) == found
    assert scan.filter_findings(found, baseline={f"secret-assignment:{scan.fingerprint(secret)}": "قاعدة أخرى"}) == found


@pytest.mark.parametrize("path, text", [
    (".env.example", "TELEGRAM_BOT_TOKEN=\nTELEGRAM_CHAT_ID=\nMT5_LOGIN=\nMT5_INVESTOR_PASSWORD=\nMT5_SERVER=\n"),
    ("docs/X_AR.md", "MT5_LOGIN=رقم_الحساب\nMT5_INVESTOR_PASSWORD=كلمة_مرور_المستثمر\nMT5_SERVER=اسم_الخادم\n"),
    ("docs/X_AR.md", "تصلك رسالة فيها الرمز بصيغة `123456789:AA…`. انسخه فقط.\n"),
    ("docs/X_AR.md", "ضع رقم الحساب في `MT5_LOGIN`، وكلمة مرور المستثمر في `MT5_INVESTOR_PASSWORD`.\n"),
    ("btcpro/x.py", 'login, pw, server = os.getenv("MT5_LOGIN"), os.getenv("MT5_INVESTOR_PASSWORD"), os.getenv("MT5_SERVER")\n'),
    ("btcpro/x.py", 'for k in ("MT5_LOGIN", "MT5_INVESTOR_PASSWORD", "MT5_SERVER"):\n    monkeypatch.delenv(k, raising=False)\n'),
    ("btcpro/x.py", 'kw = {"login": int(login), "password": pw, "server": server}\n'),
    ("btcpro/x.py", 'TOKEN, CHAT_ID, USER_ID = "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_USER_ID"\n'),
    ("tests/test_x.py", 'monkeypatch.setenv("MT5_LOGIN", "123"); monkeypatch.setenv("MT5_INVESTOR_PASSWORD", "x")\n'),
    ("tests/test_x.py", 'env.write_text("TELEGRAM_BOT_TOKEN=OLD-STALE-TOKEN\\nMT5_LOGIN=1\\n", encoding="utf-8")\n'),
    ("tests/test_x.py", 'other = Telegram(token="222222222:" + "C" * 35, chat_id=OWNER_ID)\n'),
    ("deploy/x.yml", 'password: "<your-password>"\napi_key: "${API_KEY}"\ntoken: "changeme-example-1234"\n'),
    ("docs/X.md", "السجل: بصمة الرأس D2:95af4ba5a4d6deaf-E0:0000000000000000 والوقت 2026-12-06T00:33:13+00:00\n"),
    ("docs/X.md", "https://github.com/binance/binance-public-data/blob/master/TERMS_AND_CONDITIONS.md\n"),
    ("docs/X.md", "1234567890123456789012345678901234567890 رقم طويل بلا حروف\n"),
    ("deploy/x.env.txt", "MT5_INVESTOR_PASSWORD=${MT5_INVESTOR_PASSWORD}\nMT5_INVESTOR_PASSWORD=$MT5_PW\nMT5_INVESTOR_PASSWORD={password}\n"
                         "MT5_INVESTOR_PASSWORD=<password>\nMT5_INVESTOR_PASSWORD=%s\nMT5_INVESTOR_PASSWORD=   # اكتبها هنا\n"
                         "MT5_INVESTOR_PASSWORD=$(cat /run/secrets/pw)\nMT5_LOGIN=$MT5_LOGIN\nTELEGRAM_CHAT_ID=42\n"),
    ("btcpro/x.py", 'os.environ["MT5_INVESTOR_PASSWORD"] = pw\nos.environ.setdefault("MT5_LOGIN", str(login))\nx = os.environ.get("MT5_INVESTOR_PASSWORD", "")\n'),
    ("docs/X_AR.md", "MT5_LOGIN: رقم الحساب (مثال: 8 أرقام). الحد 100000 صف، والمعرّف TELEGRAM_CHAT_ID يُحفظ آليًّا.\n"),
])
def test_scanner_stays_quiet_on_placeholders_key_names_and_ordinary_text(path, text):
    assert [f.format() for f in scan.scan_text(text, path)] == []


def _pw_key() -> str:
    return "MT5_INVESTOR_" + "PASSWORD"                                  # يُركَّب وقت التشغيل كي لا يطابق هذا الملف نفسه


@pytest.mark.parametrize("label, path, shape", [
    ("hash inside the first three characters", ".env.example", "{k}=Xy#{a}{b}"),
    ("starts with a dollar sign", ".env.example", "{k}=${a}{b}"),
    ("starts with a parenthesis", ".env.example", "{k}=({a}!{b}"),
    ("starts with a percent sign", "notes.txt", "{k}=%{a}{b}"),
    ("contains a brace", ".env.example", "{k}={a}{{{b}"),
    ("ends with a comma and a parenthesis", "notes.md", "{k}={a}{b},)"),
    ("python item assignment", "scripts/debug_login.py", "os.environ['{k}'] = '{a}{b}!'"),
    ("python item assignment, double quotes", "scripts/debug_login.py", 'os.environ["{k}"] = "{a}#{b}"'),
    ("login and a password with a hash on the next line", "notes.md", "login: 4{d}\npass: {a}#{b}"),
])
def test_scanner_reports_investor_passwords_with_special_characters(label, path, shape):
    """كلمات مرور MT5 تحمل محرفًا خاصًّا إلزاميًّا: # و$ و( و% و{ في أي موضع لا تجعل القيمة "قالبًا"."""
    text = shape.format(k=_pw_key(), a="Tr" + _rand(41, 4), b=_rand(42, 3, string.digits) + "Lp", d=_rand(43, 7, string.digits))
    found = scan.filter_findings(scan.scan_text(text, path))
    assert "mt5-credentials" in {f.rule for f in found}, label
    assert all("Tr" + _rand(41, 4) not in f.format() for f in found), label


def test_scanner_time_is_linear_in_line_length():
    """سطر طويل من الشرطات أو النقاط (جدول Markdown، مسار مصغَّر) لا يعلّق الـhook: القاعدة العامة بلا تراجع تربيعي."""
    for unit in ("-", ".", "_", "=", "token-", "a.b-", "{", "$(", "password=", "MT5_"):
        t0 = time.perf_counter(); scan.scan_text(unit * (40_000 // len(unit)), "table.md"); took = time.perf_counter() - t0
        assert took < 1.0, f"{unit!r}: {took:.2f}s"


def test_account_number_and_telegram_ids_are_reported_only_as_literal_digits():
    login = "4" + _rand(21, 7, string.digits)
    hit = lambda path, text: {f.rule for f in scan.filter_findings(scan.scan_text(text, path))}
    for key in ("MT5_LOGIN", "TELEGRAM_CHAT_ID", "TELEGRAM_USER_ID"):
        assert hit(".env.example", f"{key}={login}\n") == {"account-identifier"}, key
        assert hit("notes.yml", f'{key}: "-100{login}"\n') == {"account-identifier"}, key        # معرّف مجموعة سالب
        assert hit(".env.example", f"{key}=\n") == set() and hit(".env.example", f"{key}=123\n") == set(), key
    f = scan.scan_text(f"MT5_LOGIN={login}\n", ".env.example")[0]
    assert login not in f.format() and login[:4] not in f.format()                              # مقنّع كبقية القواعد


def test_real_local_values_from_dotenv_are_reported_without_showing_any_character(tmp_path):
    """أقوى من الأنماط: القيمة الحقيقية المحلية (من ‎.env‎ غير المرفوع) إن ظهرت في ملف يُفحص تُبلَّغ مهما كان شكلها أو سياقها."""
    pw = "Zq" + _rand(31, 7) + "#" + _rand(32, 2); login = "5" + _rand(33, 7, string.digits)
    (tmp_path / ".env").write_text(f"# محلي\nMT5_LOGIN={login}\n{_pw_key()}='{pw}'\nMT5_SERVER=Demo-Server\nTELEGRAM_CHAT_ID=42\n"
                                   f"TELEGRAM_BOT_TOKEN=\nMT5_TERMINAL_PATH=C:/Program Files/MT5/terminal64.exe\n", encoding="utf-8")
    assert scan.local_values(tmp_path, environ={}, use_keyring=False) == {login: "MT5_LOGIN", pw: _pw_key()}   # لا اسم الخادم ولا معرّف من رقمين
    env_only = scan.local_values(tmp_path / "missing", use_keyring=False,
                                 environ={_pw_key(): pw, "PATH": "/usr/bin:/bin", "SOME_OTHER_" + "TOKEN": "abcdefgh" + "1234", "MT5_SERVER": "Demo-Server"})
    assert env_only == {pw: _pw_key()}                                                           # من البيئة: مفاتيح المشروع فقط
    (tmp_path / "config").mkdir(); (tmp_path / "config" / "account.json").write_text(json.dumps({"balance": 137.42, "leverage": 400}), encoding="utf-8")
    with_cfg = scan.local_values(tmp_path, environ={}, use_keyring=False)
    assert with_cfg["137.42"] == "config/account.json:balance" and len(with_cfg) == 3            # رصيد مميّز يُقارن؛ الرافعة لا
    (tmp_path / "config" / "account.json").write_text(json.dumps({"balance": 1000.0}), encoding="utf-8")
    assert len(scan.local_values(tmp_path, environ={}, use_keyring=False)) == 2                   # رصيد مدوَّر يطابق نصوصًا كثيرة: لا يُقارن
    (tmp_path / "notes.md").write_text(f"سجل الجلسة: دخلت بـ {pw} على الحساب رقم {login}.\nرقم آخر 9{login}1 ليس رقم الحساب.\n", encoding="utf-8")
    local = scan.local_values(tmp_path, environ={}, use_keyring=False)
    res = scan.scan_paths(["notes.md"], tmp_path, local=local)
    assert sorted((f.line, f.rule) for f in res["findings"]) == [(1, "local-secret"), (1, "local-secret")]
    said = "\n".join(f.format() for f in res["findings"])
    assert pw not in said and pw[:3] not in said and login not in said and login[:3] not in said
    assert _pw_key() in said and "MT5_LOGIN" in said
    assert scan.scan_paths(["notes.md"], tmp_path, local={})["findings"] == []                   # بلا القيم المحلية: نص عادي لا نمط فيه
    lines = []
    assert scan.main([str(tmp_path / "notes.md")], out=lines.append, root=tmp_path) == 1                # المسار الكامل: ‎.env‎ في root يُقرأ آليًّا
    assert pw not in "\n".join(lines) and login not in "\n".join(lines) and "local-secret" in "\n".join(lines)
    assert not [k for k in scan.BASELINE if k.startswith(("local-secret:", "account-identifier:"))]   # لا استثناء لهاتين


def test_hash_contexts_checksum_files_and_data_uris_stay_quiet_but_a_bare_hex_id_is_still_reported():
    sha1 = hashlib.sha1(b"btcpro-canary-2").hexdigest(); sha256 = hashlib.sha256(b"btcpro-canary-3").hexdigest()
    b64 = base64.b64encode(random.Random(29).randbytes(60)).decode()
    quiet = lambda path, text: scan.filter_findings(scan.scan_text(text, path)) == []
    assert quiet("scripts/x.py", f"rev = '{sha1}'\n") and quiet("docs/X.md", f"sha: {sha1}\n") and quiet("docs/X.md", f"revision {sha1}\n")
    assert quiet("dist/SHA256SUMS", f"{sha256}  btcpro.zip\n") and quiet("dist/btcpro.zip.sha256", f"{sha256}\n")
    assert quiet("web/a.html", f'<img src="data:image/png;base64,{b64}">\n')
    assert not quiet("notes.txt", f"{sha1}\n") and not quiet("notes.txt", f"{sha256}  btcpro.zip\n")    # بلا سياق: يُبلَّغ عمدًا
    assert not quiet("web/a.html", f'<p data-k="{b64}">\n') and not quiet("dist/SHA256SUMS", f"k = {b64}\n")


def test_scanner_reads_utf16_files_and_skips_real_binaries(tmp_path):
    _, text, secret = _canaries()["telegram-bot-token"][0]
    for enc in ("utf-16", "utf-16-le", "utf-8-sig"):                              # Notepad على Windows قد يحفظ بأي منها
        found, status = scan.scan_bytes(text.encode(enc), "notes.txt")
        assert status == "scanned" and {f.rule for f in found} == {"telegram-bot-token"}, enc
    assert scan.scan_bytes(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + bytes(range(256)) * 4, "a.png") == ([], "binary")
    assert scan.decode(b"") == ""


def test_cli_exit_codes_and_masked_output(tmp_path):
    _, text, secret = _canaries()["telegram-bot-token"][0]
    bad = tmp_path / "leak.txt"; bad.write_text(text, encoding="utf-8")
    good = tmp_path / "ok.txt"; good.write_text("لا شيء هنا\nTELEGRAM_BOT_TOKEN=\n", encoding="utf-8")
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "scripts" / "secret_scan.py"), *a], capture_output=True, timeout=120,
                                    cwd=str(tmp_path), env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    r = run(str(bad), str(good))
    out = (r.stdout + r.stderr).decode("utf-8", "replace")
    assert r.returncode == 1 and "leak.txt:1: [telegram-bot-token]" in out and "ok.txt" not in out
    assert secret not in out and secret.split(":")[1][:6] not in out               # السر لا يُطبع، ولا جزء معتبر منه
    r = run(str(good))
    assert r.returncode == 0 and "سليم" in r.stdout.decode("utf-8", "replace")
    assert run(str(tmp_path / "missing.txt")).returncode == 1                       # ملف لا يُقرأ = لم يُفحص = ليس سليمًا
    assert run("--staged", "--all").returncode == 2


def test_gitignore_fallback_walker_matches_git():
    """بلا git (نسخة ZIP) يمشي الفاحص على المجلد ويحترم ‎.gitignore‎ بقراءة مبسطة؛ يجب أن يتجاهل الملفات المحلية الحساسة."""
    rules = scan.load_ignore(ROOT)
    ignored = [".env", ".env.local", "prod.env", "config/account.json", "config/account.tmp.bak", "data/ledger.db", "data/ledger.db-wal",
               "data/market/spot/klines/BTCUSDT-5m-2024-01.parquet", "data/exness_spec.json", "data/exness_share.json",
               "data/exness_verify.log", "data/price_diff.csv", "data/outbox.jsonl", "data/telegram_state.json", "data/runner_state.json",
               "data/runner_lock.log", "data/state.json", "dashboard/index.html", "secrets/token.txt", "private/a.md", "id.pem", "x/y.key",
               "screenshots/s.png", "btcpro/__pycache__/x.pyc", "a/b/c.parquet", "docs/PRIVACY_AUDIT.md", ".git/config"]
    kept = [".env.example", "config/account.example.json", "data/.gitkeep", "requirements.txt", "requirements-research.txt", "NOTICE.md",
            "docs/QUICKSTART_AR.md", "scripts/secret_scan.py", "tests/test_repo_guards.py", "tests/fixtures/btcusdt_5m_real_ohlc_72bars.csv",
            "research/trials.jsonl", "research/forensics/results/parity.json", "dashboard/build.py", "docs/img/dashboard_iphone.png"]
    assert [p for p in ignored if not scan.is_ignored(p, rules)] == []
    assert [p for p in kept if scan.is_ignored(p, rules)] == []
    walked = set(scan.walk_unignored(ROOT))
    assert not [p for p in walked if p.startswith(("data/market/", ".git/")) or p in (".env", "config/account.json") or p.endswith((".db", ".parquet"))]
    if HAS_GIT:
        assert walked == set(_all_files()), sorted(walked ^ set(_all_files()))[:10]


# ---------------------------------------------------------------- الـhook المحلي (في مستودع مؤقت، لا في هذه النسخة)
def _isolate_git(monkeypatch, home: Path) -> None:
    """لا متغير GIT_* موروث (لو شُغّلت الاختبارات من داخل hook) ولا إعداد عام (توقيع، hooksPath)."""
    for k in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(k, raising=False)
    for k, v in {"GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "guard", "GIT_COMMITTER_NAME": "guard",
                 "GIT_AUTHOR_EMAIL": "guard@example.invalid", "GIT_COMMITTER_EMAIL": "guard@example.invalid", "HOME": str(home),
                 "GIT_TERMINAL_PROMPT": "0", "PYTHONIOENCODING": "utf-8"}.items():
        monkeypatch.setenv(k, v)


def _tmp_repo(tmp_path: Path, monkeypatch) -> Path:
    repo = tmp_path / "repo"; repo.mkdir()
    _isolate_git(monkeypatch, tmp_path)
    r = subprocess.run(["git", "init", "-q", str(repo)], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=str(repo), capture_output=True, text=True, timeout=60).stdout.strip()
    if Path(top).resolve() != repo.resolve():                    # حماية: لا أمر كتابة خارج المستودع المؤقت
        pytest.skip("تعذر عزل مستودع مؤقت")
    return repo


def _g(repo: Path, *args):
    return subprocess.run(["git", "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false", *args], cwd=str(repo), capture_output=True,
                          timeout=120, encoding="utf-8", errors="replace")


@needs_git
def test_installer_dry_run_writes_nothing_and_refuses_foreign_hooks(tmp_path, monkeypatch):
    repo = _tmp_repo(tmp_path, monkeypatch); hdir = repo / ".git" / "hooks"
    before = sorted(p.name for p in hdir.iterdir()) if hdir.exists() else []
    lines = []
    assert hooks.install(repo, dry_run=True, out=lines.append) == 0
    assert (sorted(p.name for p in hdir.iterdir()) if hdir.exists() else []) == before          # لم يُكتب شيء
    text = "\n".join(lines)
    assert "dry-run" in text and "pre-commit" in text and hooks.MARKER in text and "--staged" in text
    hdir.mkdir(parents=True, exist_ok=True)
    (hdir / "pre-commit").write_text("#!/bin/sh\necho mine\n", encoding="utf-8")                 # hook لصاحب المستودع
    assert hooks.install(repo, out=lines.append) == 2
    assert (hdir / "pre-commit").read_text(encoding="utf-8") == "#!/bin/sh\necho mine\n" and not (hdir / hooks.SCANNER_COPY).exists()
    assert hooks.uninstall(repo, out=lines.append) == 2 and (hdir / "pre-commit").exists()      # لا يحذف ما لم يكتبه
    assert hooks.install(repo, force=True, out=lines.append) == 0
    assert (hdir / "pre-commit.bak").read_text(encoding="utf-8") == "#!/bin/sh\necho mine\n"
    assert hooks.MARKER in (hdir / "pre-commit").read_text(encoding="utf-8")
    assert b"\r\n" not in (hdir / "pre-commit").read_bytes()
    assert hooks.install(tmp_path / "not-a-repo-dir-that-does-not-exist", out=lines.append) == 2


@needs_git
def test_installed_hook_blocks_a_commit_with_a_canary_and_allows_a_clean_one(tmp_path, monkeypatch):
    repo = _tmp_repo(tmp_path, monkeypatch)
    _, text, secret = _canaries()["telegram-bot-token"][0]
    out = []
    assert hooks.install(repo, out=out.append) == 0
    hook = repo / ".git" / "hooks" / "pre-commit"
    assert hook.exists() and (repo / ".git" / "hooks" / hooks.SCANNER_COPY).exists()
    assert _g(repo, "ls-files").stdout.strip() == ""                               # الـhook داخل ‎.git‎: ليس ملفًا متتبَّعًا
    # 1) سر مجهَّز للـcommit => مرفوض، ولا يُطبع
    (repo / "notes.txt").write_text(text, encoding="utf-8")
    assert _g(repo, "add", "notes.txt").returncode == 0
    r = _g(repo, "commit", "-q", "-m", "leak")
    assert r.returncode != 0 and "telegram-bot-token" in (r.stdout + r.stderr), (r.returncode, r.stderr[-400:])
    assert secret not in (r.stdout + r.stderr)
    assert _g(repo, "rev-parse", "--verify", "-q", "HEAD").returncode != 0         # لم يُنشأ أي commit
    # 2) الملف نُظّف على القرص لكن النسخة المجهّزة ما زالت تحمل السر => مرفوض أيضًا (يُفحص المجهَّز لا القرص)
    (repo / "notes.txt").write_text("نص سليم\n", encoding="utf-8")
    assert _g(repo, "commit", "-q", "-m", "still staged").returncode != 0
    # 3) بعد تجهيز النسخة النظيفة => مقبول
    assert _g(repo, "add", "notes.txt").returncode == 0
    r = _g(repo, "commit", "-q", "-m", "clean")
    assert r.returncode == 0, r.stderr[-400:]
    assert _g(repo, "rev-parse", "--verify", "-q", "HEAD").returncode == 0
    # 4) بعد الإزالة لا hook
    assert hooks.uninstall(repo, out=out.append) == 0 and not hook.exists()


@needs_git
def test_staged_mode_reads_the_index_not_the_working_tree(tmp_path, monkeypatch):
    repo = _tmp_repo(tmp_path, monkeypatch)
    _, text, secret = _canaries()["mt5-credentials"][0]
    (repo / "a.env.txt").write_text(text, encoding="utf-8"); (repo / "b.txt").write_text("سليم\n", encoding="utf-8")
    assert _g(repo, "add", "a.env.txt", "b.txt").returncode == 0
    (repo / "a.env.txt").write_text("نُظّف على القرص فقط\n", encoding="utf-8")
    assert scan.list_staged(repo) == ["a.env.txt", "b.txt"]
    res = scan.scan_paths(scan.list_staged(repo), repo, staged=True)
    assert {(f.path, f.rule) for f in res["findings"]} == {("a.env.txt", "mt5-credentials"), ("a.env.txt", "account-identifier")}
    assert res["scanned"] == 2
    lines = []
    assert scan.main(["--staged"], out=lines.append, root=repo) == 1 and secret not in "\n".join(lines)
    assert scan.scan_paths(["a.env.txt", "b.txt"], repo)["findings"] == []          # القرص نظيف، والمجهَّز لا


def test_hook_lives_in_dot_git_and_installer_is_a_tracked_candidate():
    assert "scripts/install_hooks.py" in _all_files() and "scripts/secret_scan.py" in _all_files()
    text = hooks.hook_text(sys.executable)
    assert text.startswith("#!/bin/sh\n") and hooks.MARKER in text and "secret_scan.py" in text and "--staged" in text
    assert "exit 1" in text.strip().splitlines()[-1]                               # بلا Python: يُرفض الـcommit احتياطًا
    if HAS_GIT:
        hdir = hooks.hooks_dir(ROOT)
        assert ".git" in hdir.parts and not [p for p in _all_files() if p.startswith(".git/")]


# =====================================================================================================================
# (د) ‎.gitignore‎ والملفات المحلية
# =====================================================================================================================
REQUIRED_IGNORE = (".env", "config/account.json", "data/*.db", "data/market/")
LOCAL_ONLY_PATHS = (".env", ".env.local", "config/account.json", "config/account.tmp.bak", "data/ledger.db", "data/ledger.db-journal",
                    "data/market/spot/klines/BTCUSDT-5m-2024-01.parquet", "data/market/manifest.json",
                    "data/exness_spec.json", "data/exness_share.json", "data/exness_verify.log", "data/price_diff.csv",
                    "data/outbox.jsonl", "data/telegram_state.json", "data/runner_state.json", "data/runner_state.tmp.json",
                    "data/runner_lock.log", "data/state.json", "data/reports_state.json", "dashboard/index.html",
                    "secrets/anything.txt", "private/notes.md", "screenshots/ticket.png", "mykey.pem", "id.key", ".btcpro-abc123.env")
PUBLISHABLE_PATHS = (".env.example", "config/account.example.json", "data/.gitkeep", "requirements.txt", "requirements-research.txt",
                     "NOTICE.md", "docs/QUICKSTART_AR.md", "scripts/secret_scan.py", "scripts/install_hooks.py", "tests/test_repo_guards.py")


def test_gitignore_lists_the_four_required_patterns():
    lines = [ln.strip() for ln in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    active = [ln for ln in lines if ln and not ln.startswith("#")]
    for pat in REQUIRED_IGNORE:
        assert pat in active, f"‎.gitignore‎ ينقصه: {pat}"
    assert not [ln for ln in active if ln.startswith("!") and ln != "!.env.example"]            # لا استثناء يعيد ملفًا حساسًا


@needs_git
def test_git_really_ignores_every_local_only_file():
    def state(paths):
        r = subprocess.run(["git", "check-ignore", "--no-index", "-v", "-n", "--stdin"], cwd=str(ROOT), input="\n".join(paths) + "\n",
                           capture_output=True, encoding="utf-8", errors="replace", timeout=60)
        assert r.returncode in (0, 1), r.stderr
        out = {}
        for line in r.stdout.splitlines():
            src, _, path = line.partition("\t")
            pattern = src.split(":", 2)[2] if src.count(":") >= 2 else ""
            out[path] = bool(pattern) and not pattern.startswith("!")
        return out
    st = state(list(LOCAL_ONLY_PATHS) + list(PUBLISHABLE_PATHS))
    assert [p for p in LOCAL_ONLY_PATHS if not st.get(p)] == []
    assert [p for p in PUBLISHABLE_PATHS if st.get(p)] == []


@needs_git
def test_no_local_or_secret_file_is_tracked():
    tracked = scan.list_tracked(ROOT)
    rules = scan.load_ignore(ROOT)
    assert [p for p in tracked if scan.is_ignored(p, rules)] == []                   # لا ملف متتبَّع يطابق ‎.gitignore‎
    assert [p for p in tracked if p.startswith("data/") and p != "data/.gitkeep"] == []
    assert [p for p in tracked if p.rsplit("/", 1)[-1].startswith(".env") and p != ".env.example"] == []
    assert [p for p in tracked if p.endswith((".db", ".sqlite", ".parquet", ".zip", ".pem", ".key", ".pyc", ".p12", ".pfx"))] == []
    assert "config/account.json" not in tracked and ".env.example" in tracked and "config/account.example.json" in tracked


def test_env_example_has_names_only_and_example_config_is_marked_as_example():
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            key, sep, value = s.partition("=")
            assert sep == "=" and value.strip() == "" and re.fullmatch(r"[A-Z0-9_]+", key), key
    ex = json.loads((ROOT / "config" / "account.example.json").read_text(encoding="utf-8"))
    assert ex["verified"] is False and "مثالية" in ex["_note"] and ex["balance"] == 100.0 and ex["paper_balance"] == 1000.0


def _real_balance_hits() -> list:
    """مواضع (ملف:سطر) تظهر فيها قيمة الرصيد الحقيقي من config/account.json المحلي في ملف قابل للرفع. القيمة نفسها لا تغادر
    هذه الدالة: لا تُطبع ولا تُعاد. تُفحص فقط حين تكون القيمة بكسور (سنتات)، فالأعداد الصحيحة تتطابق صدفةً مع أمثلة الوثائق."""
    path = ROOT / "config" / "account.json"
    try:
        bal = float(json.loads(path.read_text(encoding="utf-8")).get("balance"))
    except (OSError, ValueError, TypeError):
        return []
    if not (bal > 0) or abs(bal * 100 - round(bal * 100)) > 1e-6 or round(bal * 100) % 100 == 0:
        return []
    forms = {f"{bal:.2f}", f"{bal:,.2f}", repr(bal), f"{bal:g}"}
    rx = re.compile(r"(?<![\d.,])(?:" + "|".join(re.escape(f) for f in sorted(forms)) + r")(?![\d]|[.,]\d)")
    hits = []
    for rel in _all_files():
        if rel.startswith(("research/", "tests/fixtures/")) or rel.endswith((".csv", ".jsonl")):
            continue                                              # جداول أرقام بحثية: تطابق الصدفة فيها بلا معنى
        text = scan.decode((ROOT / rel).read_bytes())
        if text is None:
            continue
        hits += [f"{rel}:{i}" for i, line in enumerate(text.splitlines(), 1) if rx.search(line)]
    return hits


def test_real_account_balance_does_not_appear_in_any_publishable_file():
    hits = _real_balance_hits()
    assert hits == [], "قيمة من config/account.json المحلي ظهرت في ملف قابل للرفع (المواضع أعلاه؛ القيمة لا تُطبع)"


# =====================================================================================================================
# ملفات المتطلبات والوثائق التي يتبعها المستخدم
# =====================================================================================================================
RUNTIME_REQS = {"pandas", "numpy", "requests", "matplotlib", "pyarrow", "pytest"}
RESEARCH_REQS = {"scipy", "scikit-learn", "lightgbm", "statsmodels"}


def _requirements(name: str) -> dict:
    out = {}
    for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
        s = line.split("#", 1)[0].strip()
        if not s or s.startswith("-"):
            continue
        m = re.fullmatch(r"([A-Za-z0-9_.-]+)\s*>=\s*([0-9][0-9A-Za-z.]*)", s)
        assert m, f"{name}: سطر بلا حد أدنى بصيغة name>=version: {s!r}"
        out[m.group(1).lower()] = m.group(2)
    return out


def _vtuple(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def test_requirements_are_runtime_only_with_tested_minimums():
    run, res = _requirements("requirements.txt"), _requirements("requirements-research.txt")
    assert set(run) == RUNTIME_REQS and set(res) == RESEARCH_REQS and not (set(run) & set(res))
    for name, minimum in {**run, **res}.items():
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        assert _vtuple(installed) >= _vtuple(minimum), f"{name}: المثبت {installed} أقدم من الحد الأدنى {minimum}"
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for optional in ("keyring", "MetaTrader5"):                    # اختياريتان: تعليق فقط، لا تبعية إلزامية
        assert optional in text and optional.lower() not in run
    assert "MIT" in text and "Windows" in text
    research_text = (ROOT / "requirements-research.txt").read_text(encoding="utf-8")
    assert research_text.count("BSD") >= 3 and "MIT" in research_text


def _script_flags(script: str) -> set:
    flags = set()
    for n in ast.walk(_tree(script)):
        if isinstance(n, ast.Call) and _call_name(n.func) == "add_argument":
            names = [a.value for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("-")]
            flags.update(names)
            if any(isinstance(k.value, ast.Attribute) and k.value.attr == "BooleanOptionalAction" for k in n.keywords):
                flags.update("--no-" + f[2:] for f in names if f.startswith("--"))
    return flags


USER_GUIDES = ("docs/QUICKSTART_AR.md", "docs/SETUP_AR.md", "docs/TELEGRAM_AR.md", "docs/EXNESS_VERIFY_AR.md", "docs/PAPER_TRADING_AR.md",
               "docs/EXNESS_ACCOUNT.md")


def test_every_command_in_the_user_guides_exists_with_real_flags():
    seen = 0
    for doc in USER_GUIDES:
        text = (ROOT / doc).read_text(encoding="utf-8")
        for m in re.finditer(r"python (scripts/[A-Za-z0-9_]+\.py)((?:[ \t]+[^\s`|#←)]+)*)", text):
            script, rest = m.group(1), m.group(2)
            assert (ROOT / script).is_file(), f"{doc}: سكربت غير موجود {script}"
            known = _script_flags(script)
            for flag in re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", rest):
                assert flag in known, f"{doc}: الخيار {flag} غير موجود في {script}"
            seen += 1
        for flag in re.findall(r"`(--[a-z][a-z0-9-]*)", text):                   # خيارات مذكورة منفردة: يجب أن توجد في سكربت ما
            assert any(flag in _script_flags(s) for s in ("scripts/run.py", "scripts/exness_verify.py", "scripts/telegram_setup.py",
                                                         "scripts/check_connections.py", "scripts/secret_scan.py",
                                                         "scripts/install_hooks.py")), f"{doc}: {flag}"
    assert seen >= 25, seen


def test_user_guides_point_to_the_quickstart_and_drop_the_old_flows():
    quick = (ROOT / "docs" / "QUICKSTART_AR.md").read_text(encoding="utf-8")
    for must in ("pip install -r requirements.txt", "python scripts/telegram_setup.py", "python scripts/exness_verify.py",
                 "python scripts/run.py", "dashboard/index.html", "data/exness_share.json", "Ctrl+C", "@BotFather", "/start"):
        assert must in quick, must
    for doc in USER_GUIDES[1:5]:
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert "QUICKSTART_AR.md" in text, doc
        assert "--source mt5 --once" not in text, doc                              # المسار القديم: التحقق الآن بـexness_verify.py
        assert "@userinfobot" not in text and "TELEGRAM_BOT_TOKEN=" not in text, doc   # الطريقة اليدوية القديمة للرمز
        assert "خيط ثانٍ" not in text, doc                                         # الخلل المُصلَح: المشغّل بخيط واحد
    for doc in USER_GUIDES:
        text = (ROOT / doc).read_text(encoding="utf-8")
        assert "ضع الرمز في" not in text, doc                                       # الرمز يُدخل عبر السؤال المخفي فقط


def test_notice_states_data_terms_and_no_code_licence_yet():
    text = (ROOT / "NOTICE.md").read_text(encoding="utf-8")
    for must in ("Binance Vision Dataset Terms", "1.0", "CC BY-NC-SA 4.0", "TradingView", "data.binance.vision", "MetaTrader5",
                 "pandas", "numpy", "requests", "matplotlib", "pyarrow", "pytest", "scipy", "scikit-learn", "lightgbm", "statsmodels", "keyring"):
        assert must in text, must
    assert "لم يختر" in text and "has not chosen a licence" in text
    assert not (ROOT / "LICENSE").exists() and not (ROOT / "LICENSE.md").exists()   # إن أُضيف ترخيص وجب تحديث NOTICE.md وهذا الاختبار
