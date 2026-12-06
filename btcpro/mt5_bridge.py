"""جسر MetaTrader 5 للقراءة فقط (Windows / VPS Windows). يستخدم كلمة مرور المستثمر (Investor) حصرًا.

أي دالة تداول تُحجب برمجيًا: ReadOnlyMT5 لا يسمح إلا بقائمة بيضاء من دوال القراءة والحساب.
القائمة تضم دوال قراءة (معلومات الرمز/الحساب/الشموع/التيك) ودالتي حساب خالص (هامش وربح افتراضيان لا يُرسلان شيئًا).
كل ما عداها محجوب: إرسال الأوامر وفحصها، قراءة أو تعديل المراكز والأوامر، السجل التاريخي للصفقات، وتبديل الحساب.

ملاحظات صدق:
- لم يُجرَّب هذا الملف على طرفية حقيقية (لا Windows ولا حساب هنا). اختُبر بمحاكٍ فقط (tests/).
- وقت التيك والشموع في MT5 هو "وقت الخادم" لا UTC بالضرورة. calibrate_clock() يقدّر الفرق من تيك حي؛
  إلى أن يُقاس على حسابك يبقى الفرق الافتراضي صفرًا وموسومًا "غير متحقق".
- العمولة غير متاحة من symbol_info؛ تُقرأ من مواصفات العقد في Exness (انظر docs/EXNESS_VERIFY_AR.md).
"""
from __future__ import annotations
import json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from .config import Account, load_account, save_account, CONFIG_PATH

ALLOWED = {"initialize", "shutdown", "symbol_info", "symbol_info_tick", "symbol_select", "copy_rates_from_pos",
           "account_info", "last_error", "terminal_info", "version",
           # قراءة قائمة الرموز + حاسبتان خالصتان (لا تتصلان بخادم التداول ولا تنشئان أمرًا)
           "symbols_get", "symbols_total", "order_calc_margin", "order_calc_profit"}
# ثوابت رقمية فقط (ليست دوال) يُسمح بقراءتها لتفسير القيم
CONST_PREFIXES = ("TIMEFRAME_", "ACCOUNT_TRADE_MODE_", "ACCOUNT_MARGIN_MODE_", "ACCOUNT_STOPOUT_MODE_",
                  "SYMBOL_TRADE_MODE_", "SYMBOL_SWAP_MODE_", "ORDER_TYPE_BUY", "ORDER_TYPE_SELL")
TF_NAMES = {"1m": "TIMEFRAME_M1", "5m": "TIMEFRAME_M5", "15m": "TIMEFRAME_M15", "30m": "TIMEFRAME_M30",
            "1h": "TIMEFRAME_H1", "4h": "TIMEFRAME_H4", "1D": "TIMEFRAME_D1"}

# قيم تعدادات MQL5 (احتياط إن لم تُقرأ من المكتبة). تُطبع القيمة الرقمية الخام دائمًا بجانب الاسم.
_ENUMS = {
    "ACCOUNT_TRADE_MODE_": {"DEMO": 0, "CONTEST": 1, "REAL": 2},
    "ACCOUNT_MARGIN_MODE_": {"RETAIL_NETTING": 0, "EXCHANGE": 1, "RETAIL_HEDGING": 2},
    "ACCOUNT_STOPOUT_MODE_": {"PERCENT": 0, "MONEY": 1},
    "SYMBOL_TRADE_MODE_": {"DISABLED": 0, "LONGONLY": 1, "SHORTONLY": 2, "CLOSEONLY": 3, "FULL": 4},
    "SYMBOL_SWAP_MODE_": {"DISABLED": 0, "POINTS": 1, "CURRENCY_SYMBOL": 2, "CURRENCY_MARGIN": 3, "CURRENCY_DEPOSIT": 4,
                          "INTEREST_CURRENT": 5, "INTEREST_OPEN": 6, "REOPEN_CURRENT": 7, "REOPEN_BID": 8},
}
CCY_TO_USD = {"USD": 1.0, "USC": 0.01}            # عملات الحساب المدعومة في حسابات المخاطر (USC = سنت أمريكي)


class ReadOnlyMT5:
    """غلاف يحجب كل ما ليس في القائمة البيضاء. وحدة MT5 الأصلية محفوظة داخل إغلاق (closure) لا كخاصية ظاهرة.
    الدالة المسموحة تُعاد داخل دالة رقيقة لا كدالة الوحدة المرتبطة نفسها، فلا تحمل خاصية تعيد الوحدة الخام مباشرة.
    هذا يمنع الخطأ البرمجي لا من يعدّل الكود: الحماية الحقيقية هي كلمة مرور المستثمر."""
    __slots__ = ("_get",)

    def __init__(self, mt5):
        def _get(name: str):
            if name.startswith("__") and name.endswith("__"):      # بروتوكولات بايثون (hasattr/copy/pickle): غير موجودة، لا تُمرَّر
                raise AttributeError(name)
            if name.startswith(CONST_PREFIXES):
                v = getattr(mt5, name)
                if isinstance(v, int) and not isinstance(v, bool):
                    return v
                raise PermissionError(f"محظور: '{name}' ليس ثابتًا رقميًا (الجسر للقراءة فقط)")
            if name not in ALLOWED:
                raise PermissionError(f"محظور: الدالة '{name}' غير مسموحة (الجسر للقراءة فقط)")
            fn = getattr(mt5, name)                                # AttributeError إن لم تكن في الوحدة، كما كان
            if not callable(fn):
                return fn

            def call(*args, **kwargs):
                return fn(*args, **kwargs)
            call.__name__ = call.__qualname__ = name
            return call
        object.__setattr__(self, "_get", _get)

    def __getattr__(self, name):
        return object.__getattribute__(self, "_get")(name)

    def __setattr__(self, name, value):
        raise PermissionError("محظور: الغلاف غير قابل للتعديل")


def session_is_readonly(trade_allowed) -> bool | None:
    """نوع الجلسة من account_info().trade_allowed، بفشل مغلق:
    True  = قيمة صريحة تعني "لا تداول" (False أو 0): جلسة مستثمر.
    False = أي قيمة تعني السماح بالتداول (True، 1، numpy.bool_(True)، ...): الدخول تم بكلمة المرور الرئيسية.
    None  = الطرفية لم تُرجع القيمة أو أرجعت نوعًا غير مفهوم: النوع غير معروف، ولا يُعامل كقراءة فقط."""
    if isinstance(trade_allowed, (bool, int, np.bool_, np.integer)):
        return not bool(trade_allowed)
    return None


def mask_login(login) -> str:
    """رقم الحساب مخفيًا إلا آخر رقمين."""
    s = "".join(ch for ch in str(login if login is not None else "") if ch.isdigit())
    return ("*" * max(len(s) - 2, 2)) + s[-2:] if len(s) > 2 else "**"


def _server_ts(secs: float, offset_s: float) -> pd.Timestamp:
    """وقت الخادم (ثوانٍ) => طابع UTC بدقة الميلي ثانية (دقة MT5 نفسها)."""
    return pd.Timestamp(int(round((secs - offset_s) * 1000)), unit="ms", tz="UTC")


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and abs(f) != float("inf") else None


class MT5Bridge:
    def __init__(self, mt5_module=None, symbol: str | None = None, clock=time.time):
        if mt5_module is None:
            import MetaTrader5 as mt5_module  # noqa
        self.m = ReadOnlyMT5(mt5_module); self.symbol = symbol or "BTCUSD"; self.clock = clock
        self.attached = False                    # True: التصق بطرفية مفتوحة دون تمرير بيانات دخول
        self.readonly_session: bool | None = None  # True: جلسة مستثمر (لا تداول). None: غير معروف
        self.utc_offset_s = 0.0; self.clock_verified = False
        try:
            self.utc_offset_s = float(os.getenv("MT5_SERVER_UTC_OFFSET_HOURS", "0") or 0) * 3600.0
        except ValueError:
            pass

    # ---------- أدوات
    def _err(self):
        try:
            return self.m.last_error()
        except Exception:
            return "?"

    def _const(self, prefix: str, suffix: str) -> int:
        try:
            return getattr(self.m, prefix + suffix)
        except (AttributeError, PermissionError):
            return _ENUMS[prefix][suffix]

    def enum_name(self, prefix: str, value) -> str:
        for suffix in _ENUMS[prefix]:
            if value is not None and self._const(prefix, suffix) == value:
                return suffix.lower()
        return "unknown"

    def _order_type_buy(self) -> int:
        """قيمة ORDER_TYPE_BUY: معامل "نوع العملية" للحاسبتين فقط (لا أمر يُنشأ)."""
        try:
            return getattr(self.m, "ORDER_TYPE_BUY")
        except (AttributeError, PermissionError):
            return 0

    def _calc(self, fn: str, *args):
        """حاسبة خالصة (هامش/ربح افتراضي). None إن لم تتوفر أو فشلت."""
        try:
            return _num(getattr(self.m, fn)(*args))
        except Exception:
            return None

    # ---------- الاتصال
    def connect(self, attach: bool = False, require_readonly: bool = True) -> None:
        """بيانات الدخول من البيئة (MT5_LOGIN, MT5_INVESTOR_PASSWORD, MT5_SERVER)، أو attach=True للالتصاق بطرفية
        مفتوحة سجّلتَ فيها الدخول يدويًا بكلمة مرور المستثمر (فلا تُكتب كلمة المرور في أي ملف).
        require_readonly (الافتراضي True): لا يقبل إلا جلسة مؤكدة للقراءة فقط (trade_allowed = False صريحة).
        جلسة تسمح بالتداول (كلمة المرور الرئيسية) أو جلسة لا يُعرف نوعها تُرفض وتُغلق. لا متغير بيئة ولا سطر في
        ‎.env‎ يعطّل هذا الرفض. require_readonly=False لسكربتَي التشخيص فقط (exness_verify وcheck_connections):
        يعرضان نوع الجلسة ولا يكتبان إعدادًا من جلسة غير مؤكدة."""
        login, pw, server = os.getenv("MT5_LOGIN"), os.getenv("MT5_INVESTOR_PASSWORD"), os.getenv("MT5_SERVER")
        if login and pw and server:
            try:
                kw = {"login": int(login), "password": pw, "server": server}
            except ValueError:
                raise RuntimeError("MT5_LOGIN يجب أن يكون رقم الحساب (أرقام فقط)") from None
            self.attached = False
        elif attach:
            kw = {}; self.attached = True
        else:
            raise RuntimeError("اضبط MT5_LOGIN وMT5_INVESTOR_PASSWORD وMT5_SERVER في متغيرات البيئة (كلمة مرور المستثمر فقط)")
        path = os.getenv("MT5_TERMINAL_PATH")
        ok = self.m.initialize(path, **kw) if path else self.m.initialize(**kw)
        if not ok:
            raise RuntimeError(f"فشل الاتصال: {self._err()}")
        acc = self.m.account_info()
        if acc is None:
            raise RuntimeError("الطرفية تعمل لكن لا حساب مسجّل الدخول فيها. افتح MetaTrader 5 وسجّل الدخول بكلمة مرور المستثمر.")
        self.readonly_session = session_is_readonly(getattr(acc, "trade_allowed", None))
        if require_readonly and self.readonly_session is not True:
            try:
                self.m.shutdown()
            except Exception:
                pass
            if self.readonly_session is False:
                raise RuntimeError("الجلسة الحالية تسمح بالتداول: الدخول تم بكلمة المرور الرئيسية لا بكلمة مرور المستثمر. "
                                   "سجّل الدخول في MetaTrader 5 بكلمة مرور المستثمر (قراءة فقط) ثم أعد المحاولة.")
            raise RuntimeError("تعذر التأكد من أن الجلسة للقراءة فقط: الطرفية لم تُرجع نوع الجلسة (trade_allowed). "
                               "البرنامج لا يعمل إلا على جلسة مؤكدة بكلمة مرور المستثمر. أعد تسجيل الدخول في MetaTrader 5 "
                               "بكلمة مرور المستثمر ثم أعد المحاولة، أو شغّل python scripts/exness_verify.py للتشخيص.")
        self.m.symbol_select(self.symbol, True)

    def calibrate_clock(self, samples: int = 4, pause: float = 0.5, sleep=time.sleep) -> dict:
        """يقدّر فرق "وقت الخادم" عن UTC من أحدث تيك مقابل ساعة الجهاز، مقرَّبًا إلى نصف ساعة.
        يُعتمد التقدير فقط إذا وصل تيك جديد أثناء العيّنات (السوق حي) وكان العمر بعد التصحيح معقولًا."""
        seen, best = set(), None
        for i in range(max(int(samples), 1)):
            t = self.m.symbol_info_tick(self.symbol); now = self.clock()
            if t is not None:
                msc = getattr(t, "time_msc", None)
                secs = msc / 1000.0 if msc else float(getattr(t, "time", 0) or 0)
                if secs > 0:
                    seen.add(secs); raw = now - secs
                    best = raw if best is None or raw < best else best
            if i < samples - 1:
                sleep(pause)
        if best is None:
            return {"verified": False, "live": False, "offset_s": self.utc_offset_s, "tick_age_s": None,
                    "note": "لا تيك للرمز: تعذر قياس فرق توقيت الخادم"}
        offset = round(-best / 1800.0) * 1800.0
        age = best + offset; live = len(seen) > 1
        verified = live and -5.0 <= age <= 120.0
        if verified:
            self.utc_offset_s, self.clock_verified = offset, True
        return {"verified": verified, "live": live, "offset_s": offset, "offset_hours": offset / 3600.0,
                "tick_age_s": round(age, 3), "ticks_seen": len(seen),
                "note": "" if verified else ("لم يصل تيك جديد أثناء القياس: التقدير غير مؤكد" if not live
                                             else "عمر التيك بعد التصحيح غير معقول: تحقق من ساعة الجهاز")}

    # ---------- قراءة السوق
    def tick(self) -> dict:
        t = self.m.symbol_info_tick(self.symbol)
        if t is None:
            raise RuntimeError(f"لا تيك للرمز {self.symbol}: {self._err()}")
        msc = getattr(t, "time_msc", None)
        secs = msc / 1000.0 if msc else float(t.time)
        return {"bid": t.bid, "ask": t.ask, "time": _server_ts(secs, self.utc_offset_s),
                "spread": t.ask - t.bid, "symbol": self.symbol}

    def rates(self, tf: str, n: int = 500) -> pd.DataFrame:
        r = self.m.copy_rates_from_pos(self.symbol, getattr(self.m, TF_NAMES[tf]), 0, n)
        if r is None or len(r) == 0:
            raise RuntimeError(f"لا شموع {tf} للرمز {self.symbol}: {self._err()}")
        d = pd.DataFrame(r); d.index = pd.to_datetime(d["time"] - self.utc_offset_s, unit="s", utc=True)
        d["volume"] = d.get("tick_volume", d.get("real_volume", 0))
        return d[["open", "high", "low", "close", "volume"]].astype(float)

    # ---------- الحساب والطرفية
    def account_summary(self) -> dict:
        """بلا اسم صاحب الحساب، ورقم الحساب مخفي إلا آخر رقمين. الرصيد يبقى محليًا (لا يدخل قسم المشاركة)."""
        a = self.m.account_info()
        if a is None:
            raise RuntimeError(f"تعذر قراءة الحساب: {self._err()}")
        g = lambda k: getattr(a, k, None)
        return {"login_masked": mask_login(g("login")), "company": g("company"), "server": g("server"),
                "trade_mode": g("trade_mode"), "trade_mode_name": self.enum_name("ACCOUNT_TRADE_MODE_", g("trade_mode")),
                "margin_mode": g("margin_mode"), "margin_mode_name": self.enum_name("ACCOUNT_MARGIN_MODE_", g("margin_mode")),
                "currency": g("currency"), "leverage": g("leverage"), "balance": g("balance"), "equity": g("equity"),
                "credit": g("credit"), "margin": g("margin"), "margin_free": g("margin_free"), "margin_level": g("margin_level"),
                "margin_so_mode": g("margin_so_mode"), "margin_so_mode_name": self.enum_name("ACCOUNT_STOPOUT_MODE_", g("margin_so_mode")),
                "margin_so_call": g("margin_so_call"), "margin_so_so": g("margin_so_so"),
                "trade_allowed": g("trade_allowed"), "trade_expert": g("trade_expert"), "limit_orders": g("limit_orders")}

    def terminal_summary(self) -> dict:
        """بلا مسارات الملفات (قد تحمل اسم مستخدم Windows)."""
        out = {}
        try:
            t = self.m.terminal_info()
            for k in ("connected", "trade_allowed", "tradeapi_disabled", "build", "company", "name", "ping_last"):
                out[k] = getattr(t, k, None)
        except Exception:
            pass
        try:
            v = self.m.version(); out["version"] = list(v) if v else None
        except Exception:
            pass
        return out

    # ---------- الرموز
    def discover_btc(self) -> list:
        """كل رمز في اسمه BTC (مثل BTCUSD، BTCUSDm، BTCUSDc) مع حالة العرض والتداول."""
        try:
            syms = self.m.symbols_get(group="*BTC*")
        except TypeError:
            syms = None
        if syms is None:
            syms = [s for s in (self.m.symbols_get() or ()) if "BTC" in str(getattr(s, "name", "")).upper()]
        full = self._const("SYMBOL_TRADE_MODE_", "FULL")
        out = []
        for s in syms:
            g = lambda k, d=None: getattr(s, k, d)
            if "BTC" not in str(g("name", "")).upper():
                continue
            out.append({"name": g("name"), "description": g("description"), "path": g("path"),
                        "visible": bool(g("visible", False)), "selected": bool(g("select", False)),
                        "trade_mode": g("trade_mode"), "trade_mode_name": self.enum_name("SYMBOL_TRADE_MODE_", g("trade_mode")),
                        "tradable": g("trade_mode") == full, "currency_base": g("currency_base"),
                        "currency_profit": g("currency_profit"), "currency_margin": g("currency_margin")})
        return sorted(out, key=lambda x: x["name"])

    @staticmethod
    def pick_symbol(candidates: list, preferred: str | None = None) -> tuple[str | None, str]:
        """يختار رمز BTC مقابل الدولار القابل للتداول. يعيد (الاسم، سبب الاختيار)."""
        fam = [c for c in candidates if (c.get("currency_base") == "BTC" and c.get("currency_profit") in ("USD", "USC"))
               or (c.get("currency_base") is None and str(c["name"]).upper().startswith("BTCUSD"))]
        if not fam:
            return None, "لا يوجد رمز BTC مقابل الدولار في هذا الحساب"
        for c in fam:
            if c["name"] == preferred and c["tradable"]:
                return c["name"], "الرمز المضبوط في الإعداد وهو قابل للتداول"
        fam.sort(key=lambda c: (not c["tradable"], not c["visible"], len(c["name"]), c["name"]))
        best = fam[0]
        if not best["tradable"]:
            return best["name"], "لا رمز قابلًا للتداول الكامل؛ اختير الأقرب (راجع وضع التداول)"
        return best["name"], "قابل للتداول الكامل" + (" ومعروض في Market Watch" if best["visible"] else " (أضيف إلى Market Watch للقراءة)")

    def symbol_spec(self, name: str, live: bool = True) -> dict:
        i = self.m.symbol_info(name)
        if i is None:
            return {"name": name, "error": f"الرمز غير موجود: {self._err()}"}
        g = lambda k: getattr(i, k, None)
        point = _num(g("point"))
        s = {"name": name, "description": g("description"), "visible": bool(g("visible") or False),
             "trade_mode": g("trade_mode"), "trade_mode_name": self.enum_name("SYMBOL_TRADE_MODE_", g("trade_mode")),
             "tradable": g("trade_mode") == self._const("SYMBOL_TRADE_MODE_", "FULL"),
             "currency_base": g("currency_base"), "currency_profit": g("currency_profit"), "currency_margin": g("currency_margin"),
             "contract_size": g("trade_contract_size"), "min_lot": g("volume_min"), "lot_step": g("volume_step"),
             "max_lot": g("volume_max"), "digits": g("digits"), "point": point,
             "spread_points": g("spread"), "spread_price": (g("spread") * point) if point and g("spread") is not None else None,
             "spread_floating": g("spread_float"), "stops_level_points": g("trade_stops_level"),
             "freeze_level_points": g("trade_freeze_level"), "swap_long": g("swap_long"), "swap_short": g("swap_short"),
             "swap_mode": g("swap_mode"), "swap_mode_name": self.enum_name("SYMBOL_SWAP_MODE_", g("swap_mode")),
             "swap_rollover3days": g("swap_rollover3days"), "tick_value": g("trade_tick_value"), "tick_size": g("trade_tick_size")}
        if not live:
            return s
        t = self.m.symbol_info_tick(name)
        bid, ask = (_num(getattr(t, "bid", None)), _num(getattr(t, "ask", None))) if t is not None else (None, None)
        if not (bid and ask and bid > 0 and ask >= bid):
            s["tick_error"] = "لا تيك حي لهذا الرمز (غير معروض في Market Watch أو غير متاح للحساب)"
            return s
        msc = getattr(t, "time_msc", None)
        secs = msc / 1000.0 if msc else float(getattr(t, "time", 0) or 0)
        buy, vmin = self._order_type_buy(), _num(g("volume_min"))
        s.update(bid=bid, ask=ask, tick_time_utc=_server_ts(secs, self.utc_offset_s).isoformat(),
                 spread_live_price=ask - bid, spread_live_points=round((ask - bid) / point) if point else None)
        if vmin:
            cost = self._calc("order_calc_profit", buy, name, vmin, ask, bid)
            s["margin_min_lot"] = self._calc("order_calc_margin", buy, name, vmin, ask)
            s["spread_cost_min_lot"] = -cost if cost is not None else None
            s["value_per_1usd_move_min_lot"] = self._calc("order_calc_profit", buy, name, vmin, ask, ask + 1.0)
        return s

    def spec(self) -> dict:
        i = self.m.symbol_info(self.symbol)
        if i is None: raise RuntimeError(f"الرمز {self.symbol} غير موجود: {self._err()}")
        acc = self.m.account_info()
        return {"symbol": self.symbol, "contract_size": i.trade_contract_size, "min_lot": i.volume_min,
                "lot_step": i.volume_step, "max_lot": i.volume_max, "spread_points": i.spread, "digits": i.digits,
                "point": i.point, "stops_level": i.trade_stops_level, "currency_profit": i.currency_profit,
                "balance": getattr(acc, "balance", None), "leverage": getattr(acc, "leverage", None),
                "currency": getattr(acc, "currency", None), "margin_so_call": getattr(acc, "margin_so_call", None),
                "margin_so_so": getattr(acc, "margin_so_so", None),
                "login_masked": mask_login(getattr(acc, "login", None)), "readonly_session": self.readonly_session,
                "server_utc_offset_s": self.utc_offset_s, "clock_verified": self.clock_verified}

    def usd_terms(self, sym: dict, currency: str | None) -> dict:
        """يحوّل مواصفات الرمز إلى الدولار لحسابات المخاطر: قيمة حركة 1$ لكل لوت، بعملة الحساب ثم بالدولار.
        المصدر المفضل حاسبة الربح (تعطي الأثر الفعلي بعملة الحساب)، وإلا حجم العقد المعلن."""
        f = CCY_TO_USD.get(str(currency or "").upper())
        per_lot = None
        if (sym.get("value_per_1usd_move_min_lot") or 0) > 0 and sym.get("min_lot"):
            per_lot = sym["value_per_1usd_move_min_lot"] / sym["min_lot"]
        declared = _num(sym.get("contract_size"))
        if declared is not None:
            declared *= CCY_TO_USD.get(str(sym.get("currency_profit") or "USD").upper(), 1.0) / (f or 1.0)
        value = per_lot if per_lot is not None else declared
        mismatch = (per_lot is not None and declared is not None and abs(per_lot - declared) > 0.01 * max(abs(declared), 1e-12))
        return {"supported": f is not None, "ccy_to_usd": f, "value_per_1usd_move_per_lot_ccy": value,
                "contract_size_usd": (value * f) if (value is not None and f) else None,
                "source": "calculator" if per_lot is not None else "declared", "declared_mismatch": bool(mismatch)}

    def sync_account_config(self, path=CONFIG_PATH) -> Account:
        """يحدّث config/account.json بالمواصفات الفعلية ويضع verified=true. الحجم الدقيق للوت يأتي من الحساب لا من المعلومات العامة.
        الأرقام تُحفظ بالدولار: حساب بالسنت (USC) يُحوَّل رصيده وقيمة عقده.
        فشل مغلق: عملة حساب غير مدعومة، أو جلسة غير مؤكدة للقراءة فقط => RuntimeError ولا يُكتب شيء ولا يُعاد رصيد
        (رصيد بعملة أخرى يُقرأ كأنه دولار يعطي لوتًا خاطئًا بمضاعف سعر الصرف)."""
        if self.readonly_session is not True:
            raise RuntimeError("لم يُكتب الإعداد: الجلسة غير مؤكدة للقراءة فقط (هذه الجلسة تسمح بالتداول أو نوعها غير معروف). "
                               "سجّل الدخول في MetaTrader 5 بكلمة مرور المستثمر ثم أعد المحاولة.")
        s, a = self.spec(), load_account(path)
        tk = self.tick()
        sym = self.symbol_spec(self.symbol)
        usd = self.usd_terms(sym if "error" not in sym else {"contract_size": s["contract_size"], "currency_profit": s["currency_profit"]},
                             s["currency"] or "USD")
        if not usd["supported"]:
            raise RuntimeError(f"عملة الحساب {s['currency'] or '؟'} غير مدعومة في حسابات المخاطر (المدعوم: USD وUSC). "
                               "لم يُكتب config/account.json ولم تُستعمل قيم هذا الحساب: اللوت يُحسب بالدولار، ورصيد بعملة "
                               "أخرى يعطي لوتًا خاطئًا. استعمل حسابًا بالدولار، أو شغّل المراقب بمصدر binance (رصيد ورقي).")
        f = usd["ccy_to_usd"]
        new = a.with_(contract_size=usd["contract_size_usd"] or s["contract_size"], min_lot=s["min_lot"], lot_step=s["lot_step"],
                      max_lot=s["max_lot"], spread=tk["spread"], balance=(s["balance"] * f) if s["balance"] else a.balance,
                      leverage=int(s["leverage"] or a.leverage), symbol=s["symbol"], verified=True)
        save_account(new, path)
        s.update(usd_terms=usd, swap_long=sym.get("swap_long"), swap_short=sym.get("swap_short"), swap_mode_name=sym.get("swap_mode_name"))
        out = Path(path).parent.parent / "data"; out.mkdir(parents=True, exist_ok=True)
        (out / "exness_spec.json").write_text(json.dumps(s, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return new
