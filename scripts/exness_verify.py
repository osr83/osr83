"""تحقق للقراءة فقط من حساب Exness عبر MetaTrader 5 (Windows). أمر واحد:

    python scripts/exness_verify.py

لا يفتح ولا يعدّل ولا يغلق أي صفقة: يقرأ مواصفات الحساب والرموز والأسعار فقط، ودوال التداول محجوبة في الجسر.
يطبع قائمة تحقق عربية ويكتب (كلها داخل data/ المستثنى من git):
    data/exness_spec.json     كل ما قُرئ (محلي: فيه الرصيد)
    data/exness_share.json    النسخة التي ترسلها: بلا رصيد، بلا اسم خادم التداول، بلا مسارات جهازك، ورقم الحساب مخفي إلا آخر رقمين
    data/exness_verify.log    القائمة نفسها نصًا (افتحها بـNotepad إن ظهرت العربية مقطّعة في الطرفية)
    data/price_diff.csv       مقارنات سعر Exness بسعر Binance المرجعي (إلحاق)

الدخول: الأبسط أن تفتح MetaTrader 5 وتسجّل الدخول يدويًا بكلمة مرور المستثمر ثم تشغّل الأمر (لا تُكتب كلمة المرور في أي ملف).
أو ضع MT5_LOGIN وMT5_INVESTOR_PASSWORD وMT5_SERVER في ‎.env‎. لا تُطبع كلمة المرور أبدًا، ورقم الحساب يظهر مخفيًا.
خيارات: --samples N (عدد مقارنات السعر، الافتراضي 10)  --pause S  --no-reference  --apply (يكتب المواصفات في config/account.json)
‎--apply‎ لا يكتب شيئًا إلا من جلسة مؤكدة للقراءة فقط (كلمة مرور المستثمر) وبعملة حساب مدعومة (USD أو USC)؛ غير ذلك يطبع السبب ويخرج برمز 1.
"""
from __future__ import annotations
import argparse, json, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from btcpro.config import CONFIG_PATH, Account, load_account, load_env  # noqa: E402
from btcpro.data_sources import BinancePublicProvider, PriceGate  # noqa: E402
from btcpro.mt5_bridge import CCY_TO_USD, MT5Bridge  # noqa: E402

DATA = ROOT / "data"
LOCAL_ONLY = ("balance", "equity", "credit", "margin", "margin_free", "margin_level")   # لا تدخل نسخة المشاركة
SHARE_HIDDEN = LOCAL_ONLY + ("server",)      # اسم خادم التداول مع آخر رقمين من الحساب يضيّق هوية الحساب: يبقى محليًا
SERVER_MASK = "(محجوب في نسخة المشاركة)"
TRADE_MODE_AR = {"demo": "تجريبي (Demo)", "real": "حقيقي (Real)", "contest": "مسابقة (Contest)", "unknown": "غير معروف"}
MARGIN_MODE_AR = {"retail_hedging": "Hedging (مراكز متعددة للرمز)", "retail_netting": "Netting (مركز واحد للرمز)",
                  "exchange": "Exchange", "unknown": "غير معروف"}
SWAP_MODE_AR = {"disabled": "معطّل (بلا Swap)", "points": "بالنقاط", "currency_symbol": "بعملة الأساس", "currency_margin": "بعملة الهامش",
                "currency_deposit": "بعملة الحساب", "interest_current": "فائدة سنوية % على السعر الحالي",
                "interest_open": "فائدة سنوية % على سعر الفتح", "reopen_current": "إعادة فتح بالسعر الحالي",
                "reopen_bid": "إعادة فتح بسعر Bid", "unknown": "غير معروف"}
TAG = {"ok": "[OK]  ", "warn": "[تنبيه]", "fail": "[خطأ] ", "info": "[i]   "}


def _f(v, nd=2, dash="—") -> str:
    if v is None:
        return dash
    try:
        return f"{float(v):,.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def _g(v) -> str:
    return "—" if v is None else f"{v:g}" if isinstance(v, float) else str(v)


# ------------------------------------------------------------------ جمع التقرير
def build_report(bridge: MT5Bridge, cfg: Account, *, samples: int = 10, pause: float = 2.0, sleep=time.sleep,
                 ref=None, csv_path=None, now_fn=lambda: datetime.now(timezone.utc)) -> dict:
    """يقرأ كل شيء من الجسر (قراءة وحساب فقط) ويعيد قاموس التقرير. ref: مزوّد مرجعي له book_ticker() أو None."""
    rep: dict = {"tool": "exness_verify", "generated_utc": now_fn().isoformat(timespec="seconds"), "checks": []}
    add = lambda status, title, detail="": rep["checks"].append({"status": status, "title": title, "detail": detail})

    term, acc = bridge.terminal_summary(), bridge.account_summary()
    rep["terminal"], rep["account"] = term, acc
    rep["session"] = {"attached": bridge.attached, "readonly": bridge.readonly_session}
    conn = term.get("connected")
    add("ok" if conn else "fail" if conn is False else "warn",
        "الاتصال بالوسيط", f"الشركة: {acc.get('company') or '—'} | الخادم: {acc.get('server') or '—'} | "
        f"الطرفية {'متصلة بالخادم' if conn else 'غير متصلة بالخادم' if conn is False else 'حالة الاتصال غير معروفة'}"
        f" | build {_g(term.get('build'))}")
    ro = bridge.readonly_session
    add("ok" if ro else "fail" if ro is False else "warn", "الجلسة للقراءة فقط (كلمة مرور المستثمر)",
        "نعم: الحساب في هذه الجلسة لا يسمح بالتداول (trade_allowed=False)." if ro else
        "لا: هذه الجلسة تسمح بالتداول، أي أن الدخول تم بكلمة المرور الرئيسية. سجّل الدخول بكلمة مرور المستثمر. "
        "(دوال التداول محجوبة في الكود في كل حال.)" if ro is False else "تعذر تحديد نوع الجلسة (trade_allowed غير متاح).")
    add("info", "نوع الحساب",
        f"الحساب {acc['login_masked']} | {TRADE_MODE_AR.get(acc['trade_mode_name'], '؟')} (trade_mode={_g(acc['trade_mode'])}) | "
        f"نظام الهامش: {MARGIN_MODE_AR.get(acc['margin_mode_name'], '؟')} (margin_mode={_g(acc['margin_mode'])}) | "
        f"العملة: {acc.get('currency') or '—'} | الرافعة 1:{_g(acc.get('leverage'))}")
    ccy = str(acc.get("currency") or "").upper()
    if ccy not in CCY_TO_USD:
        add("warn", "عملة الحساب", f"العملة {ccy or '؟'} غير مدعومة في حسابات المخاطر (المدعوم: USD وUSC). الأرقام بالدولار لن تُحسب.")
    elif ccy == "USC":
        add("info", "عملة الحساب", "حساب بالسنت (USC): 100 USC = 1 دولار. النظام يحوّل الأرقام إلى الدولار.")

    # --- الرموز
    cands = bridge.discover_btc()
    name, why = bridge.pick_symbol(cands, preferred=cfg.symbol)
    rep["symbols_found"], rep["primary_symbol"], rep["primary_reason"] = cands, name, why
    if not cands:
        add("fail", "رموز BTC", "لم يُعثر على أي رمز في اسمه BTC. تأكد أن الحساب يدعم العملات الرقمية.")
    else:
        lines = [f"{c['name']}: {'قابل للتداول' if c['tradable'] else 'غير قابل للتداول (' + c['trade_mode_name'] + ')'}"
                 f"، {'معروض' if c['visible'] else 'غير معروض'} في Market Watch" for c in cands]
        add("ok" if name else "fail", f"رموز BTC ({len(cands)})", " ؛ ".join(lines))
    specs = []
    if name:
        bridge.symbol = name
        if not next((c for c in cands if c["name"] == name), {}).get("visible"):
            try:
                bridge.m.symbol_select(name, True)       # إضافة إلى Market Watch للقراءة فقط
            except Exception:
                pass
        add("ok" if next(c for c in cands if c["name"] == name)["tradable"] else "warn", "الرمز المعتمد", f"{name} — {why}"
            + ("" if name == cfg.symbol else f" | تنبيه: الإعداد الحالي يفترض «{cfg.symbol}»"))
    rep["clock"] = clock = bridge.calibrate_clock(sleep=sleep) if name else {"verified": False, "note": "لا رمز"}
    for c in cands:
        specs.append(bridge.symbol_spec(c["name"], live=(c["name"] == name or c["visible"])))
    rep["symbols"] = specs
    prim = next((s for s in specs if s["name"] == name), None)
    rep["usd_terms"] = usd = bridge.usd_terms(prim, ccy) if prim and "error" not in prim else None

    if prim and "error" not in prim:
        add("info", "مواصفات العقد",
            f"حجم العقد {_g(prim['contract_size'])} {prim.get('currency_base') or ''} للوت | أقل لوت {_g(prim['min_lot'])} | "
            f"خطوة اللوت {_g(prim['lot_step'])} | أقصى لوت {_g(prim['max_lot'])} | الخانات {_g(prim['digits'])} | "
            f"النقطة {_g(prim['point'])} | Stops level {_g(prim['stops_level_points'])} نقطة | Freeze level {_g(prim['freeze_level_points'])} نقطة")
        if usd and usd["declared_mismatch"]:
            add("warn", "حجم العقد المعلن مقابل الحاسبة",
                "قيمة حركة 1$ من حاسبة الربح تختلف عن حجم العقد المعلن؛ يُعتمد رقم الحاسبة لأنه الأثر الفعلي بعملة الحساب.")
        live_sp = prim.get("spread_live_price")
        add("info" if live_sp is not None else "warn", "السبريد الآن",
            f"{_g(prim.get('spread_live_points') if live_sp is not None else prim.get('spread_points'))} نقطة = "
            f"{_f(live_sp if live_sp is not None else prim.get('spread_price'))}$ لكل 1 BTC"
            f" ({'عائم يتغير' if prim.get('spread_floating') else 'ثابت' if prim.get('spread_floating') is False else '؟'})"
            + (f" | تكلفته لأقل لوت: {_f(prim.get('spread_cost_min_lot'))} {ccy}" if prim.get("spread_cost_min_lot") is not None else ""))
        add("info", "Swap (تبييت)",
            f"شراء {_g(prim.get('swap_long'))} | بيع {_g(prim.get('swap_short'))} | الطريقة: "
            f"{SWAP_MODE_AR.get(prim.get('swap_mode_name'), '؟')} (swap_mode={_g(prim.get('swap_mode'))}) | "
            f"يوم الثلاثة أضعاف: {_g(prim.get('swap_rollover3days'))} (0=الأحد … 3=الأربعاء)")
        add("info" if prim.get("margin_min_lot") is not None else "warn", "الهامش",
            f"عملة الهامش {prim.get('currency_margin') or '—'} | هامش أقل لوت ({_g(prim['min_lot'])}): "
            f"{_f(prim.get('margin_min_lot'))} {ccy} | Margin call {_g(acc.get('margin_so_call'))} | Stop out {_g(acc.get('margin_so_so'))} "
            f"({'نسبة %' if acc.get('margin_so_mode_name') == 'percent' else 'مبلغ' if acc.get('margin_so_mode_name') == 'money' else '؟'})")
    elif name:
        add("fail", "مواصفات العقد", (prim or {}).get("error", "تعذر قراءة مواصفات الرمز"))

    add("info", "الرصيد (محلي، لا ترسله)",
        f"الرصيد {_f(acc.get('balance'))} | Equity {_f(acc.get('equity'))} | الهامش الحر {_f(acc.get('margin_free'))} {ccy}")

    # --- التيك وعمره
    rep["tick"] = None
    if name:
        try:
            tk = bridge.tick(); now = now_fn()
            age = (now - tk["time"].to_pydatetime()).total_seconds()
            rep["tick"] = {"symbol": name, "bid": tk["bid"], "ask": tk["ask"], "time_utc": tk["time"].isoformat(), "age_s": round(age, 3),
                           "server_utc_offset_hours": clock.get("offset_hours"), "clock_verified": bool(clock.get("verified"))}
            fresh = clock.get("verified") and -5 <= age <= cfg.max_tick_age_s
            add("ok" if fresh else "warn", "آخر تيك",
                f"Bid {_f(tk['bid'])} | Ask {_f(tk['ask'])} | وقته {tk['time']:%Y-%m-%d %H:%M:%S} UTC | عمره {age:,.1f} ث "
                f"(الحد {cfg.max_tick_age_s:g} ث) | فرق توقيت الخادم عن UTC: {_g(clock.get('offset_hours'))} ساعة "
                f"({'مقيس من تيك حي' if clock.get('verified') else 'غير مؤكد: ' + str(clock.get('note') or '')})")
        except Exception as e:
            add("fail", "آخر تيك", f"تعذر قراءة التيك: {type(e).__name__}")

    add("info", "العمولة",
        "لا يعرضها MT5 برمجيًا (symbol_info لا يحمل حقل عمولة). اقرأها بإحدى طريقتين: "
        "(1) موقع أو تطبيق Exness ← مواصفات العقود (Contract specifications) ← رمز BTC لنوع حسابك ← خانة Commission. "
        "(2) في MetaTrader 5 ← نافذة History ← عمود Commission لصفقة BTC سابقة. "
        f"ثم اكتبها (دولار لكل لوت، ذهابًا وإيابًا) في commission_per_lot داخل config/account.json. المضبوط الآن: {cfg.commission_per_lot:g}")

    # --- مطابقة السعر مع المرجع
    rep["reconciliation"] = None
    if name and ref is not None and samples > 0:
        skew = None
        try:
            skew = ref.clock_skew_s(refresh=True)
        except Exception:
            pass
        gate = PriceGate(bridge.tick, ref.book_ticker, max_tick_age_s=cfg.max_tick_age_s, max_diff_bps=cfg.max_price_diff_bps,
                         csv_path=csv_path, symbol=name, ref_source=f"{ref.name} {ref.symbol}")
        rows = []
        for i in range(samples):
            rows.append(gate.check(now_fn()))
            if i < samples - 1:
                sleep(pause)
        bps = [r["diff_bps"] for r in rows if r["diff_bps"] is not None]
        ages = [r["tick_age_s"] for r in rows if r["tick_age_s"] is not None]
        rec = {"samples": len(rows), "compared": len(bps), "passed": sum(bool(r["ok"]) for r in rows),
               "ref_source": gate.ref_source, "max_diff_bps_limit": cfg.max_price_diff_bps, "max_tick_age_s_limit": cfg.max_tick_age_s,
               "diff_bps_median": statistics.median(bps) if bps else None, "diff_bps_min": min(bps) if bps else None,
               "diff_bps_max": max(bps) if bps else None, "diff_usd_median": statistics.median([r["diff_usd"] for r in rows if r["diff_usd"] is not None]) if bps else None,
               "tick_age_s_max": max(ages) if ages else None, "device_clock_minus_binance_s": (-skew if skew is not None else None),
               # اسم الملف فقط: المسار الكامل يحمل اسم مستخدم الجهاز (C:\\Users\\<الاسم>\\…) وهذا القسم يدخل نسخة المشاركة
               "csv": Path(csv_path).name if csv_path else None, "first_reasons": next((r["reasons"] for r in rows if not r["ok"]), [])}
        rep["reconciliation"] = rec
        if skew is not None and abs(skew) > 2:
            add("warn", "ساعة الجهاز", f"ساعة جهازك تختلف عن ساعة Binance بـ{-skew:+.1f} ث. اضبط مزامنة الوقت في Windows؛ عمر التيك يتأثر بها.")
        if not bps:
            add("warn", "مطابقة السعر مع Binance", "تعذرت المقارنة: " + " ؛ ".join(rec["first_reasons"] or ["لا عينات صالحة"]))
        else:
            add("ok" if rec["passed"] == rec["samples"] else "warn", "مطابقة السعر مع Binance (BTCUSDT)",
                f"{rec['compared']} مقارنة: الفرق الوسيط {rec['diff_bps_median']:+.1f} نقطة أساس ({rec['diff_usd_median']:+,.2f}$)، "
                f"المدى {rec['diff_bps_min']:+.1f} إلى {rec['diff_bps_max']:+.1f} | أقصى عمر تيك {_f(rec['tick_age_s_max'], 1)} ث | "
                f"نجح {rec['passed']}/{rec['samples']} ضمن الحدين ({cfg.max_price_diff_bps:g} نقطة أساس، {cfg.max_tick_age_s:g} ث)"
                + ("" if rec["passed"] == rec["samples"] else " | أول سبب: " + " ؛ ".join(rec["first_reasons"])))
    elif name and ref is None:
        add("info", "مطابقة السعر مع Binance", "تُخطّيت (‎--no-reference‎).")

    # --- أثر المواصفات على قواعد المخاطر (محلي)
    rep["risk_local"] = None
    if prim and usd and usd["supported"] and usd["contract_size_usd"] and prim.get("min_lot") and acc.get("balance"):
        f = usd["ccy_to_usd"]; bal = acc["balance"] * f
        per_usd = usd["contract_size_usd"] * prim["min_lot"]                  # دولار لكل 1$ حركة بأقل لوت
        spread = prim.get("spread_live_price") or prim.get("spread_price") or 0.0
        budget = bal * cfg.risk_pct - cfg.commission_per_lot * prim["min_lot"]
        max_stop = budget / per_usd - spread if per_usd else None
        rep["risk_local"] = {"balance_usd": bal, "risk_pct": cfg.risk_pct, "usd_per_1usd_move_min_lot": per_usd,
                             "spread_price": spread, "max_stop_distance_usd": max_stop}
        add("info" if max_stop and max_stop > 0 else "warn", "أثر أقل لوت على قاعدة المخاطرة (محلي)",
            f"بأقل لوت، كل 1$ حركة في السعر = {_f(per_usd, 4)}$. بمخاطرة {cfg.risk_pct:.1%} من رصيدك، أقصى مسافة وقف ممكنة "
            f"{_f(max_stop)}$ بعد السبريد." + ("" if max_stop and max_stop > 0 else " أي أن الحساب لا يستطيع الالتزام بالقاعدة حتى بأقل لوت."))

    # --- مقارنة مع ما يفترضه الإعداد الحالي
    diffs = []
    if prim and "error" not in prim:
        pairs = [("symbol", cfg.symbol, name), ("min_lot", cfg.min_lot, prim.get("min_lot")), ("lot_step", cfg.lot_step, prim.get("lot_step")),
                 ("max_lot", cfg.max_lot, prim.get("max_lot")), ("leverage", cfg.leverage, acc.get("leverage")),
                 ("contract_size (بالدولار)", cfg.contract_size, usd["contract_size_usd"] if usd else None)]
        for key, assumed, actual in pairs:
            if actual is None:
                continue
            same = (assumed == actual) if isinstance(actual, str) else abs(float(assumed) - float(actual)) <= 1e-9 * max(1.0, abs(float(actual)))
            if not same:
                diffs.append({"field": key, "config": assumed, "actual": actual})
    rep["config_diffs"] = diffs
    if prim and "error" not in prim:
        add("ok" if not diffs else "warn", "مطابقة الإعداد الحالي (config/account.json)",
            "الإعداد يطابق الحساب." if not diffs else
            "يختلف في: " + " ؛ ".join(f"{d['field']}: الإعداد {_g(d['config'])} والفعلي {_g(d['actual'])}" for d in diffs)
            + " — شغّل الأمر مع ‎--apply‎ لكتابة القيم الفعلية.")
    rep["share"] = share_block(rep)
    return rep


def share_block(rep: dict) -> dict:
    """ما يُرسل: مواصفات فقط. بلا رصيد ولا Equity ولا هامش، بلا اسم خادم التداول، بلا مسار محلي،
    ورقم الحساب مخفي إلا آخر رقمين."""
    full = rep.get("account") or {}
    acc = {k: v for k, v in full.items() if k not in SHARE_HIDDEN}
    server = str(full.get("server") or "")
    hide = (lambda t: t.replace(server, SERVER_MASK)) if server else (lambda t: t)
    checks = [{**c, "title": hide(str(c["title"])), "detail": hide(str(c["detail"]))}
              for c in rep.get("checks", []) if "محلي" not in c["title"]]
    return {"tool": rep.get("tool"), "generated_utc": rep.get("generated_utc"), "terminal": rep.get("terminal"),
            "session": rep.get("session"), "account": acc, "primary_symbol": rep.get("primary_symbol"),
            "primary_reason": rep.get("primary_reason"), "symbols_found": rep.get("symbols_found"),
            "symbols": rep.get("symbols"), "usd_terms": rep.get("usd_terms"), "clock": rep.get("clock"),
            "tick": rep.get("tick"), "reconciliation": rep.get("reconciliation"), "config_diffs": rep.get("config_diffs"),
            "checks": checks}


def format_checklist(rep: dict) -> str:
    out = ["=" * 72, "BTC INTELLIGENCE PRO — التحقق من حساب Exness (قراءة فقط، لا تداول)",
           f"الوقت: {rep.get('generated_utc')} UTC", "=" * 72]
    for i, c in enumerate(rep["checks"], 1):
        out.append(f"{TAG[c['status']]} {i:>2}. {c['title']}")
        if c["detail"]:
            out.append(f"          {c['detail']}")
    n = {s: sum(c["status"] == s for c in rep["checks"]) for s in TAG}
    out += ["-" * 72, f"الخلاصة: {n['ok']} سليم | {n['warn']} تنبيه | {n['fail']} خطأ | {n['info']} معلومة",
            "لم يُفتح ولم يُعدَّل ولم يُغلق أي أمر: هذا الأمر يقرأ فقط."]
    return "\n".join(out)


# ------------------------------------------------------------------ التشغيل
def main(argv=None, mt5_module=None, data_dir: Path = DATA, config_path: Path = CONFIG_PATH, ref="auto", sleep=time.sleep,
         clock=time.time) -> int:
    """رمز الخروج: 0 لا أخطاء في القائمة، 1 وُجد بند [خطأ] (مثل جلسة تسمح بالتداول أو لا رمز BTC) أو رُفض ‎--apply‎،
    2 تعذر الاتصال أصلًا.
    mt5_module/ref/sleep/clock للاختبار بمحاكٍ فقط؛ على جهازك لا تمرّر شيئًا."""
    ap = argparse.ArgumentParser(description="تحقق للقراءة فقط من حساب Exness عبر MetaTrader 5")
    ap.add_argument("--samples", type=int, default=10, help="عدد مقارنات السعر مع Binance")
    ap.add_argument("--pause", type=float, default=2.0, help="ثوانٍ بين المقارنات")
    ap.add_argument("--no-reference", action="store_true", help="بلا مقارنة مع Binance")
    ap.add_argument("--apply", action="store_true", help="اكتب المواصفات الفعلية في config/account.json (محلي)")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):                    # طرفية Windows أو إعادة توجيه بترميز غير UTF-8
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    load_env()
    if mt5_module is None:
        try:
            import MetaTrader5 as mt5_module  # noqa
        except ImportError:
            print("[خطأ] مكتبة MetaTrader5 غير مثبتة. هذا الأمر يعمل على Windows فقط وبجواره برنامج MetaTrader 5 من Exness:\n"
                  "       pip install MetaTrader5\n       ثم افتح MetaTrader 5 وسجّل الدخول بكلمة مرور المستثمر وأعد تشغيل الأمر.")
            return 2
    cfg = load_account(config_path)
    bridge = MT5Bridge(mt5_module, symbol=cfg.symbol, clock=clock)
    now_fn = lambda: datetime.fromtimestamp(clock(), timezone.utc)
    try:
        bridge.connect(attach=True, require_readonly=False)    # لا يرفض هنا: الغرض هو التشخيص، والنتيجة تُعرض في القائمة
    except Exception as e:
        print(f"[خطأ] تعذر الاتصال بـMetaTrader 5: {e}\n"
              "       تأكد أن البرنامج مفتوح ومسجّل الدخول (بكلمة مرور المستثمر) وأن الإنترنت يعمل، ثم أعد المحاولة.")
        return 2
    try:
        if a.no_reference or ref is None:
            ref = None
        elif ref == "auto":
            ref = BinancePublicProvider()
        data_dir = Path(data_dir); data_dir.mkdir(parents=True, exist_ok=True)
        rep = build_report(bridge, cfg, samples=a.samples, pause=a.pause, sleep=sleep, ref=ref, csv_path=data_dir / "price_diff.csv",
                           now_fn=now_fn)
        text = format_checklist(rep)
        (data_dir / "exness_spec.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        (data_dir / "exness_share.json").write_text(json.dumps(rep["share"], ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        (data_dir / "exness_verify.log").write_text(text + "\n", encoding="utf-8-sig")
        print(text)
        refused = False
        if a.apply:
            # الكتابة من جلسة مؤكدة للقراءة فقط وحدها: إعداد verified=true مكتوب من جلسة كلمة المرور الرئيسية يخالف وعد الأدلة
            if bridge.readonly_session is not True:
                refused = True
                print("\nلم يُكتب الإعداد: " + ("هذه الجلسة تسمح بالتداول (الدخول بكلمة المرور الرئيسية)." if bridge.readonly_session is False
                                                else "تعذر التأكد من أن الجلسة للقراءة فقط.")
                      + " سجّل الدخول في MetaTrader 5 بكلمة مرور المستثمر ثم أعد الأمر مع ‎--apply‎.")
            elif rep.get("primary_symbol") and rep.get("usd_terms") and rep["usd_terms"]["supported"]:
                try:
                    new = bridge.sync_account_config(config_path)
                except RuntimeError as e:                         # الجسر يرفض بدوره (فشل مغلق) ولا يكتب شيئًا
                    refused = True; new = None
                    print(f"\nلم يُكتب الإعداد: {e}")
                if new is not None:
                    # sync يعيد كتابة exness_spec.json بصيغته المختصرة؛ نعيد التقرير الكامل
                    (data_dir / "exness_spec.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
                    print(f"\nكُتبت المواصفات الفعلية في {config_path} (الرمز {new.symbol}، أقل لوت {new.min_lot:g}، verified={new.verified}).")
            else:
                refused = True
                print("\nلم يُكتب الإعداد: لا رمز معتمدًا أو عملة الحساب غير مدعومة.")
        print("\nما ترسله: محتوى الملف  " + str(data_dir / "exness_share.json")
              + "  (بلا رصيد، بلا اسم الخادم، بلا مسارات جهازك، ورقم الحساب مخفي).\n"
              "ما لا ترسله أبدًا: كلمة المرور (المستثمر أو الرئيسية)، ملف ‎.env‎، رقم الحساب كاملًا، ولقطة شاشة تظهر أيًّا منها.")
        return 1 if refused or any(c["status"] == "fail" for c in rep["checks"]) else 0
    finally:
        try:
            bridge.m.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
