"""محرك التوصيات الحتمي (بلا نموذج لغوي). يرفض (WAIT) عند أي فيتو.
البيانات: frames = {'5m','15m','1h','4h','1D'} DataFrames مغلقة الشموع فقط.

المخاطرة تُحسب من أسوأ طرف في منطقة الدخول المعلنة (أعلاها للشراء، أدناها للبيع): اللوت، الخسارة عند الوقف، أرباح
الأهداف وR:R، ورفض الحد الأدنى للوت. المتابعة الورقية تفعّل الدخول عند ذلك الطرف، فلا تتجاوز الخسارة المسجَّلة عند
الوقف ما طُبع في التوصية ولا 1% من الرصيد (شاملة السبريد والعمولة).

كل رفض يحمل رمزًا إنجليزيًا ثابتًا (Recommendation.veto_codes) بجانب النص العربي (vetoes). الرموز نوعان:
- "لا إعداد" (NO_SETUP_CODES): بيانات، اتجاه، إرهاق، توافق، وقف واسع. المحرك يتوقف عندها.
- "إعداد وُجد ثم رُفض" (REFUSAL_CODES): أخبار، حواجز الخسارة، سبريد، إدارة المخاطر. لا توقف الفحص: يُكمل المحرك
  بناء الإعداد الفني ويضعه في Recommendation.candidate (اتجاه، منطقة دخول، وقف، أهداف، اللوت الذي تسمح به قاعدة
  المخاطرة، خسارة أقل لوت) كي يُسجَّل ما كان سيصدر. القرار في الحالتين WAIT."""
from __future__ import annotations
import math
from datetime import datetime, timedelta
import pandas as pd
from .config import Account
from .indicators import ema, rsi, atr, adx
from .structure import market_structure, liquidity_sweep, fair_value_gaps, order_block
from .config import MAX_RISK_PCT
from .risk import lot_size, loss_per_lot, trade_economics, RiskGuard
from .recommendation import (DAILY_OPPOSES, DATA_INSUFFICIENT, DATA_STALE, EXHAUSTION, LOW_CONFLUENCE, NEWS, PRICE_MOVED,
                             RISK_GUARD, RISK_LEVERAGE, RISK_MARGIN, RISK_MIN_LOT, SPREAD_TOO_WIDE, STOP_INVALID,
                             STOP_TOO_WIDE, TREND_DISAGREE, Recommendation)

TF_MIN = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1D": 1440}
R_MULTS = (1.0, 2.0, 3.0)


def trend_of(df: pd.DataFrame) -> int:
    """+1 صاعد، -1 هابط، 0 عرضي: المتوسطات + بنية السوق."""
    c = df["close"]; e20, e50 = ema(c, 20).iloc[-1], ema(c, 50).iloc[-1]
    ms = market_structure(df)["trend"]
    s = (1 if e20 > e50 else -1) + (1 if c.iloc[-1] > e20 else -1) + {"up": 1, "down": -1, "range": 0}[ms]
    return 1 if s >= 2 else -1 if s <= -2 else 0


def sizing_code(sz) -> str:
    """رمز رفض إدارة المخاطر مأخوذ من حقول Sizing نفسها لا من نصها:
    خسارة مسجّلة على رفض = خسارة أقل لوت تجاوزت المسموح (RISK_MIN_LOT)؛ مخاطرة محسوبة بلا خسارة = حد الرافعة الفعلية
    (RISK_LEVERAGE)؛ غير ذلك = الهامش المطلوب (RISK_MARGIN). الاختبارات تثبّت هذا التطابق مع btcpro/risk.py.
    رفض يحمل رمزه الصريح (Sizing.code، مثل RISK_PCT_INVALID لنسبة مخاطرة خارج القاعدة) يُعاد رمزه كما هو."""
    if getattr(sz, "code", ""):
        return sz.code
    if sz.loss_at_sl > 0:
        return RISK_MIN_LOT
    if sz.risk_usd_target > 0:
        return RISK_LEVERAGE
    return RISK_MARGIN


def analyze(frames: dict, acct: Account, now: datetime, last_price: float, *, guard: RiskGuard | None = None,
            events: list | None = None, price_source: str = "TradingView", risk_pct: float | None = None,
            rec_id: str | None = None) -> Recommendation:
    now_ts = pd.Timestamp(now)
    rid = rec_id or now.strftime("%Y%m%d-%H%M%S")
    rec = Recommendation(id=rid, ts=now, decision="WAIT", symbol=acct.symbol, price=last_price,
                         price_source=price_source, price_time=now)
    reasons = rec.reasons

    # ---- بيانات غير كافية أو قديمة: لا تحليل. يشمل كل إطار يدخل القرار: 15m و1h و4h (الاتجاه والإرهاق)،
    #      واليومي حين يُستعمل (أكثر من 55 شمعة). إطار ناقص أو فارغ = انتظار برمز، لا استثناء.
    stale = lambda df, tf: now_ts - (df.index[-1] + pd.Timedelta(minutes=TF_MIN[tf])) > pd.Timedelta(minutes=2 * TF_MIN[tf])
    for tf in ("15m", "1h", "4h"):
        df = frames.get(tf)
        if df is None or len(df) < 60:
            rec.veto(DATA_INSUFFICIENT, f"بيانات {tf} غير كافية"); return rec
        if stale(df, tf):
            rec.veto(DATA_STALE, f"بيانات {tf} قديمة: آخر شمعة {df.index[-1]}"); return rec
    f1d = frames.get("1D")
    use_1d = f1d is not None and len(f1d) > 55
    if use_1d and stale(f1d, "1D"):
        rec.veto(DATA_STALE, f"بيانات 1D قديمة: آخر شمعة {f1d.index[-1]}"); return rec
    # ---- أخبار عالية التأثير وحواجز الخسارة: ترفض التوصية لكنها لا تنفي وجود الإعداد الفني، فيستمر الفحص بعدها
    for ev in events or []:
        dt = (ev["time"] - now).total_seconds() / 60
        if -30 <= dt <= 60:
            rec.news.append(f"{ev['title']} بعد {dt:.0f} دقيقة" if dt >= 0 else f"{ev['title']} قبل {-dt:.0f} دقيقة")
    if rec.news:
        rec.veto(NEWS, "حدث اقتصادي عالي التأثير قريب: لا دخول قبله بساعة ولا بعده بنصف ساعة")
    if guard is not None:
        ok, why = guard.allowed(now.strftime("%Y-%m-%d"))
        if not ok: rec.veto(RISK_GUARD, why)

    # ---- الاتجاه
    f15, f1h, f4h = frames["15m"], frames["1h"], frames["4h"]
    t4, t1, td = trend_of(f4h), trend_of(f1h), trend_of(f1d) if use_1d else 0
    side_n = t4 if t4 == t1 else 0
    if side_n == 0:
        rec.veto(TREND_DISAGREE, "اتجاه 4h و1h غير متفقين أو عرضي: لا توصيات عكس الاتجاه"); return rec
    side = "BUY" if side_n > 0 else "SELL"
    if td == -side_n:
        rec.veto(DAILY_OPPOSES, "الاتجاه اليومي يعاكس الإطارين 4h/1h"); return rec

    a15 = float(atr(f15).iloc[-1]); c15 = f15["close"]; px = float(c15.iloc[-1])
    ms15 = market_structure(f15)
    e20 = float(ema(c15, 20).iloc[-1]); e50 = float(ema(c15, 50).iloc[-1])
    rsi15 = float(rsi(c15).iloc[-1]); rsi4h = float(rsi(f4h["close"]).iloc[-1])
    sweep = liquidity_sweep(f15)
    fvg = [z for z in fair_value_gaps(f15) if z["side"] == side]
    ob = order_block(f15, side)
    vol_ok = float(f15["volume"].iloc[-1]) >= 1.2 * float(f15["volume"].iloc[-21:-1].mean()) if f15["volume"].iloc[-21:-1].mean() > 0 else False

    # إرهاق الاتجاه: بيع بعد تشبع بيعي شديد أو شراء بعد تشبع شرائي شديد
    if (side == "SELL" and rsi4h < 30) or (side == "BUY" and rsi4h > 70):
        rec.veto(EXHAUSTION, f"إرهاق: RSI(4h)={rsi4h:.0f} يرفع خطر الارتداد ضد الصفقة"); return rec

    near = lambda lo, hi: lo - 0.25 * a15 <= px <= hi + 0.25 * a15
    conf = {
        "هيكل 15m يتوافق (BOS/اتجاه)": (ms15["bos"] == side_n) or (ms15["trend"] == ("up" if side_n > 0 else "down")),
        "تراجع إلى EMA20/50 على 15m": abs(px - e20) <= 0.6 * a15 or abs(px - e50) <= 0.6 * a15,
        "داخل/قرب فجوة قيمة عادلة FVG": any(near(z["lo"], z["hi"]) for z in fvg),
        "داخل/قرب Order Block": bool(ob) and near(ob["lo"], ob["hi"]),
        "سحب سيولة ثم استعادة": sweep == side_n,
        "ارتفاع حجم التداول": vol_ok,
    }
    score = sum(conf.values())
    reasons += [f"4h و1h {'صاعدان' if side_n > 0 else 'هابطان'}" + ("، واليومي يؤيد" if td == side_n else "، واليومي محايد")]
    reasons += [k for k, v in conf.items() if v]
    rec.score = score + 2
    if score < 3:
        rec.veto(LOW_CONFLUENCE, f"توافق الإشارات غير كافٍ ({score}/6 على 15m)"); return rec
    rec.quality = "عالية" if score >= 5 else "متوسطة"

    # ---- الوقف والأهداف
    sw = ms15["swing_low_recent"] if side == "BUY" else ms15["swing_high_recent"]
    if side == "BUY":
        stop = min(sw if sw else px - 1.2 * a15, px - 1.0 * a15) - 0.3 * a15
    else:
        stop = max(sw if sw else px + 1.2 * a15, px + 1.0 * a15) + 0.3 * a15
    dist = abs(px - stop)
    if not (math.isfinite(dist) and dist > 0):
        rec.veto(STOP_INVALID, "تعذر حساب وقف خسارة صالح (ATR غير متاح)"); return rec
    if dist > 3.0 * a15:
        rec.veto(STOP_TOO_WIDE, f"وقف الخسارة واسع ({dist:,.0f}$ > 3×ATR)"); return rec

    # ---- من هنا يوجد إعداد فني كامل. ما يليه أحكام تنفيذ ومخاطر: تُجمع كلها ولا تُخفي الإعداد.
    tps = [px + (m * dist if side == "BUY" else -m * dist) for m in R_MULTS]
    entry_lo, entry_hi = px - 0.25 * a15, px + 0.25 * a15
    fill = entry_hi if side == "BUY" else entry_lo       # أسوأ دخول داخل المنطقة المعلنة: عليه تُحسب المخاطرة كلها
    risk_dist = abs(fill - stop)
    if acct.spread > 0.1 * dist:
        rec.veto(SPREAD_TOO_WIDE, f"السبريد {acct.spread} يتجاوز 10% من مسافة الوقف")
    # السعر الحي تجاوز الوقف أو الهدف الأول: المستويات مبنية على إغلاق آخر شمعة 15m ولم تعد صالحة للسعر الحالي
    live = float(last_price) if last_price is not None else float("nan")
    if not math.isfinite(live) or live <= 0:
        rec.veto(PRICE_MOVED, "السعر الحي غير متاح: لا توصية بلا سعر حالي صالح")
    elif (live <= stop or live >= tps[0]) if side == "BUY" else (live >= stop or live <= tps[0]):
        past = "وقف الخسارة" if ((live <= stop) if side == "BUY" else (live >= stop)) else "الهدف الأول"
        rec.veto(PRICE_MOVED, f"السعر الحي {live:,.2f} تجاوز {past} للإعداد المبني على إغلاق 15m ({px:,.2f}): فات الدخول")
    sz = lot_size(acct, fill, stop, risk_pct)
    if not sz.ok:
        rec.veto(sizing_code(sz), "رفض إدارة المخاطر: " + sz.reason)
    if rec.veto_codes:                                   # إعداد وُجد ثم رُفض: يُسجَّل ما كان سيصدر، والقرار WAIT
        lpl = loss_per_lot(acct, fill, stop)
        rp = acct.risk_pct if risk_pct is None else risk_pct
        rp = min(rp, MAX_RISK_PCT) if isinstance(rp, (int, float)) and math.isfinite(rp) and rp > 0 else 0.0
        risk_usd = acct.balance * rp                     # هدف المخاطرة ضمن القاعدة (حتى 1%) مهما كانت القيمة المُدخلة
        min_loss = acct.min_lot * lpl
        rec.candidate = {
            "side": side, "entry_lo": entry_lo, "entry_hi": entry_hi, "px": px, "fill_px": fill, "sl": stop, "tps": tps,
            "stop_dist": risk_dist,                      # مسافة الوقف من أسوأ طرف في منطقة الدخول (تُحسب عليها المخاطرة)
            "score": rec.score, "quality": rec.quality, "risk_target_usd": risk_usd,
            "lot_needed": risk_usd / lpl if lpl > 0 else 0.0,            # اللوت الذي تسمح به قاعدة المخاطرة (قبل التقريب للأسفل)
            "min_lot": acct.min_lot, "min_lot_loss_usd": min_loss,       # خسارة أقل لوت عند الوقف (سبريد وعمولة ضمنًا)
            "min_lot_risk_pct": (min_loss / acct.balance) if acct.balance > 0 else None,
            "lot": sz.lot if sz.ok else 0.0, "refused_by": list(dict.fromkeys(rec.veto_codes)), "hypothetical": True}
        return rec

    eco = trade_economics(acct, side, fill, stop, tps, sz.lot)
    rec.decision, rec.trade_type = side, "يومية قصيرة المدى (Day/Scalp)"
    rec.entry_lo, rec.entry_hi = entry_lo, entry_hi
    rec.sl, rec.tps, rec.lot = stop, tps, sz.lot
    rec.loss_usd, rec.profit_usd, rec.rr = eco.loss_at_sl, eco.profit_at_tp, eco.rr
    rec.usd_per_point = sz.lot * acct.contract_size
    rec.cost_usd = (acct.spread * acct.contract_size + acct.commission_per_lot) * sz.lot
    rec.valid_until = now + timedelta(minutes=60)
    # النص يصف ما تطبّقه المتابعة الورقية فعلًا (btcpro/ledger.py وbtcpro/monitor.py)، لا أكثر.
    rec.confirm = ["المتابعة الورقية تفعّل الدخول عند أول تداول داخل منطقة الدخول بعد الإصدار، وتحسبه عند أسوأ طرف فيها",
                   "تحقق من سعر Exness الفعلي (فرق ≤ 0.1%) قبل أي قرار"]
    rec.cancel = [f"كسر {stop:,.2f} قبل الدخول", "مرور ساعة دون تفعيل"]
    if events is None:                                   # لا تقويم متصل: لا فيتو أخبار ولا إلغاء بسببها، ويُقال ذلك صراحة
        rec.confirm.append("لا تقويم اقتصادي متصل بالمراقب: فيتو الأخبار غير مفعّل. راجع الأحداث عالية التأثير بنفسك قبل أي قرار")
    else:
        rec.cancel.insert(1, "اقتراب حدث اقتصادي عالي التأثير (قبله بساعة) والتوصية لم تتفعّل")
    return rec
