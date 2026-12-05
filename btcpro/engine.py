"""محرك التوصيات الحتمي (بلا نموذج لغوي). يرفض (WAIT) عند أي فيتو.
البيانات: frames = {'5m','15m','1h','4h','1D'} DataFrames مغلقة الشموع فقط."""
from __future__ import annotations
from datetime import datetime, timedelta
import pandas as pd
from .config import Account
from .indicators import ema, rsi, atr, adx
from .structure import market_structure, liquidity_sweep, fair_value_gaps, order_block
from .risk import lot_size, trade_economics, RiskGuard
from .recommendation import Recommendation

TF_MIN = {"5m": 5, "15m": 15, "1h": 60, "4h": 240, "1D": 1440}
R_MULTS = (1.0, 2.0, 3.0)


def trend_of(df: pd.DataFrame) -> int:
    """+1 صاعد، -1 هابط، 0 عرضي: المتوسطات + بنية السوق."""
    c = df["close"]; e20, e50 = ema(c, 20).iloc[-1], ema(c, 50).iloc[-1]
    ms = market_structure(df)["trend"]
    s = (1 if e20 > e50 else -1) + (1 if c.iloc[-1] > e20 else -1) + {"up": 1, "down": -1, "range": 0}[ms]
    return 1 if s >= 2 else -1 if s <= -2 else 0


def analyze(frames: dict, acct: Account, now: datetime, last_price: float, *, guard: RiskGuard | None = None,
            events: list | None = None, price_source: str = "TradingView", risk_pct: float | None = None,
            rec_id: str | None = None) -> Recommendation:
    now_ts = pd.Timestamp(now)
    rid = rec_id or now.strftime("%Y%m%d-%H%M%S")
    rec = Recommendation(id=rid, ts=now, decision="WAIT", symbol=acct.symbol, price=last_price,
                         price_source=price_source, price_time=now)
    veto, reasons = rec.vetoes, rec.reasons

    # ---- فيتو البيانات القديمة
    for tf in ("15m", "1h"):
        df = frames.get(tf)
        if df is None or len(df) < 60:
            veto.append(f"بيانات {tf} غير كافية"); return rec
        if now_ts - (df.index[-1] + pd.Timedelta(minutes=TF_MIN[tf])) > pd.Timedelta(minutes=2 * TF_MIN[tf]):
            veto.append(f"بيانات {tf} قديمة: آخر شمعة {df.index[-1]}"); return rec
    # ---- أخبار عالية التأثير
    for ev in events or []:
        dt = (ev["time"] - now).total_seconds() / 60
        if -30 <= dt <= 60:
            rec.news.append(f"{ev['title']} بعد {dt:.0f} دقيقة" if dt >= 0 else f"{ev['title']} قبل {-dt:.0f} دقيقة")
    if rec.news:
        veto.append("حدث اقتصادي عالي التأثير قريب: لا دخول قبله بساعة ولا بعده بنصف ساعة")
    # ---- حواجز الخسارة
    if guard is not None:
        ok, why = guard.allowed(now.strftime("%Y-%m-%d"))
        if not ok: veto.append(why)

    f15, f1h, f4h = frames["15m"], frames["1h"], frames["4h"]
    f1d = frames.get("1D")
    t4, t1, td = trend_of(f4h), trend_of(f1h), trend_of(f1d) if f1d is not None and len(f1d) > 55 else 0
    side_n = t4 if t4 == t1 else 0
    if side_n == 0:
        veto.append("اتجاه 4h و1h غير متفقين أو عرضي: لا توصيات عكس الاتجاه")
    if veto: return rec
    side = "BUY" if side_n > 0 else "SELL"
    if td == -side_n:
        veto.append("الاتجاه اليومي يعاكس الإطارين 4h/1h"); return rec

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
        veto.append(f"إرهاق: RSI(4h)={rsi4h:.0f} يرفع خطر الارتداد ضد الصفقة"); return rec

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
        veto.append(f"توافق الإشارات غير كافٍ ({score}/6 على 15m)"); rec.reasons = reasons; return rec
    rec.quality = "عالية" if score >= 5 else "متوسطة"

    # ---- الوقف والأهداف
    sw = ms15["swing_low_recent"] if side == "BUY" else ms15["swing_high_recent"]
    if side == "BUY":
        stop = min(sw if sw else px - 1.2 * a15, px - 1.0 * a15) - 0.3 * a15
    else:
        stop = max(sw if sw else px + 1.2 * a15, px + 1.0 * a15) + 0.3 * a15
    dist = abs(px - stop)
    if dist > 3.0 * a15:
        veto.append(f"وقف الخسارة واسع ({dist:,.0f}$ > 3×ATR)"); return rec
    if acct.spread > 0.1 * dist:
        veto.append(f"السبريد {acct.spread} يتجاوز 10% من مسافة الوقف"); return rec
    sz = lot_size(acct, px, stop, risk_pct)
    if not sz.ok:
        veto.append("رفض إدارة المخاطر: " + sz.reason); return rec

    tps = [px + (m * dist if side == "BUY" else -m * dist) for m in R_MULTS]
    eco = trade_economics(acct, side, px, stop, tps, sz.lot)
    rec.decision, rec.trade_type = side, "يومية قصيرة المدى (Day/Scalp)"
    rec.entry_lo, rec.entry_hi = px - 0.25 * a15, px + 0.25 * a15
    rec.sl, rec.tps, rec.lot = stop, tps, sz.lot
    rec.loss_usd, rec.profit_usd, rec.rr = eco.loss_at_sl, eco.profit_at_tp, eco.rr
    rec.usd_per_point = sz.lot * acct.contract_size
    rec.cost_usd = (acct.spread * acct.contract_size + acct.commission_per_lot) * sz.lot
    rec.valid_until = now + timedelta(minutes=60)
    rec.confirm = [f"إغلاق شمعة 5m في اتجاه الصفقة داخل منطقة الدخول", "تحقق من سعر Exness الفعلي (فرق ≤ 0.1%) قبل الدخول"]
    rec.cancel = [f"كسر {stop:,.2f} قبل الدخول", "اقتراب حدث اقتصادي عالي التأثير", "مرور ساعة دون تفعيل", "انعكاس بنية 15m (CHoCH)"]
    return rec
