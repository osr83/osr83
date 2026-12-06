from __future__ import annotations
from dataclasses import dataclass, field, asdict, fields
from datetime import datetime, timedelta, timezone
from . import UAE_OFFSET_HOURS

UAE = timezone(timedelta(hours=UAE_OFFSET_HOURS))

# نضج الاستراتيجية: كل توصية "تجريبية" ما لم تُسجَّل استراتيجيتها معتمدةً في research/approved_strategies.json
# (انظر btcpro/paper.py). السجل يبدأ فارغًا: لم تجتز أي استراتيجية بوابات docs/RESEARCH_PROTOCOL.md بعد.
EXPERIMENTAL = "تجريبية — غير مثبتة"
APPROVED = "معتمدة"
DEFAULT_STRATEGY_ID = "mtf_confluence_v1"       # محرك btcpro/engine.py: توافق 4h/1h + بنية 15m

# ------------------------------------------------------------------ رموز الفيتو (للآلة)
# أسماء إنجليزية ثابتة يقرؤها السجل والمراقب واللوحة والعدّادات. النص العربي في Recommendation.vetoes للعرض فقط
# ولا يُطابَق برمجيًا في أي مكان. القائمتان متوازيتان: veto_codes[i] هو رمز vetoes[i].
DATA_INSUFFICIENT, DATA_STALE = "DATA_INSUFFICIENT", "DATA_STALE"
TREND_DISAGREE, DAILY_OPPOSES, EXHAUSTION = "TREND_DISAGREE", "DAILY_OPPOSES", "EXHAUSTION"
LOW_CONFLUENCE, STOP_TOO_WIDE, STOP_INVALID = "LOW_CONFLUENCE", "STOP_TOO_WIDE", "STOP_INVALID"
NEWS, RISK_GUARD, SPREAD_TOO_WIDE = "NEWS", "RISK_GUARD", "SPREAD_TOO_WIDE"
RISK_MIN_LOT, RISK_LEVERAGE, RISK_MARGIN = "RISK_MIN_LOT", "RISK_LEVERAGE", "RISK_MARGIN"
PRICE_GATE, LEDGER_ERROR = "PRICE_GATE", "LEDGER_ERROR"
# نسبة مخاطرة خارج القاعدة (أكثر من 1% أو غير موجبة)، وسعر حي تجاوز الوقف أو الهدف الأول قبل الإصدار
RISK_PCT_INVALID, PRICE_MOVED = "RISK_PCT_INVALID", "PRICE_MOVED"
# إعداد وُجد ولم يصدر لأن المراقب يمنع التكرار: توصية مفتوحة في السجل، أو فترة تهدئة بعد آخر إصدار في الاتجاه نفسه
SUPPRESSED_OPEN, SUPPRESSED_COOLDOWN = "SUPPRESSED_OPEN", "SUPPRESSED_COOLDOWN"

# لا إعداد صفقة أصلًا: المحرك يتوقف عندها ولا يبني مرشحًا.
NO_SETUP_CODES = frozenset({DATA_INSUFFICIENT, DATA_STALE, TREND_DISAGREE, DAILY_OPPOSES, EXHAUSTION, LOW_CONFLUENCE,
                            STOP_TOO_WIDE, STOP_INVALID})
# وُجد إعداد فني كامل ثم رُفض: يُسجَّل معه "الإعداد المرشح" (Recommendation.candidate).
REFUSAL_CODES = frozenset({NEWS, RISK_GUARD, SPREAD_TOO_WIDE, RISK_MIN_LOT, RISK_LEVERAGE, RISK_MARGIN, PRICE_GATE,
                           RISK_PCT_INVALID, PRICE_MOVED, SUPPRESSED_OPEN, SUPPRESSED_COOLDOWN})
VETO_CODES = NO_SETUP_CODES | REFUSAL_CODES | {LEDGER_ERROR}
# وصف عربي قصير لكل رمز (للّوحة والتقارير). النص المفصّل بأرقامه يبقى في vetoes.
VETO_AR = {
    DATA_INSUFFICIENT: "بيانات غير كافية", DATA_STALE: "بيانات قديمة", TREND_DISAGREE: "اتجاه 4h و1h غير متفقين",
    DAILY_OPPOSES: "الاتجاه اليومي معاكس", EXHAUSTION: "إرهاق الاتجاه (RSI 4h)", LOW_CONFLUENCE: "توافق الإشارات غير كافٍ",
    STOP_TOO_WIDE: "وقف الخسارة واسع", STOP_INVALID: "تعذر حساب وقف الخسارة", NEWS: "حدث اقتصادي قريب",
    RISK_GUARD: "حاجز المخاطر (خسارة يومية/تراجع/خسائر متتالية)", SPREAD_TOO_WIDE: "السبريد واسع",
    RISK_MIN_LOT: "أقل لوت يتجاوز المخاطرة المسموحة", RISK_LEVERAGE: "الرافعة الفعلية تتجاوز الحد",
    RISK_MARGIN: "الهامش المطلوب كبير", PRICE_GATE: "بوابة السعر (تيك قديم أو فرق عن المرجع)",
    LEDGER_ERROR: "تعذر تسجيل التوصية في السجل",
    RISK_PCT_INVALID: "نسبة المخاطرة خارج القاعدة (أكثر من 1%)", PRICE_MOVED: "السعر الحي تجاوز الوقف أو الهدف الأول",
    SUPPRESSED_OPEN: "توصية مفتوحة في السجل: لا توصية ثانية", SUPPRESSED_COOLDOWN: "فترة تهدئة بعد آخر توصية",
}

_SOURCE_AR = {"binance-public": "Binance (BTCUSDT)", "synthetic": "بيانات اصطناعية للمحاكاة (ليست أسعار سوق)",
              "csv": "ملف CSV محلي", "": "مصدر غير محدد"}


def uae(ts) -> str:
    return ts.astimezone(UAE).strftime("%Y-%m-%d %H:%M") + " (الإمارات)"


def is_exness_source(price_source: str | None) -> bool:
    return str(price_source or "").strip().lower().startswith("exness")


def source_notice(price_source: str | None) -> str:
    """سطر تنبيه يُلحق بكل رسالة حين لا يكون السعر من Exness. نص فارغ إذا كان المصدر Exness."""
    if is_exness_source(price_source):
        return ""
    src = str(price_source or "").strip()
    return (f"⚠️ الأسعار من {_SOURCE_AR.get(src.lower(), src)} وليست أسعار Exness. "
            "قد تختلف عن سعر منصتك؛ طابق السعر في Exness قبل أي قرار.")


@dataclass
class Recommendation:
    id: str
    ts: datetime
    decision: str                       # BUY / SELL / WAIT
    symbol: str = "BTCUSD"
    price: float = 0.0
    price_source: str = ""
    price_time: datetime | None = None
    trade_type: str = ""
    entry_lo: float = 0.0
    entry_hi: float = 0.0
    sl: float = 0.0
    tps: list = field(default_factory=list)
    lot: float = 0.0
    loss_usd: float = 0.0
    usd_per_point: float = 0.0          # lot × contract_size
    cost_usd: float = 0.0               # سبريد + عمولة للصفقة كاملة
    profit_usd: list = field(default_factory=list)
    rr: list = field(default_factory=list)
    quality: str = ""                   # عالية / متوسطة / ضعيفة
    score: int = 0
    reasons: list = field(default_factory=list)
    confirm: list = field(default_factory=list)
    cancel: list = field(default_factory=list)
    vetoes: list = field(default_factory=list)       # أسباب الرفض بالعربية (للعرض)
    veto_codes: list = field(default_factory=list)   # الرموز المقابلة لها بالترتيب نفسه (للآلة)
    # الإعداد المرشح: يُملأ فقط حين وُجد إعداد فني كامل ثم رُفض (رموزه كلها من REFUSAL_CODES).
    # مفاتيحه: side, entry_lo, entry_hi, px (منتصف المنطقة), fill_px (أسوأ طرف في المنطقة: سعر الدخول المحسوب),
    # sl, tps, stop_dist (مسافة الوقف من أسوأ طرف: هي التي تُحسب عليها المخاطرة), score, quality, risk_target_usd,
    # lot_needed (اللوت الذي تسمح به قاعدة المخاطرة قبل التقريب), min_lot, min_lot_loss_usd (خسارة أقل لوت عند الوقف),
    # min_lot_risk_pct, lot (اللوت الذي كان سيصدر؛ صفر إن رفضته إدارة المخاطر), refused_by (الرموز), hypothetical=True.
    candidate: dict | None = None
    news: list = field(default_factory=list)
    valid_until: datetime | None = None
    kind: str = "virtual"               # virtual / real (يحدده المستخدم يدويًا)
    strategy_id: str = DEFAULT_STRATEGY_ID
    maturity: str = EXPERIMENTAL        # لا يصير "معتمدة" إلا عبر سجل الاعتماد (btcpro.paper.maturity_of)

    def veto(self, code: str, text: str) -> None:
        """يضيف سبب رفض: الرمز للآلة والنص العربي للعرض، معًا دائمًا."""
        self.veto_codes.append(code); self.vetoes.append(text)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("ts", "price_time", "valid_until"):
            d[k] = d[k].isoformat() if d[k] else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Recommendation":
        """عكس to_dict (لقراءة توصية محفوظة في السجل كما صدرت). المفاتيح غير المعروفة تُتجاهل."""
        names = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in names}
        for k in ("ts", "price_time", "valid_until"):
            if isinstance(kw.get(k), str):
                kw[k] = datetime.fromisoformat(kw[k])
        return cls(**kw)


def _lines(title, items):
    return [f"\n{title}"] + [f"• {x}" for x in items] if items else []


def format_ar(r: Recommendation) -> str:
    head = {"BUY": "🟢 شراء BUY", "SELL": "🔴 بيع SELL", "WAIT": "⚪ انتظار WAIT"}[r.decision]
    out = [f"*{r.symbol}* — {head}", f"السعر: {r.price:,.2f} ({r.price_source})",
           f"الوقت: {uae(r.ts)}", f"النوع: {'افتراضية (محاكاة)' if r.kind == 'virtual' else 'فعلية'}",
           f"الاستراتيجية: {r.strategy_id} — {r.maturity}"]
    notice = source_notice(r.price_source)
    if r.decision == "WAIT":
        out += _lines("سبب الانتظار:", r.vetoes or r.reasons)
        out += _lines("الأخبار:", r.news)
        if notice: out.append("\n" + notice)
        return "\n".join(out)
    out += [f"نوع الصفقة: {r.trade_type}", f"جودة الإشارة: {r.quality} (نقاط التوافق {r.score})",
            f"منطقة الدخول: {r.entry_lo:,.2f} – {r.entry_hi:,.2f}", f"وقف الخسارة: {r.sl:,.2f}"]
    for i, tp in enumerate(r.tps):
        out.append(f"الهدف {i + 1}: {tp:,.2f}  (ربح صافٍ {r.profit_usd[i]:+.2f}$ | R:R {r.rr[i]:.2f})")
    out += [f"اللوت: {r.lot:.2f}", f"الخسارة المحتملة عند الوقف: -{r.loss_usd:.2f}$ (بعد السبريد)",
            f"الصلاحية حتى: {uae(r.valid_until)}"]
    out += _lines("الأسباب:", r.reasons) + _lines("شروط التأكيد:", r.confirm) + _lines("شروط الإلغاء:", r.cancel)
    out += _lines("الأخبار:", r.news)
    out.append("\n⚠️ تحليل فقط وليس تنفيذًا. جودة الإشارة ليست احتمال نجاح مثبتًا.")
    if r.maturity != APPROVED:
        out.append("⚠️ الاستراتيجية تجريبية: لم تثبت ربحيتها في أي اختبار. للتداول الورقي فقط، لا لمال حقيقي.")
    if notice: out.append(notice)
    return "\n".join(out)
