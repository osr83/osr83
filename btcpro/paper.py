"""التداول الورقي: رصيد افتراضي قابل للتعديل، نضج الاستراتيجيات، وإعداد الصفقة المرفوضة.

- الرصيد الورقي (paper_balance في الإعداد، الافتراضي 1000) مستقل عن رصيد الحساب الحقيقي. لا شيء هنا ينفّذ صفقة.
- كل ضبط للرصيد وكل "إقرار توقف" يُلحق بسجل القرارات (لا يُعدَّل)، فلا يمكن إخفاء تراجع بتغيير الرصيد خلسة.
- حواجز المخاطر (خسارة يومية، تراجع من القمة، خسائر متتالية) تُستعاد من السجل بعد إعادة التشغيل:
  إيقاف البرنامج وتشغيله لا يمحو توقفًا فرضته القواعد.
- كل توصية تحمل strategy_id ونضجًا: "تجريبية — غير مثبتة" إلا إذا سُجّلت الاستراتيجية في
  research/approved_strategies.json مع البوابات السبع كلها (docs/RESEARCH_PROTOCOL.md). السجل يبدأ فارغًا.
"""
from __future__ import annotations
import json, math
from datetime import datetime, timezone
from pathlib import Path
from .config import Account, ROOT
from .recommendation import APPROVED, DEFAULT_STRATEGY_ID, EXPERIMENTAL, Recommendation
from .risk import RiskGuard, lot_size

REGISTRY_PATH = ROOT / "research" / "approved_strategies.json"
REQUIRED_GATES = [1, 2, 3, 4, 5, 6, 7]            # بوابات الاعتماد في بروتوكول البحث، كلها إلزامية

# نتائج دورة القرار (عمود outcome في جدول decisions)
ISSUED, WAIT, REJECTED, PRICE_GATE = "ISSUED", "WAIT", "REJECTED", "PRICE_GATE"
SUPPRESSED_OPEN, SUPPRESSED_COOLDOWN = "SUPPRESSED_OPEN", "SUPPRESSED_COOLDOWN"
PAPER_START, HALT_ACK = "PAPER_START", "RISK_HALT_ACK"

# "هل وُجد إعداد ثم رُفض؟" يُحسم من بنية نتيجة المحرك (Recommendation.candidate ورموز veto_codes)،
# لا من مطابقة النص العربي. النص للعرض فقط.


# ------------------------------------------------------------------ سجل الاعتماد
def load_registry(path: str | Path = REGISTRY_PATH) -> dict:
    """{strategy_id: entry} للاستراتيجيات المعتمدة فقط. أي خلل في الملف أو نقص في المدخل => غير معتمدة."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    items = raw.get("approved") if isinstance(raw, dict) else None
    out = {}
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        sid, gates = it.get("strategy_id"), it.get("gates_passed")
        if (isinstance(sid, str) and sid.strip() and it.get("approved_on") and it.get("evidence")
                and isinstance(gates, list) and sorted(set(g for g in gates if isinstance(g, int))) == REQUIRED_GATES):
            out[sid] = it
    return out


def maturity_of(strategy_id: str, path: str | Path = REGISTRY_PATH) -> str:
    return APPROVED if strategy_id in load_registry(path) else EXPERIMENTAL


def stamp(rec: Recommendation, strategy_id: str = DEFAULT_STRATEGY_ID, registry_path: str | Path = REGISTRY_PATH) -> Recommendation:
    """يضع معرّف الاستراتيجية ونضجها على التوصية (يُستدعى لكل نتيجة تحليل، ومنها WAIT)."""
    rec.strategy_id = strategy_id
    rec.maturity = maturity_of(strategy_id, registry_path)
    return rec


# ------------------------------------------------------------------ إعداد الصفقة (الصادر والمرفوض)
def worst_fill(side: str, entry_lo: float, entry_hi: float) -> float:
    """أسوأ سعر دخول داخل منطقة الدخول المعلنة: أعلاها للشراء وأدناها للبيع. عليه تُحسب المخاطرة واللوت والخسارة،
    لأن المتابعة الورقية تفعّل الدخول عنده (btcpro/ledger.py)."""
    return entry_hi if side == "BUY" else entry_lo


def setup_of(rec: Recommendation) -> dict | None:
    """ملخص إعداد صفقة من توصية BUY/SELL. None لنتيجة WAIT. stop_dist = مسافة الوقف من أسوأ طرف في منطقة الدخول."""
    if rec.decision not in ("BUY", "SELL"):
        return None
    px = (rec.entry_lo + rec.entry_hi) / 2
    fill = worst_fill(rec.decision, rec.entry_lo, rec.entry_hi)
    return {"side": rec.decision, "px": px, "fill_px": fill, "entry_lo": rec.entry_lo, "entry_hi": rec.entry_hi, "sl": rec.sl,
            "tps": list(rec.tps), "stop_dist": abs(fill - rec.sl), "score": rec.score, "quality": rec.quality,
            "lot": rec.lot, "loss_usd": rec.loss_usd, "valid_until": rec.valid_until.isoformat() if rec.valid_until else None}


def candidate_setup(rec: Recommendation) -> dict | None:
    """الإعداد المرفوض كما بناه المحرك في المرور نفسه (rec.candidate) بمفاتيح setup_of نفسها مع حقول المخاطر.
    None إذا لم يوجد إعداد (رموز الرفض كلها من نوع "لا إعداد") أو كانت النتيجة توصية صادرة."""
    c = rec.candidate if rec.decision == "WAIT" else None
    if not isinstance(c, dict):
        return None
    s = {k: c.get(k) for k in ("side", "px", "fill_px", "entry_lo", "entry_hi", "sl", "stop_dist", "score", "quality")}
    s.update(tps=list(c.get("tps") or []), lot=c.get("lot") or 0.0, loss_usd=c.get("loss_usd"), valid_until=c.get("valid_until"),
             hypothetical=True, risk_target_usd=c.get("risk_target_usd"), lot_needed=c.get("lot_needed"),
             min_lot=c.get("min_lot"), min_lot_loss_usd=c.get("min_lot_loss_usd"), min_lot_risk_pct=c.get("min_lot_risk_pct"),
             refused_by=list(c.get("refused_by") or dict.fromkeys(rec.veto_codes)))
    return s


def probe_setup(frames: dict, acct: Account, now: datetime, price: float, rec: Recommendation, *,
                risk_pct: float | None = None, analyze_fn=None) -> dict | None:
    """الطريقة القديمة (للتوصيات التي لا تحمل رموزًا، وللمقارنة في الاختبارات): يُعاد تشغيل المحرك بحساب "متساهل"
    (رصيد ضخم، بلا سبريد ولا حد أدنى للوت، بلا حواجز ولا أخبار). إن أخرج BUY/SELL فالإعداد الفني موجود."""
    if analyze_fn is None:
        from .engine import analyze as analyze_fn
    probe_acct = acct.with_(balance=1e15, leverage=10 ** 6, min_lot=1e-8, lot_step=1e-8, max_lot=1e15, spread=0.0,
                            commission_per_lot=0.0, max_effective_leverage=1e15)
    try:
        p = analyze_fn(frames, probe_acct, now, price, guard=None, events=None, rec_id=rec.id)
    except Exception:
        return None
    s = setup_of(p)
    if s is None:
        return None
    sz = lot_size(acct, s["fill_px"], s["sl"], risk_pct) if acct.balance > 0 else None   # حكم إدارة المخاطر على الحساب الفعلي
    s.update(lot=sz.lot if sz and sz.ok else 0.0, loss_usd=None, valid_until=None, hypothetical=True,
             risk_target_usd=sz.risk_usd_target if sz else None,
             min_lot_loss_usd=(acct.min_lot * (s["stop_dist"] + acct.spread) * acct.contract_size
                               + acct.min_lot * acct.commission_per_lot))
    return s


def would_be_setup(frames: dict, acct: Account, now: datetime, price: float, rec: Recommendation, *,
                   risk_pct: float | None = None, analyze_fn=None) -> dict | None:
    """الإعداد الذي كان سيصدر لولا فيتو المخاطر/الأخبار/الحواجز/السبريد. None إذا لم يوجد إعداد أصلًا.
    المحرك يبني الإعداد المرشح في المرور نفسه (rec.candidate)، فلا مطابقة نصية ولا تشغيل ثانٍ.
    توصية بلا رموز (كائن قديم يحمل نصًا فقط) تُفحص بالطريقة القديمة probe_setup، بلا مطابقة نصية أيضًا."""
    if rec.decision != "WAIT":
        return setup_of(rec)
    if rec.candidate is not None:
        return candidate_setup(rec)
    if rec.veto_codes or not rec.vetoes:
        return None                                       # المحرك حكم بالرموز: لا إعداد
    return probe_setup(frames, acct, now, price, rec, risk_pct=risk_pct, analyze_fn=analyze_fn)


# ------------------------------------------------------------------ الحساب الورقي
def _dt(v) -> datetime:
    d = datetime.fromisoformat(str(v))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


class PaperAccount:
    """رصيد افتراضي + حواجز مخاطر مبنية من السجل. mode: 'paper' (paper_balance) أو 'account' (رصيد الحساب في الإعداد).
    في الحالتين التوصيات افتراضية: الفرق فقط في الرصيد الذي يُحسب عليه اللوت والحدود."""

    def __init__(self, ledger, base: Account, *, mode: str = "paper", balance: float | None = None,
                 now: datetime | None = None, reset: bool = False):
        if mode not in ("paper", "account"):
            raise ValueError("mode must be 'paper' or 'account'")
        start = float(balance if balance is not None else (base.paper_balance if mode == "paper" else base.balance))
        if not (math.isfinite(start) and start > 0):
            raise ValueError("الرصيد الورقي يجب أن يكون رقمًا موجبًا")
        self.led, self.mode, self.start_balance = ledger, mode, start
        self.base = base.with_(balance=start)
        self.guard = RiskGuard(self.base)
        self.epoch_seq, self.new_epoch = self._ensure_epoch(now or datetime.now(timezone.utc), reset)
        self.restore()

    def _last_epoch(self):
        return self.led.db.execute("select seq, ts, mode, balance from decisions where kind='ACCOUNT' and outcome=? "
                                   "order by seq desc limit 1", (PAPER_START,)).fetchone()

    def _ensure_epoch(self, now: datetime, reset: bool) -> tuple[int, bool]:
        """فترة ورقية جديدة تبدأ عند أول تشغيل، أو تغيّر الرصيد/الوضع، أو طلب إعادة ضبط صريح. تُسجَّل في السجل."""
        last = self._last_epoch()
        if last is not None and not reset and last["mode"] == self.mode and abs((last["balance"] or 0) - self.start_balance) < 1e-9:
            return last["seq"], False
        prev = {"previous_balance": last["balance"], "previous_mode": last["mode"]} if last is not None else {}
        seq = self.led.record_decision(now, kind="ACCOUNT", mode=self.mode, decision="NONE", outcome=PAPER_START,
                                       balance=self.start_balance, equity=self.start_balance,
                                       extra={**prev, "reset": bool(reset)})
        return seq, True

    def restore(self) -> None:
        """يعيد بناء الحواجز من الصفقات المغلقة في الفترة الحالية (بترتيب إغلاقها) ومن إقرارات التوقف.
        "في الفترة الحالية" = صدرت بعد بداية الفترة (فترة الإصدار). صفقة صدرت في فترة سابقة وأُغلقت بعد إعادة الضبط
        تبقى في السجل والتقارير ولا تدخل رصيد الفترة الجديدة ولا حواجزها، هنا وفي التشغيل الحي (Monitor._on_event).
        يوم الخسارة اليومية = يوم إغلاق الصفقة بتوقيت UTC، هنا وفي التشغيل الحي."""
        g = self.guard = RiskGuard(self.base)
        items = []
        for r in self.led.db.execute(
                "select r.pnl, r.closed_ts from recs r join decisions d on d.rec_id = r.id and d.outcome = ? "
                "where d.seq > ? and r.status like 'CLOSED_%' and r.pnl is not null", (ISSUED, self.epoch_seq)):
            items.append((_dt(r["closed_ts"]), 0, r["pnl"]))
        for a in self.led.db.execute("select ts from decisions where kind='ACCOUNT' and outcome=? and seq > ?",
                                     (HALT_ACK, self.epoch_seq)):
            items.append((_dt(a["ts"]), 1, None))
        for when, is_ack, pnl in sorted(items, key=lambda x: (x[0], x[1])):
            if is_ack:
                g.consec_losses = 0
            else:
                g.record(pnl, when.astimezone(timezone.utc).strftime("%Y-%m-%d"))

    @property
    def equity(self) -> float:
        return self.guard.equity

    def sizing_account(self, spread: float | None = None) -> Account:
        """الحساب الذي يُحسب عليه اللوت: الرصيد الورقي الحالي (البداية + صافي الصفقات المغلقة)، لا رصيد البداية."""
        kw = {"balance": max(self.guard.equity, 0.01)}
        if spread is not None and math.isfinite(spread) and spread > 0:
            kw["spread"] = float(spread)
        return self.base.with_(**kw)

    def halted(self, now: datetime) -> tuple[bool, str]:
        ok, why = self.guard.allowed(now.strftime("%Y-%m-%d"))
        return (not ok), why

    def ack_halt(self, now: datetime, note: str = "") -> bool:
        """إقرار يدوي بمراجعة توقف "الخسائر المتتالية": يصفّر العدّاد ويُسجَّل. لا يرفع توقف التراجع من القمة
        (ذاك يحتاج فترة ورقية جديدة برصيد جديد) ولا حد الخسارة اليومية (يُرفع في اليوم التالي)."""
        if self.guard.consec_losses < self.base.max_consecutive_losses:
            return False
        self.led.record_decision(now, kind="ACCOUNT", mode=self.mode, decision="NONE", outcome=HALT_ACK,
                                 balance=self.start_balance, equity=self.guard.equity,
                                 extra={"consecutive_losses": self.guard.consec_losses, "note": note})
        self.guard.consec_losses = 0
        return True

    def summary_ar(self) -> str:
        g, label = self.guard, ("الرصيد الورقي" if self.mode == "paper" else "رصيد الحساب (من الإعداد)")
        dd = (g.peak - g.equity) / g.peak if g.peak else 0.0
        return (f"{label}: بداية {self.start_balance:,.2f}$ | الآن {g.equity:,.2f}$ ({g.equity - self.start_balance:+,.2f}$) | "
                f"تراجع من القمة {dd:.1%} | خسائر متتالية {g.consec_losses}")
