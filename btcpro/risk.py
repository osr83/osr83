"""إدارة المخاطر: حجم اللوت، الاقتصاد الصافي للصفقة، وحواجز الخسارة اليومية.
القاعدة: إذا لم يسمح الحد الأدنى للوت بالمخاطرة المحددة => رفض (لا تقريب لأعلى أبدًا).
نسبة المخاطرة لكل صفقة محصورة في (0، 1%]: أي قيمة خارجها تُرفض هنا مهما كان مصدرها (الإعداد، الوسيط، سطر الأوامر).
يوم حد الخسارة اليومية هو اليوم التقويمي بتوقيت UTC (يبدأ 04:00 بتوقيت الإمارات)، ويُؤخذ من وقت إغلاق الصفقة."""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from .config import Account, MAX_RISK_PCT, risk_pct_error


@dataclass
class Sizing:
    ok: bool
    lot: float = 0.0
    risk_usd_target: float = 0.0
    loss_at_sl: float = 0.0          # الخسارة الفعلية عند وقف الخسارة شاملة السبريد والعمولة
    actual_risk_pct: float = 0.0
    margin: float = 0.0
    notional: float = 0.0
    reason: str = ""
    code: str = ""                   # رمز رفض صريح حين لا تكفي الحقول لتمييزه (مثل RISK_PCT_INVALID)


def _floor_step(x: float, step: float) -> float:
    return math.floor(round(x / step, 9)) * step


def loss_per_lot(acct: Account, entry: float, stop: float) -> float:
    """خسارة لوت واحد عند الوقف: المسافة + السبريد + العمولة."""
    return (abs(entry - stop) + acct.spread) * acct.contract_size + acct.commission_per_lot


def lot_size(acct: Account, entry: float, stop: float, risk_pct: float | None = None) -> Sizing:
    rp = acct.risk_pct if risk_pct is None else risk_pct
    bad = risk_pct_error(rp)
    if bad:                                              # فشل مغلق: لا لوت لنسبة مخاطرة خارج القاعدة
        return Sizing(False, reason=bad, code="RISK_PCT_INVALID")
    risk_usd = acct.balance * rp
    lpl = loss_per_lot(acct, entry, stop)
    if abs(entry - stop) <= 0:
        return Sizing(False, reason="مسافة وقف الخسارة صفر")
    raw = risk_usd / lpl
    lot = _floor_step(raw, acct.lot_step)
    if lot < acct.min_lot - 1e-12:
        min_loss = acct.min_lot * lpl
        return Sizing(False, 0.0, risk_usd, min_loss, min_loss / acct.balance,
                      reason=(f"الحد الأدنى للوت {acct.min_lot} يعني خسارة {min_loss:.2f}$ "
                              f"({min_loss / acct.balance:.1%} من الرصيد) عند الوقف، "
                              f"والمسموح {risk_usd:.2f}$ ({rp:.1%})"))
    lot = min(lot, acct.max_lot)
    notional = lot * acct.contract_size * entry
    margin = notional / acct.leverage
    if notional / acct.balance > acct.max_effective_leverage:
        cap = _floor_step(acct.max_effective_leverage * acct.balance / (acct.contract_size * entry), acct.lot_step)
        if cap < acct.min_lot - 1e-12:
            return Sizing(False, 0.0, risk_usd, 0.0, 0.0,
                          reason=f"الرافعة الفعلية تتجاوز {acct.max_effective_leverage:g}x حتى بأقل لوت")
        lot = cap; notional = lot * acct.contract_size * entry; margin = notional / acct.leverage
    if margin > acct.balance * 0.5:
        return Sizing(False, reason=f"الهامش المطلوب {margin:.2f}$ يتجاوز 50% من الرصيد")
    loss = lot * lpl
    return Sizing(True, lot, risk_usd, loss, loss / acct.balance, margin, notional)


@dataclass
class Economics:
    loss_at_sl: float
    profit_at_tp: list = field(default_factory=list)
    rr: list = field(default_factory=list)


def trade_economics(acct: Account, side: str, entry: float, stop: float, tps: list[float], lot: float) -> Economics:
    cost = acct.spread * acct.contract_size * lot + acct.commission_per_lot * lot
    loss = abs(entry - stop) * acct.contract_size * lot + cost
    profits, rrs = [], []
    for tp in tps:
        gross = (tp - entry if side == "BUY" else entry - tp) * acct.contract_size * lot
        net = gross - cost
        profits.append(net); rrs.append(net / loss if loss else 0.0)
    return Economics(loss, profits, rrs)


class RiskGuard:
    """حواجز: خسارة يومية، تراجع من القمة، خسائر متتالية. لا ترفع المخاطرة تلقائيًا أبدًا."""
    def __init__(self, acct: Account):
        self.acct = acct
        self.equity = acct.balance
        self.peak = acct.balance
        self.day = None
        self.day_start_equity = acct.balance
        self.consec_losses = 0

    def record(self, pnl: float, day: str) -> None:
        if day != self.day:
            self.day = day; self.day_start_equity = self.equity
        self.equity += pnl
        self.peak = max(self.peak, self.equity)
        self.consec_losses = self.consec_losses + 1 if pnl < 0 else 0

    def allowed(self, day: str) -> tuple[bool, str]:
        start = self.day_start_equity if day == self.day else self.equity
        if (start - self.equity) / start >= self.acct.daily_loss_limit_pct:
            return False, f"بلغت حد الخسارة اليومية {self.acct.daily_loss_limit_pct:.0%}"
        if (self.peak - self.equity) / self.peak >= self.acct.max_drawdown_pct:
            return False, f"بلغ التراجع من القمة حد {self.acct.max_drawdown_pct:.0%}"
        if self.consec_losses >= self.acct.max_consecutive_losses:
            return False, f"{self.consec_losses} خسائر متتالية: توقف حتى مراجعة يدوية"
        return True, ""
