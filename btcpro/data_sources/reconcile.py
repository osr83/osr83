"""مطابقة سعر Exness مع سعر مرجعي (Binance العام) + بوابة تحجب التوصية عند تيك قديم أو فرق كبير.

- كل مقارنة تُلحق سطرًا في data/price_diff.csv (مستثنى من git): الوقت، عرض/طلب Exness، عرض/طلب المرجع،
  الفرق بالدولار وبنقاط الأساس، السبريد، عمر التيك، والحكم.
- البوابة مغلقة عند الشك: إن تعذر قراءة التيك أو جلب المرجع فلا توصية قابلة للتنفيذ.
- الفرق = منتصف Exness ناقص منتصف المرجع. BTCUSD (Exness) وBTCUSDT (Binance) ليسا الأصل نفسه تمامًا،
  ففرق صغير ثابت طبيعي؛ الحد يُعاير من الملف بعد جمع بيانات فعلية.
"""
from __future__ import annotations
import csv, math
from datetime import datetime
from pathlib import Path
import pandas as pd

CSV_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "price_diff.csv"
FIELDS = ["time_utc", "exness_symbol", "exness_bid", "exness_ask", "ref_source", "ref_bid", "ref_ask", "diff_usd",
          "diff_bps", "exness_spread", "ref_spread", "tick_time_utc", "tick_age_s", "ref_latency_ms", "ok", "reasons"]
FUTURE_TOLERANCE_S = 5.0            # تيك "من المستقبل" بأكثر من هذا يعني ساعة جهاز أو فرق توقيت خادم خاطئًا


def _utc(ts) -> datetime:
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.floor("us").to_pydatetime()                 # بلا نانوثوانٍ: datetime لا يحملها (ويمنع تحذير pandas)


def _valid_quote(q) -> bool:
    try:
        b, a = float(q["bid"]), float(q["ask"])
    except (TypeError, KeyError, ValueError):
        return False
    return math.isfinite(b) and math.isfinite(a) and b > 0 and a >= b


def compare(now, tick: dict | None, ref: dict | None, *, max_tick_age_s: float = 30.0, max_diff_bps: float = 10.0,
            symbol: str = "", ref_source: str = "", require_reference: bool = True,
            tick_error: str = "", ref_error: str = "") -> dict:
    """مقارنة واحدة. tick: {'bid','ask','time'} من Exness (الوقت UTC). ref: {'bid','ask'} من المرجع.
    يعيد صفًا بحقول FIELDS مع ok (منطقي) وreasons (قائمة أسباب الحجب بالعربية)."""
    now = _utc(now)
    row = {k: None for k in FIELDS}
    row.update(time_utc=now.isoformat(timespec="milliseconds"), exness_symbol=symbol,
               ref_source=ref_source or (ref or {}).get("source", ""))
    reasons: list = []
    mid = ref_mid = None
    if not (tick and _valid_quote(tick)):
        reasons.append("تعذر قراءة تيك Exness صالح" + (f": {tick_error}" if tick_error else ""))
    else:
        bid, ask = float(tick["bid"]), float(tick["ask"]); mid = (bid + ask) / 2
        row.update(exness_bid=bid, exness_ask=ask, exness_spread=ask - bid)
        if tick.get("time") is None:
            reasons.append("تيك Exness بلا وقت: لا يمكن التحقق من حداثته")
        else:
            tt = _utc(tick["time"]); age = (now - tt).total_seconds()
            row.update(tick_time_utc=tt.isoformat(timespec="milliseconds"), tick_age_s=round(age, 3))
            if age > max_tick_age_s:
                reasons.append(f"تيك Exness قديم: عمره {age:,.0f} ث (الحد {max_tick_age_s:g} ث)")
            elif age < -FUTURE_TOLERANCE_S:
                reasons.append(f"وقت تيك Exness يسبق ساعة الجهاز بـ{-age:,.0f} ث: تحقق من ساعة الجهاز أو فرق توقيت الخادم")
    if not (ref and _valid_quote(ref)):
        if require_reference:
            reasons.append("تعذر جلب السعر المرجعي (Binance): لا يمكن مطابقة السعر" + (f": {ref_error}" if ref_error else ""))
    else:
        rb, ra = float(ref["bid"]), float(ref["ask"]); ref_mid = (rb + ra) / 2
        row.update(ref_bid=rb, ref_ask=ra, ref_spread=ra - rb, ref_latency_ms=ref.get("latency_ms"))
    if mid is not None and ref_mid is not None:
        diff = mid - ref_mid; bps = diff / ref_mid * 1e4
        row.update(diff_usd=round(diff, 4), diff_bps=round(bps, 3))
        if abs(bps) > max_diff_bps:
            reasons.append(f"فرق سعر Exness عن المرجع {bps:+.1f} نقطة أساس ({diff:+,.2f}$) يتجاوز الحد {max_diff_bps:g}")
    row["ok"] = not reasons
    row["reasons"] = reasons
    return row


def append_csv(row: dict, path: str | Path = CSV_PATH) -> None:
    """إلحاق سطر. يُكتب العنوان عند إنشاء الملف فقط."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists() or p.stat().st_size == 0
    out = dict(row); out["ok"] = int(bool(row.get("ok"))); out["reasons"] = " | ".join(row.get("reasons") or [])
    with open(p, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: ("" if out.get(k) is None else out[k]) for k in FIELDS})


class PriceGate:
    """tick_fn() -> تيك Exness، ref_fn() -> عرض/طلب المرجع. check(now) يقارن، يسجّل في CSV، ويعيد الحكم."""

    def __init__(self, tick_fn, ref_fn, *, max_tick_age_s: float = 30.0, max_diff_bps: float = 10.0,
                 csv_path: str | Path | None = CSV_PATH, symbol: str = "", ref_source: str = "binance-public BTCUSDT",
                 require_reference: bool = True):
        self.tick_fn, self.ref_fn = tick_fn, ref_fn
        self.max_tick_age_s, self.max_diff_bps = float(max_tick_age_s), float(max_diff_bps)
        self.csv_path, self.symbol, self.ref_source, self.require_reference = csv_path, symbol, ref_source, require_reference
        self.last: dict | None = None; self.checks = 0; self.blocked = 0

    def check(self, now) -> dict:
        tick = ref = None; terr = rerr = ""
        try:
            tick = self.tick_fn()
        except Exception as e:
            terr = f"{type(e).__name__}"
        try:
            ref = self.ref_fn()
        except Exception as e:
            rerr = f"{type(e).__name__}"
        row = compare(now, tick, ref, max_tick_age_s=self.max_tick_age_s, max_diff_bps=self.max_diff_bps,
                      symbol=self.symbol, ref_source=self.ref_source, require_reference=self.require_reference,
                      tick_error=terr, ref_error=rerr)
        self.checks += 1; self.blocked += 0 if row["ok"] else 1
        if self.csv_path is not None:
            try:
                append_csv(row, self.csv_path)
            except OSError:
                pass                                   # تعذّر كتابة الملف لا يغيّر الحكم
        self.last = row
        return row

    @staticmethod
    def describe(row: dict) -> str:
        """سطر عربي قصير عن آخر مطابقة ناجحة (يُضاف إلى أسباب التوصية)."""
        if row.get("diff_bps") is None:
            return "مطابقة السعر: غير متاحة"
        return (f"مطابقة السعر: Exness {((row['exness_bid'] + row['exness_ask']) / 2):,.2f} مقابل المرجع "
                f"{((row['ref_bid'] + row['ref_ask']) / 2):,.2f} (فرق {row['diff_bps']:+.1f} نقطة أساس، عمر التيك {row['tick_age_s']:.0f} ث)")
