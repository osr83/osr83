"""تقارير يومية وأسبوعية بالعربية من سجل التوصيات (SQLite)، بالقراءة فقط.

- المصدر: جدولا recs وevents كما ينشئهما btcpro/ledger.py. أي جداول أو أعمدة إضافية لاحقة تُتجاهل بأمان.
- جدول decisions اختياري: إن وُجد تُعدّ منه "الفرص المرفوضة" بقراءة متسامحة للأعمدة (انظر _rejections).
  أسباب الرفض تُجمع برموز الفيتو الثابتة (extra.veto_codes) حين توجد، وبنص السبب في الصفوف القديمة فقط.
- تعريف واحد للفترات: daily_report (يوم إماراتي تقويمي) وweekly_report (آخر 7 أيام إماراتية). مساعد Telegram
  يجيب عن "نتائج اليوم/الأسبوع" بالدالتين نفسيهما (btcpro.monitor.Assistant.stats).
- الأيام بتوقيت الإمارات (UTC+4)؛ الطوابع في القاعدة UTC.
- كل صفقة مغلقة تظهر في تقرير يومي واحد لليوم الذي أُغلقت فيه: التقرير يُرسل 23:00، وإن سُجّل شيء بين 23:00 ونهاية
  اليوم يُرسل بعد منتصف الليل "تحديث ختامي" بأرقام اليوم كاملة. تقرير أسبوعي فات موعده (المراقب متوقف) يُرسل متأخرًا.
- كل الأرقام افتراضية/تجريبية: يحسبها السجل آليًا من الأسعار، وليست كشف حساب من الوسيط ولا دليل ربحية.
"""
from __future__ import annotations
import json, logging, os, re, sqlite3
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from . import UAE_OFFSET_HOURS
from .recommendation import VETO_AR

UAE = timezone(timedelta(hours=UAE_OFFSET_HOURS))
REPORT_STATE = Path(__file__).resolve().parent.parent / "data" / "report_state.json"   # تواريخ آخر إرسال (مستثنى من git)
log = logging.getLogger("btcpro.reports")
LABEL = "افتراضية/تجريبية"
OPEN_STATUSES = ("PENDING", "ACTIVE", "TP1", "TP2")
SMALL_SAMPLE = 30
_SIDE = {"BUY": "شراء", "SELL": "بيع"}
_STATUS = {"PENDING": "بانتظار الدخول", "ACTIVE": "مفعّلة", "TP1": "بلغت الهدف 1", "TP2": "بلغت الهدف 2"}
_DAYS = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]
LATE_NOTE = "⏰ تقرير متأخر: المراقب كان متوقفًا وقت التقرير اليومي."
LATE_WEEKLY_NOTE = "⏰ تقرير أسبوعي متأخر: المراقب كان متوقفًا وقت التقرير الأسبوعي."
FINAL_NOTE = ("🔁 تحديث ختامي للتقرير اليومي: سُجّلت أحداث بعد إرسال التقرير وقبل نهاية اليوم. "
              "الأرقام أدناه هي أرقام اليوم كاملة وتحل محل التقرير السابق.")
MAX_WEEKLY_DAYS = 35                                     # أقصى فترة يغطيها تقرير أسبوعي متأخر بعد توقف طويل
_REJECT_WORDS = {"WAIT", "REJECT", "REJECTED", "VETO", "VETOED", "SKIP", "SKIPPED", "NO_TRADE", "NOTRADE", "HOLD", "BLOCKED"}


# ------------------------------------------------------------------ الوقت
def _utc(dt: datetime) -> datetime:
    return (dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt).astimezone(timezone.utc)


def _dt(v) -> datetime | None:
    """يحوّل قيمة طابع من القاعدة (نص ISO أو ثوانٍ) إلى UTC. غير المفهوم => None."""
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        try:
            return datetime.fromtimestamp(v / 1000 if v > 1e11 else v, timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    try:
        return _utc(datetime.fromisoformat(str(v).strip().replace("Z", "+00:00")))
    except ValueError:
        return None


def uae_date(now_utc: datetime) -> date:
    return _utc(now_utc).astimezone(UAE).date()


def _as_date(v) -> date | None:
    if v is None or v == "":
        return None
    if isinstance(v, datetime):
        return uae_date(v)
    if isinstance(v, date):
        return v
    try:
        return date.fromisoformat(str(v)[:10])
    except ValueError:
        return None


def _day_bounds(day: date) -> tuple[datetime, datetime]:
    start = datetime(day.year, day.month, day.day, tzinfo=UAE).astimezone(timezone.utc)
    return start, start + timedelta(days=1)


def should_send_daily(now_utc: datetime, last_sent_date, hour_uae: int = 23) -> bool:
    """True إذا حان وقت التقرير اليومي (الساعة hour_uae فأكثر بتوقيت الإمارات) ولم يُرسل تقرير هذا اليوم بعد.
    last_sent_date: تاريخ إماراتي (date أو نص YYYY-MM-DD) أو None. بعد الإرسال خزّن uae_date(now_utc)."""
    local = _utc(now_utc).astimezone(UAE)
    if local.hour < hour_uae:
        return False
    last = _as_date(last_sent_date)
    return last is None or last < local.date()


def due_daily(now_utc: datetime, last_sent_date, hour_uae: int = 23) -> date | None:
    """اليوم الإماراتي المستحق تقريره: اليوم إن حان وقته، وإلا أمس إن فات (المشغّل كان متوقفًا)، وإلا None."""
    local = _utc(now_utc).astimezone(UAE)
    last = _as_date(last_sent_date)
    if should_send_daily(now_utc, last, hour_uae):
        return local.date()
    yesterday = local.date() - timedelta(days=1)
    if last is not None and last < yesterday:
        return yesterday
    return None


def should_send_weekly(now_utc: datetime, last_sent_date, weekday: int = 6, hour_uae: int = 23) -> bool:
    """تقرير أسبوعي مرة في الأسبوع: يوم weekday (0=الاثنين … 6=الأحد) عند hour_uae بتوقيت الإمارات."""
    local = _utc(now_utc).astimezone(UAE)
    return local.weekday() == weekday and should_send_daily(now_utc, last_sent_date, hour_uae)


def due_weekly(now_utc: datetime, last_weekly, weekday: int = 6, hour_uae: int = 23, last_daily=None) -> date | None:
    """تاريخ آخر موعد أسبوعي مضى (يوم weekday عند hour_uae بتوقيت الإمارات) إن لم يُرسل تقريره بعد، وإلا None.
    - في الموعد نفسه: كما should_send_weekly.
    - بعد الموعد (المراقب كان متوقفًا): يُستحق متأخرًا إذا كان آخر أسبوعي أقدم من ذلك الموعد، أو لم يُرسل أسبوعي قط
      لكن يوميًا أُرسل في ذلك الموعد أو قبله (دليل أن المراقب كان يعمل قبله). أول تشغيل بلا أي حالة لا يرسل متأخرًا."""
    local = _utc(now_utc).astimezone(UAE)
    slot = local.date() - timedelta(days=(local.weekday() - weekday) % 7)
    if slot == local.date() and local.hour < hour_uae:
        slot -= timedelta(days=7)
    last = _as_date(last_weekly)
    if last is not None:
        return slot if last < slot else None
    if slot == local.date():
        return slot
    seen = _as_date(last_daily)
    return slot if seen is not None and seen <= slot else None


# ------------------------------------------------------------------ القراءة فقط
def open_readonly(path: str | Path) -> sqlite3.Connection:
    """اتصال SQLite بوضع mode=ro: أي محاولة كتابة تفشل، والملف لا يُنشأ إن لم يوجد."""
    p = Path(path)
    if str(path) == ":memory:":
        raise ValueError("قاعدة ‎:memory:‎ لا تُفتح من مسار؛ مرّر كائن Ledger أو اتصال sqlite3 نفسه.")
    if not p.exists():
        raise FileNotFoundError(f"ملف السجل غير موجود: {p}")
    return sqlite3.connect(f"{p.resolve().as_uri()}?mode=ro", uri=True, timeout=5)


def _connect(src):
    """src: مسار ملف، أو اتصال sqlite3، أو كائن له .db (مثل Ledger). يعيد (connection, يجب_إغلاقه)."""
    if isinstance(src, sqlite3.Connection):
        return src, False
    inner = getattr(src, "db", None)
    if isinstance(inner, sqlite3.Connection):
        return inner, False
    return open_readonly(src), True


def _table(con, name: str) -> list | None:
    """صفوف الجدول كقواميس، أو None إن لم يوجد. select فقط."""
    hit = con.execute("select name from sqlite_master where type in ('table','view') and lower(name)=?", (name,)).fetchone()
    if not hit:
        return None
    cur = con.execute(f'select * from "{hit[0]}"')
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def load(src) -> dict:
    con, close = _connect(src)
    try:
        return {"recs": _table(con, "recs") or [], "events": _table(con, "events") or [], "decisions": _table(con, "decisions")}
    finally:
        if close:
            con.close()


# ------------------------------------------------------------------ الحساب
def _num(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _first(row: dict, names) -> str | None:
    low = {k.lower(): k for k in row}
    for n in names:
        if n in low:
            return low[n]
    return None


def _reasons(v) -> list:
    if v is None or v == "":
        return []
    if isinstance(v, str) and v.strip()[:1] in "[{":
        try:
            j = json.loads(v)
            v = j if isinstance(j, list) else list(j.values()) if isinstance(j, dict) else [j]
        except ValueError:
            v = [v]
    items = v if isinstance(v, (list, tuple)) else [v]
    # مفتاح التجميع: ما قبل ": " أو " (" لإسقاط الأرقام المتغيرة (مثل "إرهاق: RSI(4h)=78" و"توافق غير كافٍ (3/6)")
    return [re.split(r":\s|\s\(", str(x).strip(), maxsplit=1)[0].strip()[:60] for x in items if str(x).strip()]


def _codes(v) -> list:
    """رموز الفيتو من عمود extra (JSON فيه veto_codes) إن وُجدت. بلا تكرار داخل الصف الواحد."""
    if not isinstance(v, str) or "veto_codes" not in v:
        return []
    try:
        j = json.loads(v)
    except ValueError:
        return []
    got = j.get("veto_codes") if isinstance(j, dict) else None
    return list(dict.fromkeys(str(c) for c in got if c)) if isinstance(got, list) else []


def _rejections(rows: list | None, start: datetime, end: datetime, codes_out: dict | None = None) -> dict | None:
    """قراءة متسامحة لجدول decisions الاختياري (مخططه غير معروف هنا):
    عمود الوقت: ts/time/timestamp/created_ts/created_at/decided_at. المرفوض: rejected=1، أو accepted/sent/issued=0،
    أو قيمة decision/action/verdict/outcome/status/result ضمن WAIT/REJECT/VETO/SKIP/NO_TRADE/HOLD/BLOCKED.
    السبب: reason/reasons/vetoes/veto/why/note/notes (نص أو قائمة JSON).
    codes_out: قاموس اختياري يُملأ بعدد المرفوضات لكل رمز فيتو (من extra.veto_codes) للصفوف التي تحمل رموزًا."""
    if rows is None:
        return None
    if not rows:
        return {"count": 0, "reasons": [], "note": ""}
    ts_col = _first(rows[0], ("ts", "time", "timestamp", "created_ts", "created_at", "decided_at"))
    dec_col = _first(rows[0], ("decision", "action", "verdict", "outcome", "status", "result"))
    rej_col = _first(rows[0], ("rejected", "is_rejected", "vetoed"))
    acc_col = _first(rows[0], ("accepted", "sent", "issued"))
    why_col = _first(rows[0], ("reason", "reasons", "vetoes", "veto", "why", "note", "notes"))
    code_col = _first(rows[0], ("extra",))
    if ts_col is None or (dec_col is None and rej_col is None and acc_col is None):
        return {"count": None, "reasons": [], "note": "جدول القرارات موجود لكن أعمدته غير معروفة لهذا التقرير."}
    n, why, by_code = 0, Counter(), Counter()
    for r in rows:
        t = _dt(r.get(ts_col))
        if t is None or not (start <= t < end):
            continue
        if rej_col is not None:
            rejected = bool(r.get(rej_col))
        elif acc_col is not None:
            rejected = not bool(r.get(acc_col))
        else:
            rejected = str(r.get(dec_col) or "").strip().upper() in _REJECT_WORDS
        if rejected:
            n += 1
            cs = _codes(r.get(code_col)) if code_col else []
            if cs:                                       # صف يحمل رموزًا: التجميع بالرمز الثابت، والعرض بوصفه العربي
                for c in cs:
                    why[VETO_AR.get(c, c)] += 1; by_code[c] += 1
            else:                                        # صف قديم بلا رموز: التجميع بمطلع النص (للعرض فقط)
                for x in (_reasons(r.get(why_col)) if why_col else []):
                    why[x] += 1
    if codes_out is not None:
        codes_out.update(by_code)
    return {"count": n, "reasons": why.most_common(3), "note": ""}


def summarize(data: dict, start_utc: datetime, end_utc: datetime) -> dict:
    """أرقام الفترة [start, end). الصفقة تُحسب في الفترة التي أُغلقت فيها؛ التوصية في الفترة التي صدرت فيها."""
    start, end = _utc(start_utc), _utc(end_utc)
    inside = lambda t: t is not None and start <= t < end
    recs = data.get("recs") or []
    status = lambda r: str(r.get("status") or "").upper()
    issued = [r for r in recs if inside(_dt(r.get("ts")))]
    closed = sorted((r for r in recs if status(r).startswith("CLOSED") and inside(_dt(r.get("closed_ts")))),
                    key=lambda r: _dt(r.get("closed_ts")))
    pnl = [_num(r.get("pnl")) for r in closed]
    wins, losses = sum(p > 0 for p in pnl), sum(p < 0 for p in pnl)
    gp, gl = sum(p for p in pnl if p > 0), -sum(p for p in pnl if p < 0)
    eq = peak = dd = 0.0
    for p in pnl:                                        # أقصى تراجع لمنحنى الصافي التراكمي داخل الفترة (يبدأ من صفر)
        eq += p; peak = max(peak, eq); dd = max(dd, peak - eq)
    rs = [_num(r.get("r_mult")) for r in closed if r.get("r_mult") is not None]
    n = len(closed)
    ev = Counter(str(e.get("type") or "").upper() for e in (data.get("events") or []) if inside(_dt(e.get("ts"))))
    by_day, rej_codes = {}, {}
    for r, p in zip(closed, pnl):
        d = _dt(r.get("closed_ts")).astimezone(UAE).date()
        c = by_day.setdefault(d, [0, 0.0]); c[0] += 1; c[1] += p
    return {
        "start": start, "end": end,
        "issued": len(issued), "issued_buy": sum(str(r.get("side") or r.get("decision") or "").upper() == "BUY" for r in issued),
        "issued_sell": sum(str(r.get("side") or r.get("decision") or "").upper() == "SELL" for r in issued),
        "entries": ev.get("ENTRY", 0), "tp1": ev.get("TP1", 0), "tp2": ev.get("TP2", 0),
        "expired": sum(status(r) == "EXPIRED" and inside(_dt(r.get("closed_ts"))) for r in recs),
        "cancelled": sum(status(r) == "CANCELLED" and inside(_dt(r.get("closed_ts"))) for r in recs),
        "closed": n, "wins": wins, "losses": losses, "flat": n - wins - losses,
        "win_rate": wins / n if n else None, "net_pnl": sum(pnl), "gross_profit": gp, "gross_loss": gl,
        "profit_factor": (gp / gl) if gl else None, "expectancy": (sum(pnl) / n) if n else None,
        "avg_r": (sum(rs) / len(rs)) if rs else None, "max_drawdown": dd,
        "best": max(pnl) if pnl else None, "worst": min(pnl) if pnl else None,
        "open": [r for r in recs if status(r) in OPEN_STATUSES],
        "real_flagged": sum(str(r.get("kind") or "").lower() == "real" for r in issued + closed),
        "by_day": dict(sorted(by_day.items())),
        "rejected": _rejections(data.get("decisions"), start, end, rej_codes),
        "rejected_codes": rej_codes,                     # {رمز الفيتو: عدد الفرص المرفوضة به} للصفوف التي تحمل رموزًا
    }


def period_stats(src, start_utc: datetime, end_utc: datetime) -> dict:
    return summarize(load(src), start_utc, end_utc)


# ------------------------------------------------------------------ النص العربي
def _money(x: float) -> str:
    return f"{x:+,.2f}$"


def _body(s: dict, period_word: str) -> list:
    out = [f"التوصيات الصادرة: {s['issued']} (شراء {s['issued_buy']} | بيع {s['issued_sell']})"]
    if s["entries"] or s["tp1"] or s["tp2"]:
        out.append(f"أحداث الفترة: دخول {s['entries']} | الهدف 1: {s['tp1']} | الهدف 2: {s['tp2']}")
    out.append(f"لم تُفعَّل: {s['expired'] + s['cancelled']} (انتهت صلاحيتها {s['expired']} | أُلغيت {s['cancelled']})")
    if not s["closed"]:
        out.append(f"الصفقات المغلقة: 0 — لا نتائج {period_word}.")
    else:
        out.append(f"الصفقات المغلقة: {s['closed']} — رابحة {s['wins']} | خاسرة {s['losses']} | تعادل {s['flat']}")
        out.append(f"نسبة الربح: {s['win_rate']:.0%}")
        out.append(f"صافي الربح/الخسارة: {_money(s['net_pnl'])} (ربح إجمالي {s['gross_profit']:,.2f}$ | خسارة إجمالية {s['gross_loss']:,.2f}$)")
        avg_r = f" | متوسط R: {s['avg_r']:+.2f}" if s["avg_r"] is not None else ""
        out.append(f"التوقع لكل صفقة: {_money(s['expectancy'])}{avg_r}")
        out.append("معامل الربح: " + (f"{s['profit_factor']:.2f}" if s["profit_factor"] is not None else "غير معرّف (لا خسائر في الفترة)"))
        out.append(f"أقصى تراجع خلال الفترة: {s['max_drawdown']:,.2f}$")
        out.append(f"أفضل صفقة: {_money(s['best'])} | أسوأ صفقة: {_money(s['worst'])}")
    opn = s["open"]
    out.append(f"التوصيات المفتوحة الآن: {len(opn)}")
    for r in opn[:5]:
        side = _SIDE.get(str(r.get("side") or "").upper(), str(r.get("side") or "?"))
        st = _STATUS.get(str(r.get("status") or "").upper(), str(r.get("status") or ""))
        out.append(f"• {r.get('id')} {side} — {st} | دخول {_num(r.get('entry_lo')):,.2f}–{_num(r.get('entry_hi')):,.2f} | وقف {_num(r.get('sl')):,.2f}")
    if len(opn) > 5:
        out.append(f"• … و{len(opn) - 5} أخرى")
    rej = s["rejected"]
    if rej is not None:
        if rej["count"] is None:
            out.append("الفرص المرفوضة: " + rej["note"])
        else:
            out.append(f"الفرص المرفوضة (سجل القرارات): {rej['count']}")
            for why, c in rej["reasons"]:
                out.append(f"• {why} ({c})")
    if s["real_flagged"]:
        out.append(f"ملاحظة: {s['real_flagged']} توصية مُعلَّمة يدويًا «فعلية»، لكن أرقامها هنا محسوبة آليًا من السجل لا من كشف الوسيط.")
    if s["closed"] < SMALL_SAMPLE:
        out.append(f"ℹ️ عينة صغيرة ({s['closed']} صفقة مغلقة): لا يُبنى عليها أي استنتاج عن الربحية.")
    return out


def _head(title: str, when: str, now: datetime) -> list:
    return [f"📊 *{title}* — BTCUSD", when, f"أُعدّ: {now.astimezone(UAE):%Y-%m-%d %H:%M} (الإمارات)",
            f"⚠️ النتائج {LABEL}: توصيات يتابعها السجل آليًا، ليست صفقات منفّذة وليست دليل ربحية.", ""]


def daily_report(src, now_utc: datetime | None = None, day: date | None = None) -> str:
    """تقرير يوم إماراتي واحد (الافتراضي: يوم now_utc). src: مسار ledger.db أو Ledger أو اتصال sqlite3."""
    now = _utc(now_utc or datetime.now(timezone.utc))
    day = day or uae_date(now)
    start, end = _day_bounds(day)
    s = summarize(load(src), start, end)
    when = f"اليوم: {_DAYS[day.weekday()]} {day.isoformat()} بتوقيت الإمارات (UTC+{UAE_OFFSET_HOURS})"
    return "\n".join(_head("التقرير اليومي", when, now) + _body(s, "اليوم"))


def weekly_report(src, now_utc: datetime | None = None, days: int = 7, last_day: date | None = None) -> str:
    """آخر days أيام إماراتية منتهية باليوم الحالي (شاملًا إياه)، أو باليوم last_day لتقرير متأخر عن أسبوع فات."""
    now = _utc(now_utc or datetime.now(timezone.utc))
    last = last_day or uae_date(now)
    first = last - timedelta(days=days - 1)
    start, end = _day_bounds(first)[0], _day_bounds(last)[1]
    s = summarize(load(src), start, end)
    when = f"الفترة: من {first.isoformat()} إلى {last.isoformat()} بتوقيت الإمارات (UTC+{UAE_OFFSET_HOURS})"
    out = _head("التقرير الأسبوعي", when, now) + _body(s, "هذا الأسبوع")
    if s["by_day"]:
        out.append("")
        out.append("حسب يوم الإغلاق:")
        out += [f"• {_DAYS[d.weekday()]} {d.isoformat()}: {c} صفقة | صافي {_money(p)}" for d, (c, p) in s["by_day"].items()]
    return "\n".join(out)


# ------------------------------------------------------------------ للمشغّل: إرسال المستحق مرة واحدة
def _read_state(path) -> dict:
    try:
        st = json.loads(Path(path).read_text(encoding="utf-8"))
        return st if isinstance(st, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_state(path, st: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp" + p.suffix)
    tmp.write_text(json.dumps(st), encoding="utf-8")
    os.replace(tmp, p)


def _late_activity(src, day: date, hour_uae: int) -> bool:
    """هل سُجّل شيء في اليوم الإماراتي `day` بعد موعد تقريره (hour_uae) وقبل نهايته؟ (إصدار، دخول، هدف، إلغاء، إغلاق)."""
    start, end = _day_bounds(day)
    s = summarize(load(src), start + timedelta(hours=hour_uae), end)
    return bool(s["issued"] or s["entries"] or s["tp1"] or s["tp2"] or s["expired"] or s["cancelled"] or s["closed"])


def send_due_reports(src, send, now_utc: datetime | None = None, state_path: str | Path = REPORT_STATE,
                     hour_uae: int = 23, weekly_weekday: int = 6, *, state: dict | None = None,
                     keys: tuple = ("daily", "weekly"), footer=None) -> list:
    """يستدعيه المشغّل في كل دورة: يرسل التقرير اليومي (وتقرير أمس إن فات، موسومًا "متأخر") والأسبوعي عند استحقاقهما
    مرة واحدة، ويحفظ تاريخ آخر إرسال كي لا يتكرر بعد إعادة التشغيل. send(text) -> bool (مثل Telegram.send).
    إن فشل الإرسال لا يُعلَّم التقرير مرسلًا فيُعاد في الدورة التالية. يعيد قائمة ما أُرسل: "daily" و/أو "weekly"
    (و"daily_final" للتحديث الختامي).
    - التحديث الختامي: التقرير اليومي يُرسل عند hour_uae واليوم لم ينته. بعد نهاية اليوم، إن سُجّل فيه شيء بعد موعد
      التقرير (صفقة أُغلقت في آخر ساعة مثلًا) يُرسل تقرير اليوم نفسه مرة ثانية بأرقامه الكاملة، فلا تبقى صفقة مغلقة
      خارج كل التقارير اليومية. يُحفظ تاريخ آخر يوم خُتم في المفتاح "<daily>_final".
    - الأسبوعي المتأخر: إن فات موعده والمراقب متوقف يُرسل عند أول دورة بعد العودة، ويغطي الأسبوع الفائت (وما قبله
      منذ آخر تقرير أسبوعي، حتى MAX_WEEKLY_DAYS يومًا).
    - state: قاموس حالة يملكه المستدعي (scripts/run.py يحفظه في runner_state.json). إن مُرِّر يُحدَّث في مكانه
      ولا يُقرأ state_path ولا يُكتب؛ الحفظ على المستدعي. keys: اسما مفتاحي آخر يومي وآخر أسبوعي فيه.
    - footer(kind) -> نص يُلحق بكل تقرير (kind = "daily" أو "weekly"). المشغّل يلحق به سلامة السجل وبصمة الرأس،
      لأن هذا الملف يقرأ فقط ولا يملك كائن السجل."""
    now = _utc(now_utc or datetime.now(timezone.utc))
    own = state is None
    st = _read_state(state_path) if own else state
    k_daily, k_weekly = keys
    k_final = f"{k_daily}_final"
    foot = lambda kind: str(footer(kind) or "") if footer is not None else ""
    sent, dirty = [], False
    try:
        prev_daily = _as_date(st.get(k_daily))                   # آخر يوم أُرسل تقريره قبل هذه الدورة
        if prev_daily is not None and _as_date(st.get(k_final)) != prev_daily and now >= _day_bounds(prev_daily)[1]:
            if not _late_activity(src, prev_daily, hour_uae):
                st[k_final] = prev_daily.isoformat(); dirty = True
            elif send(FINAL_NOTE + "\n\n" + daily_report(src, now, day=prev_daily) + foot("daily")):
                st[k_final] = prev_daily.isoformat(); sent.append("daily_final")
        day = due_daily(now, st.get(k_daily), hour_uae)
        if day is not None:
            is_late = day != uae_date(now)
            if send((LATE_NOTE + "\n\n" if is_late else "") + daily_report(src, now, day=day) + foot("daily")):
                st[k_daily] = day.isoformat(); sent.append("daily")
                if is_late: st[k_final] = day.isoformat()         # تقرير أُرسل بعد نهاية يومه: أرقامه كاملة أصلًا
        slot = due_weekly(now, st.get(k_weekly), weekly_weekday, hour_uae, prev_daily)
        if slot is not None:
            last_w = _as_date(st.get(k_weekly))
            days = min(max((slot - last_w).days, 7), MAX_WEEKLY_DAYS) if last_w is not None else 7
            late_w = slot != uae_date(now)
            text = (LATE_WEEKLY_NOTE + "\n\n" if late_w else "") + weekly_report(src, now, days=days, last_day=slot)
            if send(text + foot("weekly")):
                st[k_weekly] = slot.isoformat(); sent.append("weekly")
    except (OSError, sqlite3.Error) as e:              # سجل غير موجود/مقفل: لا يوقف المشغّل
        log.warning("report skipped: %s: %s", type(e).__name__, e)
    if (sent or dirty) and own:
        try:
            _write_state(state_path, st)
        except OSError as e:
            log.warning("cannot persist report state: %s", type(e).__name__)
    return sent
