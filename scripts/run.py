"""التشغيل الحي (جهازك أو VPS). تحليل وتوصيات وتداول ورقي فقط: لا ينفّذ أي صفقة.

  python scripts/run.py --source binance            # أسعار Binance العامة (ليست أسعار Exness) — بلا مفاتيح
  python scripts/run.py --source mt5                # أسعار Exness الفعلية (Windows + جلسة مستثمر للقراءة فقط)
  python scripts/run.py --source binance --max-steps 5 --interval 20 --dry-telegram     # تشغيل قصير للتجربة
  python scripts/run.py --verify-ledger             # فحص سلامة السجل (سلسلة البصمات) ثم الخروج

الوضع الورقي مفعّل افتراضيًا (--paper): اللوت والحدود تُحسب على paper_balance في الإعداد لا على رصيدك الحقيقي.
  --no-paper            احسب على رصيد الحساب المكتوب في الإعداد (تبقى التوصيات افتراضية)
  --paper-balance N     رصيد ورقي لهذه الجلسة (تغييره يبدأ فترة ورقية جديدة تُسجَّل في السجل)
  --paper-reset         ابدأ فترة ورقية جديدة بالرصيد نفسه (يصفّر حواجز التراجع)
  --ack-halt            إقرار بمراجعة توقف "الخسائر المتتالية" لاستئناف التوصيات (يُسجَّل في السجل)
  --max-steps N         توقف بعد N دورة        --interval S   ثوانٍ بين الدورات        --once   دورة واحدة
  --dry-telegram        لا إرسال حقيقي: الرسائل في data/outbox.jsonl
  --data-dir DIR        مجلد بديل لكل ملفات التشغيل (السجل، الحالة، outbox، state.json، اللوحة): تجربة لا تلمس data/
التقارير: اليومي (23:00 الإمارات، أو متأخرًا إن كان المشغّل متوقفًا) والأسبوعي (الأحد، أو متأخرًا عند العودة) يمران من
btcpro.reports.send_due_reports. إن أُغلقت صفقة بين 23:00 ومنتصف الليل يُرسل "تحديث ختامي" لليوم نفسه بعد انتهائه.
وكل منها يحمل سلامة السجل وبصمة الرأس. كل ما يُرسل إلى Telegram يُعدّ: ما وصل وما لم يصل (سطر واحد في الطرفية عند الفشل).
الأسرار لا تُطبع أبدًا. رمز Telegram يقرؤه btcpro/telegram_bot.py (البيئة ← حلقة المفاتيح ← ‎.env‎ المحلي).
مصدر mt5 يلتصق بطرفية MetaTrader 5 المفتوحة والمسجّل فيها الدخول بكلمة مرور المستثمر (لا كلمة مرور في أي ملف)،
أو يقرأ MT5_LOGIN/MT5_INVESTOR_PASSWORD/MT5_SERVER من البيئة أو ‎.env‎. يرفض العمل إن كانت الجلسة تسمح بالتداول
أو تعذر التأكد من أنها للقراءة فقط (لا تجاوز لهذا الرفض)، ويرفض حسابًا عملته غير USD/USC.
لا تقويم اقتصادي متصل بالمشغّل: فيتو الأخبار غير مفعّل هنا، وكل توصية تقول ذلك صراحةً.
الحالة المحفوظة: data/runner_state.json (التنبيهات، تاريخ آخر تقرير) + داخل السجل (آخر شمعة عولجت)."""
from __future__ import annotations
import argparse, json, os, signal, sys, threading, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "dashboard"))
from btcpro.config import load_account, load_env  # noqa: E402
from btcpro.data_sources import BinancePublicProvider, MT5Provider, PriceGate  # noqa: E402
from btcpro.ledger import Ledger  # noqa: E402
from btcpro.monitor import Monitor, Assistant  # noqa: E402
from btcpro.paper import PaperAccount  # noqa: E402
from btcpro.reports import send_due_reports  # noqa: E402
from btcpro.telegram_bot import Telegram, api_base_notice  # noqa: E402

DATA = ROOT / "data"


def backoff_delay(base: float, fails: int, cap: float = 900.0) -> float:
    """تراجع تصاعدي: الفاصل العادي بلا أخطاء، ثم base، 2×base، 4×base… حتى cap."""
    if fails <= 0:
        return float(base)
    return float(min(cap, base * (2 ** min(fails - 1, 20))))


def read_state(path: Path) -> dict:
    try:
        st = json.loads(Path(path).read_text(encoding="utf-8"))
        return st if isinstance(st, dict) else {}
    except (OSError, ValueError):
        return {}


def write_state(path: Path, st: dict) -> None:
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.stem + ".tmp" + p.suffix)                 # يبقى ضمن data/*.json المستثنى من git
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def acquire_lock(path: Path):
    """قفل نظام على ملف يمنع تشغيل نسختين على السجل نفسه. يُفك تلقائيًا عند خروج العملية. None إن كان مقفلًا."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close(); return None
    return f


class Runner:
    """حلقة التشغيل بخيط واحد: خطوة المراقب ← التقارير ← الإجابة عن رسائل Telegram أثناء الانتظار.
    (اتصال SQLite مقيّد بالخيط الذي أنشأه، فكل شيء يجري في الخيط نفسه.)"""

    def __init__(self, mon: Monitor, tg, *, interval: float = 60, max_steps: int | None = None, state_path: Path = DATA / "runner_state.json",
                 now_fn=lambda: datetime.now(timezone.utc), clock=time.monotonic, stop: threading.Event | None = None,
                 out=print, max_backoff: float = 900.0, report_hour_uae: int = 23, poll_timeout: int = 10,
                 dashboard=None, report_src=None, first_seq: int | None = None):
        self.mon, self.tg, self.led = mon, tg, mon.led
        self.assistant = Assistant(mon, now_fn)
        self.interval, self.max_steps, self.state_path = float(interval), max_steps, Path(state_path)
        self.now, self.clock, self.stop, self.out = now_fn, clock, stop or threading.Event(), out
        self.max_backoff, self.report_hour, self.poll_timeout = max_backoff, report_hour_uae, poll_timeout
        self.dashboard, self.report_src = dashboard, (report_src if report_src is not None else mon.led)
        self.state = {"alerts_on": True, "last_daily": None, "last_weekly": None, **read_state(self.state_path)}
        self.mon.alerts_on = bool(self.state.get("alerts_on", True))            # يُستعاد بعد إعادة التشغيل
        self.steps = 0; self.internal_fails = 0; self.tg_fails = 0; self.tg_poll_errors = 0; self.offset = 0; self.delays: list = []
        self.reports_sent: list = []
        self.mon.console = self.out                               # إشعار فشل التسليم يظهر في طرفية المشغّل (مرة واحدة)
        # ملخص الجلسة يعدّ الصفوف بعد هذا الرقم؛ يُمرَّر من main كي يشمل صف بدء الفترة الورقية إن كُتب في هذه الجلسة
        self.first_seq = first_seq if first_seq is not None else self.led.db.execute("select coalesce(max(seq), 0) from decisions").fetchone()[0]

    # ---------- الحالة
    def save_state(self) -> None:
        self.state["alerts_on"] = bool(self.mon.alerts_on)
        self.state["updated"] = self.now().isoformat(timespec="seconds")
        try:
            write_state(self.state_path, self.state)
        except OSError as e:
            self.out(f"state: تعذر الحفظ ({type(e).__name__})")

    def _sync_alerts(self) -> None:
        if bool(self.state.get("alerts_on")) != bool(self.mon.alerts_on):
            self.save_state()

    def send(self, text: str) -> bool:
        """كل رسائل المشغّل تمر من عدّاد التسليم في المراقب (ما وصل / ما لم يصل) وتحمل تنبيه مصدر السعر."""
        return self.mon.deliver(self.mon.tag(text))

    # ---------- خطوة واحدة
    def step_once(self) -> float:
        """ينفّذ دورة واحدة ويعيد عدد ثواني الانتظار قبل التالية (مع التراجع التصاعدي عند الأخطاء)."""
        now = self.now(); before = self.mon.analyses; rec = None; err = None
        try:
            rec = self.mon.step(now)
        except Exception as e:                                   # خطأ داخلي غير متوقع: لا يوقف الحلقة ولا يُخفى
            err = e
        self.steps += 1
        if err is not None:
            self.internal_fails += 1
            try:
                self.led.db.rollback()
            except Exception:
                pass
            self.out(f"{now.isoformat(timespec='seconds')} | خطأ داخلي ({self.internal_fails}): {type(err).__name__}: {str(err)[:200]}")
            if self.internal_fails == 1 and self.mon.alerts_on:
                self.send(f"⚠️ خطأ داخلي في المراقب ({type(err).__name__}). المحاولة مستمرة بفواصل متزايدة؛ لا توصيات حتى يزول.")
        else:
            if self.internal_fails and self.mon.alerts_on:
                self.send("✅ زال الخطأ الداخلي وعاد المراقب للعمل.")
            self.internal_fails = 0
            self._line(now, rec, analysed=self.mon.analyses > before)
            self._reports(now)
            self._dashboard()
        fails = self.internal_fails or self.mon.fail_count
        return backoff_delay(self.interval, fails, self.max_backoff)

    def _line(self, now, rec, analysed: bool) -> None:
        ts = now.isoformat(timespec="seconds")
        if self.mon.stale or rec is None:
            self.out(f"{ts} | لا بيانات (محاولة فاشلة رقم {self.mon.fail_count}) — إعادة المحاولة بفاصل متزايد" if self.mon.stale
                     else f"{ts} | لا بيانات بعد")
            return
        price = f"{self.mon.last_price:,.2f}" if self.mon.last_price is not None else "—"
        why = "; ".join((rec.vetoes or rec.reasons)[:3])
        tags = f"[{','.join(dict.fromkeys(rec.veto_codes))}] " if rec.veto_codes else ""
        gate = ""
        if self.mon.last_gate is not None:
            g = self.mon.last_gate
            gate = f" | بوابة السعر: {'سليمة' if g['ok'] else 'حجب'} (فرق {g.get('diff_bps')} bps، عمر التيك {g.get('tick_age_s')} ث)"
        if analysed:
            row = self.led.db.execute("select seq, outcome from decisions where kind='CYCLE' order by seq desc limit 1").fetchone()
            self.out(f"{ts} | السعر {price} ({self.mon.p.name}) | قرار: {rec.decision} | النتيجة: {row['outcome']} | "
                     f"سجل القرارات #{row['seq']} | {tags}{why}{gate}")
        else:
            self.out(f"{ts} | السعر {price} ({self.mon.p.name}) | لا شمعة 15m جديدة ولا محفز؛ القرار القائم: {rec.decision}{gate}")

    def _reports(self, now) -> None:
        """التقرير اليومي (23:00 الإمارات) والأسبوعي (الأحد)، مرة واحدة لكل منهما، عبر reports.send_due_reports
        (تعريف واحد للاستحقاق وللنص). كل تقرير يحمل سلامة السجل وبصمة الرأس. إن كان المشغّل متوقفًا وقت التقرير
        يُرسل تقرير أمس متأخرًا عند العودة، مرة واحدة. تاريخ آخر إرسال يُحفظ في runner_state.json."""
        if not self.mon.alerts_on:
            return
        try:
            sent = send_due_reports(self.report_src, self.send, now, hour_uae=self.report_hour, weekly_weekday=6,
                                    state=self.state, keys=("last_daily", "last_weekly"), footer=self._integrity_lines)
            if sent:
                self.reports_sent += sent; self.save_state()
        except Exception as e:                                   # تقرير فاشل لا يوقف المراقبة
            self.out(f"report: {type(e).__name__}: {str(e)[:160]}")

    def _integrity_lines(self, kind: str = "daily") -> str:
        v = self.led.verify_chain()
        head = (f"\n\n🔒 سلامة السجل: {'سليم' if v['ok'] else 'خلل — ' + ' ؛ '.join(v['errors'][:2])}"
                f" ({v['decisions']['rows']} قرار، {v['events']['rows']} حدث)\nبصمة الرأس: {v['anchor']}")
        if self.mon.paper is not None:
            head += "\n" + self.mon.paper.summary_ar()
        return head

    def _dashboard(self) -> None:
        if self.dashboard is None or not Path(self.mon.state_path).exists():
            return
        try:
            self.dashboard(self.mon.state_path)
        except Exception as e:
            self.out(f"dashboard: {type(e).__name__}: {str(e)[:120]}")

    # ---------- الانتظار مع خدمة Telegram
    def wait(self, seconds: float) -> None:
        deadline = self.clock() + seconds
        while not self.stop.is_set():
            remaining = deadline - self.clock()
            if remaining <= 0:
                return
            if self.tg.dry or remaining < 1.0:
                self.stop.wait(min(remaining, 1.0)); continue
            try:
                msgs, self.offset = self.tg.poll(self.offset, timeout=int(min(remaining, self.poll_timeout)))
                for m in msgs:
                    self.send(self.tg.answer(m["text"], self.assistant))
                self._sync_alerts(); self.tg_fails = 0
            except Exception as e:                               # TelegramError نصه منقّى من الرمز؛ غيره يُطبع نوعه فقط
                self.tg_fails += 1; self.tg_poll_errors += 1
                safe = str(e) if type(e).__name__ == "TelegramError" else ""
                self.out(f"telegram ({self.tg_fails}): {type(e).__name__} {safe[:160]}")
                self.stop.wait(min(remaining, min(60.0, 5.0 * self.tg_fails)))

    # ---------- الحلقة
    def run(self) -> dict:
        while not self.stop.is_set():
            delay = self.step_once()
            if self.max_steps and self.steps >= self.max_steps:
                break
            self.delays.append(delay)
            self.wait(delay)
        return self.finish()

    def finish(self) -> dict:
        """إغلاق منظم: حفظ الحالة، ملخص الجلسة، وفحص سلامة السجل."""
        self.save_state()
        rows = [dict(r) for r in self.led.db.execute(
            "select seq, ts, kind, decision, outcome, rejected, vetoes, price, extra from decisions where seq > ? order by seq", (self.first_seq,))]
        for row in rows:                                         # رموز الفيتو من الصف نفسه (extra.veto_codes)
            try:
                row["veto_codes"] = list((json.loads(row.pop("extra") or "{}") or {}).get("veto_codes") or [])
            except (ValueError, AttributeError):
                row["veto_codes"] = []
        v = self.led.verify_chain()
        return {"steps": self.steps, "analyses": self.mon.analyses, "outcomes": dict(self.mon.outcomes), "decision_rows": rows,
                "veto_codes": dict(self.mon.veto_counts),
                "ledger_ok": v["ok"], "ledger_errors": v["errors"], "anchor": v["anchor"], "reports_sent": self.reports_sent,
                "telegram": {"sent": self.mon.sent, "failed": self.mon.send_failed, "photo_failed": self.mon.photo_failed,
                             "poll_errors": self.tg_poll_errors},
                "stopped_by_signal": self.stop.is_set()}


# ------------------------------------------------------------------ التجهيز
def build_source(source: str, out=print, *, config_path=None, mt5_module=None, ref=None, clock=time.time, sleep=time.sleep, csv_path=None):
    """يعيد (provider, account, gate, bridge). لمصدر mt5: جلسة قراءة فقط، اختيار الرمز، قياس فرق التوقيت، بوابة السعر.
    المعاملات بعد out للاختبار بمحاكٍ فقط (tests/test_exness_verify.py)؛ التشغيل العادي لا يمرّر شيئًا."""
    cfg = {} if config_path is None else {"path": config_path}
    if source == "binance":
        out("تنبيه: السعر من Binance (BTCUSDT) وليس من Exness. كل رسالة ستحمل هذا التنبيه، ولا تُعد الأسعار قابلة للتنفيذ قبل المطابقة.")
        return BinancePublicProvider(), load_account(**cfg), None, None
    from btcpro.mt5_bridge import MT5Bridge
    acct = load_account(**cfg)
    # connect يرفض (RuntimeError) كل جلسة لا يثبت أنها للقراءة فقط: تسمح بالتداول، أو نوعها غير معروف. لا تجاوز لذلك.
    b = MT5Bridge(mt5_module, symbol=acct.symbol, clock=clock); b.connect(attach=True)
    try:
        if b.readonly_session is not True:                       # حزام ثانٍ: لا عبارة "قراءة فقط" ولا تشغيل بلا تأكيد
            raise RuntimeError("تعذر التأكد من أن جلسة MetaTrader 5 للقراءة فقط. سجّل الدخول بكلمة مرور المستثمر ثم أعد التشغيل.")
        name, why = b.pick_symbol(b.discover_btc(), preferred=acct.symbol)
        if name is None:
            raise RuntimeError(f"{why}. شغّل python scripts/exness_verify.py لرؤية الرموز المتاحة.")
        if name != b.symbol:
            b.symbol = name
        b.m.symbol_select(name, True)
        clk = b.calibrate_clock(sleep=sleep)
        acct = b.sync_account_config(**cfg)                      # يرفض عملة حساب غير USD/USC ولا يكتب شيئًا عندها
        s = b.spec()
    except Exception:
        try:
            b.m.shutdown()                                       # لا تبقى الطرفية مربوطة بعد رفض التجهيز
        except Exception:
            pass
        raise
    out(f"Exness (قراءة فقط): الحساب {s['login_masked']} | الرمز {s['symbol']} ({why}) | أقل لوت {s['min_lot']:g} | "
        f"قيمة 1$ حركة للوت {acct.contract_size:g}$ | السبريد الآن {acct.spread:.2f}$ | "
        f"فرق توقيت الخادم {clk.get('offset_hours')} س ({'مقيس' if clk.get('verified') else 'غير مؤكد: ' + str(clk.get('note'))})")
    if not clk.get("verified"):
        out("تنبيه: فرق توقيت الخادم غير مؤكد؛ بوابة السعر ستحجب التوصيات إن بدا التيك قديمًا. أعد التشغيل والسوق يتحرك.")
    prov = MT5Provider(b); ref = ref or BinancePublicProvider()
    gate = PriceGate(prov.tick, ref.book_ticker, max_tick_age_s=acct.max_tick_age_s, max_diff_bps=acct.max_price_diff_bps,
                     symbol=b.symbol, ref_source=f"{ref.name} {ref.symbol}", **({} if csv_path is None else {"csv_path": csv_path}))
    return prov, acct, gate, b


def verify_ledger(path: Path, anchor: str | None, out=print) -> int:
    if not Path(path).exists():
        out(f"لا يوجد سجل في {path}"); return 2
    v = Ledger(path).verify_chain(anchor)
    out(f"السجل: {path}\nالقرارات: {v['decisions']['rows']} صف | الأحداث: {v['events']['rows']} صف | التوصيات: {v['recs']}")
    out("النتيجة: سليم — لا تعديل ولا حذف مكتشف." if v["ok"] else "النتيجة: خلل في سلامة السجل:")
    for e in v["errors"]:
        out("  • " + e)
    out(f"بصمة الرأس الحالية: {v['anchor']}")
    return 0 if v["ok"] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="BTC INTELLIGENCE PRO — مراقبة وتوصيات وتداول ورقي (بلا تنفيذ)")
    ap.add_argument("--source", choices=["binance", "mt5"], default="binance",
                    help="binance: أسعار BTCUSDT العامة (ليست أسعار Exness). mt5: أسعار Exness عبر MetaTrader 5 للقراءة فقط (Windows)")
    ap.add_argument("--interval", type=float, default=60, help="ثوانٍ بين الدورات (الافتراضي 60)")
    ap.add_argument("--once", action="store_true", help="دورة واحدة ثم خروج")
    ap.add_argument("--max-steps", type=int, default=None, help="يتوقف بعد N دورة (للتجربة المحدودة)")
    ap.add_argument("--paper", action=argparse.BooleanOptionalAction, default=True,
                    help="تداول ورقي برصيد افتراضي مستقل (الافتراضي). --no-paper: يحسب اللوت على رصيد الحساب من الإعداد")
    ap.add_argument("--paper-balance", type=float, default=None, help="الرصيد الورقي عند بدء فترة جديدة (الافتراضي paper_balance من الإعداد = 1000)")
    ap.add_argument("--paper-reset", action="store_true", help="ابدأ فترة ورقية جديدة (السجل القديم يبقى كما هو ولا يُحذف)")
    ap.add_argument("--ack-halt", action="store_true", help="إقرار توقف الخسائر المتتالية بعد المراجعة (يُسجَّل في السجل)")
    ap.add_argument("--dry-telegram", action="store_true", help="لا إرسال فعلي: الرسائل تُكتب في data/outbox.jsonl")
    ap.add_argument("--data-dir", default=None,
                    help="مجلد بديل لكل ملفات التشغيل (السجل، حالة المشغّل، outbox، state.json، اللوحة، price_diff.csv). الافتراضي data/")
    ap.add_argument("--ledger", default=None, help="مسار سجل SQLite (الافتراضي data/ledger.db أو داخل --data-dir)")
    ap.add_argument("--state", default=None, help="ملف حالة المشغّل: التنبيهات وآخر تقرير (الافتراضي data/runner_state.json)")
    ap.add_argument("--max-backoff", type=float, default=900.0, help="أقصى انتظار بالثواني عند انقطاع البيانات")
    ap.add_argument("--no-dashboard", action="store_true", help="لا تبنِ لوحة التحكم")
    ap.add_argument("--verify-ledger", action="store_true", help="تحقق من سلامة السجل (سلسلة البصمات) واخرج")
    ap.add_argument("--anchor", default=None, help="بصمة رأس منشورة سابقًا (من التقرير اليومي) للتحقق منها")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ddir = Path(a.data_dir) if a.data_dir else None              # None: المسارات الافتراضية كما هي
    home = ddir or DATA
    a.ledger = a.ledger or str(home / "ledger.db")
    a.state = a.state or str(home / "runner_state.json")
    if a.verify_ledger:
        return verify_ledger(Path(a.ledger), a.anchor)
    if a.interval < 1:
        ap.error("--interval يجب ألا يقل عن ثانية واحدة")
    load_env()
    lock = acquire_lock(Path(a.ledger).with_name("runner_lock.log"))
    if lock is None:
        print("نسخة أخرى من المشغّل تعمل على السجل نفسه. أوقفها أولًا."); return 3
    now = lambda: datetime.now(timezone.utc)
    bridge = None
    try:
        try:
            prov, acct, gate, bridge = build_source(a.source, **({} if ddir is None else {"csv_path": ddir / "price_diff.csv"}))
        except ImportError:
            print("[خطأ] مكتبة MetaTrader5 غير مثبتة. المصدر mt5 يعمل على Windows فقط بجوار برنامج MetaTrader 5 من Exness:\n"
                  "       pip install MetaTrader5   (ثم راجع docs/EXNESS_VERIFY_AR.md)"); return 2
        except RuntimeError as e:
            print(f"[خطأ] تعذر تجهيز مصدر البيانات: {e}"); return 2
        led = Ledger(a.ledger)
        seq0 = led.db.execute("select coalesce(max(seq), 0) from decisions").fetchone()[0]
        paper = PaperAccount(led, acct, mode="paper" if a.paper else "account", balance=a.paper_balance, now=now(), reset=a.paper_reset)
        if a.ack_halt:
            print("إقرار التوقف: " + ("سُجّل وصُفّر عدّاد الخسائر المتتالية." if paper.ack_halt(now(), "ack via --ack-halt")
                                      else "لا توقف بسبب خسائر متتالية الآن؛ لم يُسجَّل شيء."))
        box = {} if ddir is None else {"outbox": ddir / "outbox.jsonl"}
        tg = Telegram(token="", chat_id="", **box) if a.dry_telegram else Telegram(**box)
        mon = Monitor(prov, acct, led, tg, paper=paper, gate=gate, **({} if ddir is None else {"state_path": ddir / "state.json"}))
        dash = None
        if not a.no_dashboard:
            try:
                import build as _dash
                dash = (lambda sp: _dash.build(sp)) if ddir is None else (lambda sp: _dash.build(sp, ddir / "dashboard.html"))
            except Exception as e:
                print(f"dashboard: غير متاحة ({type(e).__name__})")
        report_src = a.ledger if a.ledger != ":memory:" else led
        stop = threading.Event()

        def on_signal(signum, frame):
            if stop.is_set():
                raise KeyboardInterrupt                          # إشارة ثانية: خروج فوري
            print("\nطلب إيقاف: يُكمل الدورة الحالية ثم يحفظ ويخرج…"); stop.set()
        for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            if hasattr(signal, name):
                try:
                    signal.signal(getattr(signal, name), on_signal)
                except (ValueError, OSError):
                    pass
        r = Runner(mon, tg, interval=a.interval, max_steps=1 if a.once else a.max_steps, state_path=Path(a.state),
                   now_fn=now, stop=stop, max_backoff=a.max_backoff, dashboard=dash, report_src=report_src, first_seq=seq0)
        print(f"الوضع: {'ورقي' if a.paper else 'رصيد الحساب من الإعداد'} | {paper.summary_ar()}"
              + (" | فترة ورقية جديدة" if paper.new_epoch else " | استكمال الفترة السابقة"))
        still_open = led.open_recs()
        if paper.new_epoch and still_open:                       # توصية صدرت قبل بدء الفترة الجديدة وما زالت مفتوحة
            print(f"تنبيه: {len(still_open)} توصية مفتوحة من الفترة الورقية السابقة تبقى متابَعة حتى تُغلق. نتيجتها تُحسب على "
                  "فترتها السابقة: لا تدخل رصيد الفترة الجديدة ولا حد الخسارة اليومي ولا عدّاد الخسائر المتتالية.")
        halted, why = paper.halted(now())
        if halted:
            print(f"تنبيه: التوصيات متوقفة بقاعدة المخاطر: {why}")
        print("Telegram:", f"محاكاة (dry-run): الرسائل في {tg.outbox}" if tg.dry else "متصل",
              "| التنبيهات:", "تعمل" if mon.alerts_on else "موقوفة (من جلسة سابقة)")
        if not tg.dry and api_base_notice(tg.api_base):          # الرمز والرسائل تذهب إلى خادم غير api.telegram.org: يُقال صراحةً
            print(api_base_notice(tg.api_base))
        print(f"السجل: {a.ledger} | الفاصل {a.interval:g} ث" + (f" | يتوقف بعد {r.max_steps} دورة" if r.max_steps else " | Ctrl+C للإيقاف"))
        if mon.alerts_on:
            r.send(f"▶️ بدأ المراقب. المصدر: {prov.name} | الوضع: {'ورقي' if a.paper else 'رصيد الإعداد'} | تحليل فقط، لا تنفيذ.")
        try:
            summary = r.run()
        except KeyboardInterrupt:
            summary = r.finish(); summary["stopped_by_signal"] = True
        if mon.alerts_on:
            r.send("⏹️ توقف المراقب (إيقاف منظم). لا متابعة للتوصيات المفتوحة حتى يُشغَّل من جديد.")
        summary["telegram"].update(sent=mon.sent, failed=mon.send_failed, photo_failed=mon.photo_failed)   # يشمل رسالة التوقف
        print("-" * 60)
        print(f"انتهت الجلسة: {summary['steps']} دورة | {summary['analyses']} تحليل | النتائج: {summary['outcomes'] or '—'}"
              + (" | أُوقفت بإشارة" if summary["stopped_by_signal"] else ""))
        print(f"صفوف أُلحقت بسجل القرارات في هذه الجلسة: {len(summary['decision_rows'])}")
        for row in summary["decision_rows"][-12:]:
            vet = "; ".join(json.loads(row["vetoes"] or "[]")[:2])
            tags = f"[{','.join(dict.fromkeys(row['veto_codes']))}] " if row["veto_codes"] else ""
            print(f"  #{row['seq']} {row['ts'][:19]} {row['kind']:<7} {row['decision']:<4} {row['outcome']:<18} "
                  f"{'' if row['price'] is None else format(row['price'], ',.2f')} {tags}{vet}")
        t = summary["telegram"]
        print(f"رموز الفيتو في هذه الجلسة: {summary['veto_codes'] or '—'}")
        print(f"رسائل Telegram: وصلت {t['sent']}" + (" (محاكاة: كُتبت في outbox)" if tg.dry else "") + f" | لم تصل {t['failed']}"
              + (f" | صور لم تصل {t['photo_failed']}" if t["photo_failed"] else "")
              + (f" | أخطاء استقبال {t['poll_errors']}" if t["poll_errors"] else ""))
        print(f"سلامة السجل: {'سليم' if summary['ledger_ok'] else 'خلل: ' + ' ؛ '.join(summary['ledger_errors'][:3])} | بصمة الرأس: {summary['anchor']}")
        print(paper.summary_ar())
        led.db.close()
        return 0 if summary["ledger_ok"] else 1
    finally:
        if bridge is not None:
            try:
                bridge.m.shutdown()
            except Exception:
                pass
        lock.close()


if __name__ == "__main__":
    sys.exit(main())
