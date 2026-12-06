"""مراقب حتمي: يعمل بالبرمجة وحدها كل خطوة. النموذج اللغوي (ai_hook) يُستدعى فقط عند حدث مهم أو توصية جديدة.

كل دورة قرار (تشغيل للمحرك) تُلحق صفًا بسجل القرارات: ما صدر، وما انتُظر، وما رُفض مع أسبابه والإعداد الذي كان سيصدر.
التصنيف (انتظار / مرفوضة) يقرأ بنية نتيجة المحرك: الرموز veto_codes والإعداد المرشح candidate، لا النص العربي.
الرموز تُحفظ في الصف نفسه (extra.veto_codes) فتدخل سلسلة البصمات.
حين لا يكون المصدر Exness تحمل كل رسالة تنبيهًا بأن الأسعار ليست أسعار Exness.
حين يكون المصدر Exness تمر كل توصية قابلة للتنفيذ ببوابة السعر (عمر التيك + الفرق عن المرجع) وإلا حُجبت.
كل إرسال إلى Telegram يمر من deliver(): الناجح يُعدّ في sent والفاشل في send_failed، مع إشعار واحد في الطرفية.

المتابعة الورقية (كلها افتراضية، وكل رسالة تقول ذلك):
- تُتابَع التوصية على شموع 5m التي فُتحت بعد إصدارها فقط؛ لا حدث يُختم بوقت يسبق الإصدار.
- توصية معلّقة تُلغى إذا دخل وقتها نافذة حدث اقتصادي عالي التأثير (قبله بساعة)، كما تقول شروط الإلغاء في نصها.
- last_rec هو ما يُعرض للمستخدم: إعداد حُجب (توصية مفتوحة، تهدئة، بوابة السعر) يُعرض انتظارًا مع سببه، لا توصية قائمة.
- نتيجة الصفقة تدخل حواجز المخاطر تحت يوم إغلاقها (UTC) في المسارين: التشغيل الحي والاستعادة بعد إعادة التشغيل."""
from __future__ import annotations
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
from .config import Account, risk_pct_error
from .engine import analyze
from .indicators import atr
from .ledger import Ledger, LedgerIntegrityError
from . import reports
from . import recommendation as codes
from .paper import (ISSUED, PRICE_GATE, REJECTED, REGISTRY_PATH, SUPPRESSED_COOLDOWN, SUPPRESSED_OPEN, WAIT,
                    PaperAccount, maturity_of, setup_of, stamp, would_be_setup)
from .recommendation import DEFAULT_STRATEGY_ID, Recommendation, format_ar, source_notice, uae
from .risk import RiskGuard
from .structure import market_structure

STATE = Path(__file__).resolve().parent.parent / "data" / "state.json"
BAR = pd.Timedelta(minutes=5)
NEWS_BEFORE_MIN, NEWS_AFTER_MIN = 60, 30                  # نافذة فيتو الأخبار في المحرك: قبل الحدث بساعة وبعده بنصف ساعة
VIRTUAL = "افتراضية"                                      # وسم كل رسالة متابعة: لا صفقة منفّذة
STATUS_AR = {"PENDING": "بانتظار الدخول", "ACTIVE": "مفعّلة (دخول افتراضي)", "TP1": "بلغت الهدف 1", "TP2": "بلغت الهدف 2",
             "CLOSED_SL": "أُغلقت على وقف الخسارة", "CLOSED_TP3": "أُغلقت على الهدف 3", "CLOSED_BE": "أُغلقت عند سعر الدخول",
             "CLOSED_MANUAL": "أُغلقت يدويًا", "EXPIRED": "انتهت صلاحيتها دون دخول", "CANCELLED": "أُلغيت قبل الدخول"}


class Monitor:
    def __init__(self, provider, acct: Account, ledger: Ledger, telegram, *, events=None, ai_hook=None,
                 cooldown_min: int = 45, state_path: Path = STATE, risk_pct=None, paper: PaperAccount | None = None,
                 gate=None, strategy_id: str = DEFAULT_STRATEGY_ID, registry_path=REGISTRY_PATH, console=print):
        if risk_pct is not None and risk_pct_error(risk_pct):    # القاعدة: حتى 1% لكل صفقة، لا استثناء من أي مصدر
            raise ValueError(risk_pct_error(risk_pct))
        self.p, self.acct, self.led, self.tg = provider, acct, ledger, telegram
        self.has_calendar = events is not None                   # None = لا تقويم اقتصادي متصل (يُقال ذلك في نص التوصية)
        self.events = events or []; self.ai_hook = ai_hook; self.cool = timedelta(minutes=cooldown_min)
        self.paper = paper; self._guard = None if paper else RiskGuard(acct)
        self.gate = gate; self.strategy_id = strategy_id; self.registry_path = registry_path
        self.mode = paper.mode if paper else "account"
        self.notice = source_notice(getattr(provider, "name", ""))
        self.alerts_on = True; self.state_path = state_path; self.risk_pct = risk_pct
        self.last_bar_ts = None; self.last_rec: Recommendation | None = None; self.last_sent: dict = {}
        self.stale = False; self.fail_count = 0; self.last_price: float | None = None; self.last_gate: dict | None = None
        self.log: list[dict] = []; self.sent = 0; self.triggers_seen = 0; self.analyses = 0
        self.last_struct = None; self.ai_calls = 0; self.outcomes = Counter()
        self._last15 = None; self.last_outcome: str | None = None; self.down_since: datetime | None = None
        self.veto_counts = Counter()                             # عدد دورات القرار لكل رمز فيتو (بالرمز لا بالنص)
        # التسليم: sent = رسائل نصية وصلت فعلًا (أو كُتبت في outbox في وضع المحاكاة)، send_failed = لم تصل
        self.console = console; self.send_failed = 0; self.photo_failed = 0; self.delivery_down = False
        if hasattr(telegram, "tagger"):                          # إشعارات العميل نفسه (رسائل قديمة، حد المعدل) تحمل التنبيه أيضًا
            telegram.tagger = self.tag
        self._restore()

    @property
    def guard(self) -> RiskGuard:
        return self.paper.guard if self.paper else self._guard

    def _restore(self):
        """بعد إعادة التشغيل: آخر شمعة عولجت (كي لا تُتخطى شموع فترة التوقف لصفقة مفتوحة) وآخر إصدار لكل اتجاه."""
        try:
            v = self.led.meta_get("last_bar_ts")
            if v: self.last_bar_ts = pd.Timestamp(v)
            for side, ts in self.led.db.execute("select decision, max(ts) from recs group by decision"):
                if ts: self.last_sent[side] = datetime.fromisoformat(ts)
        except Exception as e:                                   # سجل قديم أو تالف: نبدأ كأول تشغيل
            self.log.append({"ts": datetime.now(timezone.utc).isoformat(), "kind": "error", "msg": f"restore: {type(e).__name__}"})

    # ---------- مساعدات
    def tag(self, text: str) -> str:
        """يلحق تنبيه "ليست أسعار Exness" بأي رسالة حين يكون المصدر غير Exness (مرة واحدة)."""
        return text if (not self.notice or self.notice in text) else f"{text}\n\n{self.notice}"

    def deliver(self, text, photo=None) -> bool:
        """إرسال واحد إلى Telegram مع عدّ النتيجة الفعلية. Telegram.send يعيد False ولا يرفع، فتجاهل قيمته يعدّ الفاشل مرسلًا.
        إشعار واحد في الطرفية عند أول فشل، وآخر عند عودة التسليم (بلا تكرار بينهما). الصورة اختيارية وتُعدّ وحدها."""
        try:
            ok = bool(self.tg.send(text))
        except Exception:                                        # عميل بديل قد يرفع: يُعامل كفشل تسليم لا كخطأ داخلي
            ok = False
        if not ok:
            self.send_failed += 1
            if not self.delivery_down:
                self.delivery_down = True
                why = str(getattr(self.tg, "last_error", "") or "")[:120]
                self._console("⚠️ تعذر تسليم رسالة إلى Telegram" + (f" ({why})" if why else "") + ". النص محفوظ في ملف outbox المحلي. "
                              "ما يفشل بعدها يُعدّ ولا يتكرر هذا السطر حتى يعود التسليم.")
            return False
        self.sent += 1
        if self.delivery_down:
            self.delivery_down = False
            self._console(f"✅ عاد تسليم رسائل Telegram (لم يصل قبلها {self.send_failed} رسالة في هذه الجلسة).")
        if photo:                                                # الصورة رسالة مستقلة: تحمل وسم "افتراضية" وتنبيه المصدر في شرحها
            try:
                pok = bool(self.tg.send_photo(photo, self.photo_caption()))
            except Exception:
                pok = False
            if not pok: self.photo_failed += 1
        return True

    def photo_caption(self) -> str:
        return self.tag(f"رسم التوصية ال{VIRTUAL} (تحليل فقط، لا صفقة منفّذة).")

    def _console(self, line: str) -> None:
        try:
            if self.console: self.console(line)
        except Exception:
            pass

    def _say(self, text, photo=None) -> bool:
        """تنبيه للمستخدم (يحترم إيقاف التنبيهات). يعيد True فقط إذا وصلت الرسالة فعلًا."""
        return self.deliver(self.tag(text), photo) if self.alerts_on else False

    def _log(self, now, kind, msg):
        self.log.append({"ts": now.isoformat(), "kind": kind, "msg": msg}); self.log = self.log[-200:]

    def triggers(self, fr, now, new5: bool = True) -> list[str]:
        """محفزات رخيصة. محفزا الحجم والتقلب يُحسبان من آخر شمعة 5m مغلقة، فيطلقان مرة واحدة لكل شمعة جديدة (new5)
        لا في كل خطوة: صف واحد في سجل القرارات يقابل معلومة جديدة واحدة، مهما كان إيقاع الاستعلام."""
        out = []; f5, f15 = fr["5m"], fr["15m"]
        if new5 and len(f5) > 40 and f5["volume"].iloc[-1] > 3 * f5["volume"].iloc[-21:-1].mean(): out.append("ارتفاع حجم غير عادي")
        if new5 and len(f5) > 40:
            rng = f5["high"].iloc[-1] - f5["low"].iloc[-1]
            if rng > 3 * float(atr(f5).iloc[-2]): out.append("تقلب غير طبيعي")
        if len(f15) > 60:
            ms = market_structure(f15); sig = (ms["trend"], ms["bos"], ms["choch"])
            if self.last_struct is not None and sig != self.last_struct and (ms["bos"] or ms["choch"]): out.append("اختراق/تغير بنية على 15m")
            self.last_struct = sig
        for ev in self.events:
            dt = (ev["time"] - now).total_seconds() / 60
            if 0 <= dt <= 60 and ev.get("_warned") is None: ev["_warned"] = True; out.append(f"اقتراب حدث: {ev['title']}")
        return out

    def _sizing_account(self, now) -> Account:
        """الحساب الذي يُحسب عليه اللوت: الرصيد الورقي الحالي إن وُجد، والسبريد الحي إن وفّره المصدر (Exness)."""
        spread = None
        fn = getattr(self.p, "spread", None)
        if callable(fn):
            try: spread = float(fn(now))
            except Exception: spread = None
        if self.paper: return self.paper.sizing_account(spread)
        return self.acct.with_(spread=spread) if spread and spread > 0 else self.acct

    def _system(self, now, outcome, note="", rec_id=None):
        try:
            self.led.record_decision(now, kind="SYSTEM", source=getattr(self.p, "name", ""), mode=self.mode,
                                     decision="NONE", outcome=outcome, rec_id=rec_id, extra={"note": note})
        except Exception as e:
            self._log(now, "error", f"journal: {type(e).__name__}")

    # ---------- الخطوة الرئيسية
    def step(self, now: datetime) -> Recommendation | None:
        try:
            fr = self.p.frames(pd.Timestamp(now)); price = self.p.last_price(now)
        except Exception as e:                                   # انقطاع الاتصال
            self.fail_count += 1
            if not self.stale:
                self.stale = True; self.down_since = now
                self._say("⚠️ توقف الاتصال بالبيانات: " + str(e)[:120]); self._log(now, "conn", "down")
                self._system(now, "DATA_DOWN", type(e).__name__)
            return None
        if self.stale:
            self.stale = False; self.down_since = None
            self._say("✅ عاد الاتصال بالبيانات."); self._log(now, "conn", "up")
            self._system(now, "DATA_UP", f"بعد {self.fail_count} محاولة فاشلة")
        self.fail_count = 0; self.last_price = price
        gate_row = None
        if self.gate is not None:                                # مطابقة السعر في كل خطوة (تُسجَّل في price_diff.csv)
            gate_row = self.last_gate = self.gate.check(now)
        f5 = fr["5m"]; self.closes = fr["15m"]["close"].tail(96).round(2).tolist()
        # 1) متابعة الصفقات على الشموع المغلقة الجديدة (بالترتيب الزمني)
        new = f5 if self.last_bar_ts is None else f5[f5.index > self.last_bar_ts]
        if self.last_bar_ts is None: new = f5.tail(1)
        elif len(new) > 1:
            if not self.led.open_recs(): new = new.tail(1)       # لا صفقة مفتوحة: لا حاجة لإعادة شموع فترة التوقف
            elif len(f5) and f5.index[0] > self.last_bar_ts + pd.Timedelta(minutes=5):
                self._log(now, "error", "فجوة بيانات أطول من نافذة الشموع: متابعة صفقة مفتوحة قد تكون ناقصة")
                self._system(now, "DATA_GAP", f"آخر شمعة معالجة {self.last_bar_ts}، أول شمعة متاحة {f5.index[0]}")
        for ts, b in new.iterrows():
            opened, end = ts.to_pydatetime(), (ts + BAR).to_pydatetime()
            self._cancel_for_news(end, now)                      # شرط الإلغاء المكتوب في التوصية: حدث عالي التأثير يقترب
            # الشمعة التي فُتحت قبل إصدار التوصية لا تُحسب لها (bar_end يفعّل هذا الفحص والصلاحية بنهاية الشمعة)
            for ev in self.led.update(float(b.high), float(b.low), opened, bar_end=end):
                self._on_event(ev, now)
        self._cancel_for_news(now, now)
        new5 = bool(len(f5)) and (self.last_bar_ts is None or f5.index[-1] != self.last_bar_ts)
        if new5:
            self.last_bar_ts = f5.index[-1]; self.led.meta_set("last_bar_ts", self.last_bar_ts.isoformat())
        # 2) محفزات رخيصة؛ التحليل الحتمي عند إغلاق شمعة 15m أو عند محفز
        trg = self.triggers(fr, now, new5); self.triggers_seen += len(trg)
        f15 = fr["15m"]; new15 = bool(len(f15)) and (self._last15 is None or f15.index[-1] > self._last15)
        if not (trg or new15): return self.last_rec
        if len(f15): self._last15 = f15.index[-1]
        acct = self._sizing_account(now)
        rec = analyze(fr, acct, now, price, guard=self.guard, events=self.events if self.has_calendar else None,
                      price_source=self.p.name, risk_pct=self.risk_pct); self.analyses += 1
        stamp(rec, self.strategy_id, self.registry_path)
        # 3) تصنيف النتيجة: صدرت / انتظار / مرفوضة (مع الإعداد الذي كان سيصدر) / محجوبة ببوابة السعر / مكررة
        outcome, rejected = WAIT, False
        shown = rec                                              # ما يُعرض للمستخدم (المساعد واللوحة): لا إعداد محجوب كتوصية قائمة
        if rec.decision != "WAIT":
            setup = setup_of(rec)
            if gate_row is not None and not gate_row["ok"]:
                outcome, rejected = PRICE_GATE, True
                why = ["بوابة السعر حجبت التوصية: " + r for r in gate_row["reasons"]] or ["بوابة السعر حجبت التوصية"]
                setup = {**setup, "hypothetical": True, "refused_by": [codes.PRICE_GATE]}     # المفاتيح نفسها كأي إعداد مرفوض
                rec = shown = self._held(rec, setup, why, codes.PRICE_GATE)
            elif self.led.open_recs():                           # لا توصيات متكررة أو متعارضة أثناء صفقة مفتوحة
                outcome = SUPPRESSED_OPEN
                shown = self._held(rec, setup, ["توجد توصية مفتوحة في السجل: لا تصدر توصية ثانية قبل إغلاقها. الإعداد الجديد لم يصدر ولا يُتابَع."],
                                   codes.SUPPRESSED_OPEN)
            elif not self._cooled(rec, now):
                outcome = SUPPRESSED_COOLDOWN
                shown = self._held(rec, setup, [f"فترة تهدئة {int(self.cool.total_seconds() // 60)} دقيقة بعد آخر توصية في الاتجاه نفسه: الإعداد الجديد لم يصدر ولا يُتابَع."],
                                   codes.SUPPRESSED_COOLDOWN)
            else: outcome = ISSUED
        else:                                                    # WAIT: الإعداد المرشح من المحرك نفسه (بنية، لا نص)
            setup = would_be_setup(fr, acct, now, price, rec, risk_pct=self.risk_pct)
            if setup is not None: outcome, rejected = REJECTED, True
        self.last_rec = shown; self.last_outcome = outcome
        for c in dict.fromkeys(rec.veto_codes): self.veto_counts[c] += 1
        extra = {"triggers": trg, "bar15": str(self._last15), "score": rec.score, "confluence": rec.reasons,
                 "veto_codes": list(rec.veto_codes)}
        if gate_row is not None:
            extra["price_gate"] = {k: gate_row.get(k) for k in ("ok", "diff_bps", "diff_usd", "tick_age_s", "exness_spread")}
        journal = dict(source=self.p.name, mode=self.mode, price=price, decision=rec.decision, rejected=rejected,
                       vetoes=rec.vetoes, setup=setup, strategy_id=rec.strategy_id, maturity=rec.maturity,
                       balance=self.paper.start_balance if self.paper else self.acct.balance, equity=self.guard.equity, extra=extra)
        if outcome == ISSUED:
            if gate_row is not None: rec.reasons.append(self.gate.describe(gate_row))
            if self.ai_hook: self.ai_calls += 1; rec.reasons.append("مراجعة النموذج: " + str(self.ai_hook(rec, trg)))
            try:                                                 # القرار والتوصية في معاملة واحدة: إما يُسجَّلان معًا أو لا شيء
                self.led.record_decision(now, outcome=ISSUED, rec_id=rec.id, commit=False, **journal); self.led.add(rec)
            except LedgerIntegrityError as e:
                self.led.db.rollback()                            # لا يبقى قرار "صدرت" بلا توصية
                outcome = "ERROR"; self._log(now, "error", f"ledger: {e}"); self.veto_counts[codes.LEDGER_ERROR] += 1
                shown = self.last_rec = self._held(rec, setup, [f"تعذر تسجيل التوصية في السجل: {e}"], codes.LEDGER_ERROR)
                self.led.record_decision(now, outcome=outcome, **{**journal, "vetoes": [f"تعذر تسجيل التوصية: {e}"],
                                                                  "extra": {**extra, "veto_codes": [codes.LEDGER_ERROR]}})
            else:
                self.last_sent[rec.decision] = now; self._log(now, "rec", f"{rec.decision} @ {rec.price:.0f}")
                delivered = self._say(format_ar(rec), self._chart(fr, rec))
                if self.alerts_on and not delivered:              # توصية مسجَّلة لم تصل للمستخدم: تُثبَّت في السجل كي لا تُحسب "مُبلَّغة"
                    self._log(now, "error", f"لم تُسلَّم التوصية {rec.id} إلى Telegram")
                    self._system(now, "DELIVERY_FAILED", "recommendation text not delivered to Telegram", rec_id=rec.id)
        else:
            self.led.record_decision(now, outcome=outcome, **journal)
        self.outcomes[outcome] += 1; self.last_outcome = outcome
        for t in trg: self._log(now, "trigger", t)
        self.export(now, price); return shown

    @staticmethod
    def _held(rec, setup, why, code) -> Recommendation:
        """إعداد وُجد ولم يصدر (بوابة السعر، توصية مفتوحة، تهدئة): كائن انتظار يحمل السبب ورمزه والإعداد مرشحًا افتراضيًا.
        لا مستويات فيه، فلا يُعرض كتوصية قائمة ولا يُرسم ولا يُحسب عليه لوت."""
        return Recommendation(id=rec.id, ts=rec.ts, decision="WAIT", symbol=rec.symbol, price=rec.price,
                              price_source=rec.price_source, price_time=rec.price_time, score=rec.score,
                              reasons=rec.reasons, news=rec.news, strategy_id=rec.strategy_id, maturity=rec.maturity,
                              vetoes=list(why), veto_codes=[code] * len(why),
                              candidate={**setup, "hypothetical": True, "refused_by": [code]})

    def _cancel_for_news(self, upto: datetime, now: datetime) -> None:
        """يلغي التوصيات المعلّقة حين يدخل الوقت `upto` نافذة حدث عالي التأثير (قبله بساعة إلى بعده بنصف ساعة):
        هذا شرط الإلغاء المطبوع في نص التوصية، والمحرك نفسه يرفض أي دخول جديد في النافذة ذاتها. المفعّلة لا تُمسّ."""
        if not self.events: return
        for r in self.led.open_recs():
            if r["status"] != "PENDING": continue
            issued = datetime.fromisoformat(r["ts"])
            for ev in self.events:
                start, end = ev["time"] - timedelta(minutes=NEWS_BEFORE_MIN), ev["time"] + timedelta(minutes=NEWS_AFTER_MIN)
                if start < upto and issued < end and upto > issued:
                    when = min(max(start, issued), now)
                    e = self.led.cancel(r["id"], when, f"أُلغيت قبل الدخول: اقتراب حدث اقتصادي عالي التأثير ({ev['title']})")
                    self._on_event(e, now); break

    def _chart(self, fr, rec):
        try:
            from .chart import draw
            d = self.state_path.parent / "charts"; d.mkdir(parents=True, exist_ok=True)
            return draw(fr["15m"], rec, str(d / f"{rec.id}.png"))
        except Exception as e:                      # الرسم اختياري: لا يوقف التوصية
            self.log.append({"ts": rec.ts.isoformat(), "kind": "error", "msg": f"chart: {e}"}); return None

    def _cooled(self, rec, now) -> bool:
        last = self.last_sent.get(rec.decision)
        return last is None or now - last >= self.cool

    def _should_send(self, rec, now) -> bool:
        if self.led.open_recs(): return False                         # لا توصيات متكررة أو متعارضة أثناء صفقة مفتوحة
        return self._cooled(rec, now)

    def _in_current_epoch(self, rec_id: str) -> bool:
        """هل صدرت التوصية في الفترة الورقية الحالية؟ التعريف نفسه في PaperAccount.restore (فترة الإصدار)، كي يتطابق
        الرصيد والحواجز في التشغيل الحي وبعد إعادة التشغيل. توصية بلا قرار إصدار مسجَّل (سجل قديم) تُحسب كما كانت."""
        if not self.paper: return True
        row = self.led.db.execute("select max(seq) from decisions where rec_id=? and outcome=?", (rec_id, ISSUED)).fetchone()
        return row is None or row[0] is None or row[0] > self.paper.epoch_seq

    def _on_event(self, ev, now):
        icons = {"ENTRY": "🔔", "TP1": "🎯", "TP2": "🎯🎯", "CLOSED_TP3": "🏆", "CLOSED_SL": "🛑", "CANCELLED": "❌", "EXPIRED": "⌛",
                 "CLOSED_BE": "➖", "CLOSED_MANUAL": "✋"}
        typ, rid = ev["type"], ev["rec_id"]
        at = f" عند {ev['price']:,.2f}" if ev.get("price") is not None and typ not in ("CANCELLED", "EXPIRED") else ""
        text = f"{icons.get(typ, '•')} توصية {rid}: {ev['note']}{at}"
        extra = [f"متابعة {VIRTUAL} (ورقية): لا صفقة منفّذة."]
        if typ.startswith("CLOSED"):
            r = self.led.db.execute("select pnl, closed_ts from recs where id=?", (rid,)).fetchone()
            if r and r["pnl"] is not None:
                extra.insert(0, f"النتيجة الصافية ال{VIRTUAL}: {r['pnl']:+.2f}$")
                if self._in_current_epoch(rid):                  # يوم الخسارة = يوم إغلاق الصفقة (UTC)، لا يوم الخطوة التي لاحظته
                    day = datetime.fromisoformat(r["closed_ts"]).astimezone(timezone.utc).strftime("%Y-%m-%d")
                    self.guard.record(r["pnl"], day)
                else:
                    extra.append("صدرت في فترة ورقية سابقة: نتيجتها في السجل والتقارير، ولا تدخل رصيد الفترة الحالية ولا حواجزها.")
                    self._log(now, "event", f"{rid} {typ}: خارج الفترة الورقية الحالية")
        self._say(text + "\n" + "\n".join(extra))
        self._log(now, "event", f"{rid} {typ}")

    def _rejected_rows(self, limit: int = 12) -> list:
        """آخر الفرص المرفوضة من سجل القرارات (إعداد وُجد ثم رُفض): الأسباب بالعربية، الرموز، وملخص الإعداد."""
        out = []
        for r in self.led.db.execute("select seq, ts, outcome, source, vetoes, setup, extra from decisions "
                                     "where rejected=1 order by seq desc limit ?", (int(limit),)):
            try:
                why, setup, extra = json.loads(r["vetoes"] or "[]"), json.loads(r["setup"] or "null"), json.loads(r["extra"] or "{}")
            except ValueError:
                why, setup, extra = [], None, {}
            setup = setup if isinstance(setup, dict) else {}
            keep = ("side", "entry_lo", "entry_hi", "sl", "tps", "lot", "lot_needed", "min_lot", "min_lot_loss_usd",
                    "min_lot_risk_pct", "risk_target_usd", "score", "quality")
            out.append({"seq": r["seq"], "ts": r["ts"], "outcome": r["outcome"], "source": r["source"], "reasons": why,
                        "codes": list(dict.fromkeys((extra if isinstance(extra, dict) else {}).get("veto_codes") or [])),
                        "setup": {k: setup.get(k) for k in keep if k in setup}})
        return out

    def export(self, now, price):
        st = self.led.stats()
        rows = [dict(r) for r in self.led.db.execute("select id,ts,side,status,entry_lo,entry_hi,sl,tp1,tp2,tp3,lot,pnl,r_mult,kind from recs order by ts desc limit 50")]
        exness = not self.notice
        head = self.led.chain_head()
        ok, why = self.guard.allowed(now.strftime("%Y-%m-%d"))
        totals = {r[0]: r[1] for r in self.led.db.execute("select outcome, count(*) from decisions where kind='CYCLE' group by outcome")}
        tg_state = "dry-run" if self.tg.dry else ("delivery failing" if self.delivery_down else "connected")
        state = {"updated": now.isoformat(), "price": price, "source": self.p.name, "stale": self.stale, "alerts_on": self.alerts_on,
                 "decision": self.last_rec.to_dict() if self.last_rec else None, "outcome": self.last_outcome,
                 "has_calendar": self.has_calendar, "recs": rows, "stats": st,
                 "closes": getattr(self, "closes", []), "equity": self.guard.equity,
                 "balance0": self.paper.start_balance if self.paper else self.acct.balance, "log": self.log[-40:],
                 "mode": self.mode, "price_notice": self.notice, "price_gate": self.last_gate,
                 "outcomes": dict(self.outcomes), "outcomes_total": totals, "veto_codes": dict(self.veto_counts),
                 "veto_labels": {c: codes.VETO_AR.get(c, c) for c in self.veto_counts},
                 "rejected": self._rejected_rows(),
                 "strategy": {"id": self.strategy_id, "maturity": maturity_of(self.strategy_id, self.registry_path)},
                 "ledger_anchor": head["anchor"],
                 "ledger": {"anchor": head["anchor"], "decisions": head["decisions"], "events": head["events"]},
                 "risk": {"halted": not ok, "reason": why, "consecutive_losses": self.guard.consec_losses,
                          "peak": self.guard.peak},
                 "telegram": {"dry": bool(self.tg.dry), "sent": self.sent, "failed": self.send_failed,
                              "photo_failed": self.photo_failed, "delivery_down": self.delivery_down},
                 "events": [{"title": e["title"], "time": e["time"].isoformat()} for e in self.events],
                 "connections": {"TradingView": "عبر جلسة Claude فقط (الاختبارات والتحليل اليدوي)",
                                 "Exness/MT5": ("متصل (قراءة فقط)" if exness else "verified" if self.acct.verified else "غير متصل (قيم من لقطة الشاشة)"),
                                 "Telegram": tg_state, "data": self.p.name},
                 "agents": {"market": "ok", "technical": "ok", "liquidity": "ok (FVG/OB/Sweep مستنتجة، بلا Order Book)", "news": ("ok" if self.events else "بلا أحداث") if self.has_calendar else "غير متصل: لا تقويم اقتصادي (فيتو الأخبار غير مفعّل)",
                            "strategy_lab": "pine backtests", "risk": "ok", "reviewer": "ok", "master": "ok"}}
        self.state_path.parent.mkdir(exist_ok=True)
        self.state_path.write_text(json.dumps(state, ensure_ascii=False, default=str, indent=1), encoding="utf-8")
        return state


class Assistant:
    """سياق مساعد Telegram: إجابات من السجل أولًا ثم من آخر تحليل حتمي، ومصادرها محددة.
    - توصية مفتوحة في السجل: هي "التوصية القائمة"، وتُعرض بحالتها (بانتظار الدخول / مفعّلة / بلغت هدفًا).
    - آخر توصية أُغلقت أو أُلغيت أو انتهت: يُقال ذلك بحالتها من السجل، ولا تُعرض مستوياتها كفرصة حالية.
    - إعداد حجبه المراقب (توصية مفتوحة، تهدئة، بوابة السعر): انتظار مع السبب، بلا مستويات.
    - البيانات متوقفة: يُقال ذلك أولًا مع عمر آخر تحليل، ولا يُقدَّم القديم على أنه حالي."""
    def __init__(self, mon: Monitor, now_fn): self.m, self.now = mon, now_fn

    def _rec(self):
        now = self.now(); self.m.step(now); return self.m.last_rec

    def _open(self):
        """(صف السجل، التوصية كما صدرت) لأحدث توصية مفتوحة، أو (None, None)."""
        rows = sorted(self.m.led.open_recs(), key=lambda r: r["ts"])
        if not rows: return None, None
        try:
            return rows[-1], Recommendation.from_dict(json.loads(rows[-1]["payload"]))
        except (ValueError, TypeError):
            return rows[-1], None

    def _stale_note(self, r) -> str:
        """تحذير صريح حين يكون الاتصال بالبيانات متوقفًا: ما يُعرض بعده قديم وليس تحليلًا حاليًا."""
        if not self.m.stale: return ""
        now = self.now(); since = self.m.down_since
        out = "⚠️ الاتصال بالبيانات متوقف" + (f" منذ {uae(since)}" if since else "") + ": لا يوجد تحليل حالي ولا سعر حالي."
        if r is not None:
            age = max(0, int((now - r.ts).total_seconds() // 60))
            out += f"\nما يلي آخر تحليل قبل الانقطاع، وهو قديم (عمره {age} دقيقة، منذ {uae(r.ts)}). لا تعتمد عليه."
        return out

    def _status_line(self, row) -> str:
        st = row["status"]; line = f"حالة التوصية {row['id']} في السجل: {STATUS_AR.get(st, st)}"
        if row["entry_price"] is not None: line += f" | سعر الدخول ال{VIRTUAL}: {row['entry_price']:,.2f}"
        if row["pnl"] is not None: line += f" | النتيجة الصافية ال{VIRTUAL}: {row['pnl']:+.2f}$"
        return line

    def _last_final(self, r):
        """سطر حالة آخر توصية صادرة إن لم تعد مفتوحة (ملغاة/منتهية/مغلقة)، أو None إن لم تكن r توصية صادرة."""
        if r is None or r.decision == "WAIT": return None
        row = self.m.led.db.execute("select * from recs where id=?", (r.id,)).fetchone()
        side = {"BUY": "شراء", "SELL": "بيع"}.get(r.decision, r.decision)
        if row is None: return f"آخر إعداد ({side}) لم يُسجَّل في السجل ولا يُتابَع."
        return f"آخر توصية ({side}) لم تعد قائمة. " + self._status_line(row)

    def analyze(self, intent):
        r = self._rec(); tag = self.m.tag
        if r is None: return tag("لا توجد بيانات حديثة الآن." + (" الاتصال بالبيانات متوقف." if self.m.stale else ""))
        note = self._stale_note(r); head = (note + "\n\n") if note else ""
        row, cur = self._open()
        acct = self.m.paper.base if self.m.paper else self.m.acct
        if cur is not None:                                      # توصية مفتوحة في السجل: هي المرجع، بحالتها
            status = self._status_line(row)
            if intent == "sl": return tag(f"{head}وقف الخسارة المقترح: {cur.sl:,.2f}\n{status}\nمصدر: تحليل {cur.price_source} الحتمي")
            if intent == "tp": return tag(f"{head}الأهداف: " + " | ".join(f"{t:,.2f}" for t in cur.tps) + f"\n{status}")
            if intent == "lot": return tag(f"{head}اللوت المسموح بمخاطرة {acct.risk_pct:.1%}: {cur.lot:.2f}\n{status}")
            more = ""
            if r.id != cur.id and r.decision == "WAIT" and r.candidate is not None:
                more = "\n\nآخر تحليل: " + " ".join(r.vetoes)
            return tag(f"{head}📌 توصية مفتوحة ({VIRTUAL}). {status}\n\n{format_ar(cur)}{more}")
        final = self._last_final(r)
        if final is not None:                                    # آخر توصية أُلغيت/انتهت/أُغلقت: لا تُعرض كفرصة حالية
            return tag(f"{head}لا توجد توصية قائمة الآن.\n{final}\nالتحليل التالي عند إغلاق شمعة 15m القادمة.")
        if intent in ("sl", "tp", "lot"):
            what = {"sl": "وقف خسارة", "tp": "أهداف", "lot": f"لوت (المخاطرة المسموحة {acct.risk_pct:.1%})"}[intent]
            return tag(f"{head}لا يوجد {what} الآن: لا توصية قائمة. راجع سبب الانتظار:\n" + "\n".join("• " + v for v in (r.vetoes or r.reasons)))
        return tag(head + format_ar(r))

    def market_summary(self):
        r = self._rec()
        if r is None: return self.m.tag("لا توجد بيانات حديثة الآن (الاتصال بالبيانات متوقف).")
        note = self._stale_note(r)
        row, cur = self._open()
        lines = []
        if note:
            lines += [note, f"السعر حينها {r.price:,.2f} ({r.price_source})", f"القرار حينها: {r.decision}"]
        else:
            lines += [f"السعر {r.price:,.2f} ({r.price_source})"]
            final = self._last_final(r)
            lines.append("القرار الحالي: " + ("WAIT — " + final if final else r.decision))
        if row is not None: lines.append("توصية مفتوحة: " + self._status_line(row))
        if r.decision == "WAIT" or note: lines += ["• " + v for v in (r.vetoes or r.reasons)]
        elif not self._last_final(r): lines += ["• " + v for v in r.reasons]
        return self.m.tag("\n".join(lines))

    def stats(self, period):
        """نتائج اليوم / الأسبوع بتعريف التقارير نفسه (btcpro.reports): يوم الإمارات التقويمي الحالي، وآخر 7 أيام إماراتية.
        الجواب هو نص daily_report / weekly_report كما يُرسل في التقرير الدوري، فلا تعريفان مختلفان للفترة."""
        now = self.now(); today = period == "today"
        body = reports.daily_report(self.m.led, now) if today else reports.weekly_report(self.m.led, now)
        out = f"نتائج {'اليوم' if today else 'الأسبوع'} (افتراضية) حتى هذه اللحظة:\n{body}"
        if self.m.paper: out += "\n" + self.m.paper.summary_ar()
        return self.m.tag(out)

    def set_alerts(self, on): self.m.alerts_on = on

    def cancel_last(self):
        """لا حذف من السجل: المعلّقة تُلغى (وتبقى مسجّلة ملغاة)، والمفعّلة تُغلق افتراضيًا بالسعر الحالي وتُحسب نتيجتها."""
        rows = self.m.led.open_recs()
        if not rows: return "لا توجد توصية مفتوحة لإلغائها."
        now = self.now(); out = []; price = None
        if any(r["status"] != "PENDING" for r in rows):
            self.m.step(now); price = None if self.m.stale else self.m.last_price
        for r in self.m.led.open_recs():
            if r["status"] == "PENDING":
                self.m.led.cancel(r["id"], now); out.append(f"• {r['id']}: أُلغيت قبل الدخول (تبقى في السجل ملغاة).")
            elif price is None:
                out.append(f"• {r['id']}: مفعّلة وتعذر جلب السعر الآن، فبقيت كما هي.")
            else:
                ev = self.m.led.close_manual(r["id"], price, now); self.m._on_event(ev, now)
                pnl = self.m.led.db.execute("select pnl from recs where id=?", (r["id"],)).fetchone()[0]
                out.append(f"• {r['id']}: كانت مفعّلة فأُغلقت افتراضيًا عند {price:,.2f} بنتيجة صافية {pnl:+.2f}$ (تبقى في السجل).")
        return self.m.tag("\n".join(out) if out else "لا توجد توصية مفتوحة لإلغائها.")

    def news(self):
        ev = self.m.events
        return "الأحداث القادمة:\n" + "\n".join(f"• {e['title']} — {e['time'].isoformat()}" for e in ev) if ev else "لا أحداث عالية التأثير مسجلة. (اربط التقويم الاقتصادي عبر TradingView MCP)"
    def why(self, direction):
        return "تفسير الحركة يحتاج مراجعة أخبار حديثة؛ يعمل عبر Claude + TradingView News وليس بالمراقب الحتمي. اسألني مباشرة في جلسة Claude."
