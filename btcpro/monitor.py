"""مراقب حتمي: يعمل بالبرمجة وحدها كل خطوة. النموذج اللغوي (ai_hook) يُستدعى فقط عند حدث مهم أو توصية جديدة.

كل دورة قرار (تشغيل للمحرك) تُلحق صفًا بسجل القرارات: ما صدر، وما انتُظر، وما رُفض مع أسبابه والإعداد الذي كان سيصدر.
حين لا يكون المصدر Exness تحمل كل رسالة تنبيهًا بأن الأسعار ليست أسعار Exness.
حين يكون المصدر Exness تمر كل توصية قابلة للتنفيذ ببوابة السعر (عمر التيك + الفرق عن المرجع) وإلا حُجبت."""
from __future__ import annotations
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
from .config import Account
from .engine import analyze
from .indicators import atr
from .ledger import Ledger, LedgerIntegrityError
from .paper import (ISSUED, PRICE_GATE, REJECTED, REGISTRY_PATH, SUPPRESSED_COOLDOWN, SUPPRESSED_OPEN, WAIT,
                    PaperAccount, setup_of, stamp, would_be_setup)
from .recommendation import DEFAULT_STRATEGY_ID, Recommendation, format_ar, source_notice
from .risk import RiskGuard
from .structure import market_structure

STATE = Path(__file__).resolve().parent.parent / "data" / "state.json"


class Monitor:
    def __init__(self, provider, acct: Account, ledger: Ledger, telegram, *, events=None, ai_hook=None,
                 cooldown_min: int = 45, state_path: Path = STATE, risk_pct=None, paper: PaperAccount | None = None,
                 gate=None, strategy_id: str = DEFAULT_STRATEGY_ID, registry_path=REGISTRY_PATH):
        self.p, self.acct, self.led, self.tg = provider, acct, ledger, telegram
        self.events = events or []; self.ai_hook = ai_hook; self.cool = timedelta(minutes=cooldown_min)
        self.paper = paper; self._guard = None if paper else RiskGuard(acct)
        self.gate = gate; self.strategy_id = strategy_id; self.registry_path = registry_path
        self.mode = paper.mode if paper else "account"
        self.notice = source_notice(getattr(provider, "name", ""))
        self.alerts_on = True; self.state_path = state_path; self.risk_pct = risk_pct
        self.last_bar_ts = None; self.last_rec: Recommendation | None = None; self.last_sent: dict = {}
        self.stale = False; self.fail_count = 0; self.last_price: float | None = None; self.last_gate: dict | None = None
        self.log: list[dict] = []; self.sent = 0; self.triggers_seen = 0; self.analyses = 0
        self.last_struct = None; self.ai_calls = 0; self.veto_counts = Counter(); self.outcomes = Counter()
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

    def _say(self, text, photo=None):
        if self.alerts_on:
            self.tg.send(self.tag(text)); self.sent += 1
            if photo: self.tg.send_photo(photo)

    def _log(self, now, kind, msg):
        self.log.append({"ts": now.isoformat(), "kind": kind, "msg": msg}); self.log = self.log[-200:]

    def triggers(self, fr, now) -> list[str]:
        out = []; f5, f15 = fr["5m"], fr["15m"]
        if len(f5) > 40 and f5["volume"].iloc[-1] > 3 * f5["volume"].iloc[-21:-1].mean(): out.append("ارتفاع حجم غير عادي")
        if len(f5) > 40:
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

    def _system(self, now, outcome, note=""):
        try:
            self.led.record_decision(now, kind="SYSTEM", source=getattr(self.p, "name", ""), mode=self.mode,
                                     decision="NONE", outcome=outcome, extra={"note": note})
        except Exception as e:
            self._log(now, "error", f"journal: {type(e).__name__}")

    # ---------- الخطوة الرئيسية
    def step(self, now: datetime) -> Recommendation | None:
        try:
            fr = self.p.frames(pd.Timestamp(now)); price = self.p.last_price(now)
        except Exception as e:                                   # انقطاع الاتصال
            self.fail_count += 1
            if not self.stale:
                self.stale = True; self._say("⚠️ توقف الاتصال بالبيانات: " + str(e)[:120]); self._log(now, "conn", "down")
                self._system(now, "DATA_DOWN", type(e).__name__)
            return None
        if self.stale:
            self.stale = False; self._say("✅ عاد الاتصال بالبيانات."); self._log(now, "conn", "up")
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
            for ev in self.led.update(float(b.high), float(b.low), ts.to_pydatetime()):
                self._on_event(ev, now)
        if len(f5) and (self.last_bar_ts is None or f5.index[-1] != self.last_bar_ts):
            self.last_bar_ts = f5.index[-1]; self.led.meta_set("last_bar_ts", self.last_bar_ts.isoformat())
        # 2) محفزات رخيصة؛ التحليل الحتمي عند إغلاق شمعة 15m أو عند محفز
        trg = self.triggers(fr, now); self.triggers_seen += len(trg)
        f15 = fr["15m"]; new15 = len(f15) and (self.last_rec is None or f15.index[-1] > getattr(self, "_last15", pd.Timestamp(0, tz="UTC")))
        if not (trg or new15): return self.last_rec
        if len(f15): self._last15 = f15.index[-1]
        acct = self._sizing_account(now)
        rec = analyze(fr, acct, now, price, guard=self.guard, events=self.events,
                      price_source=self.p.name, risk_pct=self.risk_pct); self.analyses += 1
        stamp(rec, self.strategy_id, self.registry_path)
        # 3) تصنيف النتيجة: صدرت / انتظار / مرفوضة (مع الإعداد الذي كان سيصدر) / محجوبة ببوابة السعر / مكررة
        outcome, rejected = WAIT, False
        if rec.decision != "WAIT":
            setup = setup_of(rec)
            if gate_row is not None and not gate_row["ok"]:
                outcome, rejected = PRICE_GATE, True
                rec = Recommendation(id=rec.id, ts=rec.ts, decision="WAIT", symbol=rec.symbol, price=rec.price,
                                     price_source=rec.price_source, price_time=rec.price_time, score=rec.score,
                                     reasons=rec.reasons, news=rec.news, strategy_id=rec.strategy_id, maturity=rec.maturity,
                                     vetoes=["بوابة السعر حجبت التوصية: " + r for r in gate_row["reasons"]])
            elif self.led.open_recs(): outcome = SUPPRESSED_OPEN          # لا توصيات متكررة أو متعارضة أثناء صفقة مفتوحة
            elif not self._cooled(rec, now): outcome = SUPPRESSED_COOLDOWN
            else: outcome = ISSUED
        else:
            setup = would_be_setup(fr, acct, now, price, rec, risk_pct=self.risk_pct)
            if setup is not None: outcome, rejected = REJECTED, True
        self.last_rec = rec
        for v in rec.vetoes: self.veto_counts[v.split(':')[0][:48]] += 1
        extra = {"triggers": trg, "bar15": str(self._last15), "score": rec.score, "confluence": rec.reasons}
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
                outcome = "ERROR"; self._log(now, "error", f"ledger: {e}")
                self.led.record_decision(now, outcome=outcome, **{**journal, "vetoes": [f"تعذر تسجيل التوصية: {e}"]})
            else:
                self.last_sent[rec.decision] = now; self._say(format_ar(rec), self._chart(fr, rec)); self._log(now, "rec", f"{rec.decision} @ {rec.price:.0f}")
        else:
            self.led.record_decision(now, outcome=outcome, **journal)
        self.outcomes[outcome] += 1
        for t in trg: self._log(now, "trigger", t)
        self.export(now, price); return rec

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

    def _on_event(self, ev, now):
        icons = {"ENTRY": "🔔", "TP1": "🎯", "TP2": "🎯🎯", "CLOSED_TP3": "🏆", "CLOSED_SL": "🛑", "CANCELLED": "❌", "EXPIRED": "⌛",
                 "CLOSED_BE": "➖", "CLOSED_MANUAL": "✋"}
        self._say(f"{icons.get(ev['type'], '•')} توصية {ev['rec_id']}: {ev['note']} عند {ev['price']:,.2f}")
        self._log(now, "event", f"{ev['rec_id']} {ev['type']}")
        if ev["type"].startswith("CLOSED"):
            r = self.led.db.execute("select pnl from recs where id=?", (ev["rec_id"],)).fetchone()
            if r and r[0] is not None: self.guard.record(r[0], now.strftime("%Y-%m-%d"))

    def export(self, now, price):
        st = self.led.stats()
        rows = [dict(r) for r in self.led.db.execute("select id,ts,side,status,entry_lo,entry_hi,sl,tp1,tp2,tp3,lot,pnl,r_mult,kind from recs order by ts desc limit 50")]
        exness = not self.notice
        state = {"updated": now.isoformat(), "price": price, "source": self.p.name, "stale": self.stale, "alerts_on": self.alerts_on,
                 "decision": self.last_rec.to_dict() if self.last_rec else None, "recs": rows, "stats": st,
                 "closes": getattr(self, "closes", []), "equity": self.guard.equity,
                 "balance0": self.paper.start_balance if self.paper else self.acct.balance, "log": self.log[-40:],
                 "mode": self.mode, "price_notice": self.notice, "price_gate": self.last_gate,
                 "outcomes": dict(self.outcomes), "ledger_anchor": self.led.chain_head()["anchor"],
                 "events": [{"title": e["title"], "time": e["time"].isoformat()} for e in self.events],
                 "connections": {"TradingView": "عبر جلسة Claude فقط (الاختبارات والتحليل اليدوي)",
                                 "Exness/MT5": ("متصل (قراءة فقط)" if exness else "verified" if self.acct.verified else "غير متصل (قيم من لقطة الشاشة)"),
                                 "Telegram": "dry-run" if self.tg.dry else "connected", "data": self.p.name},
                 "agents": {"market": "ok", "technical": "ok", "liquidity": "ok (FVG/OB/Sweep مستنتجة، بلا Order Book)", "news": "ok" if self.events else "بلا أحداث",
                            "strategy_lab": "pine backtests", "risk": "ok", "reviewer": "ok", "master": "ok"}}
        self.state_path.parent.mkdir(exist_ok=True)
        self.state_path.write_text(json.dumps(state, ensure_ascii=False, default=str, indent=1), encoding="utf-8")
        return state


class Assistant:
    """سياق مساعد Telegram: إجابات من آخر تحليل حتمي ومصادره محددة."""
    def __init__(self, mon: Monitor, now_fn): self.m, self.now = mon, now_fn

    def _rec(self):
        now = self.now(); self.m.step(now); return self.m.last_rec

    def analyze(self, intent):
        r = self._rec(); tag = self.m.tag
        if r is None: return tag("لا توجد بيانات حديثة الآن.")
        txt = format_ar(r)
        if intent == "sl" and r.decision != "WAIT": return tag(f"وقف الخسارة المقترح: {r.sl:,.2f}\nمصدر: تحليل {r.price_source} الحتمي")
        if intent == "tp" and r.decision != "WAIT": return tag("الأهداف: " + " | ".join(f"{t:,.2f}" for t in r.tps))
        if intent == "lot":
            acct = self.m.paper.base if self.m.paper else self.m.acct
            return tag(f"اللوت المسموح بمخاطرة {acct.risk_pct:.1%}: " + (f"{r.lot:.2f}" if r.decision != "WAIT" else "لا يوجد (لا توصية حالية؛ راجع سبب الانتظار)\n" + "\n".join(r.vetoes)))
        return tag(txt)

    def market_summary(self):
        r = self._rec()
        if r is None: return self.m.tag("لا توجد بيانات حديثة الآن (الاتصال بالبيانات متوقف).")
        return self.m.tag(f"السعر {r.price:,.2f} ({r.price_source})\nالقرار الحالي: {r.decision}\n" + "\n".join("• " + v for v in (r.vetoes or r.reasons)))

    def stats(self, period):
        now = self.now(); since = now - timedelta(days=1 if period == "today" else 7)
        s = self.m.led.stats(since)
        wr = f"{s['win_rate']:.0%}" if s["win_rate"] is not None else "—"
        out = f"نتائج {'اليوم' if period == 'today' else 'الأسبوع'} (افتراضية):\nصفقات مغلقة: {s['closed']} | نسبة الربح: {wr}\nصافي: {s['net_pnl']:+.2f}$ | أقصى تراجع: {s['max_drawdown']:.2f}$\nمفتوحة: {s['open']}"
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
