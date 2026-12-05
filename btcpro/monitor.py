"""مراقب حتمي: يعمل بالبرمجة وحدها كل خطوة. النموذج اللغوي (ai_hook) يُستدعى فقط عند حدث مهم أو توصية جديدة."""
from __future__ import annotations
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
from .config import Account
from .engine import analyze
from .indicators import atr
from .ledger import Ledger
from .recommendation import Recommendation, format_ar
from .risk import RiskGuard
from .structure import market_structure

STATE = Path(__file__).resolve().parent.parent / "data" / "state.json"


class Monitor:
    def __init__(self, provider, acct: Account, ledger: Ledger, telegram, *, events=None, ai_hook=None,
                 cooldown_min: int = 45, state_path: Path = STATE, risk_pct=None):
        self.p, self.acct, self.led, self.tg = provider, acct, ledger, telegram
        self.events = events or []; self.ai_hook = ai_hook; self.cool = timedelta(minutes=cooldown_min)
        self.guard = RiskGuard(acct); self.alerts_on = True; self.state_path = state_path; self.risk_pct = risk_pct
        self.last_bar_ts = None; self.last_rec: Recommendation | None = None; self.last_sent: dict = {}
        self.stale = False; self.log: list[dict] = []; self.sent = 0; self.triggers_seen = 0; self.analyses = 0
        self.last_struct = None; self.ai_calls = 0; self.veto_counts = Counter()

    # ---------- مساعدات
    def _say(self, text, photo=None):
        if self.alerts_on:
            self.tg.send(text); self.sent += 1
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

    # ---------- الخطوة الرئيسية
    def step(self, now: datetime) -> Recommendation | None:
        try:
            fr = self.p.frames(pd.Timestamp(now)); price = self.p.last_price(now)
        except Exception as e:                                   # انقطاع الاتصال
            if not self.stale:
                self.stale = True; self._say("⚠️ توقف الاتصال بالبيانات: " + str(e)[:120]); self._log(now, "conn", "down")
            return None
        if self.stale:
            self.stale = False; self._say("✅ عاد الاتصال بالبيانات."); self._log(now, "conn", "up")
        f5 = fr["5m"]; self.closes = fr["15m"]["close"].tail(96).round(2).tolist()
        # 1) متابعة الصفقات على الشموع المغلقة الجديدة (بالترتيب الزمني)
        new = f5 if self.last_bar_ts is None else f5[f5.index > self.last_bar_ts]
        if self.last_bar_ts is None: new = f5.tail(1)
        for ts, b in new.iterrows():
            for ev in self.led.update(float(b.high), float(b.low), ts.to_pydatetime()):
                self._on_event(ev, now)
        if len(f5): self.last_bar_ts = f5.index[-1]
        # 2) محفزات رخيصة؛ التحليل الحتمي عند إغلاق شمعة 15m أو عند محفز
        trg = self.triggers(fr, now); self.triggers_seen += len(trg)
        f15 = fr["15m"]; new15 = len(f15) and (self.last_rec is None or f15.index[-1] > getattr(self, "_last15", pd.Timestamp(0, tz="UTC")))
        if not (trg or new15): return self.last_rec
        if len(f15): self._last15 = f15.index[-1]
        rec = analyze(fr, self.acct, now, price, guard=self.guard, events=self.events,
                      price_source=self.p.name, risk_pct=self.risk_pct); self.analyses += 1
        self.last_rec = rec
        for v in rec.vetoes: self.veto_counts[v.split(':')[0][:48]] += 1
        if rec.decision != "WAIT" and self._should_send(rec, now):
            if self.ai_hook: self.ai_calls += 1; rec.reasons.append("مراجعة النموذج: " + str(self.ai_hook(rec, trg)))
            self.led.add(rec); self.last_sent[rec.decision] = now; self._say(format_ar(rec), self._chart(fr, rec)); self._log(now, "rec", f"{rec.decision} @ {rec.price:.0f}")
        for t in trg: self._log(now, "trigger", t)
        self.export(now, price); return rec

    def _chart(self, fr, rec):
        try:
            from .chart import draw
            d = self.state_path.parent / "charts"; d.mkdir(parents=True, exist_ok=True)
            return draw(fr["15m"], rec, str(d / f"{rec.id}.png"))
        except Exception as e:                      # الرسم اختياري: لا يوقف التوصية
            self.log.append({"ts": rec.ts.isoformat(), "kind": "error", "msg": f"chart: {e}"}); return None

    def _should_send(self, rec, now) -> bool:
        if self.led.open_recs(): return False                         # لا توصيات متكررة أو متعارضة أثناء صفقة مفتوحة
        last = self.last_sent.get(rec.decision)
        return last is None or now - last >= self.cool

    def _on_event(self, ev, now):
        icons = {"ENTRY": "🔔", "TP1": "🎯", "TP2": "🎯🎯", "CLOSED_TP3": "🏆", "CLOSED_SL": "🛑", "CANCELLED": "❌", "EXPIRED": "⌛", "CLOSED_BE": "➖"}
        self._say(f"{icons.get(ev['type'], '•')} توصية {ev['rec_id']}: {ev['note']} عند {ev['price']:,.2f}")
        self._log(now, "event", f"{ev['rec_id']} {ev['type']}")
        if ev["type"].startswith("CLOSED"):
            r = self.led.db.execute("select pnl from recs where id=?", (ev["rec_id"],)).fetchone()
            if r and r[0] is not None: self.guard.record(r[0], now.strftime("%Y-%m-%d"))

    def export(self, now, price):
        st = self.led.stats()
        rows = [dict(r) for r in self.led.db.execute("select id,ts,side,status,entry_lo,entry_hi,sl,tp1,tp2,tp3,lot,pnl,r_mult,kind from recs order by ts desc limit 50")]
        state = {"updated": now.isoformat(), "price": price, "source": self.p.name, "stale": self.stale, "alerts_on": self.alerts_on,
                 "decision": self.last_rec.to_dict() if self.last_rec else None, "recs": rows, "stats": st,
                 "closes": getattr(self, "closes", []), "equity": self.guard.equity, "balance0": self.acct.balance, "log": self.log[-40:],
                 "events": [{"title": e["title"], "time": e["time"].isoformat()} for e in self.events],
                 "connections": {"TradingView": "عبر جلسة Claude فقط (الاختبارات والتحليل اليدوي)", "Exness/MT5": "verified" if self.acct.verified else "غير متصل (قيم من لقطة الشاشة)",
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
        r = self._rec()
        if r is None: return "لا توجد بيانات حديثة الآن."
        txt = format_ar(r)
        if intent == "sl" and r.decision != "WAIT": return f"وقف الخسارة المقترح: {r.sl:,.2f}\nمصدر: تحليل {r.price_source} الحتمي"
        if intent == "tp" and r.decision != "WAIT": return "الأهداف: " + " | ".join(f"{t:,.2f}" for t in r.tps)
        if intent == "lot": return f"اللوت المسموح بمخاطرة {self.m.acct.risk_pct:.1%}: " + (f"{r.lot:.2f}" if r.decision != "WAIT" else "لا يوجد (لا توصية حالية؛ راجع سبب الانتظار)\n" + "\n".join(r.vetoes))
        return txt

    def market_summary(self):
        r = self._rec()
        return f"السعر {r.price:,.2f} ({r.price_source})\nالقرار الحالي: {r.decision}\n" + "\n".join("• " + v for v in (r.vetoes or r.reasons))

    def stats(self, period):
        now = self.now(); since = now - timedelta(days=1 if period == "today" else 7)
        s = self.m.led.stats(since)
        wr = f"{s['win_rate']:.0%}" if s["win_rate"] is not None else "—"
        return f"نتائج {'اليوم' if period == 'today' else 'الأسبوع'} (افتراضية):\nصفقات مغلقة: {s['closed']} | نسبة الربح: {wr}\nصافي: {s['net_pnl']:+.2f}$ | أقصى تراجع: {s['max_drawdown']:.2f}$\nمفتوحة: {s['open']}"

    def set_alerts(self, on): self.m.alerts_on = on
    def cancel_last(self):
        rows = self.m.led.open_recs()
        if not rows: return "لا توجد توصية مفتوحة لإلغائها."
        for r in rows: self.m.led._set(r["id"], "CANCELLED", self.now())
        self.m.led.db.commit(); return f"أُلغيت {len(rows)} توصية."
    def news(self):
        ev = self.m.events
        return "الأحداث القادمة:\n" + "\n".join(f"• {e['title']} — {e['time'].isoformat()}" for e in ev) if ev else "لا أحداث عالية التأثير مسجلة. (اربط التقويم الاقتصادي عبر TradingView MCP)"
    def why(self, direction):
        return "تفسير الحركة يحتاج مراجعة أخبار حديثة؛ يعمل عبر Claude + TradingView News وليس بالمراقب الحتمي. اسألني مباشرة في جلسة Claude."
