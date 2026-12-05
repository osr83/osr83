"""سجل التوصيات والصفقات الافتراضية (SQLite) + آلة حالات المتابعة.
اصطلاح محافظ: الصفقة كاملة تبقى حتى TP3 أو الوقف (بلا إغلاق جزئي)، فصفقة بلغت TP1 ثم ضُرب وقفها تُحسب خسارة كاملة.
الحالات: PENDING → ACTIVE → TP1 → TP2 → CLOSED_TP3 | CLOSED_SL | EXPIRED | CANCELLED
لا نقل لوقف الخسارة تلقائيًا إلا إذا فُعّلت be_after_tp1 بعد اختبار القاعدة."""
from __future__ import annotations
import json, sqlite3
from datetime import datetime
from pathlib import Path
from .recommendation import Recommendation


class Ledger:
    def __init__(self, path: str | Path = ":memory:", be_after_tp1: bool = False):
        self.db = sqlite3.connect(str(path)); self.db.row_factory = sqlite3.Row
        self.be = be_after_tp1
        self.db.execute("""create table if not exists recs(
            id text primary key, ts text, decision text, kind text, status text, side text,
            entry_lo real, entry_hi real, sl real, tp1 real, tp2 real, tp3 real, lot real,
            loss_usd real, valid_until text, entry_price real, exit_price real, pnl real,
            r_mult real, closed_ts text, payload text)""")
        self.db.execute("create table if not exists events(id integer primary key autoincrement, rec_id text, ts text, type text, price real, note text)")
        self.db.commit()

    def add(self, r: Recommendation) -> None:
        if r.decision == "WAIT":
            return
        t = r.tps
        self.db.execute("insert or replace into recs values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (r.id, r.ts.isoformat(), r.decision, r.kind, "PENDING", r.decision, r.entry_lo, r.entry_hi, r.sl,
             t[0], t[1], t[2], r.lot, r.loss_usd, r.valid_until.isoformat(), None, None, None, None, None,
             json.dumps(r.to_dict(), ensure_ascii=False)))
        self._ev(r.id, r.ts, "ISSUED", r.price, "صدرت التوصية"); self.db.commit()

    def _ev(self, rid, ts, typ, price, note=""):
        self.db.execute("insert into events(rec_id,ts,type,price,note) values(?,?,?,?,?)", (rid, ts.isoformat(), typ, price, note))

    def open_recs(self):
        return self.db.execute("select * from recs where status in ('PENDING','ACTIVE','TP1','TP2')").fetchall()

    def update(self, bar_high: float, bar_low: float, now: datetime) -> list[dict]:
        """يغذّى بأعلى/أدنى سعر منذ آخر تحديث. يعيد قائمة أحداث للإرسال. الأسوأ أولًا (SL قبل TP في نفس الشمعة)."""
        out = []
        for r in self.open_recs():
            buy = r["side"] == "BUY"; st = r["status"]; rid = r["id"]
            sl = r["sl"]
            if st == "PENDING":
                if (buy and bar_low <= sl) or (not buy and bar_high >= sl):
                    self._set(rid, "CANCELLED", now); out.append(self._e(rid, now, "CANCELLED", sl, "كُسر الوقف قبل الدخول")); continue
                if now > datetime.fromisoformat(r["valid_until"]):
                    self._set(rid, "EXPIRED", now); out.append(self._e(rid, now, "EXPIRED", bar_low, "انتهت الصلاحية دون تفعيل")); continue
                if bar_low <= r["entry_hi"] and bar_high >= r["entry_lo"]:
                    ep = min(max(r["entry_hi"] if buy else r["entry_lo"], bar_low), bar_high)
                    self.db.execute("update recs set status='ACTIVE', entry_price=? where id=?", (ep, rid))
                    out.append(self._e(rid, now, "ENTRY", ep, "تفعّل الدخول")); st = "ACTIVE"
                else:
                    continue
            ep = self.db.execute("select entry_price from recs where id=?", (rid,)).fetchone()[0]
            cur_sl = ep if (self.be and st in ("TP1", "TP2")) else sl
            if (buy and bar_low <= cur_sl) or (not buy and bar_high >= cur_sl):
                self._close(rid, now, cur_sl, "SL" if cur_sl == sl else "BE", out); continue
            for lvl, name in (("tp1", "TP1"), ("tp2", "TP2"), ("tp3", "TP3")):
                hit = (buy and bar_high >= r[lvl]) or (not buy and bar_low <= r[lvl])
                order = {"ACTIVE": 0, "TP1": 1, "TP2": 2}.get(st, 3)
                if hit and {"tp1": 0, "tp2": 1, "tp3": 2}[lvl] >= order:
                    if name == "TP3":
                        self._close(rid, now, r[lvl], "TP3", out); break
                    self.db.execute("update recs set status=? where id=?", (name, rid)); st = name
                    out.append(self._e(rid, now, name, r[lvl], f"تحقق {name}"))
        self.db.commit(); return out

    def _e(self, rid, now, typ, price, note):
        self._ev(rid, now, typ, price, note); return {"rec_id": rid, "type": typ, "price": price, "note": note, "ts": now}

    def _set(self, rid, status, now):
        self.db.execute("update recs set status=?, closed_ts=? where id=?", (status, now.isoformat(), rid))

    def _close(self, rid, now, price, why, out):
        r = self.db.execute("select * from recs where id=?", (rid,)).fetchone()
        buy = r["side"] == "BUY"; ep = r["entry_price"]
        pl = json.loads(r["payload"]); upp = pl.get("usd_per_point") or 0.0; cost = pl.get("cost_usd") or 0.0
        move = (price - ep) if buy else (ep - price)
        if upp:
            pnl = move * upp - cost                       # صافٍ: يخصم السبريد/العمولة في الربح والخسارة
        else:                                             # توصية بلا بيانات تكلفة: تقدير محافظ
            risk0 = abs(ep - r["sl"]); pnl = (move / risk0 if risk0 else 0) * r["loss_usd"] if why != "SL" else -r["loss_usd"]
        mult = pnl / r["loss_usd"] if r["loss_usd"] else 0.0   # R صافٍ نسبةً إلى المخاطرة المخططة
        status = {"SL": "CLOSED_SL", "BE": "CLOSED_BE", "TP3": "CLOSED_TP3"}[why]
        self.db.execute("update recs set status=?, exit_price=?, pnl=?, r_mult=?, closed_ts=? where id=?",
                        (status, price, pnl, mult, now.isoformat(), rid))
        out.append(self._e(rid, now, status, price, f"أغلقت: {why} | R={mult:+.2f}"))

    def stats(self, since: datetime | None = None) -> dict:
        q = "select * from recs where status like 'CLOSED_%'" + (f" and closed_ts >= '{since.isoformat()}'" if since else "")
        rows = self.db.execute(q + " order by closed_ts").fetchall()
        n = len(rows); wins = [r for r in rows if r["pnl"] > 0]
        eq = peak = dd = 0.0
        for r in rows:
            eq += r["pnl"]; peak = max(peak, eq); dd = max(dd, peak - eq)
        gp = sum(r["pnl"] for r in wins); gl = -sum(r["pnl"] for r in rows if r["pnl"] <= 0)
        return {"closed": n, "wins": len(wins), "win_rate": len(wins) / n if n else None,
                "net_pnl": sum(r["pnl"] for r in rows), "profit_factor": (gp / gl) if gl else None,
                "expectancy": sum(r["pnl"] for r in rows) / n if n else None, "max_drawdown": dd,
                "open": len(self.open_recs()), "total": self.db.execute("select count(*) from recs").fetchone()[0]}
