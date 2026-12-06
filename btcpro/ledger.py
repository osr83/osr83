"""سجل التوصيات والصفقات الافتراضية (SQLite) + آلة حالات المتابعة + سجل قرارات لا يقبل التعديل.

اصطلاح محافظ: الصفقة كاملة تبقى حتى TP3 أو الوقف (بلا إغلاق جزئي)، فصفقة بلغت TP1 ثم ضُرب وقفها تُحسب خسارة كاملة.
الحالات: PENDING → ACTIVE → TP1 → TP2 → CLOSED_TP3 | CLOSED_SL | CLOSED_BE | CLOSED_MANUAL، أو PENDING → EXPIRED | CANCELLED.
لا نقل لوقف الخسارة تلقائيًا إلا إذا فُعّلت be_after_tp1 بعد اختبار القاعدة.
الربح/الخسارة صافٍ دائمًا: يُخصم السبريد والعمولة في الرابحة والخاسرة.

قواعد المتابعة على الشموع (الأسوأ أولًا، ولا شيء قبل الإصدار):
- شمعة فُتحت قبل إصدار التوصية لا تُحسب لها أبدًا (حركتها سبقت التوصية).
- الصلاحية أولًا: شمعة تنتهي بعد valid_until لا تفعّل الدخول؛ التوصية تنتهي EXPIRED.
- شمعة تداولت داخل منطقة الدخول = دخول عند أسوأ طرف في المنطقة. في شمعة الدخول نفسها لا يُحسب إلا الوقف
  (دخول ثم وقف = خسارة كاملة CLOSED_SL)، والأهداف تبدأ من الشمعة التالية.
- CANCELLED فقط حين يُكسر الوقف دون أن تتداول الشمعة داخل منطقة الدخول.
- فجوة تتجاوز الوقف (الشمعة كلها بعده): الخروج عند أفضل سعر في الشمعة لا عند سعر الوقف (خسارة أكبر من المخططة).

النزاهة (التداول الورقي لا قيمة له إن أمكن تجميله):
1. recs: محفزات SQLite تمنع DELETE، وتمنع UPDATE لأعمدة الإشارة (الاتجاه، منطقة الدخول، الوقف، الأهداف، اللوت،
   وقت الإصدار، الصلاحية، الاستراتيجية). يُسمح فقط بحقول الحالة/النتيجة، وبانتقالات حالة صحيحة، والحالة النهائية نهائية.
2. events (دورة حياة كل توصية) وdecisions (كل دورة قرار، ومنها WAIT والمرفوض): إلحاق فقط، لا UPDATE ولا DELETE.
3. سلسلة بصمات: كل صف في events وdecisions يخزن sha256(البصمة السابقة + الصف بصيغة قانونية).
   verify_chain() يعيد الحساب ويطابق recs مع السلسلة، فيكشف التعديل والحذف والإدراج حتى لو أُسقطت المحفزات من خارج البرنامج.
حدود صادقة: من يملك الملف يستطيع إعادة بناء السلسلة كلها من الصفر. لذلك تُنشر "بصمة الرأس" (chain_head) خارج الملف
(في التقرير اليومي على Telegram)، وverify_chain(anchor=...) يكشف أي إعادة كتابة لما قبل تلك البصمة."""
from __future__ import annotations
import hashlib, json, math, re, sqlite3
from datetime import datetime
from pathlib import Path
from .recommendation import Recommendation

GENESIS = "0" * 64
OPEN = ("PENDING", "ACTIVE", "TP1", "TP2")
FINAL = ("CLOSED_SL", "CLOSED_TP3", "CLOSED_BE", "CLOSED_MANUAL", "EXPIRED", "CANCELLED")
# أعمدة الإشارة: تُكتب مرة واحدة عند الإصدار ولا تتغير أبدًا
SIGNAL_COLS = ("id", "ts", "decision", "kind", "side", "entry_lo", "entry_hi", "sl", "tp1", "tp2", "tp3", "lot",
               "loss_usd", "valid_until", "payload", "strategy_id", "maturity")
# الأعمدة الوحيدة التي يجوز تحديثها (حالة ونتيجة)
OUTCOME_COLS = ("status", "entry_price", "exit_price", "pnl", "r_mult", "closed_ts")
_SNAP_TEXT = ("id", "ts", "decision", "kind", "side", "valid_until", "strategy_id", "maturity")
_SNAP_REAL = ("entry_lo", "entry_hi", "sl", "tp1", "tp2", "tp3", "lot", "loss_usd")

_EVENT_SPEC = (("id", int), ("rec_id", str), ("ts", str), ("type", str), ("price", float), ("note", str),
               ("pnl", float), ("data", str))
_DECISION_SPEC = (("seq", int), ("ts", str), ("kind", str), ("source", str), ("mode", str), ("price", float),
                  ("decision", str), ("outcome", str), ("rejected", int), ("vetoes", str), ("setup", str),
                  ("rec_id", str), ("strategy_id", str), ("maturity", str), ("balance", float), ("equity", float),
                  ("extra", str))
_CHAINS = {"events": ("id", _EVENT_SPEC), "decisions": ("seq", _DECISION_SPEC)}

_SCHEMA = """
create table if not exists recs(
    id text primary key, ts text, decision text, kind text, status text, side text,
    entry_lo real, entry_hi real, sl real, tp1 real, tp2 real, tp3 real, lot real,
    loss_usd real, valid_until text, entry_price real, exit_price real, pnl real,
    r_mult real, closed_ts text, payload text, strategy_id text, maturity text);
create table if not exists events(
    id integer primary key autoincrement, rec_id text, ts text, type text, price real, note text,
    pnl real, data text, prev_hash text, hash text);
create table if not exists decisions(
    seq integer primary key autoincrement, ts text, kind text, source text, mode text, price real,
    decision text, outcome text, rejected integer, vetoes text, setup text, rec_id text,
    strategy_id text, maturity text, balance real, equity real, extra text, prev_hash text, hash text);
create table if not exists meta(key text primary key, value text);
"""
_FINAL_SQL = ",".join(f"'{s}'" for s in FINAL)
_CLOSED_SQL = "'CLOSED_SL','CLOSED_TP3','CLOSED_BE','CLOSED_MANUAL'"
_TRIGGERS = f"""
create trigger if not exists recs_no_delete before delete on recs
begin select raise(abort, 'recs: delete forbidden (immutable ledger)'); end;
create trigger if not exists recs_signal_immutable before update of {", ".join(SIGNAL_COLS)} on recs
begin select raise(abort, 'recs: signal columns are immutable'); end;
create trigger if not exists recs_final_is_final before update on recs
when old.status in ({_FINAL_SQL})
begin select raise(abort, 'recs: a closed recommendation is final'); end;
create trigger if not exists recs_valid_transition before update of status on recs
when not (old.status = new.status
    or (old.status = 'PENDING' and new.status in ('ACTIVE','EXPIRED','CANCELLED'))
    or (old.status = 'ACTIVE' and new.status in ('TP1','TP2',{_CLOSED_SQL}))
    or (old.status = 'TP1' and new.status in ('TP2',{_CLOSED_SQL}))
    or (old.status = 'TP2' and new.status in ({_CLOSED_SQL})))
begin select raise(abort, 'recs: invalid status transition'); end;
create trigger if not exists recs_entry_once before update of entry_price on recs
when old.entry_price is not null or new.status = 'PENDING'
begin select raise(abort, 'recs: entry price is set once, on activation'); end;
create trigger if not exists recs_outcome_only_on_close before update of exit_price, pnl, r_mult on recs
when new.status not in ({_CLOSED_SQL})
begin select raise(abort, 'recs: outcome fields are set only when closing'); end;
create trigger if not exists recs_closed_ts_only_final before update of closed_ts on recs
when new.status not in ({_FINAL_SQL})
begin select raise(abort, 'recs: closed_ts is set only with a final status'); end;
create trigger if not exists recs_insert_pending before insert on recs
when new.status is not 'PENDING' or new.entry_price is not null or new.exit_price is not null
     or new.pnl is not null or new.r_mult is not null or new.closed_ts is not null
begin select raise(abort, 'recs: a new recommendation must be PENDING with no outcome'); end;
create trigger if not exists events_no_update before update on events
begin select raise(abort, 'events: append-only'); end;
create trigger if not exists events_no_delete before delete on events
begin select raise(abort, 'events: append-only'); end;
create trigger if not exists decisions_no_update before update on decisions
begin select raise(abort, 'decisions: append-only'); end;
create trigger if not exists decisions_no_delete before delete on decisions
begin select raise(abort, 'decisions: append-only'); end;
"""
_MIGRATIONS = {"recs": (("strategy_id", "text"), ("maturity", "text")),
               "events": (("pnl", "real"), ("data", "text"), ("prev_hash", "text"), ("hash", "text"))}
_ANCHOR_RX = re.compile(r"D(\d+):([0-9a-f]{8,64})-E(\d+):([0-9a-f]{8,64})")


class LedgerIntegrityError(RuntimeError):
    """محاولة تخالف قواعد السجل (معرّف مكرر، إلغاء صفقة مفعّلة، ...)."""


# ------------------------------------------------------------------ الصيغة القانونية والبصمة
def _norm(v, typ):
    if v is None:
        return None
    if typ is float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None
    if typ is int:
        return int(v)
    return str(v).encode("utf-8", "replace").decode("utf-8")       # نص صالح UTF-8 دائمًا (البصمة تُحسب على بايتاته)


def canonical(row: dict) -> str:
    """صيغة نصية ثابتة للصف: JSON بمفاتيح مرتبة وبلا فراغات. الأعداد الحقيقية بتمثيل repr (يعود كما هو من SQLite)."""
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def row_hash(prev_hash: str, row: dict) -> str:
    return hashlib.sha256((prev_hash + canonical(row)).encode("utf-8")).hexdigest()


def _jtext(v) -> str | None:
    """قوائم/قواميس => نص JSON ثابت يُخزَّن كما هو (فيدخل البصمة حرفيًا)."""
    if v is None:
        return None
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)


def _iso(ts) -> str:
    return ts.isoformat() if hasattr(ts, "isoformat") else str(ts)


class Ledger:
    def __init__(self, path: str | Path = ":memory:", be_after_tp1: bool = False):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path); self.db.row_factory = sqlite3.Row
        self.be = be_after_tp1
        self.db.execute("pragma recursive_triggers = on")     # كي يطلق REPLACE محفز منع الحذف أيضًا
        self.db.executescript(_SCHEMA)
        for table, cols in _MIGRATIONS.items():               # قاعدة قديمة أُنشئت قبل هذه الأعمدة
            have = {r[1] for r in self.db.execute(f"pragma table_info({table})")}
            for name, typ in cols:
                if name not in have:
                    self.db.execute(f"alter table {table} add column {name} {typ}")
        self.db.executescript(_TRIGGERS)
        self.db.commit()

    # ---------- سلسلة البصمات (إلحاق فقط)
    def _append(self, table: str, values: dict) -> int:
        key, spec = _CHAINS[table]
        if not self.db.in_transaction:
            self.db.execute("begin immediate")                # يمنع كاتبًا آخر من القراءة والإلحاق بين الخطوتين
        last = self.db.execute(f"select {key}, hash from {table} order by {key} desc limit 1").fetchone()
        n = (last[0] if last else 0) + 1
        prev = last[1] if last and last[1] else GENESIS
        row = {name: _norm(values.get(name), typ) for name, typ in spec}
        row[key] = n
        cols = [name for name, _ in spec] + ["prev_hash", "hash"]
        self.db.execute(f"insert into {table}({','.join(cols)}) values({','.join('?' * len(cols))})",
                        [row[name] for name, _ in spec] + [prev, row_hash(prev, row)])
        return n

    def record_decision(self, ts, *, kind: str = "CYCLE", source: str = "", mode: str = "", price=None,
                        decision: str = "WAIT", outcome: str = "WAIT", rejected: bool = False, vetoes=None,
                        setup=None, rec_id: str | None = None, strategy_id: str = "", maturity: str = "",
                        balance=None, equity=None, extra=None, commit: bool = True) -> int:
        """يلحق صفًا واحدًا بسجل القرارات (لا يُعدَّل ولا يُحذف بعدها). يعيد رقم التسلسل.
        kind: CYCLE (دورة قرار) | ACCOUNT (ضبط الرصيد الورقي/إقرار توقف) | SYSTEM (انقطاع/عودة البيانات).
        outcome لدورة القرار: ISSUED | WAIT | REJECTED | PRICE_GATE | SUPPRESSED_OPEN | SUPPRESSED_COOLDOWN.
        rejected=1 فقط حين وُجد إعداد صفقة فعلي ثم رُفض (فيتو مخاطر/أخبار/بوابة السعر)."""
        seq = self._append("decisions", dict(
            ts=_iso(ts), kind=kind, source=source, mode=mode, price=price, decision=decision, outcome=outcome,
            rejected=1 if rejected else 0, vetoes=_jtext(list(vetoes or [])), setup=_jtext(setup), rec_id=rec_id,
            strategy_id=strategy_id, maturity=maturity, balance=balance, equity=equity, extra=_jtext(extra)))
        if commit:
            self.db.commit()
        return seq

    # ---------- التوصيات
    @staticmethod
    def _snapshot(row) -> str:
        """لقطة الإشارة كما صدرت: تُخزَّن في حدث ISSUED فتدخل سلسلة البصمات."""
        snap = {c: _norm(row[c], str) for c in _SNAP_TEXT}
        snap.update({c: _norm(row[c], float) for c in _SNAP_REAL})
        snap["payload_sha256"] = hashlib.sha256((row["payload"] or "").encode("utf-8", "replace")).hexdigest()
        return canonical(snap)

    def add(self, r: Recommendation) -> None:
        if r.decision == "WAIT":
            return
        if len(r.tps) < 3 or r.valid_until is None:
            raise LedgerIntegrityError("توصية ناقصة: تحتاج ثلاثة أهداف ووقت صلاحية")
        t = r.tps
        row = dict(id=r.id, ts=r.ts.isoformat(), decision=r.decision, kind=r.kind, status="PENDING", side=r.decision,
                   entry_lo=r.entry_lo, entry_hi=r.entry_hi, sl=r.sl, tp1=t[0], tp2=t[1], tp3=t[2], lot=r.lot,
                   loss_usd=r.loss_usd, valid_until=r.valid_until.isoformat(),
                   payload=json.dumps(r.to_dict(), ensure_ascii=False),
                   strategy_id=getattr(r, "strategy_id", "") or "", maturity=getattr(r, "maturity", "") or "")
        try:                                                   # INSERT صريح: لا "replace" يستبدل توصية سابقة بصمت
            self.db.execute(f"insert into recs({','.join(row)}) values({','.join('?' * len(row))})", list(row.values()))
        except sqlite3.IntegrityError as e:
            self.db.rollback()
            raise LedgerIntegrityError(f"توصية بالمعرّف نفسه موجودة ولا تُستبدل: {r.id}") from e
        self._ev(r.id, r.ts, "ISSUED", r.price, "صدرت التوصية", data=self._snapshot(row)); self.db.commit()

    def _ev(self, rid, ts, typ, price, note="", pnl=None, data=None):
        self._append("events", dict(rec_id=rid, ts=_iso(ts), type=typ, price=price, note=note, pnl=pnl, data=data))

    def open_recs(self):
        return self.db.execute("select * from recs where status in ('PENDING','ACTIVE','TP1','TP2')").fetchall()

    def update(self, bar_high: float, bar_low: float, now: datetime, *, bar_end: datetime | None = None) -> list[dict]:
        """يغذّى بأعلى/أدنى سعر شمعة واحدة. يعيد قائمة أحداث للإرسال. الأسوأ أولًا (الوقف قبل الهدف في الشمعة نفسها).
        now: وقت فتح الشمعة (تُختم به الأحداث). bar_end: وقت نهايتها؛ حين يُمرَّر (المراقب يمرره دائمًا) تُتخطى لكل
        توصية الشموع التي فُتحت قبل إصدارها، وتنتهي الصلاحية إذا انتهت الشمعة بعد valid_until. بلا bar_end يُعامل now
        كلحظة واحدة: الصلاحية تنتهي عند now >= valid_until."""
        out = []
        hi, lo = float(bar_high), float(bar_low)
        for r in self.open_recs():
            buy = r["side"] == "BUY"; st = r["status"]; rid = r["id"]
            sl = r["sl"]
            if bar_end is not None and now < datetime.fromisoformat(r["ts"]):
                continue                                          # شمعة فُتحت قبل الإصدار: لا تدخل ولا توقف ولا تحقق هدفًا
            if st == "PENDING":
                vu = datetime.fromisoformat(r["valid_until"])
                if (bar_end > vu) if bar_end is not None else (now >= vu):
                    when = max(now, vu)
                    self._set(rid, "EXPIRED", when); out.append(self._e(rid, when, "EXPIRED", None, "انتهت الصلاحية دون تفعيل")); continue
                stop_hit = (lo <= sl) if buy else (hi >= sl)
                if not (lo <= r["entry_hi"] and hi >= r["entry_lo"]):  # لم تتداول الشمعة داخل منطقة الدخول
                    if stop_hit:
                        self._set(rid, "CANCELLED", now); out.append(self._e(rid, now, "CANCELLED", sl, "كُسر الوقف قبل الدخول"))
                    continue
                ep = min(max(r["entry_hi"] if buy else r["entry_lo"], lo), hi)     # أسوأ طرف في المنطقة، ضمن مدى الشمعة
                self.db.execute("update recs set status='ACTIVE', entry_price=? where id=?", (ep, rid))
                out.append(self._e(rid, now, "ENTRY", ep, "تفعّل الدخول"))
                if stop_hit:                                      # دخول ثم وقف في الشمعة نفسها: خسارة كاملة، لا "ملغاة"
                    self._close(rid, now, sl, "SL", out)
                continue                                          # في شمعة الدخول لا تُحسب الأهداف (قد تكون سبقت الدخول)
            ep = r["entry_price"]
            cur_sl = ep if (self.be and st in ("TP1", "TP2")) else sl
            if (buy and lo <= cur_sl) or (not buy and hi >= cur_sl):
                px = min(cur_sl, hi) if buy else max(cur_sl, lo)  # فجوة تتجاوز الوقف: أفضل سعر في الشمعة، وهو أسوأ من الوقف
                self._close(rid, now, px, "SL" if cur_sl == sl else "BE", out); continue
            for lvl, name in (("tp1", "TP1"), ("tp2", "TP2"), ("tp3", "TP3")):
                hit = (buy and hi >= r[lvl]) or (not buy and lo <= r[lvl])
                order = {"ACTIVE": 0, "TP1": 1, "TP2": 2}.get(st, 3)
                if hit and {"tp1": 0, "tp2": 1, "tp3": 2}[lvl] >= order:
                    if name == "TP3":
                        self._close(rid, now, r[lvl], "TP3", out); break
                    self.db.execute("update recs set status=? where id=?", (name, rid)); st = name
                    out.append(self._e(rid, now, name, r[lvl], f"تحقق {name}"))
        self.db.commit(); return out

    def _e(self, rid, now, typ, price, note, pnl=None):
        self._ev(rid, now, typ, price, note, pnl=pnl); return {"rec_id": rid, "type": typ, "price": price, "note": note, "ts": now}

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
            risk0 = abs(ep - r["sl"]); pnl = (move / risk0 if risk0 else 0) * r["loss_usd"]
            if why == "SL": pnl = min(pnl, -r["loss_usd"])    # الوقف: الخسارة المخططة على الأقل، وأكثر عند فجوة
        mult = pnl / r["loss_usd"] if r["loss_usd"] else 0.0   # R صافٍ نسبةً إلى المخاطرة المخططة
        status = {"SL": "CLOSED_SL", "BE": "CLOSED_BE", "TP3": "CLOSED_TP3", "MANUAL": "CLOSED_MANUAL"}[why]
        self.db.execute("update recs set status=?, exit_price=?, pnl=?, r_mult=?, closed_ts=? where id=?",
                        (status, price, pnl, mult, now.isoformat(), rid))
        out.append(self._e(rid, now, status, price, f"أغلقت: {why} | R={mult:+.2f}", pnl=pnl))

    # ---------- إجراءات المستخدم (لا حذف: إلغاء المعلّقة، أو إغلاق المفعّلة بسعر السوق مع تسجيل نتيجتها)
    def cancel(self, rid: str, now: datetime, note: str = "ألغاها المستخدم قبل الدخول") -> dict:
        r = self.db.execute("select status, sl from recs where id=?", (rid,)).fetchone()
        if r is None:
            raise LedgerIntegrityError(f"لا توجد توصية بالمعرّف {rid}")
        if r["status"] != "PENDING":
            raise LedgerIntegrityError("لا تُلغى إلا توصية لم تتفعّل؛ الصفقة المفعّلة تُغلق بسعر السوق وتُسجَّل نتيجتها")
        self._set(rid, "CANCELLED", now); ev = self._e(rid, now, "CANCELLED", r["sl"], note); self.db.commit()
        return ev

    def close_manual(self, rid: str, price: float, now: datetime) -> dict:
        """إغلاق يدوي لصفقة مفعّلة بالسعر الحالي: النتيجة الصافية تُسجَّل كما هي (ربحًا أو خسارة) ولا تختفي."""
        r = self.db.execute("select status from recs where id=?", (rid,)).fetchone()
        if r is None:
            raise LedgerIntegrityError(f"لا توجد توصية بالمعرّف {rid}")
        if r["status"] not in ("ACTIVE", "TP1", "TP2"):
            raise LedgerIntegrityError("الإغلاق اليدوي لصفقة مفعّلة فقط")
        out: list = []
        self._close(rid, now, float(price), "MANUAL", out); self.db.commit()
        return out[0]

    # ---------- حالة صغيرة قابلة للتغيير (ليست بيانات إشارة): آخر شمعة عولجت، ...
    def meta_get(self, key: str, default=None):
        r = self.db.execute("select value from meta where key=?", (key,)).fetchone()
        return r[0] if r else default

    def meta_set(self, key: str, value, commit: bool = True) -> None:
        self.db.execute("insert into meta(key, value) values(?, ?) on conflict(key) do update set value=excluded.value",
                        (key, None if value is None else str(value)))
        if commit:
            self.db.commit()

    def stats(self, since: datetime | None = None) -> dict:
        q, args = "select * from recs where status like 'CLOSED_%'", []
        if since:
            q += " and closed_ts >= ?"; args.append(since.isoformat())
        rows = self.db.execute(q + " order by closed_ts", args).fetchall()
        n = len(rows); wins = [r for r in rows if r["pnl"] > 0]
        eq = peak = dd = 0.0
        for r in rows:
            eq += r["pnl"]; peak = max(peak, eq); dd = max(dd, peak - eq)
        gp = sum(r["pnl"] for r in wins); gl = -sum(r["pnl"] for r in rows if r["pnl"] <= 0)
        return {"closed": n, "wins": len(wins), "win_rate": len(wins) / n if n else None,
                "net_pnl": sum(r["pnl"] for r in rows), "profit_factor": (gp / gl) if gl else None,
                "expectancy": sum(r["pnl"] for r in rows) / n if n else None, "max_drawdown": dd,
                "open": len(self.open_recs()), "total": self.db.execute("select count(*) from recs").fetchone()[0]}

    # ---------- التحقق من النزاهة
    def _verify_table(self, table: str, errors: list) -> dict:
        key, spec = _CHAINS[table]
        names = [n for n, _ in spec]
        rows = self.db.execute(f"select {','.join(names)}, prev_hash, hash from {table} order by {key}").fetchall()
        prev, expect, legacy, hashed, started = GENESIS, 1, 0, 0, False
        for r in rows:
            k = r[key]
            if k != expect:
                errors.append(f"{table}: فجوة في التسلسل قبل {key}={k} (المتوقع {expect}) — صف محذوف")
            expect = k + 1
            if r["hash"] is None:
                if started:
                    errors.append(f"{table} {key}={k}: صف بلا بصمة داخل السلسلة")
                else:
                    legacy += 1                               # صفوف قديمة سبقت تفعيل السلسلة: غير قابلة للتحقق
                continue
            started = True; hashed += 1
            if r["prev_hash"] != prev:
                errors.append(f"{table} {key}={k}: البصمة السابقة لا تطابق الصف الذي قبله — حذف أو إدراج أو إعادة ترتيب")
            row = {name: _norm(r[name], typ) for name, typ in spec}
            if row_hash(r["prev_hash"] or "", row) != r["hash"]:
                errors.append(f"{table} {key}={k}: محتوى الصف لا يطابق بصمته — الصف عُدّل")
            prev = r["hash"]
        top = self.db.execute("select seq from sqlite_sequence where name=?", (table,)).fetchone()
        last = rows[-1][key] if rows else 0
        if top and top[0] > last:
            errors.append(f"{table}: آخر {top[0] - last} صف محذوف من نهاية السجل (العدّاد {top[0]}، الموجود {last})")
        return {"rows": len(rows), "hashed": hashed, "legacy": legacy, "last": last, "head": prev}

    def _verify_recs(self, errors: list) -> int:
        """مطابقة recs مع سلسلة الأحداث: كل توصية لها حدث ISSUED بلقطة مطابقة، وكل نتيجة لها حدثها."""
        ev: dict = {}
        for e in self.db.execute("select rec_id, type, price, pnl, data, hash from events order by id"):
            ev.setdefault(e["rec_id"], []).append(e)
        recs = {r["id"]: r for r in self.db.execute("select * from recs")}
        close = lambda a, b: a is not None and b is not None and abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
        for rid, evs in ev.items():
            if any(e["type"] == "ISSUED" for e in evs) and rid not in recs:
                errors.append(f"recs: التوصية {rid} صدرت (في سلسلة الأحداث) لكنها محذوفة من الجدول")
        for rid, r in recs.items():
            evs = ev.get(rid, [])
            issued = [e for e in evs if e["type"] == "ISSUED"]
            if not issued:
                errors.append(f"recs: التوصية {rid} بلا حدث إصدار — أُدرجت من خارج السجل"); continue
            if issued[0]["hash"] is None:
                continue                                      # توصية قديمة قبل السلسلة: لا لقطة لها
            if len(issued) > 1 or issued[0]["data"] != self._snapshot(r):
                errors.append(f"recs: إشارة التوصية {rid} تختلف عمّا صدر (اتجاه/دخول/وقف/أهداف/لوت/وقت)")
            types = [e["type"] for e in evs]
            st = r["status"]
            entry = [e for e in evs if e["type"] == "ENTRY"]
            if (r["entry_price"] is None) != (not entry) or (entry and not close(entry[0]["price"], r["entry_price"])):
                errors.append(f"recs: سعر دخول التوصية {rid} لا يطابق حدث الدخول")
            fin = [e for e in evs if e["type"] in FINAL]
            if st in FINAL:
                if not fin or fin[-1]["type"] != st:
                    errors.append(f"recs: حالة التوصية {rid} ({st}) بلا حدث مطابق في السلسلة")
                elif st.startswith("CLOSED") and not (close(fin[-1]["price"], r["exit_price"]) and close(fin[-1]["pnl"], r["pnl"])):
                    errors.append(f"recs: نتيجة التوصية {rid} (سعر الخروج/الربح) تختلف عن حدث الإغلاق")
            else:
                if fin:
                    errors.append(f"recs: التوصية {rid} أُغلقت في السلسلة ({fin[-1]['type']}) لكن حالتها الآن {st}")
                need = {"PENDING": None, "ACTIVE": "ENTRY", "TP1": "TP1", "TP2": "TP2"}.get(st, "?")
                if need == "?" or (need and need not in types):
                    errors.append(f"recs: حالة التوصية {rid} ({st}) بلا حدث مطابق في السلسلة")
        for d in self.db.execute("select seq, rec_id from decisions where outcome='ISSUED' and rec_id is not null"):
            if d["rec_id"] not in recs:
                errors.append(f"decisions seq={d['seq']}: قرار بإصدار التوصية {d['rec_id']} وهي غير موجودة في الجدول")
        return len(recs)

    def chain_head(self) -> dict:
        """بصمة الرأس للنشر خارج الملف (مثل التقرير اليومي). anchor نص قصير يُمرَّر لاحقًا إلى verify_chain."""
        d = self.db.execute("select seq, hash from decisions order by seq desc limit 1").fetchone()
        e = self.db.execute("select id, hash from events order by id desc limit 1").fetchone()
        dn, dh = (d[0], d[1] or GENESIS) if d else (0, GENESIS)
        en, eh = (e[0], e[1] or GENESIS) if e else (0, GENESIS)
        return {"decisions": dn, "decisions_hash": dh, "events": en, "events_hash": eh,
                "anchor": f"D{dn}:{dh[:16]}-E{en}:{eh[:16]}"}

    def verify_chain(self, anchor: str | None = None) -> dict:
        """يعيد حساب السلسلتين ويطابق recs معهما. ok=False مع قائمة أخطاء عربية عند أي تعديل أو حذف أو إدراج.
        anchor: بصمة رأس نُشرت سابقًا (chain_head()['anchor']). إن لم تعد موجودة في السلسلة فالسجل أُعيدت كتابته أو بُتر."""
        errors: list = []
        dec = self._verify_table("decisions", errors)
        evs = self._verify_table("events", errors)
        n_recs = self._verify_recs(errors)
        if anchor:
            m = _ANCHOR_RX.fullmatch(anchor.strip())
            if not m:
                errors.append("بصمة الرأس المُدخلة بصيغة غير صحيحة (المتوقع D<n>:<hash>-E<n>:<hash>)")
            else:
                for table, key, n, h in (("decisions", "seq", int(m[1]), m[2]), ("events", "id", int(m[3]), m[4])):
                    if n == 0:
                        continue
                    r = self.db.execute(f"select hash from {table} where {key}=?", (n,)).fetchone()
                    if r is None or not (r[0] or "").startswith(h):
                        errors.append(f"{table}: الصف {n} لا يطابق بصمة الرأس المنشورة — السجل بُتر أو أُعيدت كتابته")
        return {"ok": not errors, "errors": errors, "decisions": dec, "events": evs, "recs": n_recs,
                "anchor": self.chain_head()["anchor"]}
