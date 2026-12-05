"""مساعد Telegram بالعربية. الرمز والمعرف من متغيرات البيئة فقط: TELEGRAM_BOT_TOKEN وTELEGRAM_CHAT_ID.
بلا رمز => وضع المحاكاة (dry-run): تُكتب الرسائل في data/outbox.jsonl."""
from __future__ import annotations
import json, os, re
from datetime import datetime, timezone
from pathlib import Path

OUTBOX = Path(__file__).resolve().parent.parent / "data" / "outbox.jsonl"


class Telegram:
    def __init__(self, token=None, chat_id=None, session=None, outbox: Path = OUTBOX):
        self.token = token or os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID")
        self.dry = not (self.token and self.chat_id)
        self.outbox = outbox; self.s = session

    def _log(self, kind, payload):
        self.outbox.parent.mkdir(exist_ok=True)
        with open(self.outbox, "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "kind": kind, **payload}, ensure_ascii=False) + "\n")

    def _session(self):
        if self.s is None:
            import requests; self.s = requests.Session()
        return self.s

    def send(self, text: str) -> bool:
        if self.dry:
            self._log("text", {"text": text}); return True
        r = self._session().post(f"https://api.telegram.org/bot{self.token}/sendMessage",
                                 json={"chat_id": self.chat_id, "text": text, "parse_mode": "Markdown"}, timeout=15)
        return r.ok

    def send_photo(self, path: str, caption: str = "") -> bool:
        if self.dry:
            self._log("photo", {"path": str(path), "caption": caption}); return True
        with open(path, "rb") as f:
            r = self._session().post(f"https://api.telegram.org/bot{self.token}/sendPhoto",
                                     data={"chat_id": self.chat_id, "caption": caption[:1000]}, files={"photo": f}, timeout=30)
        return r.ok

    def poll(self, offset: int = 0) -> tuple[list[dict], int]:
        r = self._session().get(f"https://api.telegram.org/bot{self.token}/getUpdates",
                                params={"offset": offset, "timeout": 20}, timeout=30).json()
        msgs = []
        for u in r.get("result", []):
            offset = u["update_id"] + 1
            m = u.get("message", {})
            if str(m.get("chat", {}).get("id")) == str(self.chat_id) and "text" in m:   # يقبل صاحب الحساب فقط
                msgs.append(m)
        return msgs, offset


INTENTS = [  # (intent, regex) — الترتيب مهم
    ("pause", r"(أوقف|اوقف|وقف).*(تنبيه|مراقب)"), ("resume", r"(استأنف|استانف|شغل|فعل).*(مراقب|تنبيه)"),
    ("week", r"(نتائج|ملخص).*(أسبوع|اسبوع)"), ("today", r"(نتائج|ملخص).*(اليوم|توصيات)"),
    ("cancel", r"(ألغ|الغ|الغي|ألغي).*توصي"), ("lot", r"(حجم|لوت)"),
    ("sl", r"(وقف|ستوب)"), ("tp", r"(هدف|أهداف|اهداف)"), ("news", r"(خبر|أخبار|اخبار)"),
    ("why_down", r"لماذا.*(هبط|نزل|انخفض)"), ("why_up", r"لماذا.*(ارتفع|صعد)"),
    ("exit", r"(أخرج|اخرج|اغلق|أغلق)"), ("changed", r"(تغير|تغيّر).*تحليل"),
    ("market", r"(ملخص|حالة).*(السوق)"), ("watch", r"(مناطق|مستويات).*(مراقب)"),
    ("direction", r"(اتجاه)"), ("opportunity", r"(فرصة|شراء أم بيع|شراء ام بيع|أفضل الشراء)"),
    ("analyze", r"(حلل|تحليل)"),
]


def intent_of(text: str) -> str:
    t = re.sub(r"[ً-ْ]", "", text.strip())
    for name, rx in INTENTS:
        if re.search(rx, t): return name
    return "unknown"


def handle(text: str, ctx) -> str:
    """ctx يوفر: analyze(), market_summary(), stats(period), set_alerts(bool), cancel_last(), news(), why(direction)."""
    it = intent_of(text)
    if it == "pause": ctx.set_alerts(False); return "⏸️ أوقفت التنبيهات. المراقبة الداخلية مستمرة لتسجيل التوصيات."
    if it == "resume": ctx.set_alerts(True); return "▶️ استأنفت المراقبة والتنبيهات."
    if it in ("analyze", "opportunity", "sl", "tp", "lot", "direction", "exit", "changed"): return ctx.analyze(it)
    if it == "market": return ctx.market_summary()
    if it in ("today", "week"): return ctx.stats(it)
    if it == "cancel": return ctx.cancel_last()
    if it == "news": return ctx.news()
    if it in ("why_down", "why_up"): return ctx.why("down" if it == "why_down" else "up")
    if it == "watch": return ctx.analyze("watch")
    return "لم أفهم الطلب. جرّب: حلل البيتكوين الآن | هل توجد فرصة؟ | ملخص السوق | نتائج اليوم | نتائج الأسبوع | أوقف التنبيهات | استأنف المراقبة"
