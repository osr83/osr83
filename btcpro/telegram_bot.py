"""مساعد Telegram بالعربية (إرسال تنبيهات + إجابة أسئلة صاحب الحساب فقط). تحليل فقط: لا ينفّذ أي صفقة.

الأسرار: TELEGRAM_BOT_TOKEN وTELEGRAM_CHAT_ID وTELEGRAM_USER_ID من البيئة، ثم حلقة المفاتيح، ثم ‎.env‎
(انظر btcpro/secrets_store.py وscripts/telegram_setup.py). بلا رمز => وضع المحاكاة (dry-run): تُكتب الرسائل في data/outbox.jsonl.

ضمانات هذا الملف (مغطاة باختبارات على خادم Bot API محلي وهمي، لا على Telegram الحقيقي):
- الرمز لا يظهر في أي استثناء أو سجل أو outbox: كل خطأ شبكة يُعاد بناؤه نصًا منقّى (requests يضمّن الرابط الحامل للرمز).
- صاحب الحساب فقط: chat.id وfrom.id معًا، محادثة خاصة فقط؛ تُتجاهل المجموعات والقنوات والبوتات والرسائل المعدّلة.
- Markdown آمن (تهريب، ثم نص عادي عند 400 "can't parse entities")، تقسيم ما فوق 4096، تعليق الصورة فوق 1024 يُرسل نصًا.
- إعادة المحاولة عند 429 (retry_after) و5xx وأخطاء الشبكة، حد معدل بالدقيقة، حفظ offset على القرص، إسقاط الرسائل القديمة.

إشعارات العميل نفسه (ثلاثة فقط، وكلها بلا أي سعر أو مستوى أو رقم سوق):
1. "تجاهلت N رسالة قديمة…" و2. "طلبات كثيرة…" من poll()، و3. سطر "حُجبت N رسالة… بسبب حد المعدل" يُضاف في أول رسالة تالية.
حين يضبط المراقب tagger (btcpro.monitor.Monitor يضبطه إلى tag) يمر الإشعاران 1 و2 وأجوبة serve_once به، فتحمل
تنبيه "الأسعار ليست أسعار Exness" مثل بقية الرسائل. السطر 3 يركب رسالة تحمل التنبيه أصلًا.
"""
from __future__ import annotations
import hashlib, json, logging, mimetypes, os, re, threading, time
from collections import deque
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote, urlparse

from . import secrets_store

OUTBOX = Path(__file__).resolve().parent.parent / "data" / "outbox.jsonl"
API_BASE_DEFAULT = "https://api.telegram.org"
MAX_TEXT, MAX_CAPTION = 4096, 1024           # حدود Bot API (بوحدات UTF-16)
MAX_PHOTO_BYTES = 10 * 1024 * 1024
OFFSET_TTL_S = 6 * 24 * 3600                 # بعد أسبوع صمت قد يعيد Telegram ترقيم update_id عشوائيًا
REDACTED = "<redacted>"
log = logging.getLogger("btcpro.telegram")


# ------------------------------------------------------------------ تنقية الأسرار
_TOKEN_RX = re.compile(r"\d{5,}(?::|%3A)[A-Za-z0-9_-]{20,}")
_BOT_URL_RX = re.compile(r"/bot[^/\s'\"]+/(?=[A-Za-z])")
_known_tokens: set = set()


def _scrub_tokens(text, *secrets) -> str:
    """يحذف الرموز المعروفة وأي نص على هيئة رمز بوت. يُطبَّق أيضًا على الرسائل الصادرة."""
    s = text if isinstance(text, str) else str(text)
    for sec in (*secrets, *tuple(_known_tokens)):
        if sec and len(sec) >= 8:
            s = s.replace(sec, REDACTED)
            q = quote(sec, safe="")
            if q != sec:
                s = s.replace(q, REDACTED)
    return _TOKEN_RX.sub(REDACTED, s)


def scrub(text, *secrets) -> str:
    """تنقية كاملة لنصوص الأخطاء والسجلات: الرموز + مسار ‎/bot<token>/‎ مهما كان شكل الرمز."""
    return _BOT_URL_RX.sub(f"/bot{REDACTED}/", _scrub_tokens(text, *secrets))


class _RedactFilter(logging.Filter):
    def filter(self, record):
        try:
            msg = record.getMessage()
            red = scrub(msg)
            if red != msg:
                record.msg, record.args = red, None
        except Exception:
            pass
        return True


def install_log_redaction() -> None:
    """urllib3 يسجّل مسار الطلب (وفيه الرمز) عند مستوى DEBUG؛ هذا الفلتر ينقّيه قبل أي معالج."""
    for name in ("btcpro.telegram", "urllib3", "urllib3.connectionpool", "requests"):
        lg = logging.getLogger(name)
        if not any(isinstance(f, _RedactFilter) for f in lg.filters):
            lg.addFilter(_RedactFilter())


install_log_redaction()


class TelegramError(RuntimeError):
    """خطأ Bot API بنص منقّى من الرمز. لا يحمل الاستثناء الأصلي (لا __cause__ ولا __context__)."""
    def __init__(self, message, status=None, retry_after=None, description=""):
        super().__init__(message)
        self.status, self.retry_after, self.description = status, retry_after, description


LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def api_base(value: str | None = None) -> str:
    """عنوان Bot API. الافتراضي Telegram الرسمي؛ TELEGRAM_API_BASE للاختبار على خادم محلي.
    يُرفض http لغير localhost كي لا يُرسل الرمز بلا تشفير. المضيف الذي يُفحص هو نفسه الذي ستتصل به مكتبة HTTP:
    تُرفض الشرطة المعكوسة وبيانات الدخول (@) والفراغات والاستعلام والجزء (#)، ويُقارن المضيف بما يراه urllib3
    (urlparse يقرأ "http://HOST\\@127.0.0.1" كأنه 127.0.0.1 بينما requests تتصل بـHOST)."""
    base = (value or os.getenv("TELEGRAM_API_BASE") or API_BASE_DEFAULT).strip().rstrip("/")
    bad = ValueError("TELEGRAM_API_BASE يجب أن يكون https (أو http على localhost للاختبار فقط)، "
                     "بلا @ ولا شرطة معكوسة ولا فراغات ولا ? ولا #.")
    if any(ch in "\\@?#" or ch.isspace() or ord(ch) < 0x21 or ord(ch) == 0x7F for ch in base):
        raise bad
    try:
        u = urlparse(base); host = (u.hostname or "").lower(); _ = u.port
        from urllib3.util import parse_url
        real = parse_url(base)
        real_host = (real.host or "").strip("[]").lower(); real_scheme = (real.scheme or "").lower()
    except Exception:
        raise bad from None
    if not host or real_host != host or real_scheme != u.scheme or real.auth:
        raise bad
    if u.scheme == "https" or (u.scheme == "http" and host in LOCAL_HOSTS):
        return base
    raise bad


def api_base_notice(base: str | None = None) -> str:
    """سطر تنبيه إن كان عنوان Bot API ليس خادم Telegram الرسمي (الرمز وكل الرسائل تذهب إليه). فارغ إن كان الرسمي.
    يُعرض اسم المضيف فقط: لا رمز ولا مسار."""
    try:
        base = api_base(base)
    except ValueError as e:
        return f"تنبيه: {e}"
    if base == API_BASE_DEFAULT:
        return ""
    host = urlparse(base).hostname or "?"
    kind = "خادم محلي للاختبار" if host in LOCAL_HOSTS else "خادم غير Telegram الرسمي"
    return (f"تنبيه: TELEGRAM_API_BASE مضبوط على {host} ({kind}). رمز البوت وكل الرسائل تُرسل إلى هذا الخادم لا إلى "
            f"api.telegram.org. إن لم تضبطه أنت عن قصد فاحذفه من البيئة ومن ‎.env‎ ثم أبطل الرمز من BotFather.")


# ------------------------------------------------------------------ أدوات النص
def utf16_len(s: str) -> int:
    return len(s.encode("utf-16-le")) // 2


def _fit(s: str, limit: int) -> int:
    """عدد المحارف من بداية s التي لا تتجاوز limit وحدة UTF-16."""
    units = 0
    for i, ch in enumerate(s):
        units += 2 if ord(ch) > 0xFFFF else 1
        if units > limit:
            return i
    return len(s)


def split_text(text: str, limit: int = MAX_TEXT) -> list:
    """يقسم النص إلى أجزاء ≤ limit، عند نهاية سطر إن أمكن ثم عند مسافة ثم قطعًا. لا يُسقط محارف غير الفراغ."""
    out, rest = [], text or ""
    while rest:
        cut = _fit(rest, limit)
        if cut < len(rest):
            window = rest[:cut]
            nl = window.rfind("\n")
            sp = window.rfind(" ")
            if nl >= cut // 2:
                cut = nl + 1
            elif sp >= cut // 2:
                cut = sp + 1
        out.append(rest[:cut])
        rest = rest[cut:]
    return [c for c in out if c.strip()]


_MD_SPECIAL = "_*`["


def md_escape(text: str) -> str:
    """Markdown القديم في Bot API: يُبقي *الغامق* المتوازن في سطر واحد ويهرّب كل _ * ` [ غيره بشرطة خلفية.
    (داخل الكيان لا يُسمح بالتهريب، لذلك يبقى محتوى الغامق كما هو.)"""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "*":
            j = text.find("*", i + 1)
            nl = text.find("\n", i + 1)
            prev_bs = i > 0 and text[i - 1] == "\\"
            if j > i + 1 and (nl == -1 or j < nl) and text[i + 1:j].strip() and not prev_bs:
                out.append(text[i:j + 1])
                i = j + 1
                continue
            out.append("\\*")
        elif c in "_`[":
            out.append("\\" + c)
        else:
            out.append(c)
        i += 1
    return "".join(out)


def _fingerprint(token: str) -> str:
    """بصمة قصيرة غير عكسية لربط ملف الحالة ببوت بعينه دون كتابة أي جزء من الرمز."""
    return hashlib.sha256(("btcpro-telegram:" + token).encode("utf-8")).hexdigest()[:12]


# ------------------------------------------------------------------ العميل
class Telegram:
    def __init__(self, token=None, chat_id=None, session=None, outbox: Path = OUTBOX, *, user_id=None,
                 api_base_url: str | None = None, state_path: Path | None = None, max_per_minute: int = 20,
                 max_commands_per_minute: int = 12, max_retries: int = 3, max_retry_wait: float = 60.0,
                 max_update_age_min: float = 10.0, sleep=time.sleep, clock=time.time):
        # None => ابحث (بيئة ← keyring ← ‎.env‎). نص فارغ "" => محاكاة صريحة بلا بحث (آمن للاختبارات والمحاكاة).
        cfg = secrets_store.load() if (token is None or chat_id is None) else {}
        from_store = token is None
        self.token = str(token if token is not None else cfg.get(secrets_store.TOKEN, "")).strip()
        cid = chat_id if chat_id is not None else cfg.get(secrets_store.CHAT_ID, "")
        self.chat_id = str(cid).strip() if cid is not None else ""
        uid = user_id if user_id is not None else (cfg.get(secrets_store.USER_ID) if from_store else None)
        self.user_id = str(uid).strip() if uid not in (None, "") else None     # None => الوضع القديم: from.id = chat.id
        self.dry = not (self.token and self.chat_id)
        self.outbox = Path(outbox); self.s = session
        self.api_base = api_base(api_base_url)
        self.state_path = Path(state_path) if state_path else self.outbox.with_name("telegram_state.json")
        self.max_per_minute, self.max_commands_per_minute = max_per_minute, max_commands_per_minute
        self.max_retries, self.max_retry_wait = max_retries, max_retry_wait
        self.max_update_age_s = (max_update_age_min or 0) * 60
        self.sleep, self.clock = sleep, clock
        self._lock = threading.RLock()
        self._out_times: deque = deque(); self._cmd_times: deque = deque()
        self._suppressed = 0; self._cmd_notice_at = -1e18; self._state: dict | None = None
        self.last_error: str | None = None
        self.sent_ok = 0; self.failed = 0; self.rate_limited = 0; self.ignored = 0; self.stale_dropped = 0
        self.tagger = None                               # دالة اختيارية نص -> نص (تنبيه مصدر السعر) يضبطها المراقب
        if self.token:
            _known_tokens.add(self.token)

    def __repr__(self):                                  # لا يكشف الرمز ولا المعرفات
        return f"<Telegram {'dry-run' if self.dry else 'live'}>"

    # ---------- أدوات داخلية
    def _scrub(self, text) -> str:
        return scrub(text, self.token)

    def _log(self, kind, payload):
        rec = {"ts": datetime.now(timezone.utc).isoformat(), "kind": kind, **payload}
        line = _scrub_tokens(json.dumps(rec, ensure_ascii=False), self.token)
        with self._lock:
            self.outbox.parent.mkdir(parents=True, exist_ok=True)
            with open(self.outbox, "a", encoding="utf-8") as f:
                f.write(line + "\n")

    def _session(self):
        if self.s is None:
            import requests
            self.s = requests.Session()
        return self.s

    def _fail(self, method: str, err: Exception, payload: dict | None = None):
        msg = self._scrub(str(err))
        self.failed += 1; self.last_error = msg
        log.warning("telegram %s failed: %s", method, msg)
        try:
            self._log("error", {"method": method, "error": msg, **(payload or {})})
        except OSError:
            pass

    def _allow(self, bucket: deque, limit: int) -> bool:
        """نافذة منزلقة 60 ثانية."""
        now = self.clock()
        with self._lock:
            while bucket and now - bucket[0] >= 60:
                bucket.popleft()
            if limit and len(bucket) >= limit:
                return False
            bucket.append(now)
            return True

    def _http(self, verb: str, method: str, **kw):
        """الرابط الحامل للرمز يُبنى هنا فقط ولا يُحفظ في متغير: فلا يبقى في متغيرات إطار ‎_request‎ التي قد يطبعها
        مسجّل أعطال يعرض المتغيرات المحلية. allow_redirects=False: الرابط لا يُعاد إرساله إلى وجهة تحويل."""
        sess = self._session()
        return (sess.get if verb == "get" else sess.post)(f"{self.api_base}/bot{self.token}/{method}", allow_redirects=False, **kw)

    def _request(self, method: str, *, payload=None, files=None, params=None, verb: str = "post",
                 timeout=15, retries: int | None = None):
        """يعيد (result, response). يرفع TelegramError منقّى. يعيد المحاولة عند 429 و5xx وأخطاء الشبكة."""
        if not self.token:
            raise TelegramError("لا يوجد رمز بوت (وضع المحاكاة).")
        attempts = (self.max_retries if retries is None else retries) + 1
        last = TelegramError(f"{method}: no attempt made")
        for attempt in range(attempts):
            err = None; resp = None; retryable = True; wait = min(2.0 ** attempt, 30.0)
            try:
                if verb == "get":
                    resp = self._http("get", method, params=params, timeout=timeout)
                elif files is not None:
                    resp = self._http("post", method, data=payload, files=files, timeout=timeout)
                else:
                    resp = self._http("post", method, json=payload, timeout=timeout)
            except Exception as e:                       # نص requests يحمل الرابط بالرمز: لا يُعاد رفعه أبدًا
                err = TelegramError(self._scrub(f"{method}: network error: {type(e).__name__}: {e}"))
            if err is None:
                status = getattr(resp, "status_code", 200)
                try:
                    body = resp.json()
                except Exception:
                    body = None
                if not isinstance(body, dict):
                    body = {}
                if status < 400 and body.get("ok", "result" in body):
                    return body.get("result"), resp
                desc = self._scrub(str(body.get("description") or "unexpected non-Bot-API response"))
                ra = (body.get("parameters") or {}).get("retry_after") if isinstance(body.get("parameters"), dict) else None
                if ra is None:
                    try:
                        ra = (getattr(resp, "headers", None) or {}).get("Retry-After")
                    except Exception:
                        ra = None
                try:
                    ra = float(ra) if ra is not None else None
                except (TypeError, ValueError):
                    ra = None
                hint = {401: " (الرمز غير صالح أو أُبطل)", 403: " (البوت محظور من المستخدم أو لم يُضغط Start)",
                        409: " (نسخة أخرى تستعمل الرمز نفسه الآن، أو Webhook مفعّل)"}.get(status, "")
                err = TelegramError(f"{method}: HTTP {status}: {desc}{hint}", status=status, retry_after=ra, description=desc)
                retryable = status == 429 or status >= 500
                if status == 429 and ra is not None:
                    wait = ra + 0.5
            last = err
            if not retryable or attempt == attempts - 1 or wait > self.max_retry_wait:
                break
            log.info("telegram %s: retry %d in %.1fs (%s)", method, attempt + 1, wait, self._scrub(str(err))[:160])
            self.sleep(wait)
        raise last

    def _call(self, method: str, **kw):
        return self._request(method, **kw)[0]

    # ---------- الحالة على القرص (offset)
    def _load_state(self) -> dict:
        if self._state is None:
            st = {}
            try:
                raw = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and raw.get("bot") == _fingerprint(self.token):
                    st = raw
            except (OSError, ValueError):
                st = {}
            self._state = st
        return self._state

    def _save_offset(self, offset: int) -> None:
        st = {"bot": _fingerprint(self.token), "offset": int(offset), "ts": self.clock(),
              "updated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self._state = st
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_name(self.state_path.stem + ".tmp" + self.state_path.suffix)   # يبقى ضمن data/*.json المستثنى من git
            tmp.write_text(json.dumps(st), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except OSError as e:
            log.warning("telegram: cannot persist offset (%s)", type(e).__name__)

    def _start_offset(self, offset) -> int:
        st = self._load_state()
        try:
            saved, ts = int(st.get("offset") or 0), float(st.get("ts") or 0)
        except (TypeError, ValueError):
            saved, ts = 0, 0.0
        if saved and self.clock() - ts > OFFSET_TTL_S:
            return 0                                     # كل ما سبق مؤكَّد؛ نطلب "أقدم غير مؤكد" تحسبًا لإعادة الترقيم
        return max(int(offset or 0), saved)

    # ---------- الإرسال
    def _tagged(self, text: str) -> str:
        """يلحق تنبيه مصدر السعر إن ضُبط tagger. خلل في الدالة لا يمنع الإرسال."""
        if callable(self.tagger):
            try:
                return str(self.tagger(text))
            except Exception:
                return text
        return text

    def get_me(self) -> dict:
        return self._call("getMe", verb="get", timeout=15) or {}

    def _send_chunk(self, chunk: str, parse_mode: str | None) -> bool:
        if not self._allow(self._out_times, self.max_per_minute):
            self.rate_limited += 1; self._suppressed += 1
            self._log("rate_limited", {"text": chunk})
            log.warning("telegram: outgoing rate limit reached (%s/min); message kept in outbox only", self.max_per_minute)
            return False
        if self._suppressed:
            n, self._suppressed = self._suppressed, 0
            note = f"⚠️ حُجبت {n} رسالة قبل قليل بسبب حد المعدل ({self.max_per_minute}/دقيقة). نصوصها في ملف outbox المحلي.\n\n"
            if utf16_len(note + chunk) <= MAX_TEXT:
                chunk = note + chunk
        payload = {"chat_id": self.chat_id, "text": chunk}
        if parse_mode == "Markdown":
            esc = md_escape(chunk)
            if utf16_len(esc) <= MAX_TEXT:               # وإلا يُرسل نصًا عاديًا بلا تهريب
                payload = {"chat_id": self.chat_id, "text": esc, "parse_mode": "Markdown"}
        elif parse_mode:
            payload["parse_mode"] = parse_mode
        try:
            try:
                self._call("sendMessage", payload=payload)
            except TelegramError as e:
                if not (e.status == 400 and "parse_mode" in payload and "parse" in (e.description or "").lower()):
                    raise
                log.info("telegram: markdown rejected, resending as plain text")
                self._call("sendMessage", payload={"chat_id": self.chat_id, "text": chunk})
        except TelegramError as e:
            self._fail("sendMessage", e, {"text": chunk})
            return False
        self.sent_ok += 1
        return True

    def send(self, text: str, parse_mode: str | None = "Markdown") -> bool:
        """لا يرفع استثناءً أبدًا: True إن وصلت كل الأجزاء، وإلا False والتفاصيل في last_error وoutbox."""
        text = _scrub_tokens("" if text is None else str(text), self.token)
        if self.dry:
            self._log("text", {"text": text}); return True
        chunks = split_text(text, MAX_TEXT)
        if not chunks:
            self.last_error = "empty message"; return False
        ok = True
        for ch in chunks:
            ok = self._send_chunk(ch, parse_mode) and ok
        return ok

    def send_photo(self, path: str, caption: str = "") -> bool:
        caption = _scrub_tokens(caption or "", self.token)
        if self.dry:
            self._log("photo", {"path": str(path), "caption": caption}); return True
        try:
            data = Path(path).read_bytes()
        except OSError as e:
            self._fail("sendPhoto", TelegramError(f"cannot read photo file ({type(e).__name__})"), {"path": str(path)})
            return False
        if len(data) > MAX_PHOTO_BYTES:
            self._fail("sendPhoto", TelegramError("photo larger than 10 MB"), {"path": str(path)}); return False
        extra = ""
        if utf16_len(caption) > MAX_CAPTION:             # التعليق الطويل يُرسل كاملًا كرسالة نصية بعد الصورة
            extra, caption = caption, ""
        if not self._allow(self._out_times, self.max_per_minute):
            self.rate_limited += 1; self._suppressed += 1
            self._log("rate_limited", {"path": str(path), "caption": caption or extra}); return False
        ext = Path(path).suffix.lower() if Path(path).suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".png"
        fields = {"chat_id": str(self.chat_id)}
        if caption:
            fields["caption"] = caption
        ok = True
        try:
            self._call("sendPhoto", payload=fields, timeout=60,
                       files={"photo": ("chart" + ext, data, mimetypes.guess_type("x" + ext)[0] or "image/png")})
            self.sent_ok += 1
        except TelegramError as e:
            self._fail("sendPhoto", e, {"path": str(path), "caption": caption}); ok = False
        if extra:
            ok = self.send(extra, parse_mode=None) and ok
        return ok

    # ---------- الاستقبال
    def _owner_message(self, u) -> dict | None:
        """يعيد الرسالة فقط إن كانت رسالة نصية جديدة من صاحب الحساب في محادثة خاصة."""
        m = u.get("message") if isinstance(u, dict) else None      # لا edited_message ولا channel_post ولا غيرها
        if not isinstance(m, dict) or not isinstance(m.get("text"), str):
            return None
        chat = m.get("chat") if isinstance(m.get("chat"), dict) else {}
        if str(chat.get("id")) != str(self.chat_id) or str(self.chat_id).startswith("-"):
            return None
        strict = self.user_id is not None
        ctype = chat.get("type")
        if ctype != "private" and (strict or ctype is not None):
            return None
        if m.get("sender_chat") is not None:
            return None
        frm = m.get("from")
        if frm is None:
            return None if strict else m                 # الوضع القديم (بلا TELEGRAM_USER_ID) فقط
        if not isinstance(frm, dict) or frm.get("is_bot"):
            return None
        return m if str(frm.get("id")) == str(self.user_id if strict else self.chat_id) else None

    @staticmethod
    def _server_time(resp) -> float | None:
        try:
            return parsedate_to_datetime(resp.headers["Date"]).timestamp()
        except Exception:
            return None

    def raw_updates(self, offset: int | None = None, timeout: int = 20):
        """getUpdates خام بلا فلترة ولا حفظ (يستعمله سكربت الإعداد). يعيد (updates, server_time)."""
        params = {"timeout": int(timeout), "allowed_updates": json.dumps(["message"])}
        if offset:
            params["offset"] = int(offset)
        result, resp = self._request("getUpdates", verb="get", params=params, timeout=(10, int(timeout) + 15))
        return (result if isinstance(result, list) else []), self._server_time(resp)

    def poll(self, offset: int = 0, timeout: int = 20) -> tuple[list[dict], int]:
        """يعيد (رسائل صاحب الحساب الصالحة، offset التالي). يحفظ offset على القرص فور الاستلام
        (مرة واحدة على الأكثر: لا يُعاد تنفيذ أمر قديم بعد إعادة التشغيل). يرفع TelegramError منقّى عند فشل الشبكة."""
        if self.dry:
            return [], int(offset or 0)
        start = self._start_offset(offset)
        updates, server_now = self.raw_updates(start, timeout)
        now = server_now if server_now is not None else self.clock()
        msgs, new_offset, stale, limited = [], start, 0, 0
        for u in updates:
            uid = u.get("update_id") if isinstance(u, dict) else None
            if isinstance(uid, int):
                new_offset = uid + 1
            m = self._owner_message(u)
            if m is None:
                self.ignored += 1; continue
            date = m.get("date")
            if self.max_update_age_s and isinstance(date, (int, float)) and now - date > self.max_update_age_s:
                stale += 1; continue
            if not self._allow(self._cmd_times, self.max_commands_per_minute):
                limited += 1; continue
            msgs.append(m)
        if updates:
            self._save_offset(new_offset)
        if stale:
            self.stale_dropped += stale
            self.send(self._tagged(f"ℹ️ تجاهلت {stale} رسالة قديمة (أقدم من {self.max_update_age_s / 60:g} دقيقة) وصلت أثناء توقف المساعد. "
                                   "أعد إرسال طلبك إن كان ما زال قائمًا."), parse_mode=None)
        if limited and self.clock() - self._cmd_notice_at >= 60:
            self._cmd_notice_at = self.clock()
            self.send(self._tagged(f"⏳ طلبات كثيرة: الحد {self.max_commands_per_minute} طلبًا في الدقيقة. "
                                   "تجاهلت الزائد؛ أعد المحاولة بعد دقيقة."), parse_mode=None)
        return msgs, new_offset

    # ---------- حلقة المحادثة (للمشغّل)
    def answer(self, text: str, ctx) -> str:
        try:
            return handle(text, ctx)
        except Exception as e:
            log.warning("telegram: handler failed: %s", self._scrub(f"{type(e).__name__}: {e}")[:300])
            return f"⚠️ تعذر تنفيذ الطلب الآن (خطأ داخلي: {type(e).__name__}). لم يتغير شيء؛ حاول بعد قليل."

    def serve_once(self, ctx, offset: int = 0, timeout: int = 20) -> int:
        """دورة واحدة: استلام ← إجابة ← إرسال. يعيد offset التالي."""
        msgs, offset = self.poll(offset, timeout=timeout)
        for m in msgs:
            self.send(self._tagged(self.answer(m["text"], ctx)))
        return offset

    def serve_forever(self, ctx, stop: threading.Event | None = None, timeout: int = 20) -> None:
        """حلقة مستمرة آمنة: لا تطبع الرمز، وتتراجع تصاعديًا عند الأخطاء."""
        offset, fails = 0, 0
        while not (stop is not None and stop.is_set()):
            try:
                offset = self.serve_once(ctx, offset, timeout)
                fails = 0
            except TelegramError as e:
                fails += 1; self.last_error = str(e)
                log.warning("telegram poll failed (%d): %s", fails, e)
                self.sleep(min(60.0, 5.0 * fails))


# ------------------------------------------------------------------ فهم الأسئلة العربية
INTENTS = [  # (intent, regex) — الترتيب مهم
    ("pause", r"(أوقف|اوقف|وقف).*(تنبيه|مراقب)"), ("resume", r"(استأنف|استانف|شغل|فعل).*(مراقب|تنبيه)"),
    ("week", r"(نتائج|ملخص).*(أسبوع|اسبوع)"), ("today", r"(نتائج|ملخص).*(اليوم|توصيات)"),
    ("cancel", r"(ألغ|الغ|الغي|ألغي).*توصي"),
    ("why_down", r"(لماذا|ليش|ليه|سبب).*(هبط|هبوط|نزل|نزول|انخفض|انخفاض)"),
    ("why_up", r"(لماذا|ليش|ليه|سبب).*(ارتفع|ارتفاع|صعد|صعود)"),
    ("lot", r"(حجم|لوت)"),
    ("sl", r"(وقف|ستوب)"), ("tp", r"(هدف|أهداف|اهداف)"), ("news", r"(خبر|أخبار|اخبار)"),
    ("exit", r"(أخرج|اخرج|اغلق|أغلق)"), ("changed", r"(تغير|تغيّر).*تحليل"),
    ("market", r"(ملخص|حالة).*(السوق)"), ("watch", r"(مناطق|مستويات).*(مراقب)"),
    ("direction", r"(اتجاه)"), ("opportunity", r"(فرصة|شراء أم بيع|شراء ام بيع|أفضل الشراء)"),
    ("analyze", r"(حلل|تحليل)"),
    ("help", r"(مساعدة|مساعده|الأوامر|الاوامر|ماذا تستطيع)"),
]
COMMANDS = {"start": "start", "help": "help", "analyze": "analyze", "market": "market", "today": "today",
            "week": "week", "pause": "pause", "resume": "resume", "watch": "watch"}
_CMD_RX = re.compile(r"^/([A-Za-z_]+)(?:@\w+)?(?:\s|$)")

HELP = ("🤖 BTC INTELLIGENCE PRO — مساعد تحليل فقط، لا ينفّذ أي صفقة.\n"
        "اكتب سؤالك بالعربية، مثل:\n"
        "• حلل البيتكوين الآن\n• هل توجد فرصة دخول؟\n• ما الاتجاه المتوقع؟\n• ما أفضل المناطق التي يجب مراقبتها؟\n"
        "• هل أخرج من الصفقة؟\n• هل تغير التحليل السابق؟\n• لماذا هبط البيتكوين؟ | لماذا ارتفع البيتكوين؟\n"
        "• أعطني ملخص السوق\n• أعطني نتائج توصيات اليوم | أعطني نتائج الأسبوع\n• أوقف التنبيهات | استأنف المراقبة\n"
        "كل التوصيات افتراضية/تجريبية: لم تثبت أي استراتيجية ربحيتها في الاختبارات حتى الآن.")


def intent_of(text: str) -> str:
    t = re.sub(r"[ً-ْـ]", "", (text or "").strip())      # حذف التشكيل والتطويل
    m = _CMD_RX.match(t)
    if m:
        return COMMANDS.get(m.group(1).lower(), "unknown")
    for name, rx in INTENTS:
        if re.search(rx, t): return name
    return "unknown"


def handle(text: str, ctx) -> str:
    """ctx يوفر: analyze(), market_summary(), stats(period), set_alerts(bool), cancel_last(), news(), why(direction)."""
    it = intent_of(text)
    if it == "start": return "أهلًا بك. الربط يعمل وهذا البوت يرد عليك وحدك.\n\n" + HELP
    if it == "help": return HELP
    if it == "pause": ctx.set_alerts(False); return "⏸️ أوقفت التنبيهات. المراقبة الداخلية مستمرة لتسجيل التوصيات."
    if it == "resume": ctx.set_alerts(True); return "▶️ استأنفت المراقبة والتنبيهات."
    if it in ("analyze", "opportunity", "sl", "tp", "lot", "direction", "exit", "changed"): return ctx.analyze(it)
    if it == "market": return ctx.market_summary()
    if it in ("today", "week"): return ctx.stats(it)
    if it == "cancel": return ctx.cancel_last()
    if it == "news": return ctx.news()
    if it in ("why_down", "why_up"): return ctx.why("down" if it == "why_down" else "up")
    if it == "watch": return ctx.analyze("watch")
    return ("لم أفهم الطلب. جرّب: حلل البيتكوين الآن | هل توجد فرصة؟ | ملخص السوق | نتائج اليوم | نتائج الأسبوع | "
            "أوقف التنبيهات | استأنف المراقبة — أو أرسل /help")
