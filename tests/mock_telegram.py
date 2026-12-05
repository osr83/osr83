"""خادم محلي يحاكي Telegram Bot API للاختبارات: http.server في خيط، منفذ عشوائي على 127.0.0.1.

يحاكي: getMe, sendMessage, sendPhoto (multipart), getUpdates (دلالات offset والتأكيد), deleteWebhook.
مفاتيح الحقن: fail_next() لأخطاء 429/500/409/قطع الاتصال، parse_error_next() لخطأ 400 "can't parse entities",
push_message() لرسائل من صاحب الحساب أو من غريب أو من مجموعة أو رسالة معدّلة.

ليس Telegram الحقيقي: محلّل Markdown هنا إعادة كتابة تقريبية لمحلّل الوضع القديم، والحدود (4096/1024) بوحدات UTF-16.
الرمز أدناه وهمي بصيغة صحيحة، ولا يطبع الخادم أي سطر طلب (المسار يحمل الرمز كما في الخدمة الحقيقية).
"""
from __future__ import annotations
import json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# رمز وهمي بصيغة صحيحة. يُركَّب من أجزاء كي لا يحوي المستودع نصًا على هيئة رمز بوت (ماسحات الأسرار تطابق الهيئة لا الصلاحية).
TOKEN = "987654321" + ":" + "AAFakeTokenForLocalTestsOnly_" + "0123456789abc"
OWNER_ID = 424242
FOREIGN_ID = 999001
GROUP_ID = -1001234567890
MAX_TEXT, MAX_CAPTION = 4096, 1024


class MarkdownError(ValueError):
    pass


def utf16_len(s: str) -> int:
    return len(s.encode("utf-16-le")) // 2


def parse_legacy_markdown(text: str) -> str:
    """محاكاة محلّل parse_mode=Markdown القديم: يعيد النص المعروض أو يرفع MarkdownError عند كيان غير مغلق.
    داخل الكيان كل شيء حرفي حتى محرف الإغلاق (لا تهريب ولا تداخل)."""
    out, i, n = [], 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n and text[i + 1] in "_*`[":
            out.append(text[i + 1]); i += 2; continue
        if c not in "_*`[":
            out.append(c); i += 1; continue
        begin, end_ch = i, ("]" if c == "[" else c)
        i += 1
        is_pre = c == "`" and text[i:i + 2] == "``"
        if is_pre:
            i += 2
        while i < n and (text[i] != end_ch or (is_pre and text[i + 1:i + 3] != "``")):
            out.append(text[i]); i += 1
        if i >= n:
            off = len(text[:begin].encode("utf-8"))
            raise MarkdownError(f"Bad Request: can't parse entities: Can't find end of the entity starting at byte offset {off}")
        i += 3 if is_pre else 1
        if c == "[" and i < n and text[i] == "(":                      # رابط [نص](url): يُتجاوز العنوان
            j = text.find(")", i)
            i = n if j == -1 else j + 1
    return "".join(out)


def parse_multipart(ctype: str, body: bytes) -> tuple[dict, dict]:
    """محلّل multipart/form-data صغير (وحدة cgi أزيلت من بايثون 3.13). يعيد (fields, files)."""
    boundary = None
    for part in ctype.split(";"):
        k, _, v = part.strip().partition("=")
        if k.lower() == "boundary":
            boundary = v.strip('"')
    if not boundary:
        raise ValueError("no boundary")
    fields, files = {}, {}
    for chunk in body.split(b"--" + boundary.encode("latin-1"))[1:]:
        if chunk.startswith(b"--"):
            break
        head, sep, content = chunk.lstrip(b"\r\n").partition(b"\r\n\r\n")
        if not sep:
            continue
        if content.endswith(b"\r\n"):
            content = content[:-2]
        disp, mime = "", ""
        for line in head.decode("utf-8", "replace").split("\r\n"):
            name, _, val = line.partition(":")
            if name.strip().lower() == "content-disposition":
                disp = val
            elif name.strip().lower() == "content-type":
                mime = val.strip()
        params = {}
        for item in disp.split(";")[1:]:
            k, _, v = item.strip().partition("=")
            params[k] = v.strip('"')
        if "filename" in params:
            files[params.get("name", "")] = {"filename": params["filename"], "content_type": mime, "data": content}
        else:
            fields[params.get("name", "")] = content.decode("utf-8")
    return fields, files


class MockTelegram:
    def __init__(self, token: str = TOKEN, owner_id: int = OWNER_ID, username: str = "btcpro_test_bot",
                 long_poll_cap: float = 0.15):
        self.token, self.owner_id, self.username = token, owner_id, username
        self.long_poll_cap = long_poll_cap
        self.honor_allowed_updates = True       # False => يسلّم كل الأنواع (لاختبار فلتر العميل نفسه)
        self.lock = threading.Condition()
        self.updates: list = []                 # غير المؤكدة بعد
        self.next_update_id = 1000
        self.next_message_id = 1
        self.sent: list = []                    # رسائل sendMessage المقبولة
        self.photos: list = []                  # صور sendPhoto المقبولة
        self.calls: list = []                   # (method, status)
        self.failures: dict = {}                # method -> قائمة حقن
        self.known_chats = {owner_id}           # من ضغط Start
        self.last_get_updates: dict = {}
        self._server = None
        self._thread = None

    # ---------- دورة الحياة
    def start(self) -> "MockTelegram":
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):          # لا طباعة: سطر الطلب يحمل الرمز
                pass

            def do_GET(self):
                mock._handle(self)

            def do_POST(self):
                mock._handle(self)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server:
            self._server.shutdown(); self._server.server_close(); self._server = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    # ---------- مفاتيح الاختبار
    def fail_next(self, method: str, status, times: int = 1, retry_after: int | None = None, description: str | None = None):
        """status: 429 | 500 | 409 | ... أو "drop" لقطع الاتصال بلا رد."""
        with self.lock:
            self.failures.setdefault(method.lower(), []).extend(
                [{"status": status, "retry_after": retry_after, "description": description}] * times)

    def parse_error_next(self, times: int = 1):
        self.fail_next("sendMessage", "parse", times)

    def push_message(self, text: str, *, chat_id: int | None = None, from_id: int | None = None, chat_type: str = "private",
                     date: float | None = None, kind: str = "message", is_bot: bool = False, with_from: bool = True) -> int:
        """يضيف تحديثًا واردًا. الافتراضي: رسالة خاصة من صاحب الحساب الآن."""
        with self.lock:
            chat_id = self.owner_id if chat_id is None else chat_id
            from_id = (chat_id if chat_type == "private" else self.owner_id) if from_id is None else from_id
            msg = {"message_id": self.next_message_id, "date": int(time.time() if date is None else date),
                   "chat": {"id": chat_id, "type": chat_type}, "text": text}
            if with_from:
                msg["from"] = {"id": from_id, "is_bot": is_bot, "first_name": "Tester"}
            if kind == "edited_message":
                msg["edit_date"] = msg["date"]
            self.next_message_id += 1
            uid = self.next_update_id; self.next_update_id += 1
            self.updates.append({"update_id": uid, kind: msg})
            self.lock.notify_all()
            return uid

    def texts(self) -> list:
        return [m["text"] for m in self.sent]

    # ---------- معالجة الطلبات
    def _reply(self, h, method: str, status: int, body: dict):
        """يسجّل النداء أولًا ثم يرد، كي يرى الاختبار mock.calls كاملة فور عودة الطلب."""
        with self.lock:
            self.calls.append((method, status))
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        h.send_response(status)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(raw)))
        if status == 429 and (body.get("parameters") or {}).get("retry_after") is not None:
            h.send_header("Retry-After", str(body["parameters"]["retry_after"]))
        h.end_headers()
        h.wfile.write(raw)

    def _err(self, h, method: str, status: int, desc: str, **params):
        body = {"ok": False, "error_code": status, "description": desc}
        if params:
            body["parameters"] = params
        self._reply(h, method, status, body)

    def _handle(self, h):
        url = urlparse(h.path)
        parts = url.path.strip("/").split("/")
        if len(parts) != 2 or not parts[0].startswith("bot"):
            return self._err(h, "?", 404, "Not Found")
        token, method = parts[0][3:], parts[1].lower()
        params = {k: v[-1] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        files = {}
        length = int(h.headers.get("Content-Length") or 0)
        body = h.rfile.read(length) if length else b""
        ctype = h.headers.get("Content-Type") or ""
        try:
            if ctype.startswith("application/json") and body:
                params.update(json.loads(body.decode("utf-8")))
            elif ctype.startswith("multipart/form-data"):
                f, files = parse_multipart(ctype, body); params.update(f)
            elif body:
                params.update({k: v[-1] for k, v in parse_qs(body.decode("utf-8"), keep_blank_values=True).items()})
        except Exception:
            return self._err(h, method, 400, "Bad Request: can't parse request body")
        if token != self.token:
            return self._err(h, method, 401, "Unauthorized")
        with self.lock:
            inj = self.failures.get(method) and self.failures[method].pop(0)
        if inj and inj["status"] != "parse":
            if inj["status"] == "drop":
                with self.lock:
                    self.calls.append((method, "drop"))
                h.close_connection = True
                try:
                    h.connection.shutdown(2)
                except OSError:
                    pass
                return
            st = int(inj["status"])
            if st == 429:
                ra = inj["retry_after"] if inj["retry_after"] is not None else 1
                return self._err(h, method, 429, f"Too Many Requests: retry after {ra}", retry_after=ra)
            desc = inj["description"] or {500: "Internal Server Error", 502: "Bad Gateway",
                                          409: "Conflict: terminated by other getUpdates request; make sure that only one bot instance is running"}.get(st, f"Error {st}")
            return self._err(h, method, st, desc)
        fn = getattr(self, "_m_" + method, None)
        if fn is None:
            return self._err(h, method, 404, "Not Found: method not found")
        status, payload = fn(params, files, force_parse_error=bool(inj))
        if status == 200:
            self._reply(h, method, 200, {"ok": True, "result": payload})
        else:
            self._err(h, method, status, payload)

    # ---------- الطرق
    def _m_getme(self, p, files, **kw):
        return 200, {"id": int(self.token.split(":")[0]), "is_bot": True, "first_name": "BTC PRO Test", "username": self.username}

    def _m_deletewebhook(self, p, files, **kw):
        return 200, True

    def _message(self, chat_id, **extra):
        with self.lock:
            mid = self.next_message_id; self.next_message_id += 1
        return {"message_id": mid, "date": int(time.time()), "chat": {"id": chat_id, "type": "private"}, **extra}

    def _chat(self, p):
        try:
            cid = int(p.get("chat_id"))
        except (TypeError, ValueError):
            return None
        return cid if cid in self.known_chats else None

    def _m_sendmessage(self, p, files, force_parse_error=False, **kw):
        cid = self._chat(p)
        if cid is None:
            return 400, "Bad Request: chat not found"
        text = p.get("text")
        if not isinstance(text, str) or not text.strip():
            return 400, "Bad Request: message text is empty"
        rendered = text
        mode = p.get("parse_mode")
        if mode:
            if force_parse_error:
                return 400, "Bad Request: can't parse entities: Can't find end of the entity starting at byte offset 0"
            if mode == "Markdown":
                try:
                    rendered = parse_legacy_markdown(text)
                except MarkdownError as e:
                    return 400, str(e)
        if utf16_len(rendered) > MAX_TEXT:
            return 400, "Bad Request: message is too long"
        with self.lock:
            self.sent.append({"chat_id": cid, "text": text, "rendered": rendered, "parse_mode": mode})
        return 200, self._message(cid, text=rendered)

    def _m_sendphoto(self, p, files, **kw):
        cid = self._chat(p)
        if cid is None:
            return 400, "Bad Request: chat not found"
        ph = files.get("photo")
        if not ph or not ph["data"]:
            return 400, "Bad Request: there is no photo in the request"
        cap = p.get("caption") or ""
        if utf16_len(cap) > MAX_CAPTION:
            return 400, "Bad Request: message caption is too long"
        with self.lock:
            self.photos.append({"chat_id": cid, "caption": cap, **ph})
        return 200, self._message(cid, caption=cap, photo=[{"file_id": "mock", "width": 1, "height": 1}])

    def _m_getupdates(self, p, files, **kw):
        try:
            offset = int(p.get("offset") or 0); limit = int(p.get("limit") or 100); timeout = float(p.get("timeout") or 0)
        except ValueError:
            return 400, "Bad Request: invalid offset/limit/timeout"
        allowed = None
        if p.get("allowed_updates") and self.honor_allowed_updates:
            try:
                allowed = p["allowed_updates"] if isinstance(p["allowed_updates"], list) else json.loads(p["allowed_updates"])
            except ValueError:
                return 400, "Bad Request: can't parse allowed_updates"
        with self.lock:
            self.last_get_updates = {"offset": p.get("offset"), "timeout": timeout, "allowed_updates": p.get("allowed_updates")}
            if offset > 0:                      # كل ما دون offset يُعدّ مؤكَّدًا ويُحذف
                self.updates = [u for u in self.updates if u["update_id"] >= offset]
            elif offset < 0:
                self.updates = self.updates[offset:]
            deadline = time.time() + min(timeout, self.long_poll_cap)
            while not self.updates and time.time() < deadline:
                self.lock.wait(max(0.0, deadline - time.time()))
            out = [u for u in self.updates if allowed is None or any(k in u for k in allowed)]
            if allowed is not None:             # الأنواع غير المطلوبة لا تُسلَّم أصلًا
                self.updates = [u for u in self.updates if any(k in u for k in allowed)]
            return 200, out[:max(1, min(limit, 100))]
