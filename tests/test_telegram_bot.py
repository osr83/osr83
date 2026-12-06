"""اختبارات Telegram من طرف إلى طرف عبر HTTP حقيقي إلى خادم Bot API وهمي محلي (tests/mock_telegram.py).
لا تتصل بـapi.telegram.org ولا تثبت التسليم الحقيقي؛ تثبت مسارات الكود فقط."""
import json, logging, os, random, re, socket, stat, sys, threading, time, traceback, types
from pathlib import Path
import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from mock_telegram import FOREIGN_ID, GROUP_ID, OWNER_ID, TOKEN, MockTelegram, parse_legacy_markdown, utf16_len
from btcpro import secrets_store
from btcpro import telegram_bot as tb
from btcpro.telegram_bot import HELP, MAX_CAPTION, MAX_TEXT, Telegram, TelegramError, handle, intent_of, md_escape, split_text
import telegram_setup

USER_SENTENCES = {  # قائمة المستخدم: الجملة -> (النية، الاستدعاء المتوقع على السياق)
    "حلل البيتكوين الآن": ("analyze", ("analyze", "analyze")),
    "هل توجد فرصة دخول؟": ("opportunity", ("analyze", "opportunity")),
    "لماذا هبط البيتكوين؟": ("why_down", ("why", "down")),
    "لماذا ارتفع البيتكوين؟": ("why_up", ("why", "up")),
    "ما الاتجاه المتوقع؟": ("direction", ("analyze", "direction")),
    "ما أفضل المناطق التي يجب مراقبتها؟": ("watch", ("analyze", "watch")),
    "هل أخرج من الصفقة؟": ("exit", ("analyze", "exit")),
    "هل تغير التحليل السابق؟": ("changed", ("analyze", "changed")),
    "أعطني ملخص السوق": ("market", ("market_summary", None)),
    "أعطني نتائج توصيات اليوم": ("today", ("stats", "today")),
    "أعطني نتائج الأسبوع": ("week", ("stats", "week")),
    "أوقف التنبيهات": ("pause", ("set_alerts", False)),
    "استأنف المراقبة": ("resume", ("set_alerts", True)),
}


class Ctx:
    """سياق وهمي يسجل ما استُدعي."""
    def __init__(self): self.calls = []
    def analyze(self, intent): self.calls.append(("analyze", intent)); return f"*BTCUSD* — ⚪ انتظار WAIT\nالنية: {intent} | price_source=mock_feed"
    def market_summary(self): self.calls.append(("market_summary", None)); return "السعر 100,000.00 (mock)\nالقرار الحالي: WAIT"
    def stats(self, period): self.calls.append(("stats", period)); return f"نتائج {period} (افتراضية)"
    def set_alerts(self, on): self.calls.append(("set_alerts", on))
    def cancel_last(self): self.calls.append(("cancel_last", None)); return "لا توجد توصية مفتوحة لإلغائها."
    def news(self): self.calls.append(("news", None)); return "لا أحداث."
    def why(self, d): self.calls.append(("why", d)); return f"تفسير الحركة ({d}) يحتاج مراجعة الأخبار."


@pytest.fixture
def mock(monkeypatch):
    with MockTelegram() as mk:
        monkeypatch.setenv("TELEGRAM_API_BASE", mk.base_url)
        monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost"); monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
        monkeypatch.setenv("BTCPRO_SECRETS_BACKEND", "dotenv")
        for k in secrets_store.KEYS: monkeypatch.delenv(k, raising=False)
        yield mk


def bot(tmp_path, **kw):
    sleeps = []
    kw.setdefault("user_id", OWNER_ID)
    tg = Telegram(token=TOKEN, chat_id=OWNER_ID, outbox=tmp_path / "outbox.jsonl", sleep=sleeps.append, **kw)
    tg.sleeps = sleeps
    return tg


def outbox_lines(tmp_path):
    p = tmp_path / "outbox.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []


def closed_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close(); return port


# ------------------------------------------------------------------ الإرسال
def test_send_text_over_real_http(mock, tmp_path):
    tg = bot(tmp_path)
    assert not tg.dry and tg.send("*BTCUSD* — 🟢 شراء BUY\nالسعر: 100,000.00 (Exness)")
    assert len(mock.sent) == 1 and mock.sent[0]["chat_id"] == OWNER_ID and mock.sent[0]["parse_mode"] == "Markdown"
    assert mock.sent[0]["rendered"] == "BTCUSD — 🟢 شراء BUY\nالسعر: 100,000.00 (Exness)"
    assert mock.calls == [("sendmessage", 200)] and tg.sent_ok == 1 and not outbox_lines(tmp_path)


def test_get_me_and_repr_hide_token(mock, tmp_path):
    tg = bot(tmp_path)
    assert tg.get_me()["username"] == mock.username
    assert TOKEN not in repr(tg) and str(OWNER_ID) not in repr(tg)


def test_markdown_special_characters_are_escaped_not_eaten(mock, tmp_path):
    tg = bot(tmp_path)
    text = "*عنوان غامق* stop_loss و take_profit [1] `كود` نجمة* منفردة\nخطأ: HTTPSConnectionPool(max_retries=0) \\_ نهاية"
    assert tg.send(text)
    assert mock.calls == [("sendmessage", 200)]                       # قُبل من أول مرة بلا خطأ 400
    assert mock.sent[0]["parse_mode"] == "Markdown"
    assert mock.sent[0]["rendered"] == text.replace("*عنوان غامق*", "عنوان غامق")


def test_md_escape_never_produces_unparseable_markdown():
    rnd = random.Random(7); alphabet = list("ab _*`[]()\\\nبيتكوين🟢")
    for _ in range(3000):
        s = "".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 40)))
        rendered = parse_legacy_markdown(md_escape(s))                  # يرفع MarkdownError إن بقي كيان مفتوح
        assert rendered.replace("*", "") == s.replace("*", ""), repr(s)
    assert md_escape("*غامق*") == "*غامق*" and md_escape("a_b") == "a\\_b" and md_escape("5 * 3") == "5 \\* 3"


def test_plain_text_fallback_on_400_cant_parse_entities(mock, tmp_path):
    tg = bot(tmp_path); mock.parse_error_next()
    text = "*BTCUSD* تحليل under_score"
    assert tg.send(text)
    assert mock.calls == [("sendmessage", 400), ("sendmessage", 200)]
    assert mock.sent[-1]["parse_mode"] is None and mock.sent[-1]["text"] == text      # النص الأصلي بلا تهريب


def test_long_message_is_split_under_4096(mock, tmp_path):
    tg = bot(tmp_path)
    lines = [f"السطر {i}: " + "ب" * 90 + " 🟢" for i in range(110)]
    text = "\n".join(lines)
    assert utf16_len(text) > 2 * MAX_TEXT and tg.send(text)
    assert len(mock.sent) == 3 and all(utf16_len(m["rendered"]) <= MAX_TEXT for m in mock.sent)
    assert "".join(m["rendered"] for m in mock.sent) == text            # بلا فقد
    assert all(m["rendered"].startswith("السطر") for m in mock.sent)    # القطع عند حدود الأسطر


def test_split_text_counts_utf16_units_and_hard_cuts():
    blob = "🟢" * 5000                                                  # 10000 وحدة UTF-16 بلا مسافات
    parts = split_text(blob)
    assert "".join(parts) == blob and all(utf16_len(p) <= MAX_TEXT for p in parts) and len(parts) == 3
    assert split_text("") == [] and split_text("  \n ") == [] and split_text("قصير") == ["قصير"]
    words = " ".join(["كلمة"] * 3000)
    parts = split_text(words)
    assert "".join(parts) == words and all(p.endswith(" ") for p in parts[:-1])


def test_empty_message_is_not_sent(mock, tmp_path):
    tg = bot(tmp_path)
    assert tg.send("   ") is False and tg.send(None) is False and mock.calls == []


def test_photo_upload_multipart(mock, tmp_path):
    tg = bot(tmp_path)
    png = tmp_path / "20261205-120000.png"
    data = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 40 + b"\r\n--boundary-like\r\n\x00\xff"
    png.write_bytes(data)
    assert tg.send_photo(str(png), "توصية *شراء* stop_loss")
    ph = mock.photos[0]
    assert ph["data"] == data and ph["chat_id"] == OWNER_ID and ph["caption"] == "توصية *شراء* stop_loss"
    assert ph["filename"] == "chart.png" and ph["content_type"] == "image/png"
    assert tg.send_photo(str(png)) and mock.photos[1]["caption"] == ""


def test_long_caption_is_sent_as_text_after_photo(mock, tmp_path):
    tg = bot(tmp_path); png = tmp_path / "c.png"; png.write_bytes(b"\x89PNG fake")
    cap = "\n".join(f"سبب {i} " + "س" * 60 for i in range(30))
    assert utf16_len(cap) > MAX_CAPTION and tg.send_photo(str(png), cap)
    assert mock.photos[0]["caption"] == "" and "".join(m["text"] for m in mock.sent) == cap
    assert [c for c in mock.calls] == [("sendphoto", 200), ("sendmessage", 200)]
    short = "ت" * MAX_CAPTION
    assert tg.send_photo(str(png), short) and mock.photos[1]["caption"] == short


def test_missing_photo_returns_false_without_exception(mock, tmp_path):
    tg = bot(tmp_path)
    assert tg.send_photo(str(tmp_path / "nope.png"), "x") is False and mock.calls == []
    assert outbox_lines(tmp_path)[0]["kind"] == "error" and tg.failed == 1


# ------------------------------------------------------------------ إعادة المحاولة
def test_429_retry_honours_retry_after(mock, tmp_path):
    tg = bot(tmp_path); mock.fail_next("sendMessage", 429, retry_after=7)
    assert tg.send("تنبيه")
    assert tg.sleeps == [7.5] and mock.calls == [("sendmessage", 429), ("sendmessage", 200)] and len(mock.sent) == 1


def test_429_longer_than_cap_gives_up_without_blocking(mock, tmp_path):
    tg = bot(tmp_path, max_retry_wait=30); mock.fail_next("sendMessage", 429, retry_after=3600)
    assert tg.send("تنبيه") is False and tg.sleeps == [] and mock.sent == []
    rec = outbox_lines(tmp_path)[0]
    assert rec["kind"] == "error" and rec["text"] == "تنبيه" and "429" in rec["error"] and "429" in tg.last_error


def test_5xx_and_dropped_connection_retry_with_backoff(mock, tmp_path):
    tg = bot(tmp_path); mock.fail_next("sendMessage", 500, times=2)
    assert tg.send("أ") and tg.sleeps == [1.0, 2.0]
    assert [s for _, s in mock.calls] == [500, 500, 200]
    tg.sleeps.clear(); mock.calls.clear(); mock.fail_next("sendMessage", "drop")
    assert tg.send("ب") and tg.sleeps == [1.0] and [s for _, s in mock.calls] == ["drop", 200]
    png = tmp_path / "c.png"; png.write_bytes(b"png-bytes"); tg.sleeps.clear(); mock.fail_next("sendPhoto", 502)
    assert tg.send_photo(str(png), "c") and tg.sleeps == [1.0] and mock.photos[0]["data"] == b"png-bytes"


def test_gives_up_after_max_retries_and_never_raises(mock, tmp_path):
    tg = bot(tmp_path, max_retries=2); mock.fail_next("sendMessage", 500, times=10)
    assert tg.send("لن تصل") is False
    assert [s for _, s in mock.calls] == [500, 500, 500] and tg.sleeps == [1.0, 2.0]
    assert outbox_lines(tmp_path)[0]["text"] == "لن تصل" and "HTTP 500" in tg.last_error


def test_redirects_are_not_followed_and_non_api_responses_fail_cleanly(mock, tmp_path):
    """بوابة/وسيط يرد بتحويل أو بصفحة ليست JSON: لا يُتبع التحويل (الرابط يحمل الرمز) ولا يُعدّ الرد نجاحًا."""
    seen = []
    class Resp:
        def __init__(s, code, headers=None): s.status_code = code; s.headers = headers or {}
        def json(s): raise ValueError("not json")
    class Sess:
        def __init__(s, code): s.code = code
        def post(s, url, **k): seen.append(k.get("allow_redirects")); return Resp(s.code, {"Location": "http://evil.example/"})
        get = post
    for code in (302, 200):
        tg = Telegram(token=TOKEN, chat_id=OWNER_ID, user_id=OWNER_ID, session=Sess(code), outbox=tmp_path / "outbox.jsonl", sleep=lambda s: None)
        assert tg.send("x") is False and f"HTTP {code}" in tg.last_error and TOKEN not in tg.last_error
        with pytest.raises(TelegramError): tg.poll()
    assert seen == [False] * 4
    (tmp_path / "telegram_state.json").write_text(json.dumps({"bot": tb._fingerprint(TOKEN), "offset": "junk", "ts": None}), encoding="utf-8")
    assert bot(tmp_path)._start_offset(3) == 3                          # قيم تالفة في ملف الحالة لا توقف البوت


def test_client_errors_are_not_retried(mock, tmp_path):
    tg = bot(tmp_path); tg.chat_id = str(FOREIGN_ID)                    # محادثة لا يعرفها البوت => 400
    assert tg.send("x") is False and mock.calls == [("sendmessage", 400)] and tg.sleeps == []
    assert "chat not found" in tg.last_error


# ------------------------------------------------------------------ الاستقبال والإجابة
def test_receive_question_and_answer_end_to_end(mock, tmp_path):
    tg = bot(tmp_path); ctx = Ctx()
    mock.push_message("حلل البيتكوين الآن")
    off = tg.serve_once(ctx)
    assert ctx.calls == [("analyze", "analyze")] and off == 1001
    assert mock.sent[0]["chat_id"] == OWNER_ID and mock.sent[0]["rendered"] == "BTCUSD — ⚪ انتظار WAIT\nالنية: analyze | price_source=mock_feed"
    assert mock.last_get_updates["allowed_updates"] == '["message"]'
    assert tg.serve_once(ctx, off) == off and len(mock.sent) == 1       # لا شيء جديد


@pytest.mark.parametrize("sentence", list(USER_SENTENCES))
def test_each_user_sentence_is_understood_and_answered(mock, tmp_path, sentence):
    intent, call = USER_SENTENCES[sentence]
    assert intent_of(sentence) == intent
    tg = bot(tmp_path); ctx = Ctx()
    mock.push_message(sentence)
    tg.serve_once(ctx)
    assert ctx.calls == [call] and len(mock.sent) == 1 and "لم أفهم" not in mock.sent[0]["rendered"]


def test_intent_variants_commands_and_unknown():
    cases = {"/start": "start", "/start ABCD2345": "start", "/help": "help", "/help@btcpro_test_bot": "help", "/HELP": "help",
             "/analyze": "analyze", "/pause": "pause", "/resume": "resume", "/today": "today", "/week": "week", "/market": "market",
             "/unknowncmd": "unknown", "مساعدة": "help", "ما الأوامر المتاحة؟": "help",
             "اوقف التنبيهات": "pause", "استانف المراقبه": "resume", "حلل البتكوين الان": "analyze", "اعطني نتائج الاسبوع": "week",
             "اعطني ملخص السوق": "market", "هل اخرج من الصفقه": "exit", "حلّل البيتكوين الآن": "analyze", "حلـــل البيتكوين": "analyze",
             "ليش نزل البيتكوين؟": "why_down", "ما سبب هبوط البيتكوين؟": "why_down", "ما سبب ارتفاع السعر؟": "why_up",
             "لماذا هبط البيتكوين بعد الأخبار؟": "why_down", "أين أضع وقف الخسارة؟": "sl", "ما الأهداف المناسبة؟": "tp",
             "ما حجم اللوت المناسب لرصيدي؟": "lot", "ما الأخبار المؤثرة؟": "news", "هل ألغي التوصية السابقة؟": "cancel",
             "صباح الخير": "unknown", "": "unknown"}
    for text, want in cases.items(): assert intent_of(text) == want, text
    assert intent_of(None) == "unknown"


def test_start_and_help_need_no_context_and_list_user_sentences():
    assert handle("/help", None) == HELP and handle("/start", None).endswith(HELP)
    for s in USER_SENTENCES: assert s in HELP, s
    assert "لا ينفّذ" in HELP and "افتراضية/تجريبية" in HELP
    assert "/help" in handle("صباح الخير", None)
    parse_legacy_markdown(md_escape(HELP))


def test_handler_exception_becomes_arabic_reply(mock, tmp_path):
    class Broken(Ctx):
        def analyze(self, intent): raise RuntimeError(f"boom https://api.telegram.org/bot{TOKEN}/x")
    tg = bot(tmp_path); mock.push_message("حلل البيتكوين الآن")
    tg.serve_once(Broken())
    assert "تعذر تنفيذ الطلب" in mock.sent[0]["rendered"] and "RuntimeError" in mock.sent[0]["rendered"] and TOKEN not in json.dumps(mock.sent)


def test_real_assistant_answers_over_mock_telegram(mock, tmp_path):
    from btcpro.config import Account
    from btcpro.data_sources import SyntheticProvider
    from btcpro.ledger import Ledger
    from btcpro.monitor import Assistant, Monitor
    tg = bot(tmp_path); p = SyntheticProvider(days=100, seed=7); t = p.base.index[85 * 288].to_pydatetime()
    mon = Monitor(p, Account(balance=5000), Ledger(), tg, state_path=tmp_path / "s.json")
    mock.push_message("هل توجد فرصة دخول؟"); mock.push_message("أوقف التنبيهات")
    tg.serve_once(Assistant(mon, lambda: t))
    assert any(w in mock.sent[0]["rendered"] for w in ("WAIT", "BUY", "SELL")) and "BTCUSD" in mock.sent[0]["rendered"]
    assert "أوقفت" in mock.sent[1]["rendered"] and mon.alerts_on is False
    assert all(s == 200 for _, s in mock.calls)


def test_single_thread_runner_pattern_answers_ledger_backed_questions(mock, tmp_path):
    """نمط التشغيل الموصى به: خيط واحد يخطو المراقب ثم ينادي serve_once (الاستطلاع الطويل هو فترة الانتظار).
    اتصال SQLite في Ledger مقيّد بالخيط الذي أنشأه، فالإجابة من الخيط نفسه تتجنب ProgrammingError."""
    from btcpro.config import Account
    from btcpro.data_sources import SyntheticProvider
    from btcpro.ledger import Ledger
    from btcpro.monitor import Assistant, Monitor
    tg = bot(tmp_path); p = SyntheticProvider(days=100, seed=7); t = p.base.index[85 * 288].to_pydatetime()
    mon = Monitor(p, Account(balance=5000), Ledger(tmp_path / "ledger.db"), tg, state_path=tmp_path / "s.json")
    assistant = Assistant(mon, lambda: t); off = 0; replies = []
    for q in ("حلل البيتكوين الآن", "أعطني نتائج توصيات اليوم", "أعطني نتائج الأسبوع", "أعطني ملخص السوق"):
        mon.step(t); mock.push_message(q)
        off = tg.serve_once(assistant, off, timeout=0)
        replies.append(mock.sent[-1]["rendered"])                       # آخر رسالة هي جواب هذا السؤال
    assert not any("تعذر تنفيذ الطلب" in m["rendered"] for m in mock.sent) and tg.failed == 0
    assert "BTCUSD" in replies[0] and "نتائج اليوم (افتراضية)" in replies[1] and "نتائج الأسبوع (افتراضية)" in replies[2]
    assert "القرار الحالي" in replies[3]


# ------------------------------------------------------------------ صاحب الحساب فقط
def test_owner_restriction_foreign_chat_and_wrong_sender_are_ignored(mock, tmp_path):
    mock.honor_allowed_updates = False                                  # الخادم يسلّم كل الأنواع: نختبر فلتر العميل نفسه
    tg = bot(tmp_path); ctx = Ctx()
    mock.push_message("أوقف التنبيهات", chat_id=FOREIGN_ID)                              # محادثة غريبة
    mock.push_message("أوقف التنبيهات", chat_id=OWNER_ID, from_id=FOREIGN_ID)            # المحادثة مطابقة والمرسل غيره
    mock.push_message("أوقف التنبيهات", chat_id=GROUP_ID, from_id=OWNER_ID, chat_type="supergroup")   # المالك لكن في مجموعة
    mock.push_message("أوقف التنبيهات", chat_id=OWNER_ID, from_id=OWNER_ID, chat_type="group")
    mock.push_message("أوقف التنبيهات", is_bot=True)                                      # بوت
    mock.push_message("أوقف التنبيهات", kind="edited_message")                            # رسالة معدّلة
    mock.push_message("أوقف التنبيهات", kind="channel_post")                              # منشور قناة
    mock.push_message("أوقف التنبيهات", with_from=False)                                  # بلا مرسل
    msgs, off = tg.poll()
    assert msgs == [] and off == 1008 and tg.ignored == 8
    assert tg.serve_once(ctx, off) == off and ctx.calls == [] and mock.sent == []         # لا تنفيذ ولا رد على أحد
    mock.push_message("استأنف المراقبة")                                                  # المالك الحقيقي
    tg.serve_once(ctx, off)
    assert ctx.calls == [("set_alerts", True)] and [m["chat_id"] for m in mock.sent] == [OWNER_ID]


def test_owner_filter_unit_cases(tmp_path):
    tg = Telegram(token=TOKEN, chat_id=OWNER_ID, user_id=OWNER_ID, outbox=tmp_path / "o")
    ok = {"message": {"chat": {"id": OWNER_ID, "type": "private"}, "from": {"id": OWNER_ID, "is_bot": False}, "text": "حلل"}}
    assert tg._owner_message(ok) is ok["message"]
    def variant(**patch):
        m = json.loads(json.dumps(ok["message"])); m.update(patch); return {"message": m}
    assert tg._owner_message(variant(text=None)) is None and tg._owner_message({"message": {k: v for k, v in ok["message"].items() if k != "text"}}) is None
    assert tg._owner_message(variant(sender_chat={"id": GROUP_ID})) is None
    assert tg._owner_message(variant(chat={"id": OWNER_ID})) is None                     # الوضع الصارم يشترط type=private
    assert tg._owner_message(variant(**{"from": {"id": str(OWNER_ID) + "0"}})) is None
    assert tg._owner_message({"edited_message": ok["message"]}) is None and tg._owner_message({"callback_query": {}}) is None
    assert tg._owner_message(None) is None and tg._owner_message({"message": "x"}) is None
    grp = Telegram(token=TOKEN, chat_id=GROUP_ID, user_id=OWNER_ID, outbox=tmp_path / "o")  # chat_id مجموعة: لا أوامر إطلاقًا
    assert grp._owner_message({"message": {"chat": {"id": GROUP_ID, "type": "private"}, "from": {"id": OWNER_ID}, "text": "x"}}) is None


def test_legacy_mode_without_user_id_still_checks_sender(mock, tmp_path):
    tg = bot(tmp_path, user_id=None); assert tg.user_id is None
    mock.push_message("أ", from_id=FOREIGN_ID); mock.push_message("ب"); mock.push_message("ج", with_from=False)
    msgs, _ = tg.poll()
    assert [m["text"] for m in msgs] == ["ب", "ج"]                       # from.id يجب أن يساوي chat.id إن وُجد


# ------------------------------------------------------------------ الرمز لا يتسرب
def test_raw_requests_error_really_contains_the_token():
    """ضبط للاختبارات التالية: نص استثناء requests الخام يحمل الرمز فعلًا، فالتنقية ضرورية."""
    with pytest.raises(requests.exceptions.ConnectionError) as ei:
        requests.get(f"http://127.0.0.1:{closed_port()}/bot{TOKEN}/getMe", timeout=5)
    assert TOKEN in str(ei.value)


def test_token_never_in_exception_outbox_or_logs(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("TELEGRAM_API_BASE", f"http://127.0.0.1:{closed_port()}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost"); monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    caplog.set_level(logging.DEBUG)
    tg = bot(tmp_path, max_retries=1)
    png = tmp_path / "c.png"; png.write_bytes(b"x")
    assert tg.send("تنبيه مهم") is False and tg.send_photo(str(png), "cap") is False
    with pytest.raises(TelegramError) as ei:
        tg.poll()
    with pytest.raises(TelegramError) as ei2:
        tg.get_me()
    for e in (ei.value, ei2.value):
        shown = str(e) + repr(e) + "".join(traceback.format_exception(e)) + repr(e.args)
        assert TOKEN not in shown and "<redacted>" in shown and "ConnectionError" in shown
        assert e.__cause__ is None and e.__context__ is None             # لا يُحمل الاستثناء الأصلي
    box = (tmp_path / "outbox.jsonl").read_text(encoding="utf-8")
    assert TOKEN not in box and "<redacted>" in box and len(box.splitlines()) == 2
    assert TOKEN not in tg.last_error and TOKEN not in caplog.text and "<redacted>" in caplog.text
    assert tg.sleeps == [1.0] * 4


def test_token_never_in_debug_logs_state_or_outgoing_text(mock, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)                                     # urllib3 يسجل مسار الطلب عند DEBUG
    tg = bot(tmp_path); mock.push_message("حلل")
    assert tg.send(f"خطأ: Max retries exceeded with url: /bot{TOKEN}/sendMessage") and tg.poll()[0]
    assert "urllib3.connectionpool" in {r.name for r in caplog.records}  # السجل التقط سطور urllib3 فعلًا
    assert TOKEN not in caplog.text and "/bot<redacted>/" in caplog.text
    assert TOKEN not in mock.sent[0]["text"] and "<redacted>" in mock.sent[0]["text"]
    assert TOKEN not in (tmp_path / "telegram_state.json").read_text(encoding="utf-8")
    dry = Telegram(token="", chat_id="", outbox=tmp_path / "dry.jsonl")
    dry.send(f"تسريب؟ {TOKEN}"); dry.send_photo("x.png", f"cap {TOKEN}")
    assert TOKEN not in (tmp_path / "dry.jsonl").read_text(encoding="utf-8")
    tg._log("error", {"error": f"raw /bot{TOKEN}/getMe", "nested": {"t": TOKEN}})          # طبقة ثانية: outbox ينقّي كل ما يُكتب فيه
    assert TOKEN not in (tmp_path / "outbox.jsonl").read_text(encoding="utf-8")


def test_unauthorized_token_error_is_clean(mock, tmp_path):
    bad = "111111111:" + "B" * 35
    tg = Telegram(token=bad, chat_id=OWNER_ID, user_id=OWNER_ID, outbox=tmp_path / "outbox.jsonl", sleep=lambda s: None)
    assert tg.send("x") is False and "401" in tg.last_error and bad not in tg.last_error
    assert bad not in (tmp_path / "outbox.jsonl").read_text(encoding="utf-8")
    with pytest.raises(TelegramError) as ei: tg.get_me()
    assert ei.value.status == 401 and bad not in str(ei.value)


def test_scrub_and_api_base_guard(monkeypatch):
    assert tb.scrub(f"GET https://api.telegram.org/bot{TOKEN}/getMe failed") == "GET https://api.telegram.org/bot<redacted>/getMe failed"
    assert TOKEN.replace(":", "%3A") not in tb.scrub("url: /bot" + TOKEN.replace(":", "%3A") + "/sendMessage")
    assert tb.scrub("/bott/getUpdates") == "/bot<redacted>/getUpdates"
    monkeypatch.delenv("TELEGRAM_API_BASE", raising=False)
    assert tb.api_base() == "https://api.telegram.org" and tb.api_base("http://localhost:8081/") == "http://localhost:8081"
    for bad in ("http://example.com", "ftp://x", "api.telegram.org", "http://10.0.0.5:8081"):
        with pytest.raises(ValueError): tb.api_base(bad)
    monkeypatch.setenv("TELEGRAM_API_BASE", "http://evil.example")
    with pytest.raises(ValueError): Telegram(token=TOKEN, chat_id="1")


def test_api_base_validates_the_host_the_http_library_really_contacts(monkeypatch):
    """urlparse وrequests يقرآن "http://HOST\\@127.0.0.1" باختلاف: الأول يرى 127.0.0.1 والثانية تتصل بـHOST والرمز في المسار."""
    import urllib3
    monkeypatch.delenv("TELEGRAM_API_BASE", raising=False)
    for bad in ("http://attacker.example\\@127.0.0.1", "http://attacker.example\\@localhost:8081", "http://localhost@example.com",
                "https://user:pw@api.telegram.org", "https://api.telegram.org?x=1", "https://api.telegram.org#frag", "https://a b.example",
                "http://127.0.0.1\t.example.com", "https://[::1", "http://127.0.0.1.example.com"):
        with pytest.raises(ValueError): tb.api_base(bad)
    for good, host in (("https://api.telegram.org", "api.telegram.org"), ("http://127.0.0.1:8081", "127.0.0.1"),
                       ("http://localhost:8081/", "localhost"), ("http://[::1]:8081", "[::1]"), ("https://other.example", "other.example")):
        base = tb.api_base(good)
        url = requests.Request("GET", f"{base}/bot{TOKEN}/getMe").prepare().url
        assert urllib3.util.parse_url(url).host == host, good                        # المضيف المفحوص هو المضيف المتصَل به
    # عنوان غير Telegram الرسمي يُقال صراحةً (اسم المضيف فقط، بلا رمز)
    assert tb.api_base_notice() == "" and tb.api_base_notice("https://api.telegram.org/") == ""
    note = tb.api_base_notice("https://other.example")
    assert "other.example" in note and "api.telegram.org" in note and "BotFather" in note and TOKEN not in note
    assert "127.0.0.1" in tb.api_base_notice("http://127.0.0.1:8081") and "اختبار" in tb.api_base_notice("http://127.0.0.1:8081")
    assert tb.api_base_notice("http://evil.example").startswith("تنبيه")           # قيمة مرفوضة: تنبيه لا استثناء


def test_token_url_is_not_left_in_frame_locals_of_a_failed_request(monkeypatch, tmp_path):
    """مسجّل أعطال يطبع المتغيرات المحلية (pytest -l، rich show_locals) لا يجد الرمز في إطارات الاستثناء."""
    monkeypatch.setenv("TELEGRAM_API_BASE", f"http://127.0.0.1:{closed_port()}")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost"); monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    tg = bot(tmp_path, max_retries=0)
    with pytest.raises(TelegramError) as ei:
        tg.get_me()
    shown = "".join(traceback.TracebackException.from_exception(ei.value, capture_locals=True).format())
    assert TOKEN not in shown and TOKEN.split(":")[1] not in shown and "_request" in shown


# ------------------------------------------------------------------ offset والرسائل القديمة والمعدل
def test_offset_is_persisted_and_old_commands_not_replayed_after_restart(mock, tmp_path):
    tg = bot(tmp_path); mock.push_message("أوقف التنبيهات"); mock.push_message("حلل")
    msgs, off = tg.poll()
    assert len(msgs) == 2 and off == 1002
    st = json.loads((tmp_path / "telegram_state.json").read_text(encoding="utf-8"))
    assert st["offset"] == 1002 and st["bot"] == tb._fingerprint(TOKEN) and TOKEN.split(":")[0] not in json.dumps(st)
    mock.updates.insert(0, {"update_id": 1000, "message": {"message_id": 1, "date": int(time.time()), "text": "أوقف التنبيهات",
                                                            "chat": {"id": OWNER_ID, "type": "private"}, "from": {"id": OWNER_ID}}})
    tg2 = bot(tmp_path)                                                 # "إعادة تشغيل": كائن جديد يبدأ من offset=0
    msgs, off2 = tg2.poll(0)
    assert msgs == [] and off2 == 1002 and mock.last_get_updates["offset"] == "1002" and mock.updates == []
    mock.push_message("استأنف المراقبة")
    msgs, off3 = bot(tmp_path).poll()
    assert [m["text"] for m in msgs] == ["استأنف المراقبة"] and off3 == 1003


def test_persisted_offset_ignored_for_other_bot_and_after_long_silence(mock, tmp_path):
    clock = [1_000_000.0]
    tg = bot(tmp_path, clock=lambda: clock[0]); mock.push_message("حلل"); tg.poll()
    other = Telegram(token="222222222:" + "C" * 35, chat_id=OWNER_ID, outbox=tmp_path / "outbox.jsonl")
    assert other._start_offset(0) == 0                                  # ملف الحالة يخص بوتًا آخر
    assert bot(tmp_path, clock=lambda: clock[0])._start_offset(0) == 1001
    clock[0] += tb.OFFSET_TTL_S + 1                                     # صمت أسبوع: قد يعاد ترقيم update_id
    tg3 = bot(tmp_path, clock=lambda: clock[0]); tg3.poll(1001)
    assert mock.last_get_updates["offset"] is None
    (tmp_path / "telegram_state.json").write_text("{not json", encoding="utf-8")
    assert bot(tmp_path)._start_offset(5) == 5                          # ملف تالف لا يوقف البوت


def test_stale_pending_updates_are_dropped_with_one_notice(mock, tmp_path):
    tg = bot(tmp_path, max_update_age_min=10); ctx = Ctx()
    mock.push_message("أوقف التنبيهات", date=time.time() - 3600); mock.push_message("أوقف التنبيهات", date=time.time() - 601 - 5)
    mock.push_message("حلل البيتكوين الآن", date=time.time() - 30)
    off = tg.serve_once(ctx)
    assert ctx.calls == [("analyze", "analyze")] and tg.stale_dropped == 2 and off == 1003
    assert sum("تجاهلت 2 رسالة قديمة" in t for t in mock.texts()) == 1 and len(mock.sent) == 2
    assert bot(tmp_path).poll()[0] == []                                # القديمة لا تعود بعد إعادة التشغيل
    keep = bot(tmp_path, max_update_age_min=0); mock.push_message("حلل", date=time.time() - 86400)
    assert len(keep.poll()[0]) == 1                                     # 0 يعطل الإسقاط


def test_incoming_commands_rate_limited_per_minute(mock, tmp_path):
    clock = [5000.0]
    tg = bot(tmp_path, max_commands_per_minute=3, clock=lambda: clock[0]); ctx = Ctx()
    for _ in range(7): mock.push_message("حلل البيتكوين الآن")
    off = tg.serve_once(ctx)
    assert len(ctx.calls) == 3 and sum("طلبات كثيرة" in t for t in mock.texts()) == 1 and len(mock.sent) == 4
    mock.push_message("حلل البيتكوين الآن"); off = tg.serve_once(ctx, off)
    assert len(ctx.calls) == 3 and sum("طلبات كثيرة" in t for t in mock.texts()) == 1   # إشعار واحد في الدقيقة
    clock[0] += 61; mock.push_message("حلل البيتكوين الآن"); tg.serve_once(ctx, off)
    assert len(ctx.calls) == 4


def test_outgoing_rate_limit_per_minute(mock, tmp_path):
    clock = [9000.0]
    tg = bot(tmp_path, max_per_minute=2, clock=lambda: clock[0])
    assert [tg.send(f"رسالة {i}") for i in range(4)] == [True, True, False, False]
    assert len(mock.sent) == 2 and tg.rate_limited == 2
    assert [(r["kind"], r["text"]) for r in outbox_lines(tmp_path)] == [("rate_limited", "رسالة 2"), ("rate_limited", "رسالة 3")]
    clock[0] += 60
    assert tg.send("بعد دقيقة") and "حُجبت 2 رسالة" in mock.sent[2]["rendered"] and mock.sent[2]["rendered"].endswith("بعد دقيقة")
    assert tg.send("عادية") and mock.sent[3]["rendered"] == "عادية"


def test_poll_conflict_raises_clean_error_and_serve_forever_backs_off(mock, tmp_path):
    tg = bot(tmp_path); mock.fail_next("getUpdates", 409)
    with pytest.raises(TelegramError) as ei: tg.poll()
    assert ei.value.status == 409 and "نسخة أخرى" in str(ei.value) and tg.sleeps == []
    stop = threading.Event(); ctx = Ctx(); mock.fail_next("getUpdates", 409, times=2); mock.push_message("حلل البيتكوين الآن")
    orig = tg.serve_once
    def once(*a, **k):
        try: return orig(*a, **k)
        finally:
            if ctx.calls: stop.set()
    tg.serve_once = once
    tg.serve_forever(ctx, stop=stop)
    assert tg.sleeps == [5.0, 10.0] and ctx.calls == [("analyze", "analyze")]


def test_alerts_from_main_thread_while_chat_thread_long_polls(mock, tmp_path):
    """كما في scripts/run.py: خيط يستقبل ويجيب، والخيط الرئيسي يرسل التنبيهات بالكائن نفسه."""
    mock.long_poll_cap = 0.05
    tg = Telegram(token=TOKEN, chat_id=OWNER_ID, user_id=OWNER_ID, outbox=tmp_path / "outbox.jsonl", max_per_minute=1000, max_commands_per_minute=1000)
    ctx = Ctx(); stop = threading.Event()
    th = threading.Thread(target=tg.serve_forever, args=(ctx,), kwargs={"stop": stop, "timeout": 1}, daemon=True); th.start()
    for i in range(40):
        assert tg.send(f"تنبيه {i}")
        if i % 4 == 0: mock.push_message("أعطني ملخص السوق")
    deadline = time.time() + 10
    while len(ctx.calls) < 10 and time.time() < deadline: time.sleep(0.02)
    stop.set(); th.join(5)
    assert not th.is_alive() and len(ctx.calls) == 10 and tg.failed == 0
    texts = mock.texts()
    assert sum(t.startswith("تنبيه") for t in texts) == 40 and sum("القرار الحالي" in t for t in texts) == 10
    assert not (tmp_path / "outbox.jsonl").exists()


# ------------------------------------------------------------------ وضع المحاكاة والتوافق مع الواجهة القديمة
def test_dry_run_unchanged_and_explicit_empty_never_reads_store(monkeypatch, tmp_path):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN); monkeypatch.setenv("TELEGRAM_CHAT_ID", str(OWNER_ID))
    monkeypatch.setattr(secrets_store, "load", lambda *a, **k: pytest.fail("store must not be read"))
    tg = Telegram(token="", chat_id="", outbox=tmp_path / "sub" / "o.jsonl")
    assert tg.dry and tg.send("مرحبا") and tg.send_photo("x.png", "cap") and tg.send("ط" * 9000)
    lines = [json.loads(l) for l in (tmp_path / "sub" / "o.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [l["kind"] for l in lines] == ["text", "photo", "text"] and lines[0]["text"] == "مرحبا" and lines[1] == {**lines[1], "path": "x.png", "caption": "cap"}
    assert tg.poll(7) == ([], 7) and not (tmp_path / "sub" / "telegram_state.json").exists()


def test_default_constructor_reads_env_then_store(monkeypatch, tmp_path):
    monkeypatch.delenv("TELEGRAM_API_BASE", raising=False)
    env = tmp_path / ".env"; env.write_text(f"TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=55\nTELEGRAM_USER_ID=55\n", encoding="utf-8")
    for k in secrets_store.KEYS: monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("BTCPRO_SECRETS_BACKEND", "dotenv"); monkeypatch.setattr(secrets_store, "ENV_PATH", env)
    tg = Telegram(outbox=tmp_path / "o.jsonl")
    assert not tg.dry and tg.token == TOKEN and tg.chat_id == "55" and tg.user_id == "55"
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "77")                         # البيئة تتقدم على الملف
    assert Telegram(outbox=tmp_path / "o.jsonl").chat_id == "77"
    monkeypatch.setattr(secrets_store, "ENV_PATH", tmp_path / "none.env"); monkeypatch.delenv("TELEGRAM_CHAT_ID")
    assert Telegram(outbox=tmp_path / "o.jsonl").dry                     # لا أسرار => محاكاة
    legacy = Telegram(token="t", chat_id="42", outbox=tmp_path / "o.jsonl")
    assert legacy.user_id is None and not legacy.dry                     # القيم الصريحة لا تُخلط بالمخزن


# ------------------------------------------------------------------ مخزن الأسرار
def test_secrets_dotenv_is_0600_and_preserves_other_lines(monkeypatch, tmp_path):
    monkeypatch.setenv("BTCPRO_SECRETS_BACKEND", "dotenv")
    for k in secrets_store.KEYS: monkeypatch.delenv(k, raising=False)
    env = tmp_path / ".env"
    env.write_text("# تعليق\nTELEGRAM_BOT_TOKEN=\nTELEGRAM_CHAT_ID=\nMT5_LOGIN=123\nMT5_SERVER=Exness-MT5Real\n", encoding="utf-8"); os.chmod(env, 0o644)
    res = secrets_store.save({"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": 42, "TELEGRAM_USER_ID": 42, "OTHER": "ignored"}, env_path=env)
    assert res.backend == "dotenv" and TOKEN not in repr(res) and TOKEN not in " ".join(res.warnings)
    text = env.read_text(encoding="utf-8")
    assert text == f"# تعليق\nTELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_CHAT_ID=42\nMT5_LOGIN=123\nMT5_SERVER=Exness-MT5Real\nTELEGRAM_USER_ID=42\n"
    if os.name != "nt":
        assert stat.S_IMODE(env.stat().st_mode) == 0o600
        assert not any("0600" in w for w in res.warnings)
    assert [p.name for p in tmp_path.iterdir()] == [".env"]              # لا ملفات مؤقتة متروكة
    assert secrets_store.load(env) == {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "42", "TELEGRAM_USER_ID": "42"}
    assert secrets_store.where(env) == dict.fromkeys(secrets_store.KEYS, "dotenv")
    new = "333333333:" + "D" * 35
    secrets_store.save({"TELEGRAM_BOT_TOKEN": new}, env_path=env)        # استبدال بعد إبطال الرمز القديم
    assert secrets_store.load(env)["TELEGRAM_BOT_TOKEN"] == new and TOKEN not in env.read_text(encoding="utf-8")
    assert secrets_store.forget(env) == [f"dotenv:{k}" for k in secrets_store.KEYS]
    assert secrets_store.load(env) == {} and "MT5_LOGIN=123" in env.read_text(encoding="utf-8")
    for bad in ({"TELEGRAM_BOT_TOKEN": "a\nb"}, {}):
        with pytest.raises(ValueError) as ei: secrets_store.save(bad, env_path=env)
        assert "a\nb" not in str(ei.value)


def test_secrets_windows_path_warns_that_chmod_is_weak(monkeypatch, tmp_path):
    monkeypatch.setenv("BTCPRO_SECRETS_BACKEND", "dotenv"); monkeypatch.setattr(secrets_store, "IS_WINDOWS", True)
    chmods = []; monkeypatch.setattr(secrets_store.os, "chmod", lambda *a, **k: chmods.append(a))
    # الافتراضي (auto) على Windows بلا keyring حقيقي: لا ملف نصي. الرفض قبل أي كتابة وبلا الرمز في الرسالة.
    assert "keyring" in secrets_store.backend_error("auto") and secrets_store.backend_error("dotenv") == ""
    with pytest.raises(RuntimeError, match="pip install keyring") as ei:
        secrets_store.save({"TELEGRAM_BOT_TOKEN": TOKEN}, env_path=tmp_path / ".env")
    assert TOKEN not in str(ei.value) and not (tmp_path / ".env").exists() and "--backend dotenv" in str(ei.value).replace("\u200e", "")
    # الملف النصي باختيار صريح فقط، ومعه التحذير
    res = secrets_store.save({"TELEGRAM_BOT_TOKEN": TOKEN}, env_path=tmp_path / ".env", backend="dotenv")
    assert res.backend == "dotenv" and chmods == []                      # لا ادعاء حماية بـchmod على Windows
    assert any("Windows" in w and "keyring" in w for w in res.warnings) and TOKEN not in " ".join(res.warnings)
    assert secrets_store.read_env_file(tmp_path / ".env") == {"TELEGRAM_BOT_TOKEN": TOKEN}


def test_windows_auto_never_falls_back_to_a_plain_file_when_the_keyring_save_fails(monkeypatch, tmp_path):
    monkeypatch.delenv("BTCPRO_SECRETS_BACKEND", raising=False); monkeypatch.setattr(secrets_store, "IS_WINDOWS", True)
    kr = FakeKeyring(_backend("keyring.backends.Windows", "WinVaultKeyring", 5), broken=True); monkeypatch.setitem(sys.modules, "keyring", kr)
    with pytest.raises(RuntimeError) as ei:
        secrets_store.save({"TELEGRAM_BOT_TOKEN": TOKEN}, env_path=tmp_path / ".env")
    assert TOKEN not in str(ei.value) and not (tmp_path / ".env").exists()


class FakeKeyring(types.ModuleType):
    """بديل في الذاكرة لحزمة keyring الاختيارية."""
    def __init__(self, backend_cls, broken=False):
        super().__init__("keyring"); self.store = {}; self._b = backend_cls(); self.broken = broken
    def get_keyring(self): return self._b
    def set_password(self, service, key, value):
        if self.broken: raise RuntimeError(f"locked collection; value={value}")
        self.store[(service, key)] = value
    def get_password(self, service, key): return self.store.get((service, key))
    def delete_password(self, service, key): del self.store[(service, key)]


def _backend(module, name, priority):
    return type(name, (), {"__module__": module, "priority": priority})


def test_secrets_use_real_keyring_backend_and_clean_stale_dotenv(monkeypatch, tmp_path):
    for k in secrets_store.KEYS: monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("BTCPRO_SECRETS_BACKEND", raising=False)
    kr = FakeKeyring(_backend("keyring.backends.SecretService", "Keyring", 5))
    monkeypatch.setitem(sys.modules, "keyring", kr)
    env = tmp_path / ".env"; env.write_text("TELEGRAM_BOT_TOKEN=OLD-STALE-TOKEN\nMT5_LOGIN=1\n", encoding="utf-8")
    res = secrets_store.save({"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": 42, "TELEGRAM_USER_ID": 42}, env_path=env)
    assert res.backend == "keyring" and kr.store[(secrets_store.SERVICE, "TELEGRAM_BOT_TOKEN")] == TOKEN
    assert env.read_text(encoding="utf-8") == "TELEGRAM_BOT_TOKEN=\nMT5_LOGIN=1\n" and TOKEN not in repr(res)
    assert secrets_store.load(env) == {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "42", "TELEGRAM_USER_ID": "42"}
    assert secrets_store.where(env)["TELEGRAM_BOT_TOKEN"] == "keyring"
    monkeypatch.setenv("BTCPRO_SECRETS_BACKEND", "dotenv"); assert secrets_store.load(env) == {}     # التعطيل الصريح
    monkeypatch.delenv("BTCPRO_SECRETS_BACKEND")
    assert sorted(secrets_store.forget(env)) == sorted(f"keyring:{k}" for k in secrets_store.KEYS) and kr.store == {}


@pytest.mark.parametrize("module,name,priority", [("keyring.backends.fail", "Keyring", 0), ("keyring.backends.null", "Keyring", -1),
                                                  ("keyrings.alt.file", "PlaintextKeyring", 0.5), ("keyring.backends.chainer", "ChainerBackend", -1)])
def test_secrets_fall_back_to_dotenv_without_real_backend(monkeypatch, tmp_path, module, name, priority):
    monkeypatch.delenv("BTCPRO_SECRETS_BACKEND", raising=False)
    kr = FakeKeyring(_backend(module, name, priority)); monkeypatch.setitem(sys.modules, "keyring", kr)
    assert secrets_store.keyring_module() is None
    res = secrets_store.save({"TELEGRAM_BOT_TOKEN": TOKEN}, env_path=tmp_path / ".env")
    assert res.backend == "dotenv" and kr.store == {}
    with pytest.raises(RuntimeError): secrets_store.save({"TELEGRAM_BOT_TOKEN": TOKEN}, env_path=tmp_path / ".env", backend="keyring")


def test_secrets_keyring_failure_falls_back_without_leaking_value(monkeypatch, tmp_path):
    monkeypatch.delenv("BTCPRO_SECRETS_BACKEND", raising=False)
    kr = FakeKeyring(_backend("keyring.backends.SecretService", "Keyring", 5), broken=True)
    monkeypatch.setitem(sys.modules, "keyring", kr)
    res = secrets_store.save({"TELEGRAM_BOT_TOKEN": TOKEN}, env_path=tmp_path / ".env")
    assert res.backend == "dotenv" and TOKEN not in " ".join(res.warnings) and "RuntimeError" in " ".join(res.warnings)
    assert secrets_store.read_env_file(tmp_path / ".env")["TELEGRAM_BOT_TOKEN"] == TOKEN
    # نسخة قديمة باقية في keyring لا يجوز أن تحجب الرمز الجديد المحفوظ في الملف
    kr.store[(secrets_store.SERVICE, "TELEGRAM_BOT_TOKEN")] = "OLD-STALE-TOKEN"
    res = secrets_store.save({"TELEGRAM_BOT_TOKEN": TOKEN}, env_path=tmp_path / ".env", backend="dotenv")
    assert res.backend == "dotenv" and kr.store == {} and secrets_store.load(tmp_path / ".env")["TELEGRAM_BOT_TOKEN"] == TOKEN
    bom = tmp_path / "bom.env"; bom.write_bytes(b"\xef\xbb\xbfTELEGRAM_CHAT_ID=42\r\nMT5_LOGIN=1\r\n")      # ملف من Notepad
    assert secrets_store.read_env_file(bom) == {"TELEGRAM_CHAT_ID": "42", "MT5_LOGIN": "1"}
    secrets_store.save({"TELEGRAM_CHAT_ID": 43}, env_path=bom, backend="dotenv")
    assert secrets_store.read_env_file(bom) == {"TELEGRAM_CHAT_ID": "43", "MT5_LOGIN": "1"}


# ------------------------------------------------------------------ سكربت الإعداد (بلا تفاعل)
class Console:
    """يلتقط ما يطبعه السكربت، وعند ظهور "/start <code>" ينفّذ رد "الهاتف" على الخادم الوهمي."""
    def __init__(self, on_code=None): self.lines = []; self.codes = []; self.on_code = on_code
    def __call__(self, line=""):
        self.lines.append(str(line))
        m = re.match(r"^\s*/start (\S+)\s*$", str(line))
        if m:
            self.codes.append(m.group(1))
            if self.on_code: self.on_code(m.group(1), len(self.codes))
    @property
    def text(self): return "\n".join(self.lines)


def run_setup(tmp_path, console, argv=(), token=TOKEN):
    prompts = []
    def fake_getpass(prompt): prompts.append(prompt); return token
    rc = telegram_setup.main(["--env-file", str(tmp_path / ".env"), "--timeout", "3", *argv], getpass_fn=fake_getpass, out=console,
                             outbox=tmp_path / "outbox.jsonl", sleep=lambda s: None)
    return rc, prompts


def test_setup_pairing_flow_end_to_end(mock, tmp_path):
    def phone(code, n):
        mock.push_message("/start", chat_id=FOREIGN_ID)                                  # فضولي بلا رمز
        mock.push_message("/start WRONGCODE", chat_id=FOREIGN_ID)                        # رمز خاطئ
        mock.push_message("مرحبا")                                                       # رسالة عادية
        mock.push_message(f"/start {code.lower()}")                                      # صاحب الحساب (حالة الأحرف لا تهم)
    con = Console(phone); mock.known_chats.add(FOREIGN_ID)
    rc, prompts = run_setup(tmp_path, con)
    assert rc == 0, con.text
    assert len(prompts) == 1 and len(con.codes) == 1 and re.fullmatch(r"[A-Z2-9]{8}", con.codes[0])
    assert f"https://t.me/{mock.username}?start={con.codes[0]}" in con.text and f"@{mock.username}" in con.text
    env = tmp_path / ".env"
    assert secrets_store.read_env_file(env) == {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": str(OWNER_ID), "TELEGRAM_USER_ID": str(OWNER_ID)}
    if os.name != "nt": assert stat.S_IMODE(env.stat().st_mode) == 0o600
    assert TOKEN not in con.text and TOKEN.split(":")[1] not in con.text and TOKEN not in "".join(prompts)   # لا صدى للرمز
    assert not (tmp_path / "outbox.jsonl").exists()
    assert [m["chat_id"] for m in mock.sent] == [OWNER_ID] and "تم ربط" in mock.sent[0]["rendered"]       # التأكيد للمالك فقط
    assert "stop_loss take_profit [1]" in mock.sent[0]["rendered"] and mock.sent[0]["parse_mode"] == "Markdown"
    assert mock.calls[0] == ("getme", 200) and "تجاهلت 3 رسالة" in con.text
    # التشغيل بعد الإعداد: القيم المحفوظة تعمل، و‎/start‎ لا يُعاد تنفيذه
    cfg = secrets_store.load(env)
    tg = Telegram(token=cfg["TELEGRAM_BOT_TOKEN"], chat_id=cfg["TELEGRAM_CHAT_ID"], user_id=cfg["TELEGRAM_USER_ID"], outbox=tmp_path / "outbox.jsonl")
    assert tg.poll() == ([], 1004) and mock.updates == []
    # ‎--check‎ يقرأ المحفوظ ويرسل رسالة اختبار
    con2 = Console(); rc2 = telegram_setup.main(["--env-file", str(env), "--check"], out=con2, outbox=tmp_path / "outbox.jsonl")
    assert rc2 == 0 and "فحص الاتصال" in mock.sent[-1]["rendered"] and TOKEN not in con2.text and "ملف" in con2.text
    # ‎--forget‎ يحذف محليًا ويذكّر بالإبطال
    con3 = Console(); assert telegram_setup.main(["--env-file", str(env), "--forget"], out=con3) == 0
    assert secrets_store.load(env) == {} and "/revoke" in con3.text
    con4 = Console(); assert telegram_setup.main(["--env-file", str(env), "--check"], out=con4, outbox=tmp_path / "outbox.jsonl") == 1


def test_setup_rejects_group_and_private_mismatch_then_pairs_with_new_code(mock, tmp_path):
    def phone(code, n):
        if n == 1: mock.push_message(f"/start {code}", chat_id=GROUP_ID, from_id=OWNER_ID, chat_type="supergroup")   # الرمز في مجموعة
        elif n == 2: mock.push_message(f"/start {code}", chat_id=OWNER_ID, from_id=FOREIGN_ID)                       # خاصة لكن المرسل غيره
        elif n == 3: mock.push_message(f"/start {code}", is_bot=True)                                                # بوت
        elif n == 4:
            mock.push_message(f"/start {con.codes[0]}")                                                              # رمز قديم أُبطل
            mock.push_message(f"/start {code}")
    con = Console(phone)
    rc, _ = run_setup(tmp_path, con)
    assert rc == 0, con.text
    assert len(set(con.codes)) == 4 and con.text.count("رُفض الربط") == 3
    assert "مجموعة أو قناة" in con.text and "لا يطابق معرّف المرسل" in con.text and "بوت" in con.text
    assert secrets_store.read_env_file(tmp_path / ".env")["TELEGRAM_USER_ID"] == str(OWNER_ID)
    assert [m["chat_id"] for m in mock.sent] == [OWNER_ID]


def test_setup_times_out_and_stores_nothing(mock, tmp_path):
    con = Console(lambda code, n: mock.push_message("/start NOTTHECODE", chat_id=FOREIGN_ID))
    rc, _ = run_setup(tmp_path, con, argv=["--timeout", "0.6"])
    assert rc == 2 and "انتهت المهلة" in con.text and not (tmp_path / ".env").exists() and mock.sent == []


def test_setup_rejects_bad_tokens_without_storing_or_echoing(mock, tmp_path):
    wrong = "555555555:" + "Z" * 35                                      # صيغة صحيحة لكن Telegram يرفضها
    con = Console(); rc, _ = run_setup(tmp_path, con, token=wrong)
    assert rc == 1 and "getMe" in con.text and "401" in con.text and wrong not in con.text and not (tmp_path / ".env").exists()
    con = Console(); rc, prompts = run_setup(tmp_path, con, token="not-a-token")
    assert rc == 2 and len(prompts) == 3 and "not-a-token" not in con.text and mock.calls == [("getme", 401)]
    assert not (tmp_path / ".env").exists() and not (tmp_path / "outbox.jsonl").exists()


def test_setup_refuses_to_read_token_when_echo_cannot_be_hidden(mock, tmp_path, monkeypatch):
    import getpass, warnings
    def echoing_getpass(prompt):                                         # ما يفعله getpass حين يعجز عن إخفاء الإدخال
        warnings.warn("Can not control echo on the terminal.", getpass.GetPassWarning)
        return TOKEN
    con = Console()
    rc = telegram_setup.main(["--env-file", str(tmp_path / ".env")], getpass_fn=echoing_getpass, out=con, outbox=tmp_path / "o.jsonl")
    assert rc == 2 and "إخفاء" in con.text and mock.calls == [] and not (tmp_path / ".env").exists()


def test_setup_on_windows_without_keyring_stops_before_asking_for_the_token(mock, tmp_path, monkeypatch):
    """على Windows لا يحمي chmod ملف ‎.env‎: بلا keyring حقيقي يتوقف الإعداد قبل طلب الرمز. الملف النصي باختيار صريح فقط."""
    monkeypatch.setattr(secrets_store, "IS_WINDOWS", True)                # fixture mock يعطّل keyring (BTCPRO_SECRETS_BACKEND=dotenv)
    con = Console(); rc, prompts = run_setup(tmp_path, con)
    assert rc == 2 and prompts == [] and mock.calls == [] and not (tmp_path / ".env").exists()   # لم يُسأل عن الرمز ولم يُتصل بأحد
    assert "pip install keyring" in con.text and "--backend dotenv" in con.text.replace("\u200e", "") and TOKEN not in con.text
    con = Console(lambda code, n: mock.push_message(f"/start {code}"))
    rc, prompts = run_setup(tmp_path, con, argv=("--backend", "dotenv"))                         # اختيار صريح عن علم
    assert rc == 0 and len(prompts) == 1 and "نصًّا صريحًا" in con.text and TOKEN not in con.text
    assert secrets_store.read_env_file(tmp_path / ".env")["TELEGRAM_BOT_TOKEN"] == TOKEN
    con = Console(); rc, prompts = run_setup(tmp_path / "k", con, argv=("--backend", "keyring"))
    assert rc == 2 and prompts == [] and "keyring" in con.text                                   # طلب keyring وهو غير متاح: توقف قبل الرمز


def test_setup_has_no_token_cli_argument():
    with pytest.raises(SystemExit):
        telegram_setup.main(["--token", TOKEN], out=lambda *a: None)
    src = (ROOT / "scripts" / "telegram_setup.py").read_text(encoding="utf-8")
    assert "getpass" in src and "input(" not in src                      # لا إدخال ظاهر للرمز


def test_setup_stores_in_keyring_when_available(mock, tmp_path, monkeypatch):
    monkeypatch.delenv("BTCPRO_SECRETS_BACKEND", raising=False)
    kr = FakeKeyring(_backend("keyring.backends.Windows", "WinVaultKeyring", 5)); monkeypatch.setitem(sys.modules, "keyring", kr)
    con = Console(lambda code, n: mock.push_message(f"/start {code}"))
    rc, _ = run_setup(tmp_path, con)
    assert rc == 0 and "keyring" in con.text and not (tmp_path / ".env").exists()
    assert kr.store == {(secrets_store.SERVICE, "TELEGRAM_BOT_TOKEN"): TOKEN, (secrets_store.SERVICE, "TELEGRAM_CHAT_ID"): str(OWNER_ID),
                        (secrets_store.SERVICE, "TELEGRAM_USER_ID"): str(OWNER_ID)}
    assert TOKEN not in con.text


# ------------------------------------------------------------------ إشعارات العميل: بلا أسعار، وتحمل تنبيه المصدر حين يُربط مراقب
NOT_EXNESS = "وليست أسعار Exness"


def _monitor_for(tg, tmp_path):
    from btcpro.config import Account
    from btcpro.data_sources import SyntheticProvider
    from btcpro.ledger import Ledger
    from btcpro.monitor import Assistant, Monitor
    p = SyntheticProvider(days=100, seed=7); t = p.base.index[85 * 288].to_pydatetime()
    mon = Monitor(p, Account(balance=5000), Ledger(), tg, state_path=tmp_path / "s.json")
    return mon, Assistant(mon, lambda: t)


def test_client_notices_are_price_free_without_a_monitor(mock, tmp_path):
    clock = [5000.0]
    tg = bot(tmp_path, max_update_age_min=10, max_commands_per_minute=2, clock=lambda: clock[0]); ctx = Ctx()
    assert tg.tagger is None
    mock.push_message("أوقف التنبيهات", date=time.time() - 3600)
    for _ in range(4): mock.push_message("حلل البيتكوين الآن")
    tg.serve_once(ctx)
    notices = [t for t in mock.texts() if "تجاهلت 1 رسالة قديمة" in t or "طلبات كثيرة" in t]
    assert len(notices) == 2 and len(ctx.calls) == 2
    for n in notices:                                                   # لا سعر ولا مستوى ولا رقم سوق: أعداد وحدود فقط
        assert NOT_EXNESS not in n and "$" not in n and "السعر" not in n and not re.search(r"\d{3,}", n), n


def test_client_notices_and_answers_carry_the_not_exness_notice_once_when_monitor_is_attached(mock, tmp_path):
    clock = [5000.0]
    tg = bot(tmp_path, max_update_age_min=10, max_commands_per_minute=2, clock=lambda: clock[0])
    mon, assistant = _monitor_for(tg, tmp_path)
    assert tg.tagger == mon.tag and NOT_EXNESS in mon.notice                 # المراقب يربط دالة التنبيه عند الإنشاء
    mock.push_message("أوقف التنبيهات", date=time.time() - 3600)
    mock.push_message("أعطني ملخص السوق"); mock.push_message("أعطني نتائج توصيات اليوم")
    for _ in range(3): mock.push_message("حلل البيتكوين الآن")
    tg.serve_once(assistant)
    texts = mock.texts()
    stale = [t for t in texts if "تجاهلت 1 رسالة قديمة" in t]; limited = [t for t in texts if "طلبات كثيرة" in t]
    assert len(stale) == 1 and len(limited) == 1 and len(texts) == 4 and mon.alerts_on is True   # الأمر القديم لم يُنفَّذ
    assert all(t.count(NOT_EXNESS) == 1 for t in texts), [t.count(NOT_EXNESS) for t in texts]     # في كل رسالة، مرة واحدة
    assert any("القرار الحالي" in t for t in texts) and any("نتائج اليوم (افتراضية)" in t for t in texts)


def test_broken_tagger_never_blocks_a_message(mock, tmp_path):
    tg = bot(tmp_path, max_update_age_min=10); ctx = Ctx()
    tg.tagger = lambda text: 1 / 0
    mock.push_message("أوقف التنبيهات", date=time.time() - 3600); mock.push_message("حلل البيتكوين الآن")
    tg.serve_once(ctx)
    assert sum("تجاهلت 1 رسالة قديمة" in t for t in mock.texts()) == 1 and len(mock.sent) == 2 and tg.failed == 0
    tg.tagger = lambda text: text + "\n[وسم]"
    mock.push_message("حلل البيتكوين الآن"); tg.serve_once(ctx, 1002)
    assert mock.texts()[-1].endswith("[وسم]")
    assert Telegram(token="", chat_id="", outbox=tmp_path / "dry.jsonl")._tagged("نص") == "نص"   # بلا مراقب: النص كما هو
