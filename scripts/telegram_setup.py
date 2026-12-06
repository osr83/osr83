"""إعداد Telegram الآمن على جهازك (لا يرسل الرمز لأي جهة غير Telegram، ولا يطبعه، ولا يكتبه في أي سجل).

  python scripts/telegram_setup.py            # الإعداد الكامل: رمز مخفي ← getMe ← ربط برمز لمرة واحدة ← حفظ ← رسالة تأكيد
  python scripts/telegram_setup.py --check    # فحص ما هو محفوظ: getMe ثم رسالة اختبار
  python scripts/telegram_setup.py --forget   # حذف الأسرار المحلية (بعد إبطال الرمز في BotFather)

مكان الحفظ: حلقة مفاتيح النظام (keyring). على Windows هي شرط: بلا keyring يتوقف الإعداد قبل طلب الرمز
(pip install keyring)، إلا إن اخترت ‎--backend dotenv‎ عن علم (ملف نصي). على Linux/macOS بلا keyring: ملف ‎.env‎ بصلاحية 0600.

الرمز لا يُقبل كوسيط سطر أوامر أبدًا (يبقى في سجل الطرفية وقائمة العمليات)؛ يُدخل فقط عبر السؤال المخفي.
الخطوات بالتفصيل وما يجب أن تراه في كل خطوة: docs/TELEGRAM_AR.md
"""
from __future__ import annotations
import argparse, getpass, hmac, os, re, secrets as pysecrets, sys, time, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from btcpro import secrets_store as store
from btcpro.telegram_bot import OUTBOX, Telegram, TelegramError, api_base_notice

TOKEN_RX = re.compile(r"^\d{5,}:[A-Za-z0-9_-]{30,}$")
START_RX = re.compile(r"^/start(?:@\w+)?\s+(\S+)\s*$")
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"        # بلا محارف ملتبسة (0/O, 1/I)


def new_code(n: int = 8) -> str:
    return "".join(pysecrets.choice(ALPHABET) for _ in range(n))


def read_token(getpass_fn, out, tries: int = 3) -> str | None:
    """سؤال مخفي. يرفض المتابعة إن تعذّر إخفاء الإدخال (حتى لا يظهر الرمز على الشاشة). لا يعيد طباعة ما أُدخل."""
    for _ in range(tries):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                tok = getpass_fn("ألصق رمز البوت ثم اضغط Enter (لن يظهر شيء على الشاشة) | Bot token (hidden): ")
        except getpass.GetPassWarning:
            out("✗ هذه النافذة لا تستطيع إخفاء الإدخال، فتوقفت قبل قراءة الرمز. شغّل السكربت من Terminal أو PowerShell عادي (ليس من داخل محرر).")
            return None
        except (EOFError, KeyboardInterrupt):
            out("\nأُلغي الإدخال. لم يُحفظ شيء.")
            return None
        tok = (tok or "").strip()
        if TOKEN_RX.match(tok):
            return tok
        out("✗ الصيغة لا تشبه رمز بوت (أرقام، ثم نقطتان، ثم نحو 35 محرفًا). لم يُحفظ شيء؛ انسخه من BotFather كاملًا وحاول مجددًا.")
    return None


def _announce(out, username: str, code: str, timeout_s: float) -> None:
    out("")
    out("── الربط بحسابك ──")
    out(f"من هاتفك افتح البوت @{username} وأرسل له هذه الرسالة كما هي (في محادثة خاصة، لا في مجموعة):")
    out(f"    /start {code}")
    out(f"أو افتح هذا الرابط من الهاتف واضغط START:  https://t.me/{username}?start={code}")
    left = f"{int(timeout_s // 60)} دقيقة" if timeout_s >= 60 else f"{int(timeout_s)} ثانية"
    out(f"الرمز صالح لمرة واحدة ولمدة {left}. أنتظر…")


def pair(tg: Telegram, username: str, out, *, timeout_s: float = 300, poll_s: int = 25, clock=time.time,
         code_fn=new_code) -> dict | None:
    """ينتظر "/start <code>" بالرمز نفسه من محادثة خاصة يتطابق فيها chat.id مع from.id.
    يعيد {"chat_id", "user_id", "next_offset", "name"} أو None. المجموعات والقنوات والبوتات تُرفض ويُبدَّل الرمز."""
    code = code_fn()
    _announce(out, username, code, timeout_s)
    deadline, offset, ignored = clock() + timeout_s, None, 0
    while clock() < deadline:
        wait = int(max(1, min(poll_s, deadline - clock())))
        try:
            updates, _ = tg.raw_updates(offset, timeout=wait)
        except TelegramError as e:
            if e.status in (401, 404, 409):
                out(f"✗ توقف الربط: {e}")
                if e.status == 409:
                    out("  أوقف أي نسخة أخرى تعمل بهذا البوت (مثل scripts/run.py) ثم أعد المحاولة.")
                return None
            out(f"… تعذر الاتصال مؤقتًا ({e}). أعيد المحاولة.")
            tg.sleep(3)
            continue
        for u in updates:
            if isinstance(u.get("update_id"), int):
                offset = u["update_id"] + 1
            m = u.get("message")
            text = m.get("text") if isinstance(m, dict) else None
            mt = START_RX.match(text.strip()) if isinstance(text, str) else None
            if not mt or not hmac.compare_digest(mt.group(1).upper().encode("utf-8"), code.encode("utf-8")):
                ignored += 1
                continue
            chat = m.get("chat") if isinstance(m.get("chat"), dict) else {}
            frm = m.get("from") if isinstance(m.get("from"), dict) else {}
            why = None
            if chat.get("type") != "private":
                why = "الرمز وصل من مجموعة أو قناة لا من محادثة خاصة"
            elif frm.get("is_bot"):
                why = "المرسل بوت"
            elif not isinstance(chat.get("id"), int) or chat.get("id") != frm.get("id"):
                why = "معرّف المحادثة الخاصة لا يطابق معرّف المرسل"
            if why:
                out(f"✗ رُفض الربط: {why}. أُبطل ذلك الرمز لأنه ربما انكشف؛ هذا رمز جديد:")
                code = code_fn()
                _announce(out, username, code, max(0.0, deadline - clock()))
                continue
            if ignored:
                out(f"(تجاهلت {ignored} رسالة لا تحمل الرمز الصحيح.)")
            return {"chat_id": chat["id"], "user_id": frm["id"], "next_offset": offset, "name": str(frm.get("first_name") or "")}
    out("✗ انتهت المهلة دون وصول الرمز. لم يُحفظ شيء. أعد تشغيل السكربت وحاول مجددًا.")
    return None


def _where_lines(env_file) -> list:
    names = {"environment": "متغير بيئة في هذه الجلسة", "keyring": "حلقة مفاتيح النظام (keyring)", "dotenv": "ملف ‎.env‎", None: "غير موجود"}
    return [f"  {k}: {names[v]}" for k, v in store.where(env_file).items()]


def do_check(args, out, outbox, sleep) -> int:
    out("أماكن القيم المحفوظة (بلا عرض أي قيمة):")
    for line in _where_lines(args.env_file):
        out(line)
    notice = api_base_notice()
    if notice:
        out("⚠ " + notice)
    cfg = store.load(args.env_file)
    if not cfg.get(store.TOKEN) or not cfg.get(store.CHAT_ID):
        out("✗ لا يوجد إعداد كامل. شغّل: python scripts/telegram_setup.py")
        return 1
    tg = Telegram(token=cfg[store.TOKEN], chat_id=cfg[store.CHAT_ID], user_id=cfg.get(store.USER_ID), outbox=outbox, sleep=sleep)
    try:
        me = tg.get_me()
    except (TelegramError, ValueError) as e:
        out(f"✗ getMe فشل: {e}")
        return 1
    out(f"✓ الرمز صالح. البوت: @{me.get('username', '?')}")
    if not cfg.get(store.USER_ID):
        out("⚠ لا يوجد TELEGRAM_USER_ID (إعداد يدوي قديم): أعد تشغيل الإعداد الكامل لتفعيل التحقق من المرسل.")
    if tg.send("✅ *فحص الاتصال* — BTC INTELLIGENCE PRO\nإن وصلتك هذه الرسالة فالإرسال يعمل."):
        out("✓ أُرسلت رسالة اختبار. تحقق من وصولها إلى هاتفك.")
        return 0
    out(f"✗ فشل الإرسال: {tg.last_error}")
    return 1


def do_forget(args, out) -> int:
    removed = store.forget(args.env_file)
    out("حُذف محليًا: " + (", ".join(removed) if removed else "لا شيء (لم توجد قيم محفوظة)"))
    if os.getenv(store.TOKEN):
        out("⚠ متغير البيئة TELEGRAM_BOT_TOKEN ما زال معرّفًا في هذه الجلسة؛ أغلق الطرفية أو احذفه.")
    out("تذكير: الحذف المحلي لا يبطل الرمز. الإبطال من BotFather: ‎/revoke‎ ثم اختر البوت.")
    return 0


def do_setup(args, out, getpass_fn, outbox, sleep, clock) -> int:
    out("إعداد Telegram — BTC INTELLIGENCE PRO (تحليل فقط؛ لا تنفيذ صفقات).")
    out("الرمز يُحفظ على هذا الجهاز فقط. لا ترسله في أي محادثة ولا تلصقه في أي ملف آخر.")
    blocked = store.backend_error(args.backend)                   # قبل طلب الرمز: لا يُكتب رمز في ملف نصي على Windows بلا طلب صريح
    if blocked:
        out("✗ " + blocked)
        out("  لم يُطلب الرمز ولم يُحفظ شيء.")
        return 2
    if args.backend == "dotenv" and store.IS_WINDOWS:
        out("⚠ اخترت ‎--backend dotenv‎: الرمز سيُكتب نصًّا صريحًا في ملف ‎.env‎. على Windows لا حماية له إلا صلاحيات المجلد.")
    notice = api_base_notice()
    if notice:
        out("⚠ " + notice)
    if any(store.where(args.env_file).values()):
        out("يوجد إعداد سابق؛ إكمال هذه الخطوات سيستبدله:")
        for line in _where_lines(args.env_file):
            out(line)
    token = read_token(getpass_fn, out)
    if not token:
        return 2
    try:
        tg = Telegram(token=token, chat_id="", outbox=outbox, sleep=sleep, max_retries=2)
        me = tg.get_me()
    except (TelegramError, ValueError) as e:
        out(f"✗ تعذر التحقق من الرمز عبر getMe: {e}")
        out("  لم يُحفظ شيء. إن كان الرمز خاطئًا انسخه من BotFather من جديد.")
        return 1
    username = str(me.get("username") or "")
    if not me.get("is_bot") or not username:
        out("✗ رد getMe غير متوقع. لم يُحفظ شيء.")
        return 1
    out(f"✓ الرمز صالح. البوت: @{username}")
    got = pair(tg, username, out, timeout_s=args.timeout, clock=clock)
    if not got:
        return 2
    out(f"✓ وصل الرمز الصحيح من محادثة خاصة ({got['name'] or 'بلا اسم'}). هذا الحساب هو المالك الوحيد للبوت.")
    try:
        tg.raw_updates(got["next_offset"], timeout=0)             # تأكيد ما قُرئ لدى Telegram
    except TelegramError:
        pass
    try:
        res = store.save({store.TOKEN: token, store.CHAT_ID: got["chat_id"], store.USER_ID: got["user_id"]},
                         env_path=args.env_file, backend=args.backend)
    except (RuntimeError, ValueError, OSError) as e:
        out(f"✗ فشل الحفظ: {type(e).__name__}: {tg._scrub(str(e))}")
        return 1
    where = "حلقة مفاتيح النظام (keyring)" if res.backend == "keyring" else f"الملف {res.location}" + ("" if store.IS_WINDOWS else " بصلاحية 0600")
    out("✓ حُفظ الرمز والمعرّفان في: " + where)
    for w in res.warnings:
        out("  ⚠ " + w)
    if os.getenv(store.TOKEN) and os.getenv(store.TOKEN) != token:
        out("  ⚠ متغير البيئة TELEGRAM_BOT_TOKEN معرّف في هذه الجلسة بقيمة أخرى وسيُقدَّم على المحفوظ. احذفه من البيئة.")
    live = Telegram(token=token, chat_id=got["chat_id"], user_id=got["user_id"], outbox=outbox, sleep=sleep)
    live._save_offset(got["next_offset"])                         # كي لا يُعاد تنفيذ ‎/start‎ عند أول تشغيل
    ok = live.send("✅ *تم ربط BTC INTELLIGENCE PRO بهذا الحساب*\n"
                   "هذه رسالة تأكيد أُرسلت من جهازك. البوت يرد عليك وحدك ويتجاهل أي شخص آخر.\n"
                   "اختبار التنسيق (يجب أن ترى الشرطات السفلية والقوسين كما هي): stop_loss take_profit [1]\n"
                   "تحليل فقط: لا ينفّذ أي صفقة. بعد تشغيل scripts/run.py اكتب: حلل البيتكوين الآن")
    if ok:
        out("✓ أُرسلت رسالة التأكيد. يجب أن تراها الآن في Telegram على هاتفك.")
    else:
        out(f"✗ الحفظ تم لكن رسالة التأكيد لم تُرسل: {live.last_error}")
        return 1
    out("")
    out("التالي:")
    out("  python scripts/telegram_setup.py --check     ← فحص سريع في أي وقت")
    out("  python scripts/run.py --source binance       ← التشغيل؛ ثم اسأل البوت بالعربية")
    return 0


def main(argv=None, *, getpass_fn=None, out=None, outbox: Path | None = None, sleep=time.sleep, clock=time.time) -> int:
    ap = argparse.ArgumentParser(description="إعداد Telegram الآمن. الرمز يُدخل عبر سؤال مخفي فقط.")
    ap.add_argument("--check", action="store_true", help="فحص الإعداد المحفوظ: getMe + رسالة اختبار")
    ap.add_argument("--forget", action="store_true", help="حذف الأسرار المحلية")
    ap.add_argument("--timeout", type=float, default=300, help="مهلة انتظار رمز الربط بالثواني (الافتراضي 300)")
    ap.add_argument("--env-file", default=None, help="مسار ملف ‎.env‎ (الافتراضي: جذر المشروع)")
    ap.add_argument("--backend", choices=["auto", "keyring", "dotenv"], default="auto",
                    help="مكان الحفظ. auto: حلقة مفاتيح النظام؛ وعلى Linux/macOS بلا keyring ملف ‎.env‎ بصلاحية 0600؛ "
                         "وعلى Windows بلا keyring يتوقف قبل طلب الرمز. dotenv: ملف نصي عن علم")
    args = ap.parse_args(argv)
    if out is None:
        for stream in (sys.stdout, sys.stderr):                    # طرفية Windows قد لا تكون UTF-8
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
        out = print
    outbox = Path(outbox) if outbox else OUTBOX
    try:
        if args.forget:
            return do_forget(args, out)
        if args.check:
            return do_check(args, out, outbox, sleep)
        return do_setup(args, out, getpass_fn or getpass.getpass, outbox, sleep, clock)
    except KeyboardInterrupt:
        out("\nأُلغي. ما لم تظهر علامة ✓ للحفظ فلم يُحفظ شيء.")
        return 130


if __name__ == "__main__":
    sys.exit(main())
