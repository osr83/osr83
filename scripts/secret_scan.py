"""فاحص أسرار بلا أي تبعية خارجية (Python القياسي فقط). يمنع وصول رمز أو كلمة مرور إلى المستودع العام.

    python scripts/secret_scan.py --staged      # ما جُهّز للـcommit (يستعمله hook قبل الـcommit)
    python scripts/secret_scan.py --all         # كل الملفات المتتبَّعة + الجديدة غير المستثناة (الافتراضي)
    python scripts/secret_scan.py FILE [FILE…]  # ملفات محددة

رمز الخروج: 0 لا شيء مشتبه به | 1 وُجد مشتبه به | 2 خطأ في التشغيل (git غير متاح مع --staged مثلًا).

ما يبحث عنه (RULES): رمز بوت Telegram، ترويسة مفتاح خاص، مفاتيح بصيغ معروفة (AWS/GitHub/Slack/Google/‏sk-…/JWT)،
كلمة مرور داخل رابط، كلمة مرور MT5 أو زوج «رقم حساب + كلمة مرور»، إسناد حرفي لمتغير اسمه token/password/secret/api_key،
رقم حساب أو معرّف Telegram مكتوب رقمًا (MT5_LOGIN / TELEGRAM_CHAT_ID / TELEGRAM_USER_ID = أرقام) [account-identifier]،
أي قيمة حقيقية محلية (ملف ‎.env‎ غير المرفوع، بيئة التشغيل، حلقة المفاتيح، رصيد config/account.json) تظهر حرفيًّا في ملف
يُفحص [local-secret]: تُقرأ عبر btcpro/secrets_store.py للمقارنة في الذاكرة فقط ولا تُطبع،
وسلاسل طويلة عالية العشوائية (hex ≥ 32 محرفًا، base64 ≥ 40 محرفًا).

قواعد ثابتة:
- لا يُطبع السر نفسه أبدًا: يُعرض الملف والسطر واسم القاعدة وأول 3 محارف وطول القيمة وبصمة قصيرة فقط.
- الاستثناءات صريحة ومحدودة: PATH_ALLOW تُسكت قاعدتي العشوائية فقط في مسارات معروفة (بصمات sha256 في research/ وملفات
  القفل)، وBASELINE تسمح بقيم وهمية محددة ببصمتها (تجهيزات الاختبار). القواعد ذات الصيغة المحددة لا تُسكَت بالمسار.
- إن ظهر تنبيه على سر حقيقي: لا تضف بصمته إلى BASELINE. احذفه من الملف وأبطله عند مصدره (BotFather ‏/revoke، كلمة مرور جديدة).
- كلمة مرور MT5 تُبلَّغ بأي محارف خاصة (# $ ( % { …): القالب المعفى هو القالب الكامل فقط (‎${X}‎، ‎{x}‎، ‎<x>‎، ‎%s‎، ‎$NAME‎).
- زمن الفحص خطّي في طول السطر (لا تراجع تربيعي على سطر طويل من الشرطات أو النقاط).
- حدود صادقة: فاحص أنماط يلتقط الأخطاء الشائعة، وليس ضمانًا. كلمة مرور قصيرة بلا سياق قد تمر. ولا يفحص تاريخ git القديم.
  معرّف 40/64 hex وحده في سطر بلا سياق (مثل رقم commit) يُبلَّغ عنه عمدًا: لا يُميَّز عن مفتاح. اكتب قبله commit/sha/rev.
"""
from __future__ import annotations
import argparse, fnmatch, hashlib, json, math, os, re, subprocess, sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


def _default_root() -> Path:
    """جذر المشروع. النسخة التي ينسخها install_hooks.py إلى ‎.git/hooks/‎ تأخذ جذر المستودع الذي يجري فيه الـcommit."""
    here = Path(__file__).resolve()
    if here.parent.name == "scripts":
        return here.parent.parent
    try:
        r = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            return Path(r.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return Path.cwd()


ROOT = _default_root()
MAX_BYTES = 20 * 1024 * 1024                      # ملف نصي أكبر من هذا يُبلَّغ عنه ولا يُفحص (لا يوجد مثله في المستودع)
_FP_SALT = "btcpro-secret-scan:"

# قاعدتا العشوائية فقط يمكن إسكاتهما بالمسار (بصمات وتجزئات لا أسرار). الصيغة: (نمط مسار، القواعد المُسكتة، السبب).
ENTROPY_RULES = frozenset({"hex-entropy", "base64-entropy"})
PATH_ALLOW = (
    ("research/*", ENTROPY_RULES, "بصمات sha256 للبيانات والإعدادات والتجارب في سجلات البحث"),
    ("*.lock", ENTROPY_RULES, "تجزئات الحزم في ملفات القفل"),
    ("*/package-lock.json", ENTROPY_RULES, "تجزئات الحزم"), ("package-lock.json", ENTROPY_RULES, "تجزئات الحزم"),
    ("requirements*.txt", frozenset({"hex-entropy"}), "تجزئات pip ‏(--hash=sha256:…)"),
    ("*SUMS", frozenset({"hex-entropy"}), "ملفات المجاميع (SHA256SUMS وأمثاله)"), ("*SUMS.txt", frozenset({"hex-entropy"}), "ملفات المجاميع"),
    ("*.sha256", frozenset({"hex-entropy"}), "ملف مجموع sha256"), ("*.sha1", frozenset({"hex-entropy"}), "ملف مجموع sha1"),
    ("*.md5", frozenset({"hex-entropy"}), "ملف مجموع md5"),
)
# قيم وهمية معروفة مسموحة ببصمتها (rule:fingerprint → السبب). لا تُضف هنا بصمة سر حقيقي أبدًا.
BASELINE = {
    "mt5-credentials:518fbab25a6d9272": "tests/test_integrations.py: كلمة مرور مستثمر وهمية في تجهيزات اختبار الجسر (لا حساب لها)",
}

# سياق يدل على أن سلسلة hex بصمة لا مفتاح (للقاعدة hex-entropy فقط، على السطر نفسه)
_HASH_CONTEXT = re.compile(r"(?i)sha-?(?:1|224|256|384|512)|md5|blake2|hash|digest|checksum|fingerprint|anchor|commit|etag|بصمة|تجزئة"
                           r"|(?<![a-z])(?:rev|revision|sha)(?![a-z])")
_PLACEHOLDER_WORDS = ("changeme", "change_me", "placeholder", "example", "redacted", "dummy", "fake", "your_", "your-", "xxxx", "****", "....")
_NAME_LIKE = re.compile(r"^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+$")          # اسم متغير بيئة لا قيمة (MT5_SERVER)
_PY_SUFFIXES = (".py", ".pyi")                                   # في بايثون تُحسب القيم المقتبسة فقط


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    preview: str            # مقنّع: لا يحمل السر
    fingerprint: str

    @property
    def key(self) -> str:
        return f"{self.rule}:{self.fingerprint}"

    def format(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.preview} fp={self.fingerprint}"


# ---------------------------------------------------------------- أدوات
def fingerprint(secret: str) -> str:
    return hashlib.sha256((_FP_SALT + secret).encode("utf-8", "replace")).hexdigest()[:16]


def mask(secret: str) -> str:
    """أول 3 محارف + الطول. لا يكفي لإعادة بناء السر."""
    s = secret.strip()
    return f"{s[:3]}…({len(s)} محرفًا/chars)"


def entropy(s: str) -> float:
    """عشوائية Shannon بالبت لكل محرف."""
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in Counter(s).values())


# مقاطع قالب كاملة ومتوازنة. محرف خاص وحده في أول القيمة أو وسطها ($ ( % { [) ليس قالبًا: كلمات مرور MT5 تحمل مثله.
_TEMPLATE_PART = re.compile(r"\$\{[^{}]*\}|\$\([^()]*\)|\{\{[^{}]*\}\}|\{[^{}]*\}|<[^<>]*>|\[[^\[\]]*\]|\([^()]*\)"
                            r"|%\([A-Za-z0-9_]*\)[sdr]|%[A-Za-z_][A-Za-z0-9_]*%|\$env:[A-Za-z_][A-Za-z0-9_]*"
                            r"|\$[A-Z_][A-Z0-9_]*(?![A-Za-z0-9_])|%[sdr](?![A-Za-z0-9])")
_TEMPLATE_OPEN = ("${", "$(", "{{", "<%", "%(")              # بداية استبدال قُطع عند فراغ: ‎$(cat …)‎ أو ‎{{ secrets.X }}‎


def is_template(s: str) -> bool:
    """قالب لا قيمة: بعد حذف المقاطع القالبية الكاملة لا يبقى ما يكفي ليكون سرًّا (أقل من 4 محارف)، أو بداية استبدال."""
    if s.startswith(_TEMPLATE_OPEN):
        return True
    rest = _TEMPLATE_PART.sub("", s)
    return rest != s and len(rest) < 4


def is_placeholder(v: str) -> bool:
    """قيمة توضيحية لا سر: فارغة، غير لاتينية (شرح عربي)، قالب كامل ({x} / ${X} / $NAME / <x> / %s)، كلمة توضيحية، أو محرف مكرر."""
    s = v.strip().strip("\"'`")
    if len(s) < 4 or len(set(s)) <= 2:
        return True
    if any(ord(ch) > 126 for ch in s) or is_template(s):
        return True
    low = s.lower()
    if any(w in low for w in _PLACEHOLDER_WORDS):
        return True
    return bool(_NAME_LIKE.match(s))


# ---------------------------------------------------------------- القواعد ذات الصيغة المحددة
def _rx(*parts: str, flags: int = 0) -> re.Pattern:
    return re.compile("".join(parts), flags)


# (اسم القاعدة، النمط، اسم المجموعة التي تحمل السر أو None للمطابقة كلها)
FORMAT_RULES = (
    ("telegram-bot-token", _rx(r"(?<!\d)\d{5,12}(?::|%3[Aa])", r"[A-Za-z0-9_-]{30,}(?![A-Za-z0-9_-])"), None),   # %3A: رمز مرمَّز في رابط
    ("private-key", _rx("-" * 5, "BEGIN", r" [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?", "-" * 5), None),
    ("aws-access-key-id", _rx(r"(?<![A-Z0-9])(?:AKIA|ASIA|AGPA|AIDA|AROA|ANPA)", r"[A-Z0-9]{16}(?![A-Z0-9])"), None),
    ("github-token", _rx(r"(?<![A-Za-z0-9])(?:gh[pousr]_", r"[A-Za-z0-9]{36,}|github_pat_", r"[A-Za-z0-9_]{40,})"), None),
    ("slack-token", _rx(r"(?<![A-Za-z0-9])xox[abeoprs]-", r"[A-Za-z0-9-]{10,}"), None),
    ("google-api-key", _rx(r"(?<![A-Za-z0-9_-])AIza", r"[0-9A-Za-z_-]{35}(?![A-Za-z0-9_-])"), None),
    ("sk-api-key", _rx(r"(?<![A-Za-z0-9_-])sk-", r"(?:ant-|proj-|live-|test-)?[A-Za-z0-9_-]{20,}"), None),
    ("jwt", _rx(r"(?<![A-Za-z0-9_-])eyJ", r"[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"), None),
)
_URL_CRED = re.compile(r"[a-z][a-z0-9+.-]{1,15}://[^/\s:@'\"`]{1,64}:(?P<v>[^/\s:@'\"`]{3,})@")

_KEY_NAMES = r"(?:passw(?:or)?d|passwd|pwd|secret|token|api[_-]?key|apikey|access[_-]?key|private[_-]?key)"
# بلا بادئة مفتوحة قبل اسم المفتاح، واللاحقة محدودة: الزمن خطّي حتى على سطر من آلاف الشرطات أو النقاط
_GENERIC_QUOTED = re.compile(r"(?i)" + _KEY_NAMES + r"[A-Za-z0-9_.-]{0,64}[\"']?\s*[=:]\s*"
                             r"(?P<q>[\"'])(?P<v>[^\"'\s]{8,})(?P=q)")
_GENERIC_DOTENV = re.compile(r"(?i)^\s*(?:export\s+|set\s+|\$env:)?[A-Za-z0-9_]*" + _KEY_NAMES + r"[A-Za-z0-9_]*\s*=\s*"
                             r"(?P<v>[^\s\"'`]{8,})")
# القيمة: مقتبسة كاملة، أو غير مقتبسة حتى أول فراغ (تشمل # و, و) و$ و{ : كلها محارف كلمة مرور ممكنة).
# ‎\]?‎ بعد الاسم يلتقط الإسناد في بايثون: os.environ["MT5_INVESTOR_PASSWORD"] = "…"
_VALUE = r"(?:(?P<q>[\"'])(?P<v>[^\"'\s]+)(?P=q)|(?P<u>[^\s\"'`]+))"
_MT5_PW = re.compile(r"MT5_[A-Z_]{0,40}PASSWORD[\"']?\s*\]?\s*[=:,]\s*" + _VALUE)
_LOGIN_NUM = re.compile(r"(?i)(?:\blogin|MT5_LOGIN)[\"']?\s*[=:,]\s*[\"']?\d{5,12}(?!\d)")
_PW_LITERAL = re.compile(r"(?i)pass(?:word|wd)?[\"']?\s*\]?\s*[=:,]\s*" + _VALUE)
# رقم حساب أو معرّف Telegram مكتوب رقمًا: "رقم الحساب كاملًا" في قائمة ما لا يُرسل، ولا مكان له في ملف مرفوع
_ACCOUNT_ID = re.compile(r"(?<![A-Za-z0-9_])(?:MT5_LOGIN|TELEGRAM_CHAT_ID|TELEGRAM_USER_ID)[\"']?\s*\]?\s*[=:,]\s*[\"']?"
                         r"(?P<v>-?\d{5,20})(?![\d.])")
_DATA_URI = re.compile(r"data:[A-Za-z0-9.+/-]{0,80}(?:;[A-Za-z0-9.+=-]{1,40}){0,3};base64,$")       # صورة مضمّنة لا مفتاح
_HEX = re.compile(r"(?<![0-9A-Za-z])[0-9a-fA-F]{32,}(?![0-9A-Za-z])")
_B64 = re.compile(r"(?<![A-Za-z0-9+/_=-])[A-Za-z0-9+/_-]{40,}={0,2}(?![A-Za-z0-9+/_=-])")


def _generic_value_ok(v: str) -> bool:
    """قيمة تستحق التنبيه في قاعدة الإسناد العامة: فيها حروف وأرقام، عشوائية كافية، وليست مسارًا ولا قالبًا."""
    if is_placeholder(v) or "/" in v or "\\" in v or v.lower().startswith(("http", "os.", "env.")):
        return False
    return any(c.isalpha() for c in v) and any(c.isdigit() for c in v) and entropy(v) >= 3.0


def _class_changes(s: str) -> float:
    """نسبة تبدّل صنف المحرف (كبير/صغير/رقم) بين المحارف المتجاورة بعد حذف الفواصل. نص عشوائي ≈ 0.6، مسار أو اسم ≈ 0.1."""
    kinds = ["u" if c.isupper() else "l" if c.islower() else "d" for c in s if c.isalnum()]
    return sum(a != b for a, b in zip(kinds, kinds[1:])) / max(len(kinds) - 1, 1)


def _b64_candidate(s: str) -> bool:
    core = s.rstrip("=")
    if re.fullmatch(r"[0-9a-fA-F]+", core):                      # hex له قاعدته
        return False
    up, lo, dg = sum(c.isupper() for c in core), sum(c.islower() for c in core), sum(c.isdigit() for c in core)
    return up >= 3 and lo >= 3 and dg >= 3 and entropy(core) >= 4.5 and _class_changes(core) >= 0.35


def _hex_candidate(s: str) -> bool:
    return any(c in "abcdefABCDEF" for c in s) and any(c.isdigit() for c in s) and entropy(s.lower()) >= 3.0


def _value(m) -> tuple[str, bool] | None:
    """(القيمة، هل هي مقتبسة) من مطابقة ‎_VALUE‎. None إن كانت تعليقًا: "KEY= # شرح"."""
    if m.group("v") is not None:
        return m.group("v"), True
    u = m.group("u")
    if u.startswith("#") and m.string[m.start("u") - 1].isspace():
        return None
    return u, False


# ---------------------------------------------------------------- القيم الحقيقية المحلية
LOCAL_KEYS = re.compile(r"(?i)PASSWORD|PASSWD|TOKEN|SECRET|API_?KEY|PRIVATE|MT5_LOGIN|TELEGRAM_CHAT_ID|TELEGRAM_USER_ID")
_PROJECT_KEY = re.compile(r"^(?:MT5|TELEGRAM)_")                 # من بيئة التشغيل تُقارن مفاتيح المشروع فقط
MIN_LOCAL_LEN = 6                                 # قيمة أقصر من هذا تطابق نصوصًا عادية كثيرة: لا تُقارَن
_STORE_CACHE: list = []


def _store():
    """وحدة btcpro/secrets_store.py من المشروع نفسه، محمّلة من ملفها مباشرة (مكتبة قياسية فقط). هي القارئ المخوَّل لملف
    الأسرار المحلي ولحلقة المفاتيح، فلا يكرر الفاحص قراءتهما بنفسه. None إن لم تكن موجودة (الفاحص منسوخ خارج المشروع)."""
    if not _STORE_CACHE:
        mod = None
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("_btcpro_scan_secrets_store", ROOT / "btcpro" / "secrets_store.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod                          # dataclass يحتاج الوحدة مسجّلة أثناء التحميل
            spec.loader.exec_module(mod)
        except Exception:
            mod = None
        _STORE_CACHE.append(mod)
    return _STORE_CACHE[0]


def local_values(root: Path | None = None, environ=None, use_keyring: bool = True) -> dict:
    """القيم الحقيقية على هذا الجهاز التي يجب ألا تظهر في أي ملف يُرفع: {القيمة: وصف المصدر}. للمقارنة في الذاكرة فقط:
    لا تُطبع ولا تدخل أي رسالة ولا أي بصمة. المصادر:
    - ملف الأسرار المحلي غير المرفوع في root: كل مفتاح اسمه يدل على سر، ورقم الحساب ومعرّفا Telegram؛
    - بيئة التشغيل: مفاتيح المشروع نفسها (MT5_* وTELEGRAM_*) بالشرط نفسه؛
    - حلقة المفاتيح (عبر secrets_store.load): رمز البوت والمعرّفان؛
    - config/account.json في root: الرصيد إن كان مميّزًا (فيه كسور، 6 محارف فأكثر).
    اسم خادم التداول لا يُقارن: ليس سرًّا بمفرده ويشترك فيه آلاف الحسابات."""
    root = Path(ROOT if root is None else root)
    env = os.environ if environ is None else environ
    vals: dict = {}

    def take(k, v) -> None:
        v = str(v or "").strip()
        if LOCAL_KEYS.search(str(k)) and len(v) >= MIN_LOCAL_LEN and not is_placeholder(v):
            vals.setdefault(v, str(k))

    store = _store()
    if store is not None:
        env_file = root / store.ENV_PATH.name
        try:
            for k, v in store.read_env_file(env_file).items():
                take(k, v)
            for k, v in store.load(env_file, environ=env, use_keyring=use_keyring).items():
                take(k, v)
        except Exception:                                         # تعذر القراءة لا يوقف فحص الأنماط
            pass
    for k, v in list(env.items()):
        if _PROJECT_KEY.match(str(k)):
            take(k, v)
    try:
        bal = float(json.loads((root / "config" / "account.json").read_text(encoding="utf-8")).get("balance"))
        if math.isfinite(bal) and round(bal * 100) % 100 != 0 and len(f"{bal:.2f}") >= MIN_LOCAL_LEN:
            vals.setdefault(f"{bal:.2f}", "config/account.json:balance")
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return vals


def _local_hits(line: str, local: dict):
    """أسماء المفاتيح المحلية التي تظهر قيمتها حرفيًّا في السطر. قيمة كلها أرقام تُطابق كرقم مستقل لا كجزء من رقم أطول."""
    for v, k in local.items():
        at = line.find(v)
        while at != -1:
            end = at + len(v)
            numeric = v.lstrip("-").replace(".", "", 1).isdigit()
            if not numeric or not ((at > 0 and line[at - 1].isdigit()) or (end < len(line) and line[end].isdigit())):
                yield k, v
                break
            at = line.find(v, at + 1)


def scan_text(text: str, path: str = "<text>", local: dict | None = None) -> list:
    """يفحص نصًّا ويعيد قائمة Finding (قبل تطبيق PATH_ALLOW وBASELINE).
    local: قيم حقيقية محلية {القيمة: اسم المفتاح} تُقارن حرفيًّا (القاعدة local-secret). None => بلا مقارنة."""
    out, seen, flagged = [], set(), set()
    is_py = path.lower().endswith(_PY_SUFFIXES)
    lines = text.splitlines()

    def add(i: int, rule: str, secret: str) -> None:
        f = Finding(path, i, rule, mask(secret), fingerprint(secret))
        if rule == "secret-assignment" and (i, f.fingerprint) in flagged:
            return                                                # القيمة نفسها بُلّغ عنها بقاعدة أدق على السطر نفسه
        if (i, f.key) not in seen:
            seen.add((i, f.key)); flagged.add((i, f.fingerprint)); out.append(f)

    for i, line in enumerate(lines, 1):
        if len(line) > 200_000:                                   # سطر عملاق (ملف مصغَّر): يُقطَّع كي لا يتعطل الفحص
            line = line[:200_000]
        specific = False
        for rule, rx, group in FORMAT_RULES:
            for m in rx.finditer(line):
                add(i, rule, m.group(group) if group else m.group(0)); specific = True
        for m in _URL_CRED.finditer(line):
            if not is_placeholder(m.group("v")):
                add(i, "url-credentials", m.group("v")); specific = True
        # --- قيمة حقيقية محلية (من ‎.env‎ أو البيئة) ظهرت حرفيًّا: لا يُعرض منها شيء، ولا تدخل البصمةَ قيمتُها
        if local:
            for k, v in _local_hits(line, local):
                f = Finding(path, i, "local-secret", f"قيمة محلية حقيقية للمفتاح {k} …({len(v)} محرفًا/chars)", fingerprint("local-key:" + k))
                if (i, f.key) not in seen:
                    seen.add((i, f.key)); out.append(f)
                specific = True
        # --- MT5: كلمة مرور بقيمة حرفية، أو رقم حساب + كلمة مرور في السطر نفسه أو المجاور
        for m in _MT5_PW.finditer(line):
            got = _value(m)
            if got and (got[1] or not is_py) and not is_placeholder(got[0]):
                add(i, "mt5-credentials", got[0]); specific = True
        if _LOGIN_NUM.search(line):
            near = lines[max(0, i - 3): i + 2]
            for j, other in enumerate(near, max(1, i - 2)):
                for m in _PW_LITERAL.finditer(other[:200_000]):
                    got = _value(m)
                    if got and (got[1] or not is_py) and not is_placeholder(got[0]):
                        add(j, "mt5-credentials", got[0]); specific = True
        # --- رقم حساب أو معرّف Telegram مكتوب رقمًا في ملف يُرفع
        for m in _ACCOUNT_ID.finditer(line):
            add(i, "account-identifier", m.group("v")); specific = True
        # --- إسناد حرفي لاسم يدل على سر
        for m in _GENERIC_QUOTED.finditer(line):
            if _generic_value_ok(m.group("v")):
                add(i, "secret-assignment", m.group("v")); specific = True
        if not is_py:
            m = _GENERIC_DOTENV.match(line)
            if m and not m.group("v").startswith("#") and _generic_value_ok(m.group("v")):
                add(i, "secret-assignment", m.group("v")); specific = True
        if specific:
            continue                                              # لا تكرار للسطر نفسه بقاعدتي العشوائية
        # --- سلاسل طويلة عالية العشوائية
        hash_line = bool(_HASH_CONTEXT.search(line))
        for m in _HEX.finditer(line):
            if not hash_line and _hex_candidate(m.group(0)):
                add(i, "hex-entropy", m.group(0))
        for m in _B64.finditer(line):
            if _b64_candidate(m.group(0)) and not _DATA_URI.search(line[max(0, m.start() - 240): m.start()]):
                add(i, "base64-entropy", m.group(0))
    return out


# ---------------------------------------------------------------- الاستثناءات
def path_allows(path: str, rule: str) -> bool:
    """هل تُسكَت هذه القاعدة في هذا المسار؟ نمط فيه "/" يطابق المسار كله، وغيره يطابق اسم الملف."""
    p = path.replace("\\", "/")
    for pat, rules, _ in PATH_ALLOW:
        if rule in rules and fnmatch.fnmatchcase(p if "/" in pat else p.rsplit("/", 1)[-1], pat):
            return True
    return False


def filter_findings(findings, baseline=None) -> list:
    base = BASELINE if baseline is None else baseline
    return [f for f in findings if f.key not in base and not path_allows(f.path, f.rule)]


# ---------------------------------------------------------------- قراءة الملفات
def decode(data: bytes) -> str | None:
    """نص الملف، أو None إن كان ثنائيًا. يتعامل مع UTF-16 (Notepad) كي لا يُعدّ ثنائيًا فيفلت."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        try:
            return data.decode("utf-16")
        except UnicodeError:
            return None
    head = data[:8192]
    if b"\0" in head:
        even, odd = head[0::2].count(0), head[1::2].count(0)        # نص لاتيني بـUTF-16: الأصفار في خانة واحدة من كل اثنتين
        if len(data) % 2 == 0 and max(even, odd) > len(head) // 4 and min(even, odd) * 20 < max(even, odd):
            try:
                return data.decode("utf-16-le" if odd > even else "utf-16-be")
            except UnicodeError:
                return None
        return None
    return data.decode("utf-8", "replace")


def scan_bytes(data: bytes, path: str, local: dict | None = None) -> tuple[list, str]:
    """يعيد (النتائج، الحالة): scanned | binary | too-large."""
    if len(data) > MAX_BYTES:
        return [], "too-large"
    text = decode(data)
    if text is None:
        return [], "binary"
    return scan_text(text, path, local), "scanned"


# ---------------------------------------------------------------- اختيار الملفات
def _git(args, root: Path, text: bool = False):
    return subprocess.run(["git", *args], cwd=str(root), capture_output=True, timeout=120, text=text,
                          **({"encoding": "utf-8", "errors": "replace"} if text else {}))


def git_available(root: Path = ROOT) -> bool:
    try:
        return _git(["rev-parse", "--is-inside-work-tree"], root, text=True).stdout.strip() == "true"
    except (OSError, subprocess.SubprocessError):
        return False


def _split_z(raw: bytes) -> list:
    return [p.decode("utf-8", "surrogateescape") for p in raw.split(b"\0") if p]


def list_all(root: Path = ROOT) -> list:
    """المتتبَّع + الجديد غير المستثنى (ما قد يدخل الـcommit القادم). بلا git: مشي على المجلد مع احترام ‎.gitignore‎."""
    if git_available(root):
        r = _git(["ls-files", "-z", "--cached", "--others", "--exclude-standard"], root)
        if r.returncode == 0:
            return sorted(set(p for p in _split_z(r.stdout) if (root / p).is_file()))
    return walk_unignored(root)


def list_tracked(root: Path = ROOT) -> list:
    r = _git(["ls-files", "-z"], root)
    if r.returncode != 0:
        raise RuntimeError("git ls-files فشل")
    return sorted(p for p in _split_z(r.stdout) if (root / p).is_file())


def list_staged(root: Path = ROOT) -> list:
    r = _git(["diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR"], root)
    if r.returncode != 0:
        raise RuntimeError("git diff --cached فشل (هل هذا مستودع git؟)")
    return _split_z(r.stdout)


def staged_blob(path: str, root: Path = ROOT) -> bytes | None:
    r = _git(["show", f":{path}"], root)
    return r.stdout if r.returncode == 0 else None


# --- بديل بلا git: قراءة مبسطة لـ‎.gitignore‎ (تعليقات، نفي "!"، مجلدات "/"، "*" و"**" و"?")
def _ignore_regex(pat: str) -> re.Pattern:
    out, i = [], 0
    while i < len(pat):
        c = pat[i]
        if c == "*":
            if pat[i:i + 2] == "**":
                out.append(".*"); i += 2
                if pat[i:i + 1] == "/":
                    i += 1
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("".join(out) + r"\Z")


def load_ignore(root: Path) -> list:
    rules = []
    try:
        lines = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        neg = s.startswith("!")
        s = s[1:] if neg else s
        dir_only = s.endswith("/")
        s = s.rstrip("/")
        anchored = "/" in s
        rules.append((neg, _ignore_regex(s.lstrip("/")), dir_only, anchored))
    return rules


def is_ignored(rel: str, rules) -> bool:
    """rel مسار نسبي بشرطات مائلة؛ ينتهي بـ"/" إن كان مجلدًا. آخر قاعدة مطابقة تحسم (كما في git)."""
    rel = rel.replace("\\", "/")
    is_dir = rel.endswith("/")
    parts = rel.strip("/").split("/")
    if parts[0] == ".git":
        return True
    ignored = False
    for neg, rx, dir_only, anchored in rules:
        for k in range(1, len(parts) + 1):
            if dir_only and k == len(parts) and not is_dir:
                continue
            if rx.match("/".join(parts[:k]) if anchored else parts[k - 1]):
                ignored = not neg
                break
    return ignored


def _self_ignored(d: Path) -> bool:
    """مجلد مخبأ يستثني نفسه بملف ‎.gitignore‎ داخله فيه "*" (مثل ‎.ruff_cache‎ و‎.pytest_cache‎)."""
    try:
        return any(ln.strip() == "*" for ln in (d / ".gitignore").read_text(encoding="utf-8").splitlines())
    except (OSError, UnicodeError):
        return False


def walk_unignored(root: Path = ROOT) -> list:
    rules, out, stack = load_ignore(root), [], [root]
    while stack:
        d = stack.pop()
        try:
            entries = sorted(d.iterdir())
        except OSError:
            continue
        for p in entries:
            rel = p.relative_to(root).as_posix()
            if p.name == ".git" or p.is_symlink():
                continue
            if p.is_dir():
                if not is_ignored(rel + "/", rules) and not _self_ignored(p):
                    stack.append(p)
            elif p.is_file() and not is_ignored(rel, rules):
                out.append(rel)
    return sorted(out)


# ---------------------------------------------------------------- الفحص
def scan_paths(paths, root: Path = ROOT, *, staged: bool = False, baseline=None, local: dict | None = None) -> dict:
    """يعيد {"findings": [...], "scanned": n, "binary": [...], "too_large": [...], "unreadable": [...]}. النتائج بعد الاستثناءات.
    local: القيم الحقيقية المحلية للمقارنة؛ None => تُقرأ من ‎.env‎ في root ومن البيئة (local_values)."""
    res = {"findings": [], "scanned": 0, "binary": [], "too_large": [], "unreadable": []}
    local = local_values(root) if local is None else local
    for rel in paths:
        if staged:
            data = staged_blob(rel, root)
        else:
            p = Path(rel)
            p = p if p.is_absolute() else root / rel
            try:
                data = p.read_bytes()
            except OSError:
                data = None
        if data is None:
            res["unreadable"].append(rel); continue
        found, status = scan_bytes(data, str(rel).replace("\\", "/"), local)
        if status == "binary":
            res["binary"].append(rel)
        elif status == "too-large":
            res["too_large"].append(rel)
        else:
            res["scanned"] += 1
            res["findings"] += filter_findings(found, baseline)
    return res


def main(argv=None, out=print, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(description="فاحص أسرار بلا تبعيات. لا يطبع السر نفسه أبدًا.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--staged", action="store_true", help="افحص ما جُهّز للـcommit (git add)")
    g.add_argument("--all", action="store_true", help="افحص كل الملفات المتتبَّعة والجديدة غير المستثناة (الافتراضي)")
    ap.add_argument("paths", nargs="*", help="ملفات محددة بدل --staged/--all")
    ap.add_argument("--quiet", action="store_true", help="اطبع النتائج فقط بلا سطر الخلاصة عند السلامة")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if a.paths and (a.staged or a.all):
        ap.error("اختر: ملفات محددة أو --staged أو --all")
    try:
        if a.paths:
            mode, paths = "paths", list(a.paths)
        elif a.staged:
            mode, paths = "staged", list_staged(root)
        else:
            mode, paths = "all", list_all(root)
        res = scan_paths(paths, root, staged=(mode == "staged"))
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        out(f"secret_scan: تعذر الفحص: {e}")
        return 2
    for f in res["findings"]:
        out(f.format())
    for rel in res["too_large"]:
        out(f"{rel}: [too-large] أكبر من {MAX_BYTES // (1024 * 1024)} ميغابايت: لم يُفحص. افحصه يدويًا أو لا ترفعه.")
    for rel in res["unreadable"]:
        out(f"{rel}: [unreadable] تعذرت قراءته: لم يُفحص.")
    bad = len(res["findings"]) + len(res["too_large"]) + len(res["unreadable"])
    if bad:
        out(f"secret_scan ({mode}): {len(res['findings'])} مشتبه به في {res['scanned']} ملفًا. الـcommit مرفوض حتى تُعالَج.\n"
            "  • سر حقيقي؟ احذفه من الملف ثم أبطله عند مصدره (BotFather ‏/revoke، كلمة مرور مستثمر جديدة). لا تضفه إلى BASELINE.\n"
            "  • [local-secret] أو [account-identifier]: قيمة من ملفك ‎.env‎ أو رقم حسابك أو معرّف Telegram. احذفها من الملف؛ لا استثناء لها.\n"
            "  • قيمة وهمية في اختبار؟ ركّبها وقت التشغيل (\"123\" + \":\" + …) أو أضف بصمتها fp إلى BASELINE في scripts/secret_scan.py مع السبب.")
        return 1
    if not a.quiet:
        out(f"secret_scan ({mode}): سليم — {res['scanned']} ملفًا نصيًّا فُحص، {len(res['binary'])} ملفًا ثنائيًّا تُخطّي.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
