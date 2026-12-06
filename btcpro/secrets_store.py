"""تخزين أسرار Telegram على جهاز المستخدم فقط.

الترتيب عند الحفظ: حلقة مفاتيح النظام (حزمة keyring، إن كانت مستوردة ولها مخزن حقيقي)،
وإلا ملف ‎.env‎ بصلاحية 0600 على Linux/macOS.
على Windows لا يحمي chmod شيئًا، فالحفظ الافتراضي (auto) يرفض الملف النصي: إما keyring (Windows Credential Manager)
وإما اختيار صريح ‎--backend dotenv‎ عن علم (مع تحذير). الرفض يحدث قبل طلب الرمز (backend_error).
الترتيب عند القراءة: متغيرات البيئة ← حلقة المفاتيح ← ملف ‎.env‎.

قاعدة ثابتة: لا تُطبع أي قيمة سرية ولا توضع في رسالة خطأ أو سجل. الدوال تعيد أسماء المفاتيح وأماكنها فقط.
"""
from __future__ import annotations
import os, stat, subprocess, tempfile
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT / ".env"
SERVICE = "btc-intelligence-pro"
TOKEN, CHAT_ID, USER_ID = "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "TELEGRAM_USER_ID"
KEYS = (TOKEN, CHAT_ID, USER_ID)
IS_WINDOWS = os.name == "nt"                         # chmod هناك لا يضبط صلاحيات حقيقية
# backends التي لا تُعد "مخزنًا حقيقيًا": فاشل/فارغ/نص صريح بلا حماية من النظام
_FAKE_BACKENDS = ("fail", "null", "plaintext", "keyrings.alt")


@dataclass
class SaveResult:
    backend: str                                   # "keyring" أو "dotenv"
    location: str                                  # وصف مقروء للمكان (بلا أسرار)
    warnings: list = field(default_factory=list)


# ---------------------------------------------------------------- keyring
def keyring_module():
    """يعيد وحدة keyring إن كانت مستوردة ولها مخزن حقيقي في النظام، وإلا None.
    BTCPRO_SECRETS_BACKEND=dotenv يعطّلها صراحةً (مفيد على الخوادم والاختبارات)."""
    if os.getenv("BTCPRO_SECRETS_BACKEND", "").strip().lower() in ("dotenv", "env", "file"):
        return None
    try:
        import keyring
        backend = keyring.get_keyring()
    except Exception:
        return None
    name = f"{type(backend).__module__}.{type(backend).__name__}".lower()
    if any(x in name for x in _FAKE_BACKENDS):
        return None
    try:
        if float(getattr(backend, "priority", 1)) <= 0:
            return None
    except Exception:
        return None
    return keyring


WINDOWS_NEEDS_KEYRING = ("على Windows لا يُحفظ الرمز في ملف نصي افتراضيًا: صلاحيات chmod لا تحمي الملف هناك. "
                         "ثبّت حزمة keyring ليُحفظ في Windows Credential Manager:  pip install keyring  ثم أعد تشغيل الإعداد. "
                         "(للحفظ في ملف ‎.env‎ نصي عن علم بالمخاطرة: أضف ‎--backend dotenv‎.)")
NO_KEYRING = "keyring غير متاح أو بلا مخزن حقيقي على هذا الجهاز. استعمل --backend dotenv أو ثبّت keyring."


def backend_error(backend: str = "auto") -> str:
    """سبب رفض الحفظ بهذا الخيار على هذا الجهاز، أو نص فارغ إن كان الحفظ ممكنًا. يُسأل قبل طلب الرمز من المستخدم."""
    if backend == "dotenv" or keyring_module() is not None:
        return ""
    if backend == "keyring":
        return NO_KEYRING
    return WINDOWS_NEEDS_KEYRING if IS_WINDOWS else ""


def _backend_name(kr) -> str:
    try:
        b = kr.get_keyring()
        return f"{type(b).__module__}.{type(b).__name__}"
    except Exception:
        return "keyring"


# ---------------------------------------------------------------- ملف .env
def read_env_file(path: str | Path | None = None) -> dict:
    """يقرأ KEY=VALUE من ملف ‎.env‎ (يتجاهل التعليقات والأسطر الفارغة). لا يلمس os.environ."""
    p = Path(path) if path else ENV_PATH
    out: dict = {}
    try:
        lines = p.read_text(encoding="utf-8-sig").splitlines()      # utf-8-sig: يتسامح مع BOM من Notepad
    except (OSError, UnicodeError):
        return out
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        if k.startswith("export "):
            k = k[7:].strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out[k] = v
    return out


def _line_key(line: str) -> str | None:
    s = line.strip()
    if not s or s.startswith("#") or "=" not in s:
        return None
    k = s.split("=", 1)[0].strip()
    return k[7:].strip() if k.startswith("export ") else k


def _atomic_write(path: Path, text: str) -> None:
    """كتابة ذرّية: ملف مؤقت بصلاحية 0600 في المجلد نفسه ثم استبدال. اللاحقة ‎.env‎ مستثناة من git."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".btcpro-", suffix=".env")   # mkstemp ينشئه 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        if not IS_WINDOWS:
            os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    if not IS_WINDOWS:
        os.chmod(path, 0o600)


def _update_env_file(path: Path, set_vals: dict, blank_keys=()) -> bool:
    """يحدّث مفاتيح محددة ويحافظ على بقية الأسطر (مثل MT5_*). يعيد True إن تغيّرت قيمة فعلًا."""
    try:
        old_lines = path.read_text(encoding="utf-8-sig").splitlines()
        exists = True
    except OSError:
        old_lines, exists = [], False
    lines, seen, changed = [], set(), False
    for line in old_lines:
        k = _line_key(line)
        if k in set_vals or k in blank_keys:
            want = f"{k}={set_vals[k]}" if k in set_vals else f"{k}="
            if k in seen:                       # سطر مكرر للمفتاح نفسه: يُحذف
                changed = True
                continue
            seen.add(k)
            changed = changed or line.strip() != want
            lines.append(want)
        else:
            lines.append(line)
    for k, v in set_vals.items():
        if k not in seen:
            lines.append(f"{k}={v}")
            changed = True
    if changed:
        _atomic_write(path, "\n".join(lines) + "\n")
    elif exists and not IS_WINDOWS:
        os.chmod(path, 0o600)
    return changed


def _git_ignored(path: Path) -> bool | None:
    """True/False إن أمكن سؤال git، وNone إن لم يكن المجلد مستودعًا أو git غير موجود."""
    try:
        r = subprocess.run(["git", "check-ignore", "-q", path.name], cwd=str(path.parent),
                           capture_output=True, timeout=5)
    except Exception:
        return None
    return True if r.returncode == 0 else False if r.returncode == 1 else None


def _file_warnings(path: Path) -> list:
    w = []
    if IS_WINDOWS:
        w.append("على Windows لا يضبط chmod صلاحيات حقيقية: الرمز الآن نص صريح في ملف محمي بصلاحيات المجلد فقط. "
                 "أبقِ مجلد المشروع داخل مجلد المستخدم (C:\\Users\\اسمك\\…)، والأفضل تثبيت keyring (pip install keyring) "
                 "ليُحفظ الرمز في Windows Credential Manager، ثم إعادة تشغيل الإعداد.")
    else:
        try:
            mode = stat.S_IMODE(os.stat(path).st_mode)
            if mode != 0o600:
                w.append(f"صلاحية الملف {oct(mode)} وليست 0600. نفّذ: chmod 600 {path}")
        except OSError:
            w.append("تعذر التحقق من صلاحية الملف.")
    if _git_ignored(path) is False:
        w.append(f"تحذير: الملف {path.name} غير مستثنى من git في هذا المجلد. لا ترفعه أبدًا (أضفه إلى ‎.gitignore‎).")
    return w


# ---------------------------------------------------------------- الواجهة العامة
def _clean(values: dict) -> dict:
    vals = {}
    for k in KEYS:
        v = values.get(k)
        if v is None or str(v).strip() == "":
            continue
        v = str(v).strip()
        if any(c in v for c in "\r\n\0") or v != v.strip("\"'"):
            raise ValueError(f"قيمة غير صالحة للمفتاح {k} (لا تُعرض القيمة).")
        vals[k] = v
    return vals


def save(values: dict, env_path: str | Path | None = None, backend: str = "auto") -> SaveResult:
    """يحفظ قيم KEYS فقط. backend: auto | keyring | dotenv. لا يعيد ولا يطبع أي قيمة.
    auto على Windows بلا keyring حقيقي => RuntimeError قبل أي كتابة (لا ملف نصي إلا بطلب صريح backend="dotenv")."""
    path = Path(env_path) if env_path else ENV_PATH
    vals = _clean(values)
    if not vals:
        raise ValueError("لا توجد قيم للحفظ.")
    warnings: list = []
    kr = keyring_module() if backend in ("auto", "keyring") else None
    if backend == "keyring" and kr is None:
        raise RuntimeError(NO_KEYRING)
    if backend == "auto" and kr is None and IS_WINDOWS:
        raise RuntimeError(WINDOWS_NEEDS_KEYRING)
    if kr is not None:
        ok = True
        try:
            for k, v in vals.items():
                kr.set_password(SERVICE, k, v)
            ok = all(kr.get_password(SERVICE, k) == v for k, v in vals.items())
        except Exception as e:                       # لا نضمّن نص الاستثناء: قد يحمل القيمة
            ok = False
            warnings.append(f"تعذر الحفظ في keyring ({type(e).__name__}).")
        if ok:
            # إزالة أي نسخة قديمة من ‎.env‎ كي لا تحجب القيمة الجديدة عند التشغيل
            try:
                if _update_env_file(path, {}, blank_keys=tuple(vals)):
                    warnings.append(f"أُفرغت القيم القديمة لمفاتيح Telegram من {path.name} (المصدر الآن keyring).")
            except OSError:
                warnings.append(f"تعذر تنظيف {path.name}؛ احذف أسطر TELEGRAM_* منه يدويًا.")
            return SaveResult("keyring", _backend_name(kr), warnings)
        if backend == "keyring":
            raise RuntimeError("فشل الحفظ في keyring. " + " ".join(warnings))
        if IS_WINDOWS:                               # auto على Windows: لا سقوط صامت إلى ملف نصي
            raise RuntimeError("فشل الحفظ في keyring ولم يُكتب الرمز في أي ملف. " + " ".join(warnings) + " " + WINDOWS_NEEDS_KEYRING)
        warnings.append("سيُستعمل ملف ‎.env‎ بدلًا منه.")
    _update_env_file(path, vals)
    stale = keyring_module()                         # نسخة أقدم في keyring كانت ستتقدم على الملف عند القراءة
    if stale is not None:
        for k in vals:
            try:
                if stale.get_password(SERVICE, k):
                    stale.delete_password(SERVICE, k)
            except Exception:
                warnings.append(f"تعذر حذف القيمة القديمة للمفتاح {k} من keyring؛ احذفها يدويًا أو استعمل --forget ثم أعد الإعداد.")
    warnings += _file_warnings(path)
    return SaveResult("dotenv", str(path), warnings)


def load(env_path: str | Path | None = None, environ=None, use_keyring: bool = True) -> dict:
    """يعيد القيم الموجودة فقط. الأولوية: البيئة ← keyring ← ملف ‎.env‎."""
    env = os.environ if environ is None else environ
    file_vals = read_env_file(env_path)
    out, kr, tried = {}, None, False
    for k in KEYS:
        v = str(env.get(k) or "").strip()
        if not v and use_keyring:
            if not tried:
                kr, tried = keyring_module(), True
            if kr is not None:
                try:
                    v = str(kr.get_password(SERVICE, k) or "").strip()
                except Exception:
                    v = ""
        if not v:
            v = str(file_vals.get(k) or "").strip()
        if v:
            out[k] = v
    return out


def where(env_path: str | Path | None = None, environ=None) -> dict:
    """لكل مفتاح: مصدره الحالي (environment/keyring/dotenv) أو None. بلا قيم."""
    env = os.environ if environ is None else environ
    file_vals = read_env_file(env_path)
    kr = keyring_module()
    out = {}
    for k in KEYS:
        src = None
        if str(env.get(k) or "").strip():
            src = "environment"
        else:
            try:
                if kr is not None and kr.get_password(SERVICE, k):
                    src = "keyring"
            except Exception:
                src = None
            if src is None and str(file_vals.get(k) or "").strip():
                src = "dotenv"
        out[k] = src
    return out


def forget(env_path: str | Path | None = None) -> list:
    """يحذف الأسرار المحلية (بعد إبطال الرمز في BotFather). يعيد قائمة بما حُذف، بلا قيم."""
    path = Path(env_path) if env_path else ENV_PATH
    removed = []
    kr = keyring_module()
    if kr is not None:
        for k in KEYS:
            try:
                if kr.get_password(SERVICE, k):
                    kr.delete_password(SERVICE, k)
                    removed.append(f"keyring:{k}")
            except Exception:
                pass
    present = [k for k in KEYS if read_env_file(path).get(k)]
    if present:
        _update_env_file(path, {}, blank_keys=tuple(present))
        removed += [f"dotenv:{k}" for k in present]
    return removed
