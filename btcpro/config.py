from __future__ import annotations
import json, math, os, re, stat, sys
from dataclasses import dataclass, asdict, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "account.json"          # محلي، غير مرفوع إلى git
EXAMPLE_PATH = ROOT / "config" / "account.example.json"
MAX_RISK_PCT = 0.01                                     # القاعدة الثابتة: مخاطرة الصفقة لا تتجاوز 1% (0.01) شاملة السبريد


def risk_pct_error(rp) -> str:
    """نص عربي إذا كانت نسبة المخاطرة خارج (0، 1%]، وإلا نص فارغ. تُكتب كسرًا: 0.01 تعني 1%، و0.005 تعني 0.5%."""
    try:
        v = float(rp)
    except (TypeError, ValueError):
        return f"نسبة المخاطرة risk_pct غير رقمية ({rp!r}). اكتبها كسرًا بين 0.005 و0.01 (أي 0.5% إلى 1%)."
    if not math.isfinite(v) or v <= 0 or v > MAX_RISK_PCT + 1e-12:
        return (f"نسبة المخاطرة risk_pct={v:g} خارج القاعدة: المسموح حتى 0.01 (أي 1% من الرصيد لكل صفقة). "
                "اكتبها كسرًا: 0.01 تعني 1%، و0.005 تعني 0.5%.")
    return ""


@dataclass(frozen=True)
class Account:
    balance: float = 100.0
    leverage: int = 400
    contract_size: float = 1.0       # BTC لكل 1.0 لوت
    min_lot: float = 0.01
    lot_step: float = 0.01
    max_lot: float = 100.0
    spread: float = 6.4              # بوحدة السعر (دولار لكل BTC)
    commission_per_lot: float = 0.0  # دولار لكل لوت (ذهاب وإياب)
    symbol: str = "BTCUSD"
    risk_pct: float = 0.01
    daily_loss_limit_pct: float = 0.03
    max_drawdown_pct: float = 0.10
    max_consecutive_losses: int = 3
    max_effective_leverage: float = 10.0
    verified: bool = False
    # --- التداول الورقي: رصيد افتراضي مستقل تمامًا عن رصيد الحساب الحقيقي أعلاه
    paper_balance: float = 1000.0
    # --- بوابة مطابقة السعر (تُطبَّق حين يكون المصدر Exness): تحجب التوصية القابلة للتنفيذ عند تجاوز أي حد
    max_tick_age_s: float = 30.0          # أقصى عمر مقبول لآخر تيك من Exness بالثواني
    max_price_diff_bps: float = 10.0      # أقصى فرق مقبول بين منتصف سعر Exness والمرجع (10 نقاط أساس = 0.10%)

    def with_(self, **kw) -> "Account":
        d = asdict(self); d.update(kw); return Account(**d)


def load_account(path: Path = CONFIG_PATH) -> Account:
    names = {f.name for f in fields(Account)}
    path = Path(path)
    if not path.exists() and path == CONFIG_PATH:
        path = EXAMPLE_PATH
    raw = json.loads(path.read_text(encoding="utf-8"))
    acct = Account(**{k: v for k, v in raw.items() if k in names})
    bad = risk_pct_error(acct.risk_pct)
    if bad:                                              # فشل مغلق: لا تشغيل بنسبة مخاطرة تخالف القاعدة
        raise ValueError(f"{path.name}: {bad}")
    return acct


def save_account(acct: Account, path: Path = CONFIG_PATH) -> None:
    """كتابة ذرّية: ملف مؤقت ثم استبدال، كي لا يبقى ملف الإعداد نصف مكتوب عند انقطاع.
    لاحقة الملف المؤقت ‎.bak‎ عمدًا: مستثناة في ‎.gitignore‎ فلا تُرفع قيم الحساب إن بقي الملف بعد انقطاع."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.bak")
    tmp.write_text(json.dumps(asdict(acct), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


SECRET_KEY_RX = re.compile(r"PASSWORD|PASSWD|TOKEN|SECRET|API_?KEY|PRIVATE", re.I)   # أسماء مفاتيح تحمل سرًّا


def _protect_env_file(p: Path, secret_keys: list) -> None:
    """ملف ‎.env‎ فيه سر (مثل كلمة مرور المستثمر) ويستطيع غير صاحبه قراءته: تُضبط صلاحيته إلى 0600 ويُقال ذلك في سطر
    واحد على stderr؛ وإن تعذر الضبط يُطبع تحذير بالأمر المطلوب. لا تُطبع أي قيمة. على Windows لا يحمي chmod شيئًا:
    الحماية هناك صلاحيات مجلد المستخدم (انظر docs/EXNESS_VERIFY_AR.md)."""
    if os.name == "nt" or not secret_keys:
        return
    try:
        mode = stat.S_IMODE(os.stat(p).st_mode)
        if mode & 0o077 == 0:
            return
        os.chmod(p, 0o600)
        print(f"ملاحظة أمان: الملف {p.name} يحمل سرًّا ({', '.join(secret_keys)}) وكان مقروءًا لغيرك ({oct(mode)}). "
              "ضُبطت صلاحيته إلى 0600 (chmod 600).", file=sys.stderr)
    except OSError:
        print(f"تحذير أمان: الملف {p.name} يحمل سرًّا ({', '.join(secret_keys)}) ويستطيع غيرك قراءته، وتعذر ضبط صلاحيته. "
              f"نفّذ: chmod 600 {p.name}", file=sys.stderr)


def load_env(path: Path | None = None) -> list:
    """يحمّل KEY=VALUE من ملف ‎.env‎ إلى متغيرات البيئة دون استبدال ما هو مضبوط. يعيد أسماء المفاتيح فقط (لا القيم أبدًا).
    إن حمل الملف سرًّا وكان مقروءًا لغير صاحبه (POSIX) تُضبط صلاحيته إلى 0600 أو يُطبع تحذير (بلا أي قيمة)."""
    p = Path(path) if path else ROOT / ".env"
    try:
        lines = p.read_text(encoding="utf-8-sig").splitlines()       # utf-8-sig: يتسامح مع BOM من Notepad
    except (OSError, UnicodeError):
        return []
    loaded, secret_keys = [], []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip(); v = v.strip()
        if k.startswith("export "):
            k = k[7:].strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        if k and v and SECRET_KEY_RX.search(k) and k not in secret_keys:
            secret_keys.append(k)
        if k and v and k not in os.environ:
            os.environ[k] = v; loaded.append(k)
    _protect_env_file(p, secret_keys)
    return loaded
