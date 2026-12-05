from __future__ import annotations
import json, os
from dataclasses import dataclass, asdict, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "account.json"          # محلي، غير مرفوع إلى git
EXAMPLE_PATH = ROOT / "config" / "account.example.json"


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
    return Account(**{k: v for k, v in raw.items() if k in names})


def save_account(acct: Account, path: Path = CONFIG_PATH) -> None:
    """كتابة ذرّية: ملف مؤقت ثم استبدال، كي لا يبقى ملف الإعداد نصف مكتوب عند انقطاع.
    لاحقة الملف المؤقت ‎.bak‎ عمدًا: مستثناة في ‎.gitignore‎ فلا تُرفع قيم الحساب إن بقي الملف بعد انقطاع."""
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.bak")
    tmp.write_text(json.dumps(asdict(acct), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_env(path: Path | None = None) -> list:
    """يحمّل KEY=VALUE من ملف ‎.env‎ إلى متغيرات البيئة دون استبدال ما هو مضبوط. يعيد أسماء المفاتيح فقط (لا القيم أبدًا)."""
    p = Path(path) if path else ROOT / ".env"
    try:
        lines = p.read_text(encoding="utf-8-sig").splitlines()       # utf-8-sig: يتسامح مع BOM من Notepad
    except (OSError, UnicodeError):
        return []
    loaded = []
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
        if k and v and k not in os.environ:
            os.environ[k] = v; loaded.append(k)
    return loaded
