from __future__ import annotations
import json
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
    Path(path).write_text(json.dumps(asdict(acct), ensure_ascii=False, indent=2), encoding="utf-8")
