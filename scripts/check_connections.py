"""فحص الاتصالات على جهازك: Binance العام، Telegram، MT5. لا يطبع أي سر."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run import load_env
load_env()
def check(name, fn):
    try: print(f"[OK]   {name}: {fn()}")
    except Exception as e: print(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:150]}")
from datetime import datetime, timezone
from btcpro.data_sources import BinancePublicProvider
check("Binance public", lambda: BinancePublicProvider().last_price(datetime.now(timezone.utc)))
from btcpro.telegram_bot import Telegram
t = Telegram(); check("Telegram", lambda: "dry-run (لا رمز)" if t.dry else t.send("✅ اختبار اتصال BTC INTELLIGENCE PRO"))
def mt5():
    from btcpro.mt5_bridge import MT5Bridge
    b = MT5Bridge(); b.connect(); return b.spec()
check("MT5 read-only", mt5)
