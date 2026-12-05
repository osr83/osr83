"""التشغيل الحي (جهازك أو VPS). تحليل وتوصيات فقط.
  python scripts/run.py --source binance      # بيانات عامة بلا مفاتيح
  python scripts/run.py --source mt5          # أسعار Exness الفعلية (Windows + كلمة مرور المستثمر)
المتغيرات: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, MT5_LOGIN, MT5_INVESTOR_PASSWORD, MT5_SERVER (من .env غير المرفوع إلى git)."""
import argparse, os, sys, time, threading
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "dashboard"))
from btcpro.config import load_account
from btcpro.data_sources import BinancePublicProvider, MT5Provider
from btcpro.ledger import Ledger
from btcpro.monitor import Monitor, Assistant
from btcpro.telegram_bot import Telegram, handle
import build as dash


def load_env(path=ROOT / ".env"):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1); os.environ.setdefault(k.strip(), v.strip())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--source", choices=["binance", "mt5"], default="binance")
    ap.add_argument("--interval", type=int, default=60); ap.add_argument("--once", action="store_true"); a = ap.parse_args()
    load_env()
    if a.source == "mt5":
        from btcpro.mt5_bridge import MT5Bridge
        b = MT5Bridge(); b.connect(); acct = b.sync_account_config(); prov = MT5Provider(b)
        print("مواصفات Exness الفعلية:", b.spec())
    else:
        acct, prov = load_account(), BinancePublicProvider()
        print("تنبيه: السعر من Binance وليس Exness. لا تعتبر الأسعار قابلة للتنفيذ قبل المطابقة.")
    tg = Telegram(); led = Ledger(ROOT / "data" / "ledger.db"); mon = Monitor(prov, acct, led, tg)
    now = lambda: datetime.now(timezone.utc); bot = Assistant(mon, now)
    print("Telegram:", "محاكاة (dry-run)" if tg.dry else "متصل")

    def chat():
        off = 0
        while True:
            try:
                msgs, off = tg.poll(off)
                for m in msgs: tg.send(handle(m["text"], bot))
            except Exception as e: print("telegram:", e); time.sleep(10)
    if not tg.dry and not a.once: threading.Thread(target=chat, daemon=True).start()
    while True:
        r = mon.step(now())
        try: dash.build()
        except Exception as e: print("dashboard:", e)
        print(now().isoformat(timespec="seconds"), r.decision if r else "no-data", "|", "; ".join((r.vetoes or r.reasons)[:2]) if r else "")
        if a.once: break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
