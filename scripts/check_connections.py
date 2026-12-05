"""فحص الاتصالات على جهازك: Binance العام، Telegram، MT5 (قراءة فقط). لا يطبع أي سر ولا رصيدًا ولا رقم حساب كاملًا.
    python scripts/check_connections.py
للتحقق الكامل من مواصفات حساب Exness استعمل: python scripts/exness_verify.py"""
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from btcpro.config import load_account, load_env  # noqa: E402

for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
load_env()


def check(name, fn):
    try:
        print(f"[OK]   {name}: {fn()}")
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:150]}")


def binance():
    from btcpro.data_sources import BinancePublicProvider
    p = BinancePublicProvider(); t = p.book_ticker(); skew = p.clock_skew_s(refresh=True)
    fr = p.frames(datetime.now(timezone.utc))
    return (f"BTCUSDT bid {t['bid']:,.2f} / ask {t['ask']:,.2f} | زمن الرد {t['latency_ms']:.0f} ms | "
            f"ساعة الجهاز مقابل Binance {-skew:+.2f} ث | آخر شمعة 15m مغلقة {fr['15m'].index[-1]:%H:%M} UTC (ليست أسعار Exness)")


def telegram():
    from btcpro.telegram_bot import Telegram
    t = Telegram()
    if t.dry:
        return "dry-run (لا رمز): شغّل python scripts/telegram_setup.py للربط"
    return "أُرسلت رسالة الاختبار" if t.send("✅ اختبار اتصال BTC INTELLIGENCE PRO") else f"فشل الإرسال: {t.last_error}"


def mt5():
    from btcpro.mt5_bridge import MT5Bridge
    b = MT5Bridge(symbol=load_account().symbol); b.connect(attach=True, require_readonly=False)
    try:
        name, why = b.pick_symbol(b.discover_btc(), preferred=b.symbol)
        if name:
            b.symbol = name; b.m.symbol_select(name, True)
        clk = b.calibrate_clock(); s = b.spec()
        ro = {True: "نعم (مستثمر)", False: "لا: الجلسة تسمح بالتداول، سجّل الدخول بكلمة مرور المستثمر", None: "غير معروف"}[b.readonly_session]
        return (f"الحساب {s['login_masked']} | قراءة فقط: {ro} | الرمز {s['symbol']} ({why}) | أقل لوت {s['min_lot']:g} | "
                f"عمر آخر تيك {clk.get('tick_age_s')} ث | فرق توقيت الخادم {clk.get('offset_hours')} س "
                f"({'مقيس' if clk.get('verified') else 'غير مؤكد'})")
    finally:
        try:
            b.m.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    check("Binance public (data-api.binance.vision)", binance)
    check("Telegram", telegram)
    check("MT5 read-only", mt5)
