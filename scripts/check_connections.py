"""فحص الاتصالات على جهازك: Binance العام، Telegram، MT5 (قراءة فقط).

    python scripts/check_connections.py                  # الرصيد مخفي
    python scripts/check_connections.py --show-balance   # يُظهر الرصيد والملكية على جهازك فقط

ما يطبعه: حالة كل اتصال، سعر Binance العام (ليس سعر Exness)، ورقم حساب MT5 مخفيًا إلا آخر رقمين، والرمز وأقل لوت.
ما لا يطبعه أبدًا: رمز البوت، كلمات المرور، رقم الحساب كاملًا، اسم صاحب الحساب.
الرصيد والملكية: مخفيان افتراضيًا (تُطبع كلمة "مخفي"). يظهران فقط مع ‎--show-balance‎.
لا تلصق ناتجًا فيه الرصيد في مكان عام أو في محادثة.
إن كان Telegram مربوطًا فالفحص يرسل رسالة اختبار واحدة إلى محادثتك. لا يُرسل أي أمر تداول إطلاقًا.
للتحقق الكامل من مواصفات حساب Exness استعمل: python scripts/exness_verify.py"""
import argparse, sys, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from btcpro.config import load_account, load_env  # noqa: E402

HIDDEN = "مخفي"
HOW_TO_SHOW = "الرصيد مخفي. لإظهاره على جهازك فقط: python scripts/check_connections.py --show-balance"


def money(value, currency, show: bool) -> str:
    """القيمة النقدية تُطبع فقط إذا طلبها المستخدم صراحة. الافتراضي كلمة "مخفي" بلا أي رقم."""
    if not show:
        return HIDDEN
    if value is None:
        return "غير متاح"
    return f"{float(value):,.2f} {currency or ''}".strip()


def check(name, fn, out=print) -> bool:
    try:
        out(f"[OK]   {name}: {fn()}")
        return True
    except Exception as e:
        out(f"[FAIL] {name}: {type(e).__name__}: {str(e)[:150]}")
        return False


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


def mt5(show_balance: bool = False, mt5_module=None, sleep=time.sleep, clock=None):
    """قراءة فقط. الرصيد والملكية لا يدخلان النص إلا مع show_balance=True."""
    from btcpro.mt5_bridge import MT5Bridge
    kw = {"clock": clock} if clock is not None else {}
    b = MT5Bridge(mt5_module, symbol=load_account().symbol, **kw); b.connect(attach=True, require_readonly=False)
    try:
        name, why = b.pick_symbol(b.discover_btc(), preferred=b.symbol)
        if name:
            b.symbol = name; b.m.symbol_select(name, True)
        clk = b.calibrate_clock(sleep=sleep); s = b.spec(); a = b.account_summary()
        ro = {True: "نعم (مستثمر)", False: "لا: الجلسة تسمح بالتداول، سجّل الدخول بكلمة مرور المستثمر", None: "غير معروف"}[b.readonly_session]
        cur = a.get("currency")
        return (f"الحساب {s['login_masked']} | قراءة فقط: {ro} | الرمز {s['symbol']} ({why}) | أقل لوت {s['min_lot']:g} | "
                f"الرصيد {money(a.get('balance'), cur, show_balance)} | الملكية {money(a.get('equity'), cur, show_balance)} | "
                f"عمر آخر تيك {clk.get('tick_age_s')} ث | فرق توقيت الخادم {clk.get('offset_hours')} س "
                f"({'مقيس' if clk.get('verified') else 'غير مؤكد'})")
    finally:
        try:
            b.m.shutdown()
        except Exception:
            pass


def main(argv=None, out=print, checks=None) -> int:
    ap = argparse.ArgumentParser(description="فحص الاتصالات (قراءة فقط). الرصيد مخفي افتراضيًا.")
    ap.add_argument("--show-balance", action="store_true",
                    help="أظهر الرصيد والملكية في الناتج على هذا الجهاز. لا تلصق الناتج في مكان عام.")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    load_env()
    for name, fn in (checks or (("Binance public (data-api.binance.vision)", binance), ("Telegram", telegram),
                                ("MT5 read-only", lambda: mt5(a.show_balance)))):
        check(name, fn, out)
    out("تنبيه: الرصيد ظاهر في السطور أعلاه. لا تلصق هذا الناتج في مكان عام." if a.show_balance else HOW_TO_SHOW)
    return 0


if __name__ == "__main__":
    sys.exit(main())
