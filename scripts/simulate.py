"""محاكاة كاملة للنظام على بيانات اصطناعية: ليست دليل ربحية، بل دليل أن الأنابيب والقواعد تعمل.

    python scripts/simulate.py                  # سيناريوهان (40 يومًا اصطناعيًا): رصيد ورقي 1000$ ثم حساب صغير 100$
    python scripts/simulate.py --days 8         # أفق قصير للتجربة
    python scripts/simulate.py --balance 250 --min-lot 0.01 --seed 3 --json

- الرصيد افتراضي دائمًا (ورقي): رصيد حسابك في config/account.json لا يُستعمل ولا يُطبع. من الإعداد تؤخذ مواصفات
  العقد فقط (أقل لوت، خطوة اللوت، السبريد، حجم العقد)؛ و‎--defaults‎ يتجاهل الإعداد كله ويستعمل القيم المثالية في الكود.
- المخرجات: عدد دورات القرار لكل نتيجة (ISSUED / WAIT / REJECTED …) ولكل رمز فيتو، ثم الإحصاءات الافتراضية.
- المسار نفسه الذي يسلكه التشغيل الحي: محرك ← مراقب ← حساب ورقي ← سجل قرارات بسلسلة بصمات (في الذاكرة هنا).
- الرسائل في data/sim_outbox.jsonl والحالة في data/sim_state.json (مستثنيان من git). ‎--data-dir‎ يضعهما في مجلد آخر.
"""
import argparse, json, sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from btcpro.config import Account, load_account, risk_pct_error  # noqa: E402
from btcpro.data_sources import SyntheticProvider  # noqa: E402
from btcpro.ledger import Ledger  # noqa: E402
from btcpro.monitor import Monitor  # noqa: E402
from btcpro.paper import PaperAccount  # noqa: E402
from btcpro.recommendation import VETO_AR  # noqa: E402
from btcpro.telegram_bot import Telegram  # noqa: E402

WARMUP_DAYS = 70                                   # شموع تمهيد قبل أول قرار (لا تُحسب في الأفق)


def run(days=40, balance=1000.0, min_lot=None, risk=None, seed=7, quiet=False, state=ROOT / "data" / "sim_state.json",
        outbox=ROOT / "data" / "sim_outbox.jsonl", use_config=True, events=None, step_min=15):
    """يعيد (ملخص، المراقب). balance رصيد ورقي افتراضي؛ رصيد الإعداد الحقيقي لا يدخل الحساب ولا المخرجات."""
    base = load_account() if use_config else Account()
    kw = {k: v for k, v in dict(min_lot=min_lot, lot_step=min_lot).items() if v is not None}
    acct = base.with_(balance=float(balance), paper_balance=float(balance), **kw)
    prov = SyntheticProvider(days=days + WARMUP_DAYS, seed=seed)
    start = prov.base.index[WARMUP_DAYS * 288]
    led = Ledger(":memory:")
    tg = Telegram(token="", chat_id="", outbox=Path(outbox))
    paper = PaperAccount(led, acct, mode="paper", balance=float(balance), now=start.to_pydatetime())
    mon = Monitor(prov, acct, led, tg, state_path=Path(state), risk_pct=risk, paper=paper, events=events)
    t = start; end = prov.base.index[-1]
    while t < end:
        mon.step(t.to_pydatetime()); t += timedelta(minutes=step_min)
    v = led.verify_chain()
    s = led.stats()
    s.update(days=days, seed=seed, start_balance=float(balance), min_lot=acct.min_lot, equity=mon.guard.equity,
             analyses=mon.analyses, outcomes=dict(mon.outcomes), veto_codes=dict(mon.veto_counts.most_common()),
             messages=mon.sent, send_failed=mon.send_failed, ledger_ok=v["ok"], decision_rows=v["decisions"]["rows"])
    if not quiet:
        report(s)
    return s, mon


def report(s: dict, out=print) -> None:
    out(f"الأفق: {s['days']} يومًا اصطناعيًا (بذرة {s['seed']}) | رصيد ورقي {s['start_balance']:,.2f}$ | أقل لوت {s['min_lot']:g}")
    out(f"دورات القرار: {s['analyses']} | صفوف سجل القرارات: {s['decision_rows']} | سلامة السجل: {'سليم' if s['ledger_ok'] else 'خلل'}")
    out("النتائج (عدد الدورات): " + (" | ".join(f"{k} {v}" for k, v in sorted(s["outcomes"].items(), key=lambda kv: -kv[1])) or "—"))
    out("رموز الفيتو (عدد الدورات التي ظهر فيها كل رمز):")
    for code, n in s["veto_codes"].items():
        out(f"  {code:<18} {n:>6}   {VETO_AR.get(code, '')}")
    if not s["veto_codes"]:
        out("  —")
    wr = "—" if s["win_rate"] is None else f"{s['win_rate']:.0%}"
    out(f"توصيات مسجَّلة: {s['total']} | مغلقة: {s['closed']} | نسبة الربح: {wr} | صافي: {s['net_pnl']:+,.2f}$ | "
        f"الرصيد الورقي الآن: {s['equity']:,.2f}$ | مفتوحة: {s['open']}")
    out(f"رسائل (محاكاة، في outbox): {s['messages']} | لم تصل: {s['send_failed']}")
    out("تذكير: بيانات اصطناعية. هذه الأرقام لا تدل على ربحية أي استراتيجية.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="محاكاة على بيانات اصطناعية (ليست دليل ربحية)")
    ap.add_argument("--days", type=int, default=40, help="أيام المحاكاة بعد التمهيد (الافتراضي 40)")
    ap.add_argument("--balance", type=float, default=None, help="رصيد ورقي واحد بدل السيناريوهين الافتراضيين (1000 ثم 100)")
    ap.add_argument("--min-lot", type=float, default=None, help="أقل لوت (وخطوة اللوت) بدل قيمة الإعداد")
    ap.add_argument("--risk", type=float, default=None,
                    help="نسبة المخاطرة للصفقة كسرًا: 0.005 تعني 0.5%% و0.01 تعني 1%% (الحد الأعلى). الافتراضي من الإعداد (1%%)")
    ap.add_argument("--seed", type=int, default=7, help="بذرة البيانات الاصطناعية")
    ap.add_argument("--defaults", action="store_true", help="تجاهل config/account.json واستعمل القيم المثالية المعلنة في الكود")
    ap.add_argument("--json", action="store_true", help="اطبع الملخص بصيغة JSON أيضًا")
    ap.add_argument("--data-dir", default=None, help="مجلد بديل لملفي sim_state.json وsim_outbox.jsonl (الافتراضي data/)")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if a.days < 1:
        ap.error("--days يجب ألا يقل عن 1")
    if a.risk is not None and risk_pct_error(a.risk):            # القاعدة الثابتة: حتى 1% للصفقة. "--risk 1" كانت تعني 100%
        ap.error("--risk: " + risk_pct_error(a.risk))
    home = Path(a.data_dir) if a.data_dir else ROOT / "data"
    home.mkdir(parents=True, exist_ok=True)
    state, outbox = home / "sim_state.json", home / "sim_outbox.jsonl"
    outbox.unlink(missing_ok=True)
    scenarios = [(a.balance, f"رصيد ورقي {a.balance:,.2f}$")] if a.balance is not None else [
        (1000.0, "رصيد ورقي 1000$ (الافتراضي في التشغيل الحي)"),
        (100.0, "حساب صغير افتراضي 100$: يُظهر رفض «أقل لوت يتجاوز المخاطرة»")]
    for bal, title in scenarios:
        print(f"== {title} ==")
        s, _ = run(days=a.days, balance=bal, min_lot=a.min_lot, risk=a.risk, seed=a.seed, use_config=not a.defaults,
                   state=state, outbox=outbox)
        if a.json:
            print(json.dumps(s, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
