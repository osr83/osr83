"""محاكاة كاملة للنظام على بيانات اصطناعية: ليست دليل ربحية، بل دليل أن الأنابيب والقواعد تعمل."""
import sys, json
from datetime import timedelta
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from btcpro.config import load_account
from btcpro.data_sources import SyntheticProvider
from btcpro.ledger import Ledger
from btcpro.monitor import Monitor
from btcpro.telegram_bot import Telegram

def run(days=40, balance=None, min_lot=None, risk=None, seed=7, quiet=False, state="data/sim_state.json"):
    acct = load_account()
    kw = {k: v for k, v in dict(balance=balance, min_lot=min_lot, lot_step=min_lot).items() if v is not None}
    acct = acct.with_(**kw)
    prov = SyntheticProvider(days=days + 70, seed=seed)
    start = prov.base.index[70 * 288]
    led = Ledger(":memory:")
    tg = Telegram(token="", chat_id="", outbox=Path("data/sim_outbox.jsonl"))
    mon = Monitor(prov, acct, led, tg, state_path=Path(state), risk_pct=risk)
    t = start; end = prov.base.index[-1]
    while t < end:
        mon.step(t.to_pydatetime()); t += timedelta(minutes=15)
    s = led.stats(); s.update(analyses=mon.analyses, messages=mon.sent, equity=mon.guard.equity, top_vetoes=mon.veto_counts.most_common(5))
    if not quiet: print(json.dumps(s, ensure_ascii=False, indent=1, default=str))
    return s, mon

if __name__ == "__main__":
    Path("data/sim_outbox.jsonl").unlink(missing_ok=True)
    print("== الحساب من config (محلي) / مخاطرة 1% =="); run()
    print("== حساب افتراضي أكبر 5000$ للمقارنة فقط =="); run(balance=5000)
