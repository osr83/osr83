import json
from datetime import timedelta
from pathlib import Path
import pandas as pd
from btcpro.config import Account
from btcpro.data_sources import SyntheticProvider
from btcpro.ledger import Ledger
from btcpro.monitor import Monitor, Assistant
from btcpro.telegram_bot import Telegram, handle

class Flaky(SyntheticProvider):
    down = False
    def frames(self, now):
        if self.down: raise ConnectionError("proxy 403")
        return super().frames(now)

def mk(tmp, prov, acct=None, **kw):
    tg = Telegram(token="", chat_id="", outbox=tmp / "o.jsonl")
    return Monitor(prov, acct or Account(balance=5000), Ledger(), tg, state_path=tmp / "s.json", **kw), tg

def test_disconnect_and_recovery_alerts_once(tmp_path):
    p = Flaky(days=100, seed=7); m, tg = mk(tmp_path, p); t = p.base.index[85 * 288].to_pydatetime()
    m.step(t); p.down = True
    for i in range(1, 4): m.step(t + timedelta(minutes=15 * i))
    p.down = False; m.step(t + timedelta(minutes=60))
    texts = [json.loads(l)["text"] for l in (tmp_path / "o.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum("توقف الاتصال" in x for x in texts) == 1 and sum("عاد الاتصال" in x for x in texts) == 1

def test_alerts_pause_suppresses_telegram_but_state_exports(tmp_path):
    p = SyntheticProvider(days=140, seed=7); m, tg = mk(tmp_path, p); m.alerts_on = False
    t = p.base.index[85 * 288]
    for i in range(0, 96 * 20, 1): m.step((t + timedelta(minutes=15 * i)).to_pydatetime())
    assert m.sent == 0 and not (tmp_path / "o.jsonl").exists()
    st = json.loads((tmp_path / "s.json").read_text(encoding="utf-8")); assert "stats" in st and "connections" in st and st["price"] > 0

def test_ai_hook_only_on_recommendations_not_every_step(tmp_path):
    calls = []
    p = SyntheticProvider(days=140, seed=7); m, tg = mk(tmp_path, p, ai_hook=lambda r, t: calls.append(r.id) or "ok")
    t = p.base.index[80 * 288]
    for i in range(0, 96 * 25): m.step((t + timedelta(minutes=15 * i)).to_pydatetime())
    assert m.analyses > 1000 and len(calls) == m.ai_calls and len(calls) < m.analyses / 20

def test_assistant_answers_from_current_state(tmp_path):
    p = SyntheticProvider(days=100, seed=7); m, tg = mk(tmp_path, p); t = p.base.index[85 * 288].to_pydatetime()
    a = Assistant(m, lambda: t)
    assert "WAIT" in handle("هل توجد فرصة دخول؟", a) or "BUY" in handle("هل توجد فرصة دخول؟", a) or "SELL" in handle("هل توجد فرصة دخول؟", a)
    assert "أوقفت" in handle("أوقف التنبيهات", a) and not m.alerts_on
    assert "استأنفت" in handle("استأنف المراقبة", a) and m.alerts_on
    assert "نتائج" in handle("نتائج اليوم", a)
