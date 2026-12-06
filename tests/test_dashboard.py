from pathlib import Path
import json, sys
sys.path.insert(0, "dashboard")
import build

def test_dashboard_builds_rtl_arabic(tmp_path):
    sp = tmp_path / "s.json"; sp.write_text(json.dumps({"updated": "2026-12-05T12:00:00+00:00", "price": 43500, "source": "t", "stale": False,
        "decision": {"decision": "WAIT", "vetoes": ["اختبار"]}, "recs": [], "stats": {}, "log": [], "events": [], "connections": {}, "agents": {}, "closes": [1, 2, 3]}))
    out = build.build(sp, tmp_path / "i.html"); h = out.read_text(encoding="utf-8")
    assert 'dir="rtl"' in h and "BTC INTELLIGENCE PRO" in h and "43500" in h and "viewport" in h


# ====================================================================== مفاتيح الحالة الجديدة، التهريب، ولا موارد خارجية
import re, shutil, subprocess
from datetime import timedelta
import pandas as pd
import pytest
from btcpro.config import Account
from btcpro.data_sources import SyntheticProvider
from btcpro.ledger import Ledger
from btcpro.monitor import Monitor
from btcpro.paper import PaperAccount
from btcpro.telegram_bot import Telegram

NODE = shutil.which("node") or ("/opt/node22/bin/node" if Path("/opt/node22/bin/node").exists() else None)
EVIL = '</script><script>alert(1)</script><img src=x onerror=alert(2)> <!-- "q" \' & \u2028'
# يشغّل سكربت الصفحة نفسه في Node فوق DOM وهمي صغير، ويعيد ما كُتب في عناصر الصفحة (بلا متصفح ولا شبكة).
HARNESS = r"""
const fs = require('fs'); const html = fs.readFileSync(process.argv[2], 'utf8');
const m = html.match(/<script>([\s\S]*)<\/script>/); const els = {}; const attrs = {};
const el = id => ({ innerHTML: '', textContent: '', style: {}, offsetWidth: 0, setAttribute(k, v) { attrs[id + '.' + k] = v; },
  addEventListener() {}, querySelector(q) { return (els[id + ' ' + q] = els[id + ' ' + q] || el(id + ' ' + q)); },
  getBoundingClientRect() { return { width: 0, left: 0, height: 0 }; } });
global.document = { getElementById: id => (els[id] = els[id] || el(id)) };
const S = new Function(m[1] + '\n;return S;')();
const out = {}; for (const k of Object.keys(els)) out[k] = els[k].innerHTML;
process.stdout.write(JSON.stringify({ els: out, attrs, state: S }));
"""


def synthetic_state(tmp, acct=None, end="2026-08-20 18:45"):
    """حالة حقيقية من المراقب على بيانات اصطناعية (لا إعداد المستخدم ولا شبكة)."""
    prov = SyntheticProvider(days=110, seed=7); acct = acct or Account(min_lot=1.0, lot_step=1.0)
    ts = lambda s: pd.Timestamp(s, tz="UTC").to_pydatetime()
    led = Ledger(":memory:"); tg = Telegram(token="", chat_id="", outbox=tmp / "o.jsonl")
    mon = Monitor(prov, acct, led, tg, state_path=tmp / "state.json", paper=PaperAccount(led, acct, now=ts("2026-08-20 17:00")))
    t = ts("2026-08-20 17:30")
    while t <= ts(end): mon.step(t); t += timedelta(minutes=15)
    return json.loads((tmp / "state.json").read_text(encoding="utf-8"))


def render_in_node(tmp, state):
    if NODE is None: pytest.skip("node غير متاح: اختبار تشغيل سكربت الصفحة يُتخطى")
    page = tmp / "page.html"; page.write_text(build.render(state), encoding="utf-8")
    (tmp / "harness.js").write_text(HARNESS, encoding="utf-8")
    r = subprocess.run([NODE, str(tmp / "harness.js"), str(page)], capture_output=True, text=True, timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


def test_page_is_one_self_contained_rtl_file_without_external_resources(tmp_path):
    st = synthetic_state(tmp_path); h = build.render(st)
    shell = build.HTML.replace("__STATE__", "{}")                       # القالب بلا بيانات الحالة
    assert '<html lang="ar" dir="rtl">' in shell and 'name="viewport" content="width=device-width,initial-scale=1"' in shell
    for bad in ("http://", "https://", "//cdn", "<link", "@import", "url(", " src=", "<iframe", "<img", "fetch(", "XMLHttpRequest", "eval("):
        assert bad not in shell, bad
    assert shell.count("<script>") == 1 == shell.count("</script>") and h.count("</script>") == 1
    assert "@media (max-width:640px)" in shell and "prefers-color-scheme:light" in shell and "overflow-x:auto" in shell
    out = build.build(tmp_path / "state.json", tmp_path / "d.html"); assert out.read_text(encoding="utf-8") == h


def test_embedded_state_cannot_close_the_script_or_open_a_comment():
    st = {"source": EVIL, "decision": {"decision": "WAIT", "vetoes": [EVIL]}, "log": [{"ts": "x", "kind": EVIL, "msg": EVIL}]}
    h = build.render(st); body = h.split("const S=", 1)[1]
    assert h.count("</script>") == 1 and "<!--" not in h and "\u2028" not in h and "<\\/script>" in body and "<\\!--" in body
    assert build.embed({"a": "</ScRiPt>"}) == '{"a": "<\\/ScRiPt>"}' and build.embed({"ع": "عربي"}) == '{"ع": "عربي"}'


def test_rendered_page_shows_mode_notice_gate_outcomes_codes_rejections_and_fingerprint(tmp_path):
    st = synthetic_state(tmp_path); r = render_in_node(tmp_path, st); main, pills, ban = r["els"]["m"], r["els"]["pills"], r["els"]["ban"]
    assert r["state"] == st                                             # الحالة تصل السكربت كما هي
    assert "الوضع: ورقي" in pills and "تجريبية — غير مثبتة" in pills and "بيانات اصطناعية" in pills and "لا تنفيذ" in pills
    assert "ليست أسعار Exness" in ban and "بيانات اصطناعية" in ban and "محاكاة" in ban
    assert "بوابة السعر" in main and "غير مفعّلة" in main and "تجريبية — غير مثبتة" in main and "mtf_confluence_v1" in main
    assert "نتائج دورات القرار (كل السجل)" in main and "انتظار (لا إعداد)" in main and "<code class=\"m\">REJECTED</code>" in main
    for code, n in st["veto_codes"].items():                            # كل رمز بوصفه العربي وعدده
        assert f'<code class="m">{code}</code>' in main and st["veto_labels"][code] in main and f">{n}</bdi>" in main
    assert "الفرص المرفوضة (آخر 2)" in main and main.count('<code class="chip">RISK_MIN_LOT</code>') >= 2
    assert "الحد الأدنى للوت" in main and "اللوت الذي تسمح به المخاطرة" in main and "خسارة أقل لوت عند الوقف" in main
    assert "ليست توصيات" in main and "بيع SELL" in main
    anchor = st["ledger"]["anchor"]
    assert "سلامة السجل (بصمة الرأس)" in main and main.count(anchor) == 2 and f'--verify-ledger --anchor "{anchor}"' in main
    assert "الرصيد الورقي (افتراضي، مستقل عن حسابك)" in main and ">1,000.00$</bdi>" in main and "ليس دليل ربحية" in main
    assert "رسائل Telegram وصلت (محاكاة)" in main and "dry-run" in main and "عينة صغيرة" in main
    assert r["attrs"]["ch #pl.points"].count(",") == len(st["closes"]) and "اصطناعي" in main    # خط الإغلاق مرسوم من الحالة
    upd = r["els"]["upd"]; assert "2026-08-20 22:45" in upd and "الإمارات" in upd and "synthetic" in upd


def test_rendered_page_warnings_price_gate_states_and_issued_recommendation(tmp_path):
    st = synthetic_state(tmp_path, Account(), end="2026-08-20 18:00")   # توصية بيع صادرة عند 18:00
    assert st["decision"]["decision"] == "SELL"
    r = render_in_node(tmp_path, st); main = r["els"]["m"]
    assert "التوصية الحالية (افتراضية)" in main and "وقف الخسارة" in main and "جودة الإشارة ليست احتمال نجاح" in main
    assert "صدرت توصية" in main and "بانتظار الدخول" in main and "لا فرص مرفوضة في السجل" in main
    assert "البيانات متوقفة" not in r["els"]["ban"] and "Telegram لا يستلم" not in r["els"]["ban"]
    bad = json.loads(json.dumps(st))
    bad.update(stale=True, alerts_on=False, mode="account", source="exness-mt5", price_notice="",
               price_gate={"ok": False, "reasons": ["تيك Exness قديم: عمره 95 ثانية"], "diff_bps": 31.0, "tick_age_s": 95})
    bad["risk"].update(halted=True, reason="بلغت الخسارة اليومية حدها"); bad["telegram"].update(failed=3, delivery_down=True, dry=False)
    bad["strategy"]["maturity"] = "معتمدة"
    r2 = render_in_node(tmp_path, bad); ban, main2, pills = r2["els"]["ban"], r2["els"]["m"], r2["els"]["pills"]
    for text in ("البيانات متوقفة", "التوصيات متوقفة بقاعدة المخاطر", "بلغت الخسارة اليومية حدها", "Telegram لا يستلم", "التنبيهات موقوفة"):
        assert text in ban, text
    assert "ليست أسعار Exness" not in ban and "اصطناعية" not in ban and "اصطناعية" not in pills
    assert "تحجب التوصيات" in main2 and "تيك Exness قديم: عمره 95 ثانية" in main2 and "رسائل لم تصل" in main2 and ">3</bdi>" in main2
    assert "الوضع: رصيد الإعداد" in pills and "استراتيجية معتمدة" in pills and "لم تثبت ربحيتها" not in main2
    good = json.loads(json.dumps(bad)); good["price_gate"] = {"ok": True, "reasons": [], "diff_bps": 1.2, "tick_age_s": 2}
    assert "✓ سليمة" in render_in_node(tmp_path, good)["els"]["m"]


def test_text_from_state_is_escaped_everywhere_and_old_minimal_state_still_renders(tmp_path):
    st = synthetic_state(tmp_path)
    st["decision"]["vetoes"] = [EVIL]; st["decision"]["veto_codes"] = [EVIL]; st["source"] = EVIL; st["price_notice"] = EVIL
    st["rejected"][0]["reasons"] = [EVIL]; st["rejected"][0]["codes"] = [EVIL]; st["rejected"][0]["outcome"] = EVIL
    st["log"] = [{"ts": "2026-08-20T18:00:00+00:00", "kind": EVIL, "msg": EVIL}]; st["connections"] = {EVIL: EVIL}
    st["events"] = [{"title": EVIL, "time": EVIL}]; st["agents"] = {EVIL: EVIL}; st["strategy"] = {"id": EVIL, "maturity": EVIL}
    st["veto_codes"] = {EVIL: 3}; st["veto_labels"] = {EVIL: EVIL}; st["ledger"]["anchor"] = EVIL; st["risk"]["reason"] = EVIL
    st["recs"] = [{"ts": EVIL, "side": EVIL, "status": EVIL, "entry_lo": EVIL, "entry_hi": 1, "sl": 1, "tp1": 1, "lot": EVIL, "pnl": EVIL, "r_mult": None}]
    r = render_in_node(tmp_path, st)
    for name, got in r["els"].items():
        assert "<img" not in got and "<script" not in got and "onerror=alert(2)>" not in got, name
    assert "&lt;img src=x onerror=alert(2)&gt;" in r["els"]["m"] and "&lt;/script&gt;" in r["els"]["ban"]
    old = {"updated": "2026-12-05T12:00:00+00:00", "price": 43500, "source": "t", "stale": False,
           "decision": {"decision": "WAIT", "vetoes": ["اختبار"]}, "recs": [], "stats": {}, "log": [], "events": [], "connections": {}, "agents": {}, "closes": [1, 2, 3]}
    r = render_in_node(tmp_path, old); main = r["els"]["m"]
    assert "43,500.00" in main and "اختبار" in main and "لا فرص مرفوضة في السجل" in main and "لا دورات قرار بعد" in main
    assert "سلامة السجل" not in main and r["els"]["ban"] == "" and "لا تنفيذ" in r["els"]["pills"]
    assert render_in_node(tmp_path, {})["els"]["m"]                     # حالة فارغة لا تكسر الصفحة
