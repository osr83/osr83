from pathlib import Path
import json, sys
sys.path.insert(0, "dashboard")
import build

def test_dashboard_builds_rtl_arabic(tmp_path):
    sp = tmp_path / "s.json"; sp.write_text(json.dumps({"updated": "2026-12-05T12:00:00+00:00", "price": 43500, "source": "t", "stale": False,
        "decision": {"decision": "WAIT", "vetoes": ["اختبار"]}, "recs": [], "stats": {}, "log": [], "events": [], "connections": {}, "agents": {}, "closes": [1, 2, 3]}))
    out = build.build(sp, tmp_path / "i.html"); h = out.read_text(encoding="utf-8")
    assert 'dir="rtl"' in h and "BTC INTELLIGENCE PRO" in h and "43500" in h and "viewport" in h
