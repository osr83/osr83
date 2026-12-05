"""يبني dashboard/index.html (ملف واحد مستقل، عربي RTL، متجاوب مع الآيفون) من data/state.json."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

HTML = r"""<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BTC INTELLIGENCE PRO</title><style>
:root{--bg:#0f1720;--card:#17212c;--fg:#e6edf3;--mut:#8b9bab;--g:#26a69a;--r:#ef5350;--y:#f0b429}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 -apple-system,Segoe UI,Tahoma,sans-serif}
header{padding:14px 16px;border-bottom:1px solid #223}h1{margin:0;font-size:18px}.sub{color:var(--mut);font-size:12px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;padding:12px}
.c{background:var(--card);border-radius:12px;padding:14px}.c h2{margin:0 0 8px;font-size:14px;color:var(--mut);font-weight:600}
.big{font-size:30px;font-weight:700}.g{color:var(--g)}.r{color:var(--r)}.y{color:var(--y)}.m{color:var(--mut)}
table{width:100%;border-collapse:collapse;font-size:12.5px}td,th{padding:5px 4px;border-bottom:1px solid #223;text-align:right}
.k{display:flex;justify-content:space-between;padding:3px 0;border-bottom:1px dashed #223}.pill{display:inline-block;margin-top:4px;padding:2px 8px;border-radius:99px;font-size:12px;background:#223;font-weight:400}
.full{grid-column:1/-1}svg{width:100%;height:130px}.warn{background:#3a2a10;color:#f0b429;padding:8px 12px;font-size:13px}
</style></head><body><header><h1>BTC INTELLIGENCE PRO</h1><span class="pill">تحليل وتوصيات فقط — لا تنفيذ</span><div class="sub" id="upd"></div></header>
<div id="warn"></div><main id="m"></main><script>
const S=__STATE__;const f=(x,d=2)=>x==null?'—':Number(x).toLocaleString('en',{minimumFractionDigits:d,maximumFractionDigits:d});
const uae=t=>new Date(t).toLocaleString('ar-AE',{timeZone:'Asia/Dubai',hour12:false});
const D=S.decision||{};const st=S.stats||{};const dec=D.decision||'—';
const dc=dec=='BUY'?'g':dec=='SELL'?'r':'y';
document.getElementById('upd').textContent='آخر تحديث: '+uae(S.updated)+' | المصدر: '+S.source;
if(S.source=='synthetic')document.getElementById('warn').innerHTML='<div class="warn">بيانات اصطناعية للمحاكاة: الأرقام هنا ليست أداءً حقيقيًا ولا أسعارًا حقيقية</div>';
if(S.stale)document.getElementById('warn').innerHTML='<div class="warn">⚠️ الاتصال بالبيانات متوقف — لا توصيات قابلة للتنفيذ</div>';
const spark=(a)=>{if(!a||a.length<2)return'';const lo=Math.min(...a),hi=Math.max(...a),W=300,H=120;
const p=a.map((v,i)=>(i/(a.length-1)*W).toFixed(1)+','+(H-(v-lo)/(hi-lo||1)*H).toFixed(1)).join(' ');
return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><polyline fill="none" stroke="#26a69a" stroke-width="1.6" points="${p}"/></svg>`};
const kv=o=>Object.entries(o).map(([k,v])=>`<div class="k"><span>${k}</span><span>${v}</span></div>`).join('');
const cards=[];
cards.push(`<div class="c"><h2>السعر المباشر</h2><div class="big">${f(S.price)}</div><div class="m">${S.source}</div></div>`);
cards.push(`<div class="c"><h2>القرار الحالي</h2><div class="big ${dc}">${dec}</div><div class="m">${(D.vetoes&&D.vetoes.length?D.vetoes:D.reasons||[]).map(x=>'• '+x).join('<br>')}</div></div>`);
cards.push(`<div class="c full"><h2>الشارت (15 دقيقة، آخر 24 ساعة)</h2>${spark(S.closes)}</div>`);
if(dec=='BUY'||dec=='SELL')cards.push(`<div class="c"><h2>التوصية الحالية</h2>${kv({'الدخول':f(D.entry_lo)+' – '+f(D.entry_hi),'الوقف':f(D.sl),'TP1':f((D.tps||[])[0]),'TP2':f((D.tps||[])[1]),'TP3':f((D.tps||[])[2]),'اللوت':f(D.lot),'الخسارة المحتملة':'-'+f(D.loss_usd)+'$','الجودة':D.quality})}</div>`);
cards.push(`<div class="c"><h2>الأداء (افتراضي)</h2>${kv({'صفقات مغلقة':st.closed,'نسبة النجاح':st.win_rate==null?'—':(st.win_rate*100).toFixed(0)+'%','صافي الربح/الخسارة':f(st.net_pnl)+'$','Profit Factor':f(st.profit_factor),'التوقع/صفقة':f(st.expectancy)+'$','أقصى تراجع':f(st.max_drawdown)+'$','الرصيد الافتراضي':f(S.equity)+'$','مفتوحة':st.open})}</div>`);
cards.push(`<div class="c"><h2>الاتصالات</h2>${kv(S.connections||{})}</div>`);
cards.push(`<div class="c"><h2>حالة الوكلاء</h2>${kv(S.agents||{})}</div>`);
cards.push(`<div class="c"><h2>أحداث اقتصادية قادمة</h2>${(S.events||[]).map(e=>`<div class="k"><span>${e.title}</span><span>${uae(e.time)}</span></div>`).join('')||'<span class="m">لا أحداث مسجلة</span>'}</div>`);
cards.push(`<div class="c full"><h2>سجل التوصيات</h2><table><tr><th>الوقت</th><th>الاتجاه</th><th>الحالة</th><th>الدخول</th><th>الوقف</th><th>TP1</th><th>لوت</th><th>P/L$</th><th>R</th></tr>${(S.recs||[]).map(r=>`<tr><td>${uae(r.ts)}</td><td class="${r.side=='BUY'?'g':'r'}">${r.side}</td><td>${r.status}</td><td>${f(r.entry_lo,0)}</td><td>${f(r.sl,0)}</td><td>${f(r.tp1,0)}</td><td>${r.lot}</td><td>${r.pnl==null?'—':f(r.pnl)}</td><td>${r.r_mult==null?'—':f(r.r_mult)}</td></tr>`).join('')}</table></div>`);
cards.push(`<div class="c full"><h2>سجل القرارات والأحداث</h2>${(S.log||[]).slice().reverse().map(l=>`<div class="k"><span>${uae(l.ts)} — ${l.kind}</span><span>${l.msg}</span></div>`).join('')}</div>`);
document.getElementById('m').innerHTML=cards.join('');
</script></body></html>"""


def build(state_path=None, out=None):
    sp = Path(state_path or ROOT / "data" / "state.json")
    state = json.loads(sp.read_text(encoding="utf-8"))
    out = Path(out or ROOT / "dashboard" / "index.html")
    out.write_text(HTML.replace("__STATE__", json.dumps(state, ensure_ascii=False)), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build(*sys.argv[1:3]))
