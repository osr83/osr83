"""يبني dashboard/index.html من data/state.json: ملف HTML واحد مستقل، عربي RTL، متجاوب مع الآيفون.

- لا موارد خارجية إطلاقًا: لا خطوط ولا سكربتات ولا صور من الشبكة. يُفتح من القرص مباشرة.
- كل نص قادم من الحالة يُهرَّب قبل إدراجه (esc)، وJSON المضمَّن لا يستطيع إغلاق وسم السكربت.
- يعرض مفاتيح الحالة التي يكتبها btcpro.monitor.Monitor.export: الوضع (ورقي)، تنبيه مصدر السعر (ليست أسعار Exness)،
  حالة بوابة السعر، أعداد نتائج دورات القرار، رموز الفيتو، الفرص المرفوضة بأسبابها، بصمة سلامة السجل،
  ووسم نضج الاستراتيجية "تجريبية — غير مثبتة".
- الألوان: حالة (سليم/تنبيه/خطر) تظهر دائمًا مع رمز ونص، لا باللون وحده. النص بلون النص لا بلون الحالة.
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent

HTML = r"""<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BTC INTELLIGENCE PRO</title><style>
:root{color-scheme:dark;--bg:#101010;--card:#191919;--line:#2e2e2e;--fg:#efefef;--mut:#9c9c9c;--chip:#272727;
--accent:#338ced;--good:#0aac23;--warn:#fbb315;--serious:#f18a59;--crit:#dc3c3d}
@media (prefers-color-scheme:light){:root{color-scheme:light;--bg:#f3f3f3;--card:#ffffff;--line:#e2e2e2;--fg:#191919;--mut:#666666;--chip:#eeeeee;--accent:#257de0}}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"Segoe UI",Tahoma,"Noto Sans Arabic","DejaVu Sans",sans-serif}
header{padding:14px 16px 10px;border-bottom:1px solid var(--line)}h1{margin:0 0 6px;font-size:18px;letter-spacing:.2px}
.sub{color:var(--mut);font-size:12.5px;margin-top:6px}
.pills{display:flex;flex-wrap:wrap;gap:6px}
.pill{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:99px;font-size:12.5px;background:var(--chip);border:1px solid var(--line)}
.dot{width:9px;height:9px;border-radius:50%;flex:none;background:var(--mut)}
.dot.good{background:var(--good)}.dot.warn{background:var(--warn)}.dot.serious{background:var(--serious)}.dot.crit{background:var(--crit)}.dot.info{background:var(--accent)}
#ban{display:grid;gap:8px;padding:10px 12px 0}
.ban{display:flex;gap:10px;align-items:flex-start;background:var(--card);border:1px solid var(--line);border-inline-start:4px solid var(--warn);border-radius:10px;padding:9px 12px;font-size:13.5px}
.ban.crit{border-inline-start-color:var(--crit)}.ban.info{border-inline-start-color:var(--accent)}
.ban b{white-space:nowrap}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));grid-auto-flow:dense;gap:12px;padding:12px}
.c{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px;min-width:0}
.c h2{margin:0 0 8px;font-size:13.5px;color:var(--mut);font-weight:600}
.full{grid-column:1/-1}
.big{font-size:32px;font-weight:700;line-height:1.2}.hero{font-size:48px;font-weight:700;line-height:1.15}
.m{color:var(--mut)}.s{font-size:12.5px}bdi{white-space:nowrap}
.k{display:flex;justify-content:space-between;gap:12px;padding:5px 0;border-bottom:1px solid var(--line)}
.k:last-child{border-bottom:0}.k>span:first-child{color:var(--mut)}.k>span:last-child{text-align:left;overflow-wrap:anywhere}
ul{margin:6px 0 0;padding-inline-start:18px}li{margin:2px 0;overflow-wrap:anywhere}
code,.code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,"DejaVu Sans Mono",monospace;font-size:12px;direction:ltr;unicode-bidi:isolate}
.chips{display:flex;flex-wrap:wrap;gap:5px;margin-top:6px}
.chip{background:var(--chip);border:1px solid var(--line);border-radius:6px;padding:1px 6px}
.fp{display:block;background:var(--chip);border:1px solid var(--line);border-radius:8px;padding:8px;word-break:break-all;text-align:left;margin:6px 0}
.st{display:inline-flex;align-items:center;gap:7px;font-weight:600}
.bar{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2px 10px;align-items:center;padding:5px 0}
.bar .t{grid-column:1/-1;display:flex;justify-content:space-between;gap:8px}
.bar .tr{grid-column:1/-1;height:6px;border-radius:4px;background:var(--chip);overflow:hidden}
.bar .tr i{display:block;height:100%;border-radius:4px;background:var(--accent)}
.rej{border:1px solid var(--line);border-radius:10px;padding:10px;margin-top:8px}
.rej .h{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;justify-content:space-between}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr));gap:0 18px}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{width:100%;border-collapse:collapse;font-size:12.5px;min-width:560px}td,th{padding:6px 5px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th{color:var(--mut);font-weight:600}
.lg{padding:6px 0;border-bottom:1px solid var(--line);overflow-wrap:anywhere}.lg:last-child{border-bottom:0}
@media (max-width:640px){.pill{font-size:12px;padding:2px 9px}
 table.r{min-width:0}table.r thead{display:none}table.r,table.r tbody,table.r tr,table.r td{display:block}
 table.r tr{border:1px solid var(--line);border-radius:10px;padding:2px 10px;margin-top:8px}
 table.r td{display:flex;justify-content:space-between;gap:12px;white-space:normal;padding:5px 0}table.r td:last-child{border-bottom:0}
 table.r td::before{content:attr(data-l);color:var(--mut)}}
.chart{position:relative;direction:ltr;touch-action:pan-y}.chart svg{display:block;width:100%;height:140px}
.chart .x{position:absolute;top:0;bottom:0;width:1px;background:var(--mut);opacity:.7;display:none;pointer-events:none}
.chart .p{position:absolute;width:10px;height:10px;margin:-5px 0 0 -5px;border-radius:50%;background:var(--accent);box-shadow:0 0 0 2px var(--card);display:none;pointer-events:none}
.chart .tip{position:absolute;top:4px;background:var(--chip);border:1px solid var(--line);border-radius:8px;padding:4px 8px;font-size:12px;display:none;pointer-events:none;white-space:nowrap;direction:rtl}
.axis{display:flex;justify-content:space-between;direction:ltr;font-size:11.5px;color:var(--mut);margin-top:2px}
footer{padding:4px 16px 22px;color:var(--mut);font-size:12px}
</style></head><body>
<header><h1>BTC INTELLIGENCE PRO</h1><div class="pills" id="pills"></div><div class="sub" id="upd"></div></header>
<div id="ban"></div><main id="m"></main>
<footer>تحليل وتوصيات وتداول ورقي فقط. لا يُنفَّذ أي أمر على أي حساب. الأرقام افتراضية وليست دليل ربحية.</footer>
<script>
const S=__STATE__;
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const ok=x=>x!=null&&x!==''&&!isNaN(Number(x));
const f=(x,d=2)=>ok(x)?Number(x).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}):'—';
const ltr=s=>'<bdi dir="ltr">'+s+'</bdi>';
const usd=(x,d=2)=>ok(x)?ltr((Number(x)<0?'−':'')+f(Math.abs(Number(x)),d)+'$'):'—';
const sgn=(x,d=2)=>ok(x)?ltr((Number(x)>0?'+':Number(x)<0?'−':'')+f(Math.abs(Number(x)),d)+'$'):'—';
const px=(x,d=2)=>ok(x)?ltr(f(x,d)):'—';
const fmtT=new Intl.DateTimeFormat('sv-SE',{timeZone:'Asia/Dubai',year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',hour12:false});
const uae=t=>{const d=new Date(t);return isNaN(d)?'—':ltr(esc(fmtT.format(d)))};
const dot=(k)=>'<span class="dot '+k+'"></span>';
const kv=rows=>rows.filter(Boolean).map(([k,v])=>'<div class="k"><span>'+esc(k)+'</span><span>'+v+'</span></div>').join('');
const card=(title,body,cls)=>'<section class="c'+(cls?' '+cls:'')+'"><h2>'+esc(title)+'</h2>'+body+'</section>';
const chips=a=>(a&&a.length)?'<div class="chips">'+a.map(c=>'<code class="chip">'+esc(c)+'</code>').join('')+'</div>':'';
const D=S.decision||{},st=S.stats||{},dec=D.decision||'—';
const SIDE={BUY:'شراء BUY',SELL:'بيع SELL',WAIT:'انتظار WAIT'};
const STATUS={PENDING:'بانتظار الدخول',ACTIVE:'مفعّلة',TP1:'بلغت الهدف 1',TP2:'بلغت الهدف 2',CLOSED_TP3:'أُغلقت على الهدف 3',CLOSED_SL:'أُغلقت على الوقف',CLOSED_BE:'أُغلقت تعادلًا',CLOSED_MANUAL:'أُغلقت يدويًا',EXPIRED:'انتهت صلاحيتها',CANCELLED:'أُلغيت'};
const OUT={ISSUED:'صدرت توصية',WAIT:'انتظار (لا إعداد)',REJECTED:'إعداد رُفض (مخاطر/أخبار/سبريد)',PRICE_GATE:'حجبتها بوابة السعر',SUPPRESSED_OPEN:'لم تُرسل: صفقة مفتوحة',SUPPRESSED_COOLDOWN:'لم تُرسل: فترة تهدئة',ERROR:'خطأ في التسجيل'};
const synthetic=String(S.source||'').toLowerCase()=='synthetic';
const paper=S.mode=='paper';
const strat=S.strategy||{id:D.strategy_id,maturity:D.maturity};
const approved=strat.maturity=='معتمدة';

// ---- الرأس
const pills=['<span class="pill">'+dot('info')+'تحليل فقط — لا تنفيذ</span>'];
if(S.mode)pills.push('<span class="pill">'+dot(paper?'info':'warn')+(paper?'الوضع: ورقي':'الوضع: رصيد الإعداد')+'</span>');
if(strat.maturity)pills.push('<span class="pill">'+dot(approved?'good':'warn')+(approved?'✓ ':'⚠ ')+'استراتيجية '+esc(strat.maturity)+'</span>');
if(synthetic)pills.push('<span class="pill">'+dot('warn')+'⚠ بيانات اصطناعية</span>');
document.getElementById('pills').innerHTML=pills.join('');
document.getElementById('upd').innerHTML='آخر تحديث: '+uae(S.updated)+' (الإمارات) · المصدر: '+ltr(esc(S.source||'—'));

// ---- التنبيهات (رمز + نص دائمًا)
const ban=[];
if(synthetic)ban.push(['warn','⚠ بيانات اصطناعية','كل ما في هذه الصفحة محاكاة: لا أسعار سوق، ولا أداء حقيقي، ولا رصيد حساب.']);
if(S.price_notice)ban.push(['warn','⚠ ليست أسعار Exness',String(S.price_notice).replace(/^⚠️?\s*/,'')]);
if(S.stale)ban.push(['crit','✕ البيانات متوقفة','الاتصال بمصدر البيانات متوقف. لا توصيات حتى يعود.']);
if(S.risk&&S.risk.halted)ban.push(['crit','✕ التوصيات متوقفة بقاعدة المخاطر',S.risk.reason||'']);
if(S.telegram&&S.telegram.delivery_down)ban.push(['crit','✕ Telegram لا يستلم','آخر رسالة لم تصل. النصوص محفوظة في ملف outbox المحلي.']);
if(S.alerts_on===false)ban.push(['info','‖ التنبيهات موقوفة','المراقبة والتسجيل مستمران، ولا تُرسل رسائل حتى تستأنفها.']);
document.getElementById('ban').innerHTML=ban.map(([k,t,x])=>'<div class="ban '+k+'"><div><b>'+esc(t)+'</b> — '+esc(x)+'</div></div>').join('');

const cards=[];
// ---- السعر وبوابة السعر
const G=S.price_gate;let gate;
if(G==null)gate='<span class="st">'+dot('')+'غير مفعّلة</span><div class="m s">تعمل فقط حين يكون المصدر Exness (‎--source mt5‎).</div>';
else if(G.ok)gate='<span class="st">'+dot('good')+'✓ سليمة</span><div class="m s">الفرق عن المرجع '+ltr(esc(f(G.diff_bps,1)))+' نقطة أساس · عمر التيك '+ltr(esc(f(G.tick_age_s,0)))+' ث</div>';
else gate='<span class="st">'+dot('crit')+'✕ تحجب التوصيات</span><ul class="s">'+(G.reasons||[]).map(r=>'<li>'+esc(r)+'</li>').join('')+'</ul>';
cards.push(card(synthetic?'السعر (اصطناعي — ليس سعر سوق)':'السعر','<div class="hero">'+px(S.price)+'</div><div class="m s">المصدر: '+ltr(esc(S.source||'—'))+'</div>'
 +'<h2 style="margin-top:14px">بوابة السعر</h2>'+gate));

// ---- القرار الحالي + وسم النضج
const dk=dec=='BUY'?'good':dec=='SELL'?'crit':'warn';
const why=(D.vetoes&&D.vetoes.length?D.vetoes:D.reasons||[]);
let decision='<div class="big"><span class="st">'+dot(dk)+esc(SIDE[dec]||dec)+'</span></div>';
if(why.length)decision+='<div class="m s" style="margin-top:6px">'+(dec=='WAIT'?'سبب الانتظار:':'الأسباب:')+'</div><ul>'+why.map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>';
decision+=chips([...new Set(D.veto_codes||[])]);
if(D.candidate)decision+='<div class="m s" style="margin-top:8px">وُجد إعداد '+esc(SIDE[D.candidate.side]||'')+' ورُفض للأسباب أعلاه. لم تصدر توصية.</div>';
if(S.has_calendar===false)decision+='<div class="k" style="margin-top:10px"><span>فيتو الأخبار</span><span class="st">'+dot('warn')+'غير مفعّل: لا تقويم اقتصادي متصل</span></div>';
decision+='<div class="k" style="margin-top:10px"><span>الاستراتيجية</span><span><code>'+esc(strat.id||'—')+'</code></span></div>'
 +'<div class="k"><span>النضج</span><span class="st">'+dot(approved?'good':'warn')+(approved?'✓ ':'⚠ ')+esc(strat.maturity||'—')+'</span></div>'
 +(approved?'':'<div class="m s">لم تثبت ربحيتها في أي اختبار. للتداول الورقي فقط، لا لمال حقيقي.</div>');
cards.push(card('القرار الحالي',decision));

// ---- الشارت (سلسلة واحدة: إغلاق 15 دقيقة) مع مؤشر تتبّع
const C=(S.closes||[]).map(Number).filter(v=>isFinite(v));
if(C.length>1){const lo=Math.min(...C),hi=Math.max(...C);
 cards.push(card('إغلاق 15 دقيقة — آخر '+C.length+' شمعة'+(synthetic?' (اصطناعي)':''),
 '<div class="chart" id="ch"><svg viewBox="0 0 300 120" preserveAspectRatio="none" role="img" aria-label="خط سعر الإغلاق"><polyline id="pl" fill="none" stroke="var(--accent)" stroke-width="2" vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg><div class="x"></div><div class="p"></div><div class="tip"></div></div>'
 +'<div class="axis"><span>الأقدم</span><span>الأحدث</span></div>'
 +kv([['الأدنى',px(lo)],['الأعلى',px(hi)],['آخر إغلاق',px(C[C.length-1])]])))}

// ---- التوصية الحالية
if(dec=='BUY'||dec=='SELL'){const t=D.tps||[];
 cards.push(card('التوصية الحالية (افتراضية)',kv([['منطقة الدخول',px(D.entry_lo)+' – '+px(D.entry_hi)],['وقف الخسارة',px(D.sl)],['الهدف 1',px(t[0])],['الهدف 2',px(t[1])],['الهدف 3',px(t[2])],
 ['اللوت',px(D.lot)],['الخسارة المحتملة عند الوقف',usd(-Math.abs(D.loss_usd))],['جودة الإشارة',esc(D.quality||'—')+' (نقاط '+esc(D.score)+')'],['الصلاحية حتى',D.valid_until?uae(D.valid_until):'—']])
 +'<div class="m s" style="margin-top:6px">جودة الإشارة ليست احتمال نجاح.</div>'))}

// ---- الحساب (ورقي) والأداء
const bal0=S.balance0,eq=S.equity;
cards.push(card(paper?'الرصيد الورقي (افتراضي، مستقل عن حسابك)':'الرصيد (من الإعداد، التوصيات افتراضية)',kv([['رصيد البداية',usd(bal0)],['الرصيد الآن',usd(eq)],
 ['التغير',ok(bal0)&&ok(eq)?sgn(eq-bal0):'—'],S.risk?['خسائر متتالية',esc(S.risk.consecutive_losses)]:null,
 S.risk?['حواجز المخاطر',S.risk.halted?'<span class="st">'+dot('crit')+'✕ متوقفة</span>':'<span class="st">'+dot('good')+'✓ تسمح</span>']:null])));
cards.push(card('الأداء (افتراضي — ليس دليل ربحية)',kv([['صفقات مغلقة',esc(st.closed==null?'—':st.closed)],['نسبة الربح',st.win_rate==null?'—':ltr((st.win_rate*100).toFixed(0)+'%')],
 ['صافي الربح/الخسارة',sgn(st.net_pnl)],['معامل الربح',px(st.profit_factor)],['التوقع لكل صفقة',sgn(st.expectancy)],['أقصى تراجع',usd(st.max_drawdown)],['مفتوحة الآن',esc(st.open==null?'—':st.open)]])
 +((st.closed||0)<30?'<div class="m s" style="margin-top:6px">عينة صغيرة: لا يُبنى عليها استنتاج.</div>':'')));

// ---- نتائج دورات القرار
const bars=(o,labels)=>{const e=Object.entries(o||{}).filter(([,v])=>v>0).sort((a,b)=>b[1]-a[1]);const tot=e.reduce((s,[,v])=>s+v,0);
 return e.length?e.map(([k,v])=>'<div class="bar"><div class="t"><span>'+esc((labels&&labels[k])||k)+' <code class="m">'+esc(k)+'</code></span><span>'+ltr(esc(v))+'</span></div><div class="tr"><i style="width:'+(100*v/tot).toFixed(1)+'%"></i></div></div>').join(''):'<span class="m">لا دورات قرار بعد.</span>'};
const OT=S.outcomes_total&&Object.keys(S.outcomes_total).length?S.outcomes_total:S.outcomes;
cards.push(card('نتائج دورات القرار ('+(OT===S.outcomes?'هذه الجلسة':'كل السجل')+')',bars(OT,OUT)
 +'<div class="m s" style="margin-top:6px">كل دورة تُسجَّل في السجل، ومنها الانتظار والرفض.</div>'));
cards.push(card('أسباب الانتظار والرفض (هذه الجلسة)',bars(S.veto_codes,S.veto_labels)));

// ---- سلامة السجل
const L=S.ledger||{anchor:S.ledger_anchor};
if(L.anchor)cards.push(card('سلامة السجل (بصمة الرأس)','<code class="fp">'+esc(L.anchor)+'</code>'+kv([ok(L.decisions)?['صفوف القرارات',ltr(esc(L.decisions))]:null,ok(L.events)?['صفوف الأحداث',ltr(esc(L.events))]:null])
 +'<div class="m s" style="margin-top:6px">البصمة تلخّص السجل ولا تثبت سلامته وحدها. للتحقق:</div><code class="fp">python scripts/run.py --verify-ledger --anchor "'+esc(L.anchor)+'"</code>'));

// ---- الفرص المرفوضة
const R=S.rejected||[];
const rej=r=>{const s=r.setup||{},t=s.tps||[];const rows=[];
 if(ok(s.entry_lo))rows.push(['منطقة الدخول',px(s.entry_lo)+' – '+px(s.entry_hi)]);
 if(ok(s.sl))rows.push(['وقف الخسارة',px(s.sl)]);
 if(t.length)rows.push(['الأهداف',t.map(v=>px(v)).join(' · ')]);
 if(ok(s.lot_needed))rows.push(['اللوت الذي تسمح به المخاطرة',px(s.lot_needed,4)]);
 if(ok(s.min_lot))rows.push(['أقل لوت في الحساب',px(s.min_lot)]);
 if(ok(s.min_lot_loss_usd))rows.push(['خسارة أقل لوت عند الوقف',usd(s.min_lot_loss_usd)]);
 if(ok(s.risk_target_usd))rows.push(['الخسارة المسموحة',usd(s.risk_target_usd)]);
 return '<div class="rej"><div class="h"><span class="st">'+dot(s.side=='BUY'?'good':s.side=='SELL'?'crit':'')+esc(SIDE[s.side]||'—')+'</span><span class="m s">'+uae(r.ts)+'</span></div>'
 +'<div class="m s">'+esc(OUT[r.outcome]||r.outcome)+'</div><ul>'+(r.reasons||[]).map(x=>'<li>'+esc(x)+'</li>').join('')+'</ul>'+chips(r.codes)+(rows.length?'<div style="margin-top:6px">'+kv(rows)+'</div>':'')+'</div>'};
cards.push(card('الفرص المرفوضة (آخر '+R.length+')','<div class="m s">إعدادات وُجدت فنيًا ثم رُفضت ولم تصدر. تُعرض للشفافية فقط وليست توصيات.</div>'
 +(R.length?'<div class="grid2">'+R.map(rej).join('')+'</div>':'<div class="m" style="margin-top:8px">لا فرص مرفوضة في السجل.</div>'),'full'));

// ---- الاتصالات
const T=S.telegram;
cards.push(card('الاتصالات',kv(Object.entries(S.connections||{}).map(([k,v])=>[k,esc(v)]))
 +(T?kv([['رسائل Telegram وصلت'+(T.dry?' (محاكاة)':''),ltr(esc(T.sent))],['رسائل لم تصل',(T.failed>0?'<span class="st">'+dot('crit')+'✕ '+ltr(esc(T.failed))+'</span>':ltr('0'))]]):'')));
cards.push(card('أحداث اقتصادية قادمة',(S.events||[]).map(e=>'<div class="k"><span>'+esc(e.title)+'</span><span>'+uae(e.time)+'</span></div>').join('')||'<span class="m">لا أحداث مسجلة.</span>'));
cards.push(card('حالة الوكلاء',kv(Object.entries(S.agents||{}).map(([k,v])=>[k,esc(v)]))));

// ---- سجل التوصيات
const recs=S.recs||[];
const COLS=['الوقت (الإمارات)','الاتجاه','الحالة','الدخول','الوقف','الهدف 1','لوت','الصافي','R'];
const row=c=>'<tr>'+c.map((v,i)=>'<td data-l="'+COLS[i]+'"><span>'+v+'</span></td>').join('')+'</tr>';
cards.push(card('سجل التوصيات (افتراضية)',recs.length?'<div class="scroll"><table class="r"><thead><tr>'+COLS.map(c=>'<th>'+c+'</th>').join('')+'</tr></thead><tbody>'
 +recs.map(r=>row([uae(r.ts),esc(SIDE[r.side]||r.side),esc(STATUS[r.status]||r.status),px(r.entry_lo,0)+' – '+px(r.entry_hi,0),px(r.sl,0),px(r.tp1,0),px(r.lot),
  r.pnl==null?'—':sgn(r.pnl),r.r_mult==null?'—':ltr((r.r_mult>0?'+':r.r_mult<0?'−':'')+f(Math.abs(r.r_mult)))])).join('')
 +'</tbody></table></div>':'<span class="m">لا توصيات بعد.</span>','full'));
const LOG=(S.log||[]).slice(-12).reverse();
cards.push(card('سجل الأحداث (آخر '+LOG.length+')',LOG.length?'<div class="grid2">'+LOG.map(l=>'<div class="lg"><div class="m s">'+uae(l.ts)+' · <code>'+esc(l.kind)+'</code></div><div>'+esc(l.msg)+'</div></div>').join('')+'</div>':'<span class="m">لا أحداث.</span>','full'));
document.getElementById('m').innerHTML=cards.join('');

// ---- رسم الخط + مؤشر التتبّع (الفأرة واللمس). القيم نفسها مكتوبة تحت الشارت، فالمؤشر إضافة لا شرط.
(function(){const el=document.getElementById('ch');if(!el)return;const W=300,H=120,n=C.length,lo=Math.min(...C),hi=Math.max(...C),pad=6;
 const X=i=>i/(n-1)*W,Y=v=>pad+(H-2*pad)*(1-(v-lo)/((hi-lo)||1));
 el.querySelector('#pl').setAttribute('points',C.map((v,i)=>X(i).toFixed(1)+','+Y(v).toFixed(1)).join(' '));
 const x=el.querySelector('.x'),p=el.querySelector('.p'),tip=el.querySelector('.tip'),svg=el.querySelector('svg');
 const show=ev=>{const r=svg.getBoundingClientRect();if(!r.width)return;let i=Math.round((ev.clientX-r.left)/r.width*(n-1));i=Math.max(0,Math.min(n-1,i));
  const cx=i/(n-1)*r.width,cy=Y(C[i])/H*r.height;x.style.left=cx+'px';p.style.left=cx+'px';p.style.top=cy+'px';
  const back=(n-1-i)*15;tip.textContent=f(C[i])+'  ·  '+(back?'قبل '+(back>=60?(back/60).toFixed(back%60?2:0)+' ساعة':back+' دقيقة'):'آخر شمعة');
  x.style.display=p.style.display=tip.style.display='block';const tw=tip.offsetWidth;tip.style.left=Math.max(0,Math.min(r.width-tw,cx-tw/2))+'px'};
 const hide=()=>{x.style.display=p.style.display=tip.style.display='none'};
 el.addEventListener('pointermove',show);el.addEventListener('pointerdown',show);el.addEventListener('pointerleave',hide)})();
</script></body></html>"""


def embed(state) -> str:
    """JSON آمن للتضمين داخل <script>: لا يستطيع نص في الحالة إغلاق الوسم أو فتح تعليق HTML."""
    return (json.dumps(state, ensure_ascii=False).replace("</", "<\\/").replace("<!--", "<\\!--")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def render(state: dict) -> str:
    return HTML.replace("__STATE__", embed(state))


def build(state_path=None, out=None):
    sp = Path(state_path or ROOT / "data" / "state.json")
    state = json.loads(sp.read_text(encoding="utf-8"))
    out = Path(out or ROOT / "dashboard" / "index.html")
    out.write_text(render(state), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(build(*sys.argv[1:3]))
