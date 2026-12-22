const sig=dec(D.sig,Int16Array),HZ=125,NS1=60*HZ,heat=D.heat,NB=heat[0].length; // 0,1 мкВ
const G=(e,i)=>sig[E21.indexOf(e)*NS1+i]/10,hR=E21.map((e,k)=>heat[k]);
const mono=ROWS.map(e=>[show(e),i=>G(e,i),[e]]);
const BI=['FP1-F7','F7-T3','T3-T5','T5-O1','FP1-F3','F3-C3','C3-P3','P3-O1','FZ-CZ','CZ-PZ','FP2-F4','F4-C4','C4-P4','P4-O2','FP2-F8','F8-T4','T4-T6','T6-O2'].map(s=>{const[a,b]=s.split('-');return[show(a)+'-'+show(b),i=>G(a,i)-G(b,i),[a,b]]});
const colSum=heat[0].map((_,b)=>heat.reduce((a,r)=>a+r[b],0));
let span=innerWidth<640?10:20,uv=D.uv,mont='mono',on=true,t=0,play=false,last=0;
const best=()=>{const k=span/2;let b=0,m=-1;for(let i=0;i+k<=NB;i++){let s=0;for(let j=0;j<k;j++)s+=colSum[i+j];if(s>m){m=s;b=i}}return b*2};t=best();
const UVS=[20,30,50,70,100,150,200,300,500],cv=el('canvas',{class:'eeg',tabindex:0,role:'img','aria-label':'ЭЭГ с картой значимости. Стрелки влево и вправо прокручивают запись.'}),mini=el('canvas',{class:'mini'});
const sens=el('span'),bs=[];const mk=(txt,f,is)=>{const b=el('button',{onclick:()=>{f();ui()}},txt);bs.push([b,is]);return b};
const set=s=>()=>{const c=t+span/2;span=s;t=clamp(c-s/2,0,60-s)};
const pb=mk('▶ Прокрутка',()=>{play=!play;if(play){if(t>=60-span)t=0;last=performance.now();requestAnimationFrame(step)}},()=>play);
const map=el('canvas',{role:'img','aria-label':'Вклад электродов'}),list=el('div');
root.append(el('div',{class:'card'},el('div',{class:'bar'},el('div',{class:'grp'},pb,mk('К самому важному',()=>{play=false;t=best()},()=>false)),
 el('div',{class:'grp'},el('span',{},'Окно'),mk('10 с',set(10),()=>span===10),mk('20 с',set(20),()=>span===20),mk('60 с',set(60),()=>span===60)),
 el('div',{class:'grp'},el('span',{},'Монтаж'),mk('Усреднённый',()=>mont='mono',()=>mont==='mono'),mk('Биполярный',()=>mont='bi',()=>mont==='bi')),
 el('div',{class:'grp'},el('span',{},'Усиление'),mk('−',()=>uv=UVS[Math.min(UVS.length-1,UVS.indexOf(uv)+1)],()=>false),mk('+',()=>uv=UVS[Math.max(0,UVS.indexOf(uv)-1)],()=>false),sens),
 mk('Подсветка',()=>on=!on,()=>on)),cv,mini,
 el('div',{class:'two'},el('div',{},map),el('div',{},el('h3',{},'Какие электроды повлияли сильнее'),list,el('div',{class:'scale'}),el('div',{class:'sub',style:'display:flex;justify-content:space-between;max-width:200px;margin:0 0 10px'},el('span',{},'слабее'),el('span',{},'сильнее')),el('p',{class:'sub',style:'margin:0'},'Подсветка показывает, на что опиралась сеть (метод интегрированных градиентов). Это не локализация очага.')))));
const top=E21.map((e,i)=>[e,D.per[i]]).sort((a,b)=>b[1]-a[1]);list.innerHTML=`<ul><li>Больше всего: ${top.slice(0,3).map(a=>`<b>${show(a[0])}</b> (${pct(a[1])})`).join(', ')}</li><li>Левое полушарие ${pct(D.lr[0])}, правое ${pct(D.lr[1])}, средняя линия ${pct(1-D.lr[0]-D.lr[1])}</li></ul>`;
let geo={},rows=mono,LL=52;
const oc=v=>v<.5?mix('#fff3ec','#f47230',v*2):mix('#f47230','#a63c06',v*2-1);
function paint(){rows=mont==='mono'?mono:BI;const[x,w,h]=canvas(cv,Math.max(430,rows.length*25+28)),W=w-LL-6,H=h-26,rh=H/rows.length;geo={W,H,rh};
 x.save();x.beginPath();x.rect(LL,0,W,H);x.clip();if(on)for(let b=Math.floor(t/2);b<Math.min(NB,(t+span)/2);b++)rows.forEach((r,k)=>{const v=r[2].reduce((a,e)=>a+heat[E21.indexOf(e)][b],0)/r[2].length;if(v<.06)return;x.fillStyle=`rgba(244,114,48,${.8*v})`;x.fillRect(LL+(b*2-t)/span*W,rh*k,2/span*W+.5,rh)});
 for(let s=Math.ceil(t);s<=t+span;s++){if(span===60&&s%5)continue;x.fillStyle=css('--grid');x.fillRect(LL+(s-t)/span*W,0,1,H)}
 x.strokeStyle='#17222d';x.lineWidth=span===60?.6:.95;const a=Math.max(0,Math.floor(t*HZ)),z=Math.min(NS1-1,Math.ceil((t+span)*HZ));rows.forEach((r,k)=>{const y0=rh*(k+.5);x.beginPath();for(let i=a;i<=z;i++){const X=LL+(i/HZ-t)/span*W,Y=y0+clamp(r[1](i)/uv,-2,2)*rh;i>a?x.lineTo(X,Y):x.moveTo(X,Y)}x.stroke()});x.restore();
 rows.forEach((r,k)=>text(x,r[0],LL-8,rh*(k+.5),{align:'right',size:12.5,color:css('--ink')}));const q=(span===10?1:span===20?2:10)*(W<420?2:1);for(let s=Math.ceil(t/q)*q;s<=t+span+.01;s+=q)text(x,s+' с',LL+(s-t)/span*W,H+15,{align:s-t<.3?'left':t+span-s<.3?'right':'center',size:12.5});
 const[m,mw,mh]=canvas(mini,40),MW=mw-LL-6,hi=Math.max(...colSum),lo=Math.min(...colSum);text(m,'минута',LL-8,20,{align:'right',size:12});for(let b=0;b<NB;b++){const v=.05+.95*(colSum[b]-lo)/(hi-lo+1e-9);m.fillStyle=rgb(oc(v));m.fillRect(LL+MW*b/NB,6,MW/NB-1,28)}m.strokeStyle='#191919';m.lineWidth=2;m.strokeRect(LL+MW*t/60,5,MW*span/60,30);
 sens.textContent=uv+' мкВ на строку'}
function ui(){bs.forEach(([b,is])=>b.setAttribute('aria-pressed',!!is()));pb.textContent=play?'⏸ Пауза':'▶ Прокрутка';paint();fit()}
function step(n){if(!play)return;t+=(n-last)/1000*2;last=n;if(t>=60-span){t=60-span;play=false;ui();return}paint();requestAnimationFrame(step)}
let drag=null;cv.onpointerdown=e=>{drag=[e.clientX,t];cv.setPointerCapture(e.pointerId);play=false;untip();ui()};cv.onpointerup=cv.onpointercancel=()=>drag=null;
cv.onpointermove=e=>{const r=cv.getBoundingClientRect();if(drag){t=clamp(drag[1]-(e.clientX-drag[0])/geo.W*span,0,60-span);paint();return}const px=e.clientX-r.left-LL,k=Math.floor((e.clientY-r.top)/geo.rh);if(px<0||px>geo.W||!rows[k]||play)return untip();const s=t+px/geo.W*span,i=clamp(Math.floor(s*HZ),0,NS1-1);tip(e,`<b>${rows[k][0]}</b>, ${fmt(s,1)} с: ${fmt(rows[k][1](i))} мкВ`)};cv.onpointerleave=untip;
cv.onkeydown=e=>{const d={ArrowLeft:-1,ArrowRight:1}[e.key];if(d){e.preventDefault();t=clamp(t+d*span/10,0,60-span);paint()}};
mini.onpointerdown=mini.onpointermove=e=>{if(!e.buttons&&e.type==='pointermove')return;const r=mini.getBoundingClientRect();play=false;t=clamp((e.clientX-r.left-LL)/(r.width-LL-6)*60-span/2,0,60-span);ui()};
let mg;const pm=Math.max(...D.per);const drawMap=()=>{mg=headMap(map,D.per.map(v=>v/pm),oc,250)};headTip(map,()=>mg,i=>`<b>${show(E21[i])}</b>: ${pct(D.per[i],1)} вклада`);
redraw.push(paint,drawMap);ui();drawMap();
