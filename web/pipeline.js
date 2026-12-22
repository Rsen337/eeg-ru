root.classList.add('dark');
const raw=dec(D.raw,Int16Array),cln=dec(D.clean,Int16Array),SN=raw.length/21; // 0,1 мкВ
const acts=D.acts.map(a=>({...a,d:dec(a.d,Uint8Array)}));
const inp=acts[0],nw=D.win.length;
const BLUE='#5aa9f5',DIM='#4a5a69';
const LAY={input:'Вход',block1:'CNN 1',block2:'CNN 2',block3:'CNN 3',tcn1:'TCN 1',tcn2:'TCN 2',tcn3:'TCN 3',tcn4:'TCN 4'};
const row=(a,e,i)=>a[E21.indexOf(e)*SN+i]/10;
function spacing(a){const v=[];for(let i=0;i<a.length;i+=37)v.push(Math.abs(a[i])/10);v.sort((x,y)=>x-y);return Math.max(12,v[Math.floor(v.length*.97)]*1.5)}
const spR=spacing(raw),spC=spacing(cln);
const dv=(p,o)=>rgb(div(clamp((p-D.cut)/(p>D.cut?1-D.cut:D.cut),-1,1),'#338ced','#39444f','#eb6263'),o);
function traces(x,rows,get,sp,L,T,W,H,upto,col,lw=1){const rh=H/rows.length;x.lineWidth=lw;x.strokeStyle=col;const n=Math.floor(SN*upto),st=Math.max(1,Math.floor(SN/W/2));
 rows.forEach((e,r)=>{x.beginPath();const y0=T+rh*(r+.5);for(let i=0;i<n;i+=st){const y=y0+clamp(get(e,i)/sp,-1.1,1.1)*rh*.62; /* отрицательность вверх */i?x.lineTo(L+i/SN*W,y):x.moveTo(L,y)}x.stroke()})}
function secs(x,L,T,W){for(let s=0;s<=10;s+=2)text(x,s+' с',L+W*s/10,T,{align:s?(s===10?'right':'center'):'left',size:12})}
const S=[
{n:'Исходный сигнал',side:()=>`<p>В файле ${D.n_ch} ${plural(D.n_ch,'канал','канала','каналов')}, ${fmt(D.sf)} измерений в секунду, длительность ${fmt(D.dur/60,1)} мин. Здесь 10 секунд в том виде, в каком их записал прибор.</p><p class=why>Каждая линия - напряжение на одном электроде. Кроме активности мозга в ней есть сетевая наводка, дрейф и движения мышц, поэтому сразу отдавать её нейросети нельзя.</p>`,
 draw(x,w,h,p){const L=34,W=w-L-8,H=h-30;ROWS.forEach((e,r)=>text(x,show(e),L-8,H/21*(r+.5)+4,{align:'right',size:11.5}));traces(x,ROWS,(e,i)=>row(raw,e,i),spR,L,4,W,H,p,'#c9d6e2',.9);
  if(p<1){x.fillStyle=BLUE;x.fillRect(L+W*p,4,2,H)}secs(x,L,h-10,W)}},
{n:'Электроды',side:()=>`<p>Программа нашла ${21-D.missing.length} из 21 нужного электрода и расставила их в том порядке, к которому привыкла модель.</p><p class=why>Названия в файлах бывают разными: например, «${D.example[0]}» - это электрод ${show(D.example[1])}. Нечётные номера слева, чётные справа, z - средняя линия.${D.missing.length?' Не найдены: '+D.missing.map(show).join(', ')+'.':''}</p>`,
 draw(x,w,h,p){const R=Math.min(w*.36,h*.4),cx=w/2,cy=h/2+8;headOutline(x,cx,cy,R,'#8093a5');text(x,'лоб',cx,cy-R*1.13-12,{align:'center'});text(x,'затылок',cx,cy+R+16,{align:'center'});
  ROWS.forEach((e,i)=>{const q=ease((p*1.15-i/21*.95)*9);if(q<=0)return;const px=cx+POS[e][0]*R,py=cy-POS[e][1]*R,miss=D.missing.includes(e),r=Math.max(13,R*.092)*q;x.beginPath();x.arc(px,py,r,0,7);x.fillStyle=miss?'#39444f':'#1f6fc4';x.fill();
   if(q<1){x.strokeStyle=`rgba(90,169,245,${1-q})`;x.lineWidth=2;x.beginPath();x.arc(px,py,r+14*q,0,7);x.stroke()}if(q>.6)text(x,show(e),px,py+.5,{align:'center',size:12,color:'#fff',weight:600})})}},
{n:'Очистка',side:()=>`<p>Из каждого канала вычтено среднее по всем электродам, затем фильтр оставил частоты от 0,5 до 40 Гц.</p><p class=why>${D.mains?`В записи видна сетевая наводка ${D.mains} Гц - после фильтра её нет. `:''}Серая линия - до обработки, голубая - после. Ритмы мозга, важные для заключения, лежат в основном между 1 и 30 Гц.</p>`,
 draw(x,w,h,p){const rows=['FP1','F3','C3','P3','O1','O2'],L=34,W=w-L-8,H=h*.56,k=ease((p-.15)/.6),sp=Math.max(spC,20);rows.forEach((e,r)=>text(x,show(e),L-8,H/6*(r+.5)+4,{align:'right',size:12}));
  traces(x,rows,(e,i)=>row(raw,e,i),sp,L,4,W,H,1,`rgba(140,155,170,${.75-.5*k})`,1);if(k>0)traces(x,rows,(e,i)=>row(cln,e,i),sp,L,4,W,H,k,BLUE,1.3);
  const T=H+42,B=h-24,fx=f=>L+W*f/80,all=[...D.p_raw.slice(2),...D.p_clean.filter((_,i)=>D.f_clean[i]<40)],hi=Math.max(...all)+3,lo=hi-62,fy=v=>B-(clamp(v,lo,hi)-lo)/(hi-lo)*(B-T);
  text(x,'Спектр: сколько сигнала на каждой частоте',L,T-16,{color:'#eef2f6'});x.fillStyle=`rgba(90,169,245,${.13*k})`;x.fillRect(fx(.5),T,fx(40)-fx(.5),B-T);
  const line=(f,v,c,lw)=>{x.beginPath();let s=0;f.forEach((q,i)=>{if(q<.5&&c!==DIM)return;if(v[i]<lo)return;const X=fx(q),Y=fy(v[i]);s++?x.lineTo(X,Y):x.moveTo(X,Y)});x.strokeStyle=c;x.lineWidth=lw;x.stroke()};
  line(D.f_raw,D.p_raw,'#8c9baa',1.5);if(k>0){x.save();x.beginPath();x.rect(L,T-4,W*k,B-T+8);x.clip();line(D.f_clean,D.p_clean,BLUE,2);x.restore()}
  x.fillStyle='#43515f';x.fillRect(L,B,W,1);for(const f of[0,10,20,30,40,60,80])text(x,f+' Гц',fx(f),B+13,{align:f?(f===80?'right':'center'):'left',size:12});
  if(k>.5)text(x,'сохраняется',fx(39),T+10,{align:'right',size:12});if(D.mains)text(x,`наводка ${D.mains} Гц`,fx(D.mains)+(D.mains>55?-6:6),T+10,{size:12,align:D.mains>55?'right':'left',color:'#c9d6e2'})}},
{n:'Нарезка',side:()=>`<p>${D.dur/60>nw+1?`Из ${fmt(D.dur/60)} минут записи взяты первые ${nw}`:`Запись разделена на ${nw}`} ${plural(nw,'минута','минуты','минут')}. Каждая минута оценивается отдельно.</p><p class=why>Так один неудачный участок, например движение пациента, не определяет весь результат. Модель обучалась точно на таких же отрезках.</p>`,
 draw(x,w,h,p){const n=D.env.length,L=6,W=w-12,cut=ease((p-.3)/.55),cols=w<520?3:4,rowsN=Math.ceil(nw/cols),hi=Math.max(...[...D.env].sort((a,b)=>a-b).slice(0,Math.ceil(n*.97)),1);
  const cw=(W-(cols-1)*12)/cols,ch=(h-20-(rowsN-1)*14)/rowsN;for(let m=0;m<nw;m++){const ax=L+W*m/nw,aw=W/nw,ay=h/2-55,ah=110,bx=L+(m%cols)*(cw+12),by=10+Math.floor(m/cols)*(ch+14),k=ease(cut*1.6-m/nw*.6),X=ax+(bx-ax)*k,Y=ay+(by-ay)*k,CW=aw+(cw-aw)*k,CH=ah+(ch-ah)*k;
   if(k>0){x.fillStyle=`rgba(27,39,51,${k})`;x.beginPath();x.roundRect(X,Y,CW,CH,8);x.fill()}x.fillStyle=BLUE;const q=n/nw;for(let s=0;s<q;s++){if((m*q+s)/n>p*4)break;const a=clamp(D.env[m*q+s]/hi)*CH*.33+.6;x.fillRect(X+(k*8)+(CW-16*k)*s/q,Y+CH*(.5+.08*k)-a,Math.max(1,(CW-16*k)/q*.65),2*a)}
   if(k>.7)text(x,(m+1)+'-я минута',X+10,Y+14,{size:12.5,color:`rgba(238,242,246,${(k-.7)/.3})`})}
  if(cut<.05)text(x,'Размах сигнала по секундам',L,h/2-76,{color:'#eef2f6'})}},
{n:'Перевод в числа',side:()=>`<p>Слишком большие выбросы обрезаны на ±${fmt(D.clip)} мкВ${D.clipped>0?` (затронуто ${D.clipped<.0001?'менее 0,01 %':pct(D.clipped,2)} точек)`:' (в этой записи таких нет)'}, а каждый канал приведён к общему масштабу.</p><p class=why>Нейросеть не видит кривых: для неё минута ЭЭГ - таблица 21 × 15 000 чисел. Чем светлее клетка, тем сильнее сигнал отклоняется от нуля. Показана ${D.top+1}-я минута.</p>`,
 draw(x,w,h,p){const L=34,W=w-L-8,H=h-28,rh=H/21,c=inp.c;ROWS.forEach((e,r)=>{text(x,show(e),L-8,rh*(r+.5)+2,{align:'right',size:11.5});const k=E21.indexOf(e);for(let i=0;i<c;i++){const q=clamp(p*1.25-i/c-r*.008,0,.12)/.12;if(q<=0)break;x.fillStyle=rgb(mix('#16202b','#cce3fd',inp.d[k*c+i]/255),q);x.fillRect(L+W*i/c,rh*r+2,W/c+.5,rh-2)}});for(const s of[0,20,40,60])text(x,s+' с',L+W*s/60,h-10,{align:s?(s===60?'right':'center'):'left',size:12})}},
{n:'Внутри сети',side:()=>`<p>Первые слои (CNN) ищут короткие формы волн. Следующие (TCN) связывают их во времени: что было до и после.</p><p class=why>Это настоящие отклики первой из ${D.nets} сетей на ${D.top+1}-ю минуту. Каждая строка - один выученный признак, светлое - признак сработал. Всего в ансамбле ${D.params.toLocaleString('ru-RU')} параметров.</p>`,
 draw(x,w,h,p){const cols=w<560?2:4,rn=Math.ceil(acts.length/cols),gx=26,gy=36,cw=(w-12-(cols-1)*gx)/cols,ch=(h-12-rn*gy)/rn;acts.forEach((a,i)=>{const q=clamp(p*acts.length*1.12-i);if(q<=0)return;const X=6+(i%cols)*(cw+gx),Y=gy-8+Math.floor(i/cols)*(ch+gy);
   text(x,LAY[a.n],X,Y-11,{color:'#eef2f6',weight:600});text(x,a.r+(i?' '+plural(a.r,'признак','признака','признаков'):' канал'),X+cw,Y-11,{align:'right',size:12});if(!a.im){const o=document.createElement('canvas');o.width=a.c;o.height=a.r;const g=o.getContext('2d'),im=g.createImageData(a.c,a.r);for(let k=0;k<a.d.length;k++){const c=mix('#16202b',i<4?'#9dc8f7':'#ffd0a8',(a.d[k]/255)**1.3);im.data.set([...c,255],k*4)}g.putImageData(im,0,0);a.im=o}
   x.imageSmoothingEnabled=false;x.drawImage(a.im,0,0,Math.max(1,a.c*q),a.r,X,Y,cw*Math.max(1/a.c,q),ch);if(q<1){x.fillStyle='#fff';x.fillRect(X+cw*q,Y,2,ch)}
   if(i<acts.length-1&&i%cols<cols-1&&q>=1){x.strokeStyle='#8093a5';x.lineWidth=1.5;x.beginPath();x.moveTo(X+cw+7,Y+ch/2);x.lineTo(X+cw+gx-8,Y+ch/2);x.moveTo(X+cw+gx-13,Y+ch/2-5);x.lineTo(X+cw+gx-8,Y+ch/2);x.lineTo(X+cw+gx-13,Y+ch/2+5);x.stroke()}})}},
{n:'Голосование',side:()=>`<p>${D.nets} независимо обученных сетей оценивают каждую из ${nw} ${plural(nw,'минуты','минут','минут')}: ${D.nets*nw} ${plural(D.nets*nw,'оценка','оценки','оценок')}. Нижняя строка - общая оценка минуты.</p><p class=why>Красное - ближе к патологии, синее - к норме, серое - около порога. Если сети расходятся, результату стоит доверять меньше.</p>`,
 draw(x,w,h,p){const L=w<520?48:74,T=26,B=8,rh=Math.min(58,(h-T-B-18)/(D.nets+1)),cw=(w-L-6)/nw,big=cw>38;text(x,'минута',L-8,12,{align:'right',size:12});for(let m=0;m<nw;m++)text(x,m+1,L+cw*(m+.5),12,{align:'center',size:12});
  const cell=(m,r,v,q,y)=>{if(q<=0)return;x.fillStyle=dv(v,q);x.beginPath();x.roundRect(L+cw*m+1,y+1,cw-2,rh-2,5);x.fill();if(q>.7)text(x,big?fmt(v*100)+' %':fmt(v*100),L+cw*(m+.5),y+rh/2,{align:'center',size:big?13.5:11.5,color:'#fff',weight:r===D.nets?600:400})};
  for(let r=0;r<D.nets;r++){text(x,(w<520?'№ ':'сеть ')+(r+1),L-8,T+rh*(r+.5),{align:'right'});for(let m=0;m<nw;m++)cell(m,r,D.net[r][m],ease((p*1.35-(m*D.nets+r)/(nw*D.nets))*12),T+rh*r)}
  const y=T+rh*D.nets+14;if(p>.78)text(x,'вместе',L-8,y+rh/2,{align:'right',color:'#eef2f6',weight:600,size:w<520?11.5:13});for(let m=0;m<nw;m++)cell(m,D.nets,D.win[m],ease((p-.78-m*.01)*10),y)}},
{n:'Результат',side:()=>`<div class=big>${pct(D.p)}</div><p><b>${D.label}</b></p><p class=why>Среднее всех оценок (по шкале внизу графика) переведено в вероятность по проверочной выборке: из записей с оценкой около 80 % патологическими действительно оказываются примерно 80 %. Порог решения ${pct(D.cut)}.</p>`,
 draw(x,w,h,p){const L=52,B=h-48,T=16,W=w-L-16,H=B-T,z0=-4.5,z1=4.5,fx=z=>L+W*(z-z0)/(z1-z0),fy=v=>B-v*H,sig=z=>1/(1+Math.exp(-z)),zE=Math.log(D.p/(1-D.p)),k=ease(p/.75),z=z0+(clamp(zE,z0,z1)-z0)*k,v=sig(z);
  for(const g of[0,.25,.5,.75,1]){x.fillStyle='#25313d';x.fillRect(L,fy(g),W,1);text(x,g*100+' %',L-8,fy(g),{align:'right',size:12})}
  const gr=x.createLinearGradient(0,B,0,T);gr.addColorStop(0,'#338ced');gr.addColorStop(clamp(D.cut),'#8093a5');gr.addColorStop(1,'#eb6263');x.strokeStyle=gr;x.lineWidth=3;x.beginPath();for(let q=z0;q<=z1;q+=.1)q===z0?x.moveTo(fx(q),fy(sig(q))):x.lineTo(fx(q),fy(sig(q)));x.stroke();
  x.setLineDash([6,4]);x.lineWidth=1.5;x.strokeStyle='#a3b0bd';x.beginPath();x.moveTo(L,fy(D.cut));x.lineTo(L+W,fy(D.cut));x.stroke();x.setLineDash([]);text(x,'порог '+pct(D.cut),L+W,fy(D.cut)+12,{align:'right',size:12.5});
  x.strokeStyle='rgba(238,242,246,.45)';x.lineWidth=1;x.beginPath();x.moveTo(fx(z),B);x.lineTo(fx(z),fy(v));x.lineTo(L,fy(v));x.stroke();x.fillStyle='#0f1720';x.beginPath();x.arc(fx(z),fy(v),11,0,7);x.fill();x.fillStyle=dv(v,1);x.beginPath();x.arc(fx(z),fy(v),9,0,7);x.fill();
  const right=fx(z)<w*.62;text(x,pct(v),fx(z)+(right?20:-20),fy(v)-(right?-4:14),{size:30,weight:600,color:'#eef2f6',align:right?'left':'right'});text(x,'← признаков нормы больше',L,h-22,{size:12.5});text(x,'признаков патологии больше →',L+W,h-22-(w<460?-15:0),{size:12.5,align:'right'})}}];
const DUR=[4200,3600,5200,5200,3600,5600,5200,3400],HOLD=3200;
let cur=0,t0=0,el0=0,play=false,raf=0;
const cv=el('canvas',{role:'img'}),side=el('div',{class:'side','aria-live':'polite'}),rail=el('div',{class:'rail'}),count=el('span');
const btn=S.map((s,i)=>{const b=el('button',{onclick:()=>go(i,play)},s.n,el('b'));b.setAttribute('aria-label',s.n);b.title=s.n;rail.append(b);return b});
const pb=el('button',{onclick:()=>{if(play){el0=now();play=false;paint()}else if(cur===S.length-1&&now()>=DUR[cur])go(0,true);else{play=true;t0=performance.now()-el0;loop()}ui()}});
root.append(el('div',{class:'wrap'},rail,el('div',{class:'main'},el('div',{},cv),side),el('div',{class:'ctl'},el('button',{'aria-label':'Предыдущий шаг',onclick:()=>go(Math.max(0,cur-1),false,true)},'←'),pb,el('button',{'aria-label':'Следующий шаг',onclick:()=>go(Math.min(S.length-1,cur+1),false,true)},'→'),el('button',{onclick:()=>go(S.length-1,false,true)},'Сразу к результату'),count)));
const now=()=>play?performance.now()-t0:el0;
function ui(){pb.textContent=play?'Пауза':(cur===S.length-1&&el0>=DUR[cur]?'Показать заново':'Продолжить');btn.forEach((b,i)=>{b.className=i<cur?'done':i===cur?'now':'';b.setAttribute('aria-current',i===cur?'step':'false');b.lastChild.style.width=i<cur?'100%':'0'});count.textContent=`Шаг ${cur+1} из ${S.length}`}
function paint(){const h=root.clientWidth<760?Math.min(380,root.clientWidth*.95):430,[x,w]=canvas(cv,h),p=clamp(now()/DUR[cur]);S[cur].draw(x,w,h,p);btn[cur].lastChild.style.width=clamp(now()/(DUR[cur]+HOLD))*100+'%'}
function loop(){cancelAnimationFrame(raf);if(!play)return;paint();if(now()>DUR[cur]+(cur===S.length-1?0:HOLD)){if(cur<S.length-1)return go(cur+1,true);el0=DUR[cur];play=false;try{sessionStorage.setItem('seen-'+D.id,1)}catch(e){}ui();paint();return}raf=requestAnimationFrame(loop)}
function go(i,pl,done){cur=i;side.innerHTML=`<h3>${S[i].n}</h3>`+S[i].side();cv.setAttribute('aria-label',S[i].n);play=pl&&!calm;el0=done||!play&&calm?DUR[i]:0;if(!play&&!done&&!calm)el0=DUR[i];t0=performance.now()-el0;ui();play?loop():paint();}
let seen=false;try{seen=!!sessionStorage.getItem('seen-'+D.id)}catch(e){}
redraw.push(paint);seen?go(S.length-1,false,true):go(0,true);
