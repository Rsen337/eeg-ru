// Общие функции для всех визуализаций. D - данные, подставленные приложением.
const root=document.getElementById('root'),NS='http://www.w3.org/2000/svg';
const calm=matchMedia('(prefers-reduced-motion: reduce)').matches;
function el(t,a={},...kids){const e=document.createElement(t);for(const k in a){if(k==='html')e.innerHTML=a[k];else if(k.startsWith('on'))e[k]=a[k];else e.setAttribute(k,a[k])}kids.flat().forEach(c=>c!=null&&e.append(c));return e}
function sv(p,t,a={},txt){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,a[k]);if(txt!=null)e.textContent=txt;p.append(e);return e}
const css=n=>getComputedStyle(root).getPropertyValue(n).trim();
const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
const ease=x=>{x=clamp(x);return x*x*(3-2*x)};
const fmt=(x,d=0)=>x.toFixed(d).replace('.',',').replace('-','−');
const pct=(x,d=0)=>fmt(x*100,d)+' %';
const plural=(n,a,b,c)=>{const m=n%10,h=n%100;return m===1&&h!==11?a:m>=2&&m<=4&&(h<12||h>14)?b:c};
function dec(b,T){const s=atob(b),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new T(u.buffer)}
const E21=['A1','A2','C3','C4','CZ','F3','F4','F7','F8','FP1','FP2','FZ','O1','O2','P3','P4','PZ','T3','T4','T5','T6'];
const show=e=>e.replace('FP','Fp').replace('Z','z');
// порядок отображения: спереди назад, левое / средняя линия / правое полушарие
const ROWS=['FP1','F7','F3','T3','C3','T5','P3','O1','A1','FZ','CZ','PZ','FP2','F8','F4','T4','C4','T6','P4','O2','A2'];
const POS={FP1:[-.25,.78],FP2:[.25,.78],F7:[-.66,.48],F8:[.66,.48],F3:[-.35,.42],F4:[.35,.42],FZ:[0,.4],T3:[-.82,0],T4:[.82,0],C3:[-.41,0],C4:[.41,0],CZ:[0,0],T5:[-.66,-.48],T6:[.66,-.48],P3:[-.35,-.42],P4:[.35,-.42],PZ:[0,-.4],O1:[-.25,-.78],O2:[.25,-.78],A1:[-1.12,-.06],A2:[1.12,-.06]};
const hex=h=>[1,3,5].map(i=>parseInt(h.slice(i,i+2),16));
function mix(a,b,t){a=hex(a);b=hex(b);return a.map((v,i)=>Math.round(v+(b[i]-v)*t))}
const rgb=(c,o=1)=>`rgba(${c[0]},${c[1]},${c[2]},${o})`;
const div=(t,lo,mid,hi)=>t<0?mix(mid,lo,clamp(-t)):mix(mid,hi,clamp(t));
const tipEl=el('div',{id:'tip',role:'status'});document.body.append(tipEl);
function tip(e,h){tipEl.innerHTML=h;tipEl.style.opacity=1;const r=tipEl.getBoundingClientRect();
 tipEl.style.left=clamp(e.clientX+14,4,innerWidth-r.width-4)+'px';tipEl.style.top=(e.clientY-r.height-12<4?e.clientY+16:e.clientY-r.height-12)+'px'}
const untip=()=>tipEl.style.opacity=0;
function hot(n,h){n.addEventListener('pointermove',e=>tip(e,h));n.addEventListener('pointerleave',untip);n.setAttribute('tabindex',0);n.setAttribute('aria-label',h.replace(/<[^>]+>/g,' '));
 n.addEventListener('focus',()=>{const r=n.getBoundingClientRect();tip({clientX:r.left+r.width/2,clientY:r.top},h)});n.addEventListener('blur',untip)}
function canvas(c,h){const w=c.clientWidth||600,d=Math.min(devicePixelRatio||1,2);if(c.width!==Math.round(w*d)||c.height!==Math.round(h*d)){c.width=Math.round(w*d);c.height=Math.round(h*d)}c.style.height=h+'px';const x=c.getContext('2d');x.setTransform(d,0,0,d,0,0);x.clearRect(0,0,w,h);x.lineJoin='round';return[x,w,h]}
const FONT='"Source Sans Pro","Source Sans",system-ui,"Segoe UI",sans-serif';
function text(x,s,px,py,{size=13,color=css('--ink2'),align='left',weight=400,base='middle'}={}){x.font=`${weight} ${size}px ${FONT}`;x.fillStyle=color;x.textAlign=align;x.textBaseline=base;x.fillText(s,px,py)}
function headOutline(x,cx,cy,R,stroke){x.strokeStyle=stroke;x.lineWidth=1.5;x.beginPath();x.arc(cx,cy,R,0,7);x.stroke();
 x.beginPath();x.moveTo(cx-R*.12,cy-R*.99);x.lineTo(cx,cy-R*1.13);x.lineTo(cx+R*.12,cy-R*.99);x.stroke();
 for(const s of[-1,1]){x.beginPath();x.ellipse(cx+s*R*1.045,cy,R*.05,R*.16,0,0,7);x.stroke()}}
// карта головы: значения 21 электрода -> интерполяция по 19 точкам на коже головы
function headMap(c,vals,colour,h){const[x,w]=canvas(c,h),R=Math.min(w*.42,h*.43),cx=w/2,cy=h/2+R*.05,N=72;
 const off=document.createElement('canvas');off.width=off.height=N;const o=off.getContext('2d'),im=o.createImageData(N,N);
 const pts=E21.map((e,i)=>[...POS[e],vals[i],e]).filter(p=>p[3][0]!=='A');
 for(let j=0;j<N;j++)for(let i=0;i<N;i++){const u=(i+.5)/N*2-1,v=1-(j+.5)/N*2;let a=0,b=0;for(const p of pts){const q=1/(((u-p[0])**2+(v-p[1])**2)**1.5+.004);a+=q*p[2];b+=q}
  const k=(j*N+i)*4,cc=colour(a/b);im.data[k]=cc[0];im.data[k+1]=cc[1];im.data[k+2]=cc[2];im.data[k+3]=255}
 o.putImageData(im,0,0);x.save();x.beginPath();x.arc(cx,cy,R,0,7);x.clip();x.imageSmoothingQuality='high';x.drawImage(off,cx-R,cy-R,2*R,2*R);x.restore();
 headOutline(x,cx,cy,R,css('--ink2'));for(const p of pts){x.fillStyle=css('--ink');x.beginPath();x.arc(cx+p[0]*R,cy-p[1]*R,2.2,0,7);x.fill()}
 return{cx,cy,R}}
function headTip(c,geo,f){c.onpointermove=e=>{const g=geo(),r=c.getBoundingClientRect(),u=(e.clientX-r.left-g.cx)/g.R,v=(g.cy-e.clientY+r.top)/g.R;let b=null,d=.09;
 E21.forEach((n,i)=>{if(n[0]==='A')return;const q=(u-POS[n][0])**2+(v-POS[n][1])**2;if(q<d){d=q;b=i}});b==null?untip():tip(e,f(b))};c.onpointerleave=untip}
// шрифт страницы и высота фрейма
try{for(const s of parent.document.styleSheets){let r;try{r=s.cssRules}catch(e){continue}for(const q of r)if(q.constructor.name==='CSSFontFaceRule'&&/Source Sans/i.test(q.cssText)){const st=el('style');st.textContent=q.cssText.replace(/url\("(?!data:|http)([^"]+)"\)/g,(m,u)=>`url("${new URL(u,s.href||parent.document.baseURI)}")`);document.head.append(st)}}}catch(e){}
const redraw=[];let lastW=0;
function fit(){try{const f=window.frameElement;if(f)f.style.height=Math.ceil(root.getBoundingClientRect().height+2)+'px'}catch(e){}}
new ResizeObserver(()=>{if(root.clientWidth!==lastW){lastW=root.clientWidth;redraw.forEach(f=>f())}fit()}).observe(root);
document.fonts&&document.fonts.ready.then(()=>{redraw.forEach(f=>f());fit()});
