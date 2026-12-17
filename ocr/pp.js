/* Lector de placas: PP-OCRv4 (det + rec) con onnxruntime-web. Todo local, sin internet. */
(function(){
const G=typeof window!=="undefined"?window:self;const INW=typeof document==="undefined";const BASE=INW?new URL("./",location.href).href:new URL("ocr/",location.href).href;const mkc=(w,h)=>{if(INW)return new OffscreenCanvas(w,h);const c=document.createElement("canvas");c.width=w;c.height=h;return c};let ready=null,det,rec,dict,ortl;
async function getBuf(u){const r=await fetch(u);if(!r.ok)throw new Error("no se pudo cargar "+u.split("/").pop()+" ("+r.status+")");return new Uint8Array(await r.arrayBuffer())}
function loadScript(u){if(INW){importScripts(u);return Promise.resolve()}return new Promise((ok,no)=>{const s=document.createElement("script");s.src=u;s.onload=ok;s.onerror=()=>no(new Error("no se pudo cargar "+u.split("/").pop()));document.head.appendChild(s)})}
function load(prog){if(ready)return ready;ready=(async()=>{
 prog&&prog("Cargando motor de lectura…");if(!G.ort)await loadScript(BASE+"ort.min.js");
 ort.env.wasm.wasmPaths=BASE;ort.env.wasm.numThreads=1;ort.env.wasm.proxy=false;
 const opt={executionProviders:["wasm"],graphOptimizationLevel:"all"};
 const [d,r,k]=await Promise.all([getBuf(BASE+"det.onnx"),getBuf(BASE+"rec.onnx"),fetch(BASE+"keys.txt").then(x=>x.text())]);
 prog&&prog("Iniciando modelos…");det=await ort.InferenceSession.create(d,opt);rec=await ort.InferenceSession.create(r,opt);dict=[...k.split("\n")," "];return true})();
 ready.catch(()=>{ready=null});return ready}
const tick=()=>new Promise(r=>setTimeout(r,0));
function toCanvas(src,w,h){const c=mkc(w,h);const x=c.getContext("2d",{willReadFrequently:true});x.imageSmoothingQuality="high";x.drawImage(src,0,0,w,h);return c}
// detección: devuelve cajas orientadas en coordenadas de la imagen fuente
async function detect(src,long){
 const k=Math.min(1,long/Math.max(src.width,src.height));let w=Math.max(32,Math.ceil(src.width*k/32)*32),h=Math.max(32,Math.ceil(src.height*k/32)*32);
 const c=toCanvas(src,w,h),d=c.getContext("2d").getImageData(0,0,w,h).data,n=w*h,f=new Float32Array(3*n);
 const M=G.PPCFG||{};const dm=M.dmean||[0.485,0.456,0.406],ds=M.dstd||[0.229,0.224,0.225];for(let i=0;i<n;i++){f[i]=(d[4*i+2]/255-dm[0])/ds[0];f[n+i]=(d[4*i+1]/255-dm[1])/ds[1];f[2*n+i]=(d[4*i]/255-dm[2])/ds[2]}
 const out=await det.run({[det.inputNames[0]]:new ort.Tensor("float32",f,[1,3,h,w])});const p=out[det.outputNames[0]].data;
 const TH=M.th||0.3,lab=new Int32Array(n),stack=new Int32Array(n),boxes=[];let L=0;const rx=src.width/w,ry=src.height/h;
 for(let s=0;s<n;s++){if(lab[s]||p[s]<=TH)continue;L++;let sp=0,cnt=0;stack[sp++]=s;lab[s]=L;let sx=0,sy=0,sxx=0,syy=0,sxy=0;const pts=[];
  while(sp){const i=stack[--sp];const y=(i/w)|0,x=i-y*w;cnt++;pts.push(x,y);sx+=x;sy+=y;sxx+=x*x;syy+=y*y;sxy+=x*y;
   if(x>0){const j=i-1;if(!lab[j]&&p[j]>TH){lab[j]=L;stack[sp++]=j}}if(x<w-1){const j=i+1;if(!lab[j]&&p[j]>TH){lab[j]=L;stack[sp++]=j}}
   if(y>0){const j=i-w;if(!lab[j]&&p[j]>TH){lab[j]=L;stack[sp++]=j}}if(y<h-1){const j=i+w;if(!lab[j]&&p[j]>TH){lab[j]=L;stack[sp++]=j}}}
  if(cnt<12)continue;const mx=sx/cnt,my=sy/cnt,cxx=sxx/cnt-mx*mx,cyy=syy/cnt-my*my,cxy=sxy/cnt-mx*my;
  let th=0.5*Math.atan2(2*cxy,cxx-cyy);const el=Math.sqrt(Math.max(cxx,cyy)/Math.max(1e-6,Math.min(cxx,cyy)));
  // si es casi horizontal/vertical y poco inclinado, alinear a los ejes
  const ad=Math.abs(th)*180/Math.PI;if(ad<4)th=0;else if(ad>86)th=th>0?Math.PI/2:-Math.PI/2;if(el<1.4)th=0;
  const co=Math.cos(th),si=Math.sin(th);let u0=1e9,u1=-1e9,v0=1e9,v1=-1e9;
  for(let q=0;q<pts.length;q+=2){const dx=pts[q]-mx,dy=pts[q+1]-my;const u=dx*co+dy*si,v=-dx*si+dy*co;if(u<u0)u0=u;if(u>u1)u1=u;if(v<v0)v0=v;if(v>v1)v1=v}
  let bl=u1-u0+1,bw=v1-v0+1;if(Math.min(bl,bw)<3)continue;
  const dd=bl*bw*1.5/(2*(bl+bw));bl+=2*dd;bw+=2*dd;const cu=(u0+u1)/2,cv=(v0+v1)/2;
  const cx=mx+cu*co-cv*si,cy=my+cu*si+cv*co;
  // a coordenadas fuente (rx≈ry)
  boxes.push({cx:cx*rx,cy:cy*ry,l:bl*rx,w:bw*ry,th});}
 let hs=0;for(const b of boxes){const a=Math.abs(b.th)*180/Math.PI;if(a<12&&b.l/b.w>2.2)hs+=b.l*b.w}
 return {boxes,scale:k,hs:hs/(src.width*src.height)}}
function cropLine(src,b,flip){ // tira horizontal de 48 px de alto
 const along=b.l>=b.w?b.l:b.w,across=b.l>=b.w?b.w:b.l;let th=b.th;if(b.l<b.w)th+=Math.PI/2; // eje largo
 const H=48,s=H/across,W=Math.max(8,Math.min(2400,Math.round(along*s)));
 const c=mkc(W,H);const x=c.getContext("2d",{willReadFrequently:true});x.imageSmoothingQuality="high";x.fillStyle="#fff";x.fillRect(0,0,W,H);
 x.translate(W/2,H/2);x.scale(s,s);x.rotate(-th+(flip?Math.PI:0));x.translate(-b.cx,-b.cy);x.drawImage(src,0,0);return c}
async function recog(c){const W=c.width,H=c.height,d=c.getContext("2d").getImageData(0,0,W,H).data,n=W*H,f=new Float32Array(3*n);
 const M=G.PPCFG||{};const rn=M.rnorm!==false;for(let i=0;i<n;i++){f[i]=rn?(d[4*i+2]/255-.5)*2:d[4*i+2]/255;f[n+i]=rn?(d[4*i+1]/255-.5)*2:d[4*i+1]/255;f[2*n+i]=rn?(d[4*i]/255-.5)*2:d[4*i]/255}
 const o=await rec.run({[rec.inputNames[0]]:new ort.Tensor("float32",f,[1,3,H,W])});const t=o[rec.outputNames[0]],T=t.dims[1],C=t.dims[2],a=t.data;
 let prev=-1,s="",sum=0,cn=0;for(let i=0;i<T;i++){let bi=0,bv=-1e9;const o0=i*C;for(let j=0;j<C;j++){const v=a[o0+j];if(v>bv){bv=v;bi=j}}
  if(bi!==0&&bi!==prev){s+=dict[bi-1]??"";sum+=bv;cn++}prev=bi}
 return {text:s,conf:cn?sum/cn:0}}

function rotCanvas(src,deg,maxSide){const r=deg*Math.PI/180,ca=Math.abs(Math.cos(r)),sa=Math.abs(Math.sin(r));let W=Math.ceil(src.width*ca+src.height*sa),H=Math.ceil(src.width*sa+src.height*ca);
 const k=Math.min(1,(maxSide||4200)/Math.max(W,H));const c=mkc(Math.max(8,Math.round(W*k)),Math.max(8,Math.round(H*k)));const x=c.getContext("2d",{willReadFrequently:true});x.imageSmoothingQuality="high";x.fillStyle="#fff";x.fillRect(0,0,c.width,c.height);
 x.translate(c.width/2,c.height/2);x.scale(k,k);x.rotate(r);x.drawImage(src,-src.width/2,-src.height/2);return c}
// orientación dominante de líneas (módulo 90°), por gradientes
function estAngle(src){const k=640/Math.max(src.width,src.height),w=Math.round(src.width*k),h=Math.round(src.height*k);const c=mkc(w,h);const x=c.getContext("2d",{willReadFrequently:true});x.imageSmoothingQuality="high";x.drawImage(src,0,0,w,h);
 const d=x.getImageData(0,0,w,h).data,g=new Float32Array(w*h);for(let i=0;i<w*h;i++)g[i]=d[4*i]*.299+d[4*i+1]*.587+d[4*i+2]*.114;
 let S=0,C=0,T=0;for(let y=1;y<h-1;y++)for(let xx=1;xx<w-1;xx++){const i=y*w+xx,gx=g[i+1]-g[i-1],gy=g[i+w]-g[i-w],m=gx*gx+gy*gy;if(m<400)continue;const psi=Math.atan2(gy,gx)+Math.PI/2;S+=m*Math.sin(4*psi);C+=m*Math.cos(4*psi);T+=m}
 if(!T)return {a:0,conf:0};return {a:Math.atan2(S,C)/4*180/Math.PI,conf:Math.hypot(S,C)/T}}
async function quick(src,deg){const sm=rotCanvas(src,deg,1024);const r=await detect(sm,1024);return r.hs}
// src: canvas/bitmap grande. opts: {long, prog}
async function readCanvas(src,opts,prog){
 prog("Buscando texto…");await tick();const {boxes}=await detect(src,opts.long||1920);
 boxes.sort((a,b)=>a.cy-b.cy);const lines=[];let i=0;
 for(const b of boxes){i++;prog("Leyendo texto "+i+"/"+boxes.length+"…");if(i%4===0)await tick();
  const vert=Math.abs(b.th)>Math.PI/4;let r=await recog(cropLine(src,b,false));
  if(vert||r.conf<0.6){const r2=await recog(cropLine(src,b,true));if(r2.conf>r.conf)r=r2}
  if(r.text.trim())lines.push({text:r.text.trim(),conf:r.conf,cx:b.cx,cy:b.cy,l:b.l,w:b.w,th:b.th})}
 return lines}
const score=ls=>ls.reduce((a,l)=>a+(l.conf>=.85?Math.min(l.text.replace(/[^A-Za-z0-9]/g,"").length,40):0),0);
async function run(src,opts){opts=opts||{};await load(opts.prog);const prog=opts.prog||(()=>{});
 let best=null,bestRot=0;
 // 1) lectura directa (la mayoría de fotos están derechas)
 const ea=estAngle(src);const tilted=ea.conf>0.12&&Math.abs(ea.a)>7;
 if(!tilted){best=await readCanvas(src,opts,prog);if(score(best)>=60||opts.noRot)return best}
 // 2) probar giros: el ángulo estimado y múltiplos de 90°
 prog("Buscando la orientación del texto…");await tick();
 const base=tilted?-ea.a:0;const cands=tilted?[base,base+90,base-90,base+180]:[90,-90,180];
 let top=null,topS=-1;for(const d of cands){const sc=await quick(src,d);if(sc>topS){topS=sc;top=d}await tick()}
 const rot=await readCanvas(rotCanvas(src,top,4200),opts,prog);
 if(!best||score(rot)>score(best)){best=rot;bestRot=top}
 best.rot=bestRot;return best}
// agrupar cajas de la misma fila en líneas de texto (para que "ETIQUETA: valor" quede junto)
function rows(lines){const hs=lines.map(l=>Math.min(l.l,l.w));const avg=hs.reduce((a,b)=>a+b,0)/Math.max(1,hs.length);const out=[];
 for(const l of lines.slice().sort((a,b)=>a.cy-b.cy)){const h=Math.min(l.l,l.w);const g=out.find(r=>Math.abs(r.cy-l.cy)<Math.max(h,r.h)*0.45&&Math.abs(r.th-l.th)<0.2);
  if(g){g.items.push(l);g.cy=(g.cy*(g.items.length-1)+l.cy)/g.items.length}else out.push({cy:l.cy,th:l.th,h,items:[l]})}
 return out.map(r=>{r.items.sort((a,b)=>(a.cx-b.cx)*Math.cos(r.th)+(a.cy-b.cy)*Math.sin(r.th));return {text:r.items.map(i=>i.text).join(" "),conf:r.items.reduce((a,i)=>a+i.conf,0)/r.items.length,items:r.items}})}
G.PP={load,run,rows,base:BASE,_detect:detect};
})();
