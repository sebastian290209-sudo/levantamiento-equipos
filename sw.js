const V="lev-v16";
const CORE=["./","index.html","manifest.webmanifest","icon-192.png","icon-512.png","tess/tesseract.min.js","tess/worker.min.js","tess/tesseract-core-simd-lstm.wasm.js","tess/tesseract-core-lstm.wasm.js","tess/eng.traineddata.gz","tess/libheif-bundle.js","ocr/pp.js","ocr/pp-worker.js","ocr/ort.min.js","ocr/keys.txt"];
self.addEventListener("install",e=>{e.waitUntil(caches.open(V).then(c=>Promise.allSettled(CORE.map(u=>c.add(new Request(u,{cache:"reload"}))))).then(()=>self.skipWaiting()))});
self.addEventListener("activate",e=>{e.waitUntil(caches.keys().then(k=>Promise.all(k.filter(x=>x!==V).map(x=>caches.delete(x)))).then(()=>self.clients.claim()))});
const net=(req,ms)=>new Promise((ok,no)=>{const t=setTimeout(()=>no("timeout"),ms);fetch(req).then(r=>{clearTimeout(t);ok(r)},e=>{clearTimeout(t);no(e)})});
self.addEventListener("fetch",e=>{const r=e.request;if(r.method!=="GET")return;const u=new URL(r.url);
 if(r.mode==="navigate"||u.pathname.endsWith("/index.html")||u.pathname.endsWith("/sw.js")){e.respondWith(net(new Request(r,{cache:"no-cache"}),4000).then(res=>{if(res.ok){const cp=res.clone();caches.open(V).then(c=>c.put(r,cp))}return res}).catch(()=>caches.match(r,{ignoreSearch:true}).then(x=>x||caches.match("index.html"))));return}
 e.respondWith(caches.match(r,{ignoreSearch:true}).then(x=>x||fetch(r).then(res=>{if(res.ok&&u.origin===location.origin){const cp=res.clone();caches.open(V).then(c=>c.put(r,cp))}return res})))});
