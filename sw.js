// Savak Field Form: keeps the app available offline, and receives KML files shared from Google Earth.
// The satellite map is NOT cached here: the app saves it in its own storage when you tap Download.
const CACHE='savak-field-v7';
const FILES=['./','index.html','manifest.webmanifest','icon-192.png','icon-512.png'];
self.addEventListener('install',e=>{e.waitUntil(caches.open(CACHE).then(c=>c.addAll(FILES)).then(()=>self.skipWaiting()))});
self.addEventListener('activate',e=>{e.waitUntil(caches.keys().then(ks=>Promise.all(ks.filter(k=>k!==CACHE&&k!=='savak-share').map(k=>caches.delete(k)))).then(()=>self.clients.claim()))});
self.addEventListener('fetch',e=>{const u=new URL(e.request.url);
 // "Share via > Savak Field" from Google Earth or Google Maps
 if(e.request.method==='POST'&&u.pathname.endsWith('/share-target')){
  e.respondWith((async()=>{try{const fd=await e.request.formData();const c=await caches.open('savak-share');let i=0;
    for(const f of fd.getAll('kml')){if(f&&f.size)await c.put(new Request('./__share/f'+(i++)),new Response(f))}
    const t=['title','text','url'].map(k=>fd.get(k)).filter(Boolean).join(' ');if(t)await c.put(new Request('./__share/text'),new Response(t))}catch(err){}
   return Response.redirect(new URL('./?shared=1',self.registration.scope).href,303)})());return}
 if(e.request.method!=='GET')return;
 if(u.origin!==location.origin||u.pathname.includes('/tiles/'))return;
 e.respondWith(fetch(e.request).then(r=>{if(r.ok){const copy=r.clone();caches.open(CACHE).then(c=>c.put(e.request,copy))}return r}).catch(()=>caches.match(e.request,{ignoreSearch:true}).then(r=>r||caches.match('index.html'))))});
