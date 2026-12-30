const V = 'wake-d4947abd3b14', FILES = ["./", "app.html", "half.html", "phone.html", "share.html", "walk.bin", "web/app.webmanifest", "web/full.js", "web/guide.js", "web/half.css", "web/half.html", "web/half.js", "web/home.html", "web/icons/192.png", "web/icons/512.png", "web/icons/apple.png", "web/icons/maskable.png", "web/live.js", "web/logo.svg", "web/map.js", "web/nn.js", "web/pano.js", "web/phone.html", "web/py/engine.py", "web/py/fuse.py", "web/py/web.py", "web/py/wire.py", "web/replay.js", "web/share.html", "web/shot.webp", "web/vendor/peerjs-LICENSE", "web/vendor/peerjs.min.js", "web/vendor/qrcode.js", "web/vendor/three-LICENSE", "web/vendor/three.core.min.js", "web/vendor/three.module.min.js", "web/viewer.css", "web/viewer.html", "web/viewer.js", "web/worker.js"]

// Keeps the demo working offline. The network comes first, so updates show at once.
addEventListener('install', e => e.waitUntil(caches.open(V).then(c => c.addAll(FILES)).then(() => skipWaiting())))
addEventListener('activate', e => e.waitUntil(caches.keys().then(k => Promise.all(k.filter(n => n.startsWith('wake-') && n !== V).map(n => caches.delete(n)))).then(() => clients.claim())))
addEventListener('fetch', e => {
  if (e.request.method !== 'GET' || !e.request.url.startsWith(registration.scope)) return
  if (/\/model\//.test(e.request.url)) return
  e.respondWith(fetch(e.request).catch(() => caches.open(V).then(c => c.match(e.request, { ignoreSearch: true }).then(r => r || (e.request.mode === 'navigate' ? c.match('./') : undefined))).then(r => r || Response.error())))
})
