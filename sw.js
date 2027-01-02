const V = 'wake-3a9e340d8ee3', FILES = ["./", "app.html", "half.html", "phone.html", "share.html", "walk.bin", "web/app.webmanifest", "web/formats.js", "web/full.js", "web/guess.js", "web/guide.js", "web/half.css", "web/half.js", "web/icons/192.png", "web/icons/512.png", "web/icons/apple.png", "web/icons/maskable.png", "web/live.js", "web/live.webp", "web/logo.svg", "web/look.css", "web/map.js", "web/model.js", "web/nn.js", "web/object.webp", "web/pano.js", "web/polish.js", "web/py/__pycache__/web.cpython-312.pyc", "web/py/coach.py", "web/py/engine.py", "web/py/fuse.py", "web/py/people.py", "web/py/room.py", "web/py/weave.py", "web/py/web.py", "web/py/wire.py", "web/replay.js", "web/shot.webp", "web/vendor/fonts/IBMPlexMono-LICENSE.txt", "web/vendor/fonts/SourceSans3-LICENSE.txt", "web/vendor/fonts/mono.woff2", "web/vendor/fonts/sans.woff2", "web/vendor/peerjs-LICENSE", "web/vendor/peerjs.min.js", "web/vendor/qrcode.js", "web/vendor/three-LICENSE", "web/vendor/three.core.min.js", "web/vendor/three.module.min.js", "web/viewer.css", "web/viewer.html", "web/viewer.js", "web/worker.js"]

// Keeps the demo working offline. The network comes first, so updates show at once.
addEventListener('install', e => e.waitUntil(caches.open(V).then(c => c.addAll(FILES)).then(() => skipWaiting())))
addEventListener('activate', e => e.waitUntil(caches.keys().then(k => Promise.all(k.filter(n => n.startsWith('wake-') && n !== V).map(n => caches.delete(n)))).then(() => clients.claim())))
addEventListener('fetch', e => {
  if (e.request.method !== 'GET' || !e.request.url.startsWith(registration.scope)) return
  if (/\/model\//.test(e.request.url)) return
  e.respondWith(fetch(e.request).catch(() => caches.open(V).then(c => c.match(e.request, { ignoreSearch: true }).then(r => r || (e.request.mode === 'navigate' ? c.match('./') : undefined))).then(r => r || Response.error())))
})
