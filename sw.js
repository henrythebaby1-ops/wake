const V = 'wake-f9f4c9f03e33', FILES = ["./", "walk.bin", "web/app.webmanifest", "web/icons/192.png", "web/icons/512.png", "web/icons/apple.png", "web/icons/maskable.png", "web/logo.svg", "web/vendor/three-LICENSE", "web/vendor/three.core.min.js", "web/vendor/three.module.min.js", "web/viewer.css", "web/viewer.js"]

// Keeps the demo working offline. The network comes first, so updates show at once.
addEventListener('install', e => e.waitUntil(caches.open(V).then(c => c.addAll(FILES)).then(() => skipWaiting())))
addEventListener('activate', e => e.waitUntil(caches.keys().then(k => Promise.all(k.filter(n => n.startsWith('wake-') && n !== V).map(n => caches.delete(n)))).then(() => clients.claim())))
addEventListener('fetch', e => {
  if (e.request.method !== 'GET' || !e.request.url.startsWith(registration.scope)) return
  e.respondWith(fetch(e.request).catch(() => caches.open(V).then(c => c.match(e.request.mode === 'navigate' ? './' : e.request, { ignoreSearch: true })).then(r => r || Response.error())))
})
