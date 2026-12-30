import { Viewer, Stitcher, attitude } from './pano.js'
const $ = i => document.getElementById(i), root = document.documentElement, key = new URLSearchParams(location.search).get('k') || '', D = Math.PI / 180
const view = new Viewer($('pano')), phone = /Android|iPhone|iPad|Mobi/.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && /Mac/.test(navigator.platform))
let hush; const say = (m, stay) => { clearTimeout(hush); $('note').textContent = m; $('note').hidden = !m; if (m && !stay) hush = setTimeout(() => $('note').hidden = true, 5000) }
if (!view.gl) say('This browser can’t show 3D pictures. Try an up-to-date Chrome, Safari, Firefox or Edge.', true)
if (key) $('back').href = './?k=' + encodeURIComponent(key)
$('in').onclick = () => view.zoom(.75); $('out').onclick = () => view.zoom(1.33)
const el = (t, p = {}, ...c) => { const e = Object.assign(document.createElement(t), p); e.append(...c); return e }
const load = async blob => createImageBitmap(blob), get = async (u, o) => { const r = await fetch(u, { signal: AbortSignal.timeout(15000), ...o }); if (!r.ok) throw Error(r.status); return r }

// ---------------------------------------------------------------- tabs
const tabs = ['Street', 'Turn', 'Views']
function tab(n) { for (const t of tabs) { const on = t === n; $('t' + t).setAttribute('aria-selected', on); $('t' + t).tabIndex = on ? 0 : -1; $(t.toLowerCase()).hidden = !on } if (n === 'Views') list() }
for (const [i, t] of tabs.entries()) { $('t' + t).onclick = () => tab(t); $('t' + t).onkeydown = e => { const s = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (s) { const n = tabs[(i + s + 3) % 3]; tab(n); $('t' + n).focus() } } }

// ---------------------------------------------------------------- streets: Panoramax, an open street-picture service; no key, no account
const API = 'https://api.panoramax.xyz/api/search', STARTS = [['Strasbourg', 7.7508, 48.5818], ['Lyon', 4.827, 45.76], ['Brussels', 4.3524, 50.8467], ['Amsterdam', 4.8936, 52.3731], ['Marseille', 5.3698, 43.2965], ['Bordeaux', -.5695, 44.8412]]
let here = null, around = [], job = 0; const down = new Set(), host = f => new URL(f.assets.sd.href).host     // picture servers that didn't answer
const full = f => f.properties['pers:interior_orientation']?.field_of_view === 360
const gap = (a, b) => { const y = (b[1] - a[1]) * 111320, x = (b[0] - a[0]) * 111320 * Math.cos(a[1] * D); return [Math.hypot(x, y), Math.atan2(x, y)] }
async function near(lon, lat, m) { const dy = m / 111320, dx = dy / Math.cos(lat * D), r = await (await get(`${API}?limit=200&filter=${encodeURIComponent('field_of_view=360')}&bbox=${[lon - dx, lat - dy, lon + dx, lat + dy].map(v => v.toFixed(6))}`)).json(); return r.features.filter(full).map(f => ({ f, d: gap([lon, lat], f.geometry.coordinates)[0] })).sort((a, b) => a.d - b.d) }
async function go(lon, lat, name) {
  const me = ++job; say(`Looking for street pictures${name ? ' in ' + name : ''}`, true)
  try { for (const m of [60, 400, 2500]) { const r = await near(lon, lat, m); if (me !== job) return; for (let k = 0; k < 5; k++) { const q = r.find(q => !down.has(host(q.f))); if (!q) break; if (await stand(q.f)) return; if (me + k + 1 !== job) return } } say(down.size ? 'The pictures there aren’t loading right now. Try another place.' : 'No all-around street pictures there yet. Try a city in France, Belgium or the Netherlands.') } catch { if (me === job) say('The street picture service didn’t answer. Try again in a moment.') }
}
async function stand(f, yaw) {
  const me = ++job, az = f.properties['view:azimuth'] ?? 0; $('steps').replaceChildren(); say('Loading', true)
  try {
    const im = await load(await (await get(f.assets.sd.href)).blob()); if (me !== job) return true; const world = yaw ?? az * D; here = { f, az: az * D }; view.show(im, { yaw: world - here.az, keep: false }); say('')
    const who = f.providers?.find(p => p.roles?.includes('producer'))?.name || f.providers?.[0]?.name || 'a contributor', when = new Date(f.properties.datetime); $('by').replaceChildren(`Photo by ${who}, ${when.toLocaleDateString(undefined, { month: 'long', year: 'numeric' })}, ${(f.properties.license || '').replaceAll('-', ' ')}, on `, el('a', { href: 'https://panoramax.fr', textContent: 'Panoramax', target: '_blank', rel: 'noopener' }), '.')
    get(f.assets.hd.href, { signal: AbortSignal.timeout(60000) }).then(r => r.blob()).then(b => createImageBitmap(b, { resizeWidth: phone ? 4096 : 8192, resizeQuality: 'high' })).then(b => { if (me === job) { const { yaw, pitch, fov } = view; view.show(b, { keep: true }); Object.assign(view, { yaw, pitch, fov }) } }).catch(() => {})
    const at = f.geometry.coordinates, r = await near(...at, 30).catch(() => []); if (me !== job) return true; around = []
    for (const { f: g, d } of r) { if (d < 3 || d > 28 || g.id === f.id || down.has(host(g))) continue; const [, b] = gap(at, g.geometry.coordinates); if (around.some(a => Math.abs(Math.atan2(Math.sin(a.b - b), Math.cos(a.b - b))) < 40 * D)) continue; around.push({ g, d, b }); if (around.length > 5) break }
    $('steps').replaceChildren(...around.map(a => { const b = el('button', { ariaLabel: `Move ${Math.round(a.d)} metres`, onclick: () => stand(a.g, view.yaw + here.az) }); b.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M5 14l7-7 7 7"/></svg>'; a.el = b; return b })); return true
  } catch { if (me === job) { down.add(host(f)); say('That picture didn’t load. Try another place.') } return false }
}
view.onframe = () => { if (!here) return; for (const a of around) { if (!a.el) continue; const y = a.b - here.az, p = view.at(y, -Math.atan2(2.2, Math.min(a.d, 9))), q = view.at(y, -Math.atan2(2.2, a.d + 8)), ok = p && view.fov < 130; a.el.style.visibility = ok ? 'visible' : 'hidden'; if (ok) a.el.style.transform = `translate(${p[0]}px,${p[1]}px) rotate(${q ? Math.atan2(q[0] - p[0], p[1] - q[1]) : 0}rad)` } }
for (const [n, x, y] of STARTS) $('starts').append(el('button', { textContent: n, onclick: () => go(x, y, n) }))
$('starts').append(el('button', { textContent: 'Near me', onclick: () => navigator.geolocation ? navigator.geolocation.getCurrentPosition(p => go(+p.coords.longitude.toFixed(4), +p.coords.latitude.toFixed(4)), () => say('Location is off for this page.')) : say('This browser can’t share its location.') }))
$('find').onsubmit = async e => {
  e.preventDefault(); const q = $('place').value.trim(); if (!q) return; say('Searching', true)
  try { const [r] = await (await get('https://nominatim.openstreetmap.org/search?format=json&limit=1&q=' + encodeURIComponent(q))).json(); if (r) go(+r.lon, +r.lat, r.name || q); else say(`Nothing found for “${q}”.`) } catch { say('Place search didn’t answer. Try again in a moment.') }
}

// ---------------------------------------------------------------- turn: make a view of your own
let sense = null, stream = null, st = null, timer = 0, lastA = null, lastT = 0
addEventListener('deviceorientation', e => { if (e.beta === null) return; sense = attitude(e); $('gyro').hidden = false; if (view.attitude) view.attitude = sense })
const permit = async () => { try { await DeviceOrientationEvent?.requestPermission?.() } catch {} }
if (phone && window.DeviceOrientationEvent?.requestPermission) $('gyro').hidden = false
$('gyro').onclick = async () => { const on = !view.attitude; if (on) { await permit(); await new Promise(r => setTimeout(r, 200)); if (!sense) return say('This device didn’t share its movement.'); const f = sense[2]; view.yaw = view.yawTo = view.yaw - Math.atan2(f[0], -f[2]) } else { const f = view.turn(); view.yaw = view.yawTo = Math.atan2(-f[6], f[8]); view.pitch = view.pitchTo = Math.asin(-f[7]) } view.attitude = on ? sense : null; $('gyro').setAttribute('aria-pressed', on); $('gyro').textContent = on ? 'Look by dragging' : 'Look by moving the phone' }
const angle = (a, b) => Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])))
$('begin').onclick = async () => {
  $('turnErr').textContent = ''; await permit(); if (!navigator.mediaDevices) return $('turnErr').textContent = 'The camera needs a secure page.'
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1440 } } }) } catch (e) { return $('turnErr').textContent = e.name === 'NotAllowedError' ? 'Camera access is off. Allow it for this page in your browser settings.' : 'The camera didn’t open. Close other camera apps and try again.' }
  await new Promise(r => setTimeout(r, 400)); if (!sense) { stream.getTracks().forEach(t => t.stop()); return $('turnErr').textContent = phone ? 'Allow motion access when your phone asks, then try again.' : 'Turning needs a phone, which can feel its own movement. Open this page on your phone.' }
  $('cam').srcObject = stream; $('cam').hidden = false; await $('cam').play().catch(() => {}); st = new Stitcher(); document.body.classList.add('turning'); $('ring').hidden = false; lastA = null; timer = setInterval(shoot, 60)
}
let busy = false
async function shoot() {
  const v = $('cam'); if (!st || !v.videoWidth || !sense) return; const A = sense, now = performance.now(), speed = lastA ? angle(lastA[2], A[2]) / ((now - lastT) / 1000) : 9; lastA = A; lastT = now
  const far = Math.min(9, ...st.shots.map(s => angle(s.A[2], A[2]))), done = dial(A); $('turnSay').textContent = !st.shots.length ? 'Hold still' : speed > 1.4 ? 'Slower' : done >= 24 ? 'All the way around. Finish, or tilt up and down for more.' : 'Keep turning'
  if (busy || speed > .9 || far < 11 * D || st.shots.length >= 70) return; busy = true
  const k = Math.min(1, 1280 / Math.max(v.videoWidth, v.videoHeight)), w = Math.round(v.videoWidth * k), h = Math.round(v.videoHeight * k), c = el('canvas', { width: w, height: h }); c.getContext('2d').drawImage(v, 0, 0, w, h); if (st) st.add(c, A, w > h ? 66 : 52); navigator.vibrate?.(8); busy = false
}
function dial(A) {
  const c = $('dial').getContext('2d'), yaw = Math.atan2(A[2][0], -A[2][2]), got = new Set(st.shots.flatMap(s => { const y = Math.atan2(s.A[2][0], -s.A[2][2]) / D; return [-12, 0, 12].map(o => Math.floor(((y + o + 720) % 360) / 15)) })); c.clearRect(0, 0, 400, 400); c.lineWidth = 34
  for (let i = 0; i < 24; i++) { const a = i * 15 * D - yaw - Math.PI / 2; c.beginPath(); c.arc(200, 200, 160, a + .02, a + 15 * D - .02); c.strokeStyle = got.has(i) ? '#fff' : '#ffffff40'; c.stroke() }
  c.fillStyle = '#4c7bff'; c.beginPath(); c.moveTo(200, 70); c.lineTo(228, 116); c.lineTo(172, 116); c.fill(); return got.size
}
function stop() { clearInterval(timer); stream?.getTracks().forEach(t => t.stop()); stream = null; $('cam').hidden = true; $('cam').srcObject = null; document.body.classList.remove('turning'); $('ring').hidden = true }
$('quit').onclick = () => { stop(); st = null }
$('finish').onclick = async () => { const s = st; st = null; stop(); if (!s || s.shots.length < 3) return say('That was too short. Turn a little further.'); await make(s) }
export async function make(s) {
  say('Joining the pictures', true); await new Promise(r => setTimeout(r, 60)); s.solve(); let c; try { c = s.render() } catch { return say('This phone’s graphics chip couldn’t join the pictures.') }
  const f = s.shots[0].A[2]; here = null; around = []; $('steps').replaceChildren(); view.show(c, { yaw: Math.atan2(f[0], -f[2]) }); const blob = await new Promise(r => c.toBlob(r, 'image/jpeg', .9))
  await put({ id: crypto.randomUUID(), title: 'View, ' + new Date().toLocaleString(undefined, { day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' }), blob, flat: 0, at: Date.now() }); say('Your view is ready. It’s kept on this device.'); tab('Views'); return c
}

// ---------------------------------------------------------------- views kept on this device
const db = new Promise((ok, no) => { const r = indexedDB.open('half-awake', 1); r.onupgradeneeded = () => r.result.createObjectStore('views', { keyPath: 'id' }); r.onsuccess = () => ok(r.result); r.onerror = no })
const act = (m, f) => db.then(d => new Promise((ok, no) => { const r = f(d.transaction('views', m).objectStore('views')); r.onsuccess = () => ok(r.result); r.onerror = no })), put = v => act('readwrite', s => s.put(v)).catch(() => say('This view couldn’t be kept on this device.'))
$('addPhoto').onclick = () => $('photo').click()
$('photo').onchange = async () => { const f = $('photo').files[0]; $('photo').value = ''; if (!f) return; const b = await load(f).catch(() => null); if (!b) return say('That picture couldn’t be opened. Try a JPEG.'); const pano = Math.abs(b.width / b.height - 2) < .02 && b.width >= 2000, v = { id: crypto.randomUUID(), title: f.name.replace(/\.\w+$/, '').slice(0, 40), blob: f, flat: pano ? 0 : b.width > b.height ? 66 : 50, at: Date.now() }; await put(v); open(v.blob, v.flat); list() }
async function open(blob, flat) { const b = await load(blob).catch(() => null); if (!b) return say('That picture couldn’t be opened.'); job++; here = null; around = []; $('steps').replaceChildren(); say(''); view.show(b, { flat }) }
const urls = []
async function list() {
  const all = (await act('readonly', s => s.getAll()).catch(() => [])).sort((a, b) => b.at - a.at); while (urls.length) URL.revokeObjectURL(urls.pop())
  $('mine').replaceChildren(...all.map(v => { const u = URL.createObjectURL(v.blob); urls.push(u); let sure = 0
    const share = el('button', { textContent: 'Share', hidden: !gallery, onclick: () => send(v, share) }), del = el('button', { textContent: 'Delete', onclick: async () => { if (!sure) { sure = 1; del.textContent = 'Delete for good?'; setTimeout(() => { sure = 0; del.textContent = 'Delete' }, 3000); return } await act('readwrite', s => s.delete(v.id)); list() } })
    return el('li', {}, el('button', { className: 'open', ariaLabel: 'Open ' + v.title, onclick: () => open(v.blob, v.flat) }, el('img', { src: u, alt: '' })), el('div', {}, el('span', { textContent: v.title }), el('div', { className: 'acts' }, share, el('button', { textContent: 'Save', onclick: () => { el('a', { href: u, download: v.title.replace(/[^\w ,-]/g, '') + '.jpg' }).click() } }), del))) }))
  if (!all.length) $('mine').append(el('li', { className: 'none', textContent: 'Views you make by turning are kept here.' })); popular()
}
// ---------------------------------------------------------------- the shared gallery, when this page comes from a Mac running Wake
const gallery = root.dataset.gallery !== undefined, G = (p, q = '') => `gallery${p}?k=${encodeURIComponent(key)}${q}`; let me = 'x'; try { me = localStorage.halfAwake ||= crypto.randomUUID() } catch {}
$('shared').hidden = !gallery; $('shareNote').textContent = gallery ? 'Shared views stay on your Mac. An AI on your Mac checks each one first, and blocked pictures are never saved. It can make mistakes, so look before you share.' : 'The shared gallery isn’t open to the public yet. Views stay on this device.'
async function send(v, b) {
  b.disabled = true; b.textContent = 'Checking'
  try { const r = await fetch(G('', `&title=${encodeURIComponent(v.title)}&flat=${v.flat}`), { method: 'POST', body: v.blob }), d = await r.json(); if (r.ok) { b.textContent = 'Shared'; say('Shared. It passed the check.'); popular() } else { b.textContent = 'Share'; b.disabled = false; say(d.why || 'That didn’t work. Try again.') } } catch { b.textContent = 'Share'; b.disabled = false; say('Your Mac didn’t answer. Try again.') }
}
async function popular() {
  if (!gallery) return; const all = await get(G('', '&me=' + me)).then(r => r.json()).catch(() => null); if (!all) return
  $('popular').replaceChildren(...all.map(v => { const src = G('/' + v.id + '.jpg'), like = el('button', { textContent: `Like ${v.likes || ''}`, ariaPressed: String(v.mine), onclick: async () => { await fetch(G('/' + v.id + '/like', '&me=' + me), { method: 'POST' }); popular() } }), rep = el('button', { textContent: 'Report', onclick: async () => { await fetch(G('/' + v.id + '/report', '&me=' + me), { method: 'POST' }); say('Hidden. The owner of this Mac can look at it.'); popular() } })
    return el('li', {}, el('button', { className: 'open', ariaLabel: 'Open ' + v.title, onclick: () => get(src).then(r => r.blob()).then(b => open(b, v.flat)).catch(() => say('That view didn’t load.')) }, el('img', { src: G('/' + v.id + '.small.jpg'), alt: '' })), el('div', {}, el('span', { textContent: v.title }), el('div', { className: 'acts' }, like, rep, ...(v.owner ? [el('button', { textContent: 'Delete', onclick: async () => { await fetch(G('/' + v.id), { method: 'DELETE' }); popular() } })] : [])))) }))
  if (!all.length) $('popular').append(el('li', { className: 'none', textContent: 'Nothing shared yet.' }))
}
window.half = { view, Stitcher, make, stand, go, get here() { return here }, get around() { return around } }
if (phone) tab('Turn'); go(...STARTS[0].slice(1), STARTS[0][0])
