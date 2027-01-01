// Live mapping without a server: this page takes the phone's pictures over WebRTC and maps them in a worker.
const LETTERS = 'ABCDEFGHJKMNPQRSTUVWXYZ23456789'                  // no look-alikes
export const ICE = { iceServers: [{ urls: 'stun:stun.l.google.com:19302' }] }
const script = src => new Promise((ok, no) => { const s = document.createElement('script'); s.src = src; s.onload = ok; s.onerror = () => no(Error('Could not load ' + src)); document.head.append(s) })
const here = p => new URL(p, import.meta.url).href

/** Why this browser cannot map, or null. */
export async function obstacle() {
  if (/Android|iPhone|iPad|Mobi/.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && /Mac/.test(navigator.platform))) return 'Phones and tablets can’t build the 3D world. Open this page on a computer, and use this device as the camera.'
  const chrome = 'Open this page in an up-to-date Chrome or Edge on a computer.'
  if (!navigator.gpu || !('Suspending' in WebAssembly)) return 'This browser can’t build the 3D world. ' + chrome
  const a = await navigator.gpu.requestAdapter().catch(() => null)
  if (!a || !a.features.has('shader-f16')) return 'This computer’s graphics chip can’t run the 3D model. Try another computer, or watch the test.'
  return null
}

function qr(text) {
  const q = window.qrcode(0, 'M'); q.addData(text); q.make(); const n = q.getModuleCount(); let d = ''
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) if (q.isDark(y, x)) d += `M${x} ${y}h1v1h-1z`
  return 'data:image/svg+xml,' + encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${n} ${n}" shape-rendering="crispEdges"><path d="${d}"/></svg>`)
}

/**
 * handle(message, buffer, offset) and binary(buffer) draw what the engine says.
 * on: { progress(fraction, bytes), ready(), code(code, link, picture), offline(isOff), fail(why) }
 */
export async function live({ handle, binary, on }) {
  const worker = new Worker(here('worker.js'), { type: 'module' }); let guide = null, ready = false, queue = ['coma', 'sleepy'].some(k => new URLSearchParams(location.search).has(k)), conn = null, heard = 0, state = {}, waiting = 0
  const reply = d => { if (conn?.open) conn.send(JSON.stringify(d)) }
  worker.onerror = e => on.fail(e.message || 'worker')
  worker.onmessage = ({ data: d }) => {
    if (typeof d === 'string') return handle(JSON.parse(d))
    if (d instanceof ArrayBuffer) return binary(d)
    if (d.type === 'seen') { waiting = Math.max(0, waiting - 1); reply({ state: ready ? state.state || 'waiting' : 'loading', keyframes: state.keyframes || 0, guide, coach: d.coach }) }
    else if (d.type === 'stats') { state = JSON.parse(d.json); handle({ ...state, phone: !!conn?.open && performance.now() - heard < 3000 }) }
    else if (d.type === 'progress') on.progress(d.f, d.bytes)
    else if (d.type === 'ready') { if (!ready) { ready = true; on.ready() } }
    else if (d.type === 'fail') on.fail(d.why)
  }
  worker.postMessage({ type: 'start', model: here('../model/'), py: { engine: here('py/engine.py'), wire: here('py/wire.py'), fuse: here('py/fuse.py'), weave: here('py/weave.py'), room: here('py/room.py'), people: here('py/people.py'), coach: here('py/coach.py'), web: here('py/web.py') } })

  await Promise.all([script(here('vendor/peerjs.min.js')), script(here('vendor/qrcode.js'))])
  const picture = data => {
    if (!(data instanceof ArrayBuffer) || data.byteLength < 8 || data.byteLength > 2 ** 20) return
    const n = new DataView(data).getUint32(0, true); if (n > 4096 || n + 4 >= data.byteLength) return
    let meta; try { meta = JSON.parse(new TextDecoder().decode(new Uint8Array(data, 4, n))) } catch { return }
    if (meta.sound) { heard = performance.now(); return handle({ type: 'sound' }, data, 4 + n) }
    if (waiting > (queue ? 12 : 3)) return                           // the engine is behind; newer pictures matter more
    heard = performance.now(); waiting++; handle({ type: 'video' }, data, 4 + n)
    const jpg = data.slice(4 + n); worker.postMessage({ type: 'frame', jpg, meta: JSON.stringify(meta) }, [jpg])
  }
  const own = (jpg, meta) => { if (waiting > (queue ? 12 : 3)) return; waiting++; const h = new Uint8Array(jpg.slice(0)); handle({ type: 'video' }, h.buffer, 0); worker.postMessage({ type: 'frame', jpg, meta: JSON.stringify(meta) }, [jpg]) }
  const host = () => {
    const code = [...crypto.getRandomValues(new Uint32Array(8))].map(v => LETTERS[v % LETTERS.length]).join('')
    const link = new URL('phone.html#' + code, location.href.split(/[?#]/)[0]).href; let peer = new window.Peer('wake-' + code, { config: ICE })
    peer.on('open', () => { on.code(code.slice(0, 4) + ' ' + code.slice(4), link, qr(link)); on.offline(false) })
    peer.on('connection', c => c.on('open', () => {
      if (conn?.open && conn !== c && conn.peer !== c.peer && performance.now() - heard < 3000) { c.send(JSON.stringify({ busy: true })); setTimeout(() => c.close(), 500); return }
      if (conn && conn !== c) conn.close(); conn = c; heard = performance.now(); waiting = 0; on.linked()
      c.on('data', d => c === conn && picture(d)); c.on('close', () => { if (c === conn) conn = null })
    }))
    peer.on('disconnected', () => { if (!peer.destroyed) setTimeout(() => peer.destroyed || peer.reconnect(), 2000) })
    peer.on('error', e => {
      if (e.type === 'unavailable-id' || e.type === 'invalid-id') { peer.destroy(); host() }
      else if (['network', 'server-error', 'socket-error', 'socket-closed'].includes(e.type)) { if (!conn) on.offline(true); if (peer.destroyed) setTimeout(host, 3000) }
    })
  }
  host()
  return { picture: own, send: d => { if (d.do === 'coma' || d.do === 'sleepy') queue = d.on; if (d.do === 'guide') guide = d.guide; else worker.postMessage({ type: 'command', ...d }) } }
}
