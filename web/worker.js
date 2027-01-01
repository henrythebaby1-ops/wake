// Runs the mapping engine (Python, through Pyodide) and the neural network (WebGPU) off the page.
import { openGPU, Net } from './nn.js'
const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/'
const PY = 'https://cdn.jsdelivr.net/pyodide/v314.0.8/full/', tell = (type, d = {}) => postMessage({ type, ...d })
let app, busy = false, frames = 0

/** Fetch the model once and keep it in the browser's storage. */
async function weights(url, onProgress) {
  const spec = await (await fetch(url + 'model.json', { cache: 'no-cache' })).json(), all = new Uint8Array(spec.bytes); let at = 0, got = 0
  const store = await caches.open('model-store').catch(() => null)
  const places = spec.parts.map((p, i) => { const s = at; at += spec.sizes[i]; return s })
  await Promise.all(spec.parts.map(async (p, i) => {
    const key = new URL(`${url}${p}?v=${spec.version}`, location.href).href
    for (let tries = 0; ; tries++) {
      let n = 0
      try {
        const hit = await store?.match(key), r = hit || await fetch(key); if (!r.ok) throw Error(`${p}: ${r.status}`)
        const rd = r.body.getReader(); for (let c; !(c = await rd.read()).done;) { all.set(c.value, places[i] + n); n += c.value.length; got += c.value.length; onProgress(got / spec.bytes, spec.bytes) }
        if (n !== spec.sizes[i]) throw Error(p + ' is incomplete')
        if (!hit) await store?.put(key, new Response(all.slice(places[i], places[i] + n))).catch(() => {})
        break
      } catch (e) { got -= n; await store?.delete(key); if (tries === 2) throw e }
    }
  }))
  for (const k of await store?.keys() ?? []) if (k.url.startsWith(new URL(url, location.href).href) && !k.url.endsWith('?v=' + spec.version)) store.delete(k)
  return [spec, all]
}

// folder under model/, and the picture size in patches of 14 pixels
const MODELS = { smallhd: ['small', [32, 24]], fast: ['small', [20, 15]], small: ['small', [24, 18]], base: ['base', [24, 18]], basehd: ['base', [32, 24]] }

async function start({ model, py }) {
  if (!await openGPU().then(d => d && (d.destroy(), true))) return tell('fail', { why: 'gpu' })
  let last = 0; const progress = (f, n) => { const now = performance.now(); if (f >= 1 || now - last > 100) { last = now; tell('progress', { f, bytes: n }) } }
  const python = (async () => {
    const { loadPyodide } = await import(PY + 'pyodide.mjs'), p = await loadPyodide({ indexURL: PY }); await p.loadPackage(['numpy', 'opencv-python'], { messageCallback: () => {} })
    p.FS.mkdirTree('/app/wake'); p.FS.writeFile('/app/wake/__init__.py', '')
    for (const [to, from] of [['wake/engine.py', py.engine], ['wake/wire.py', py.wire], ['wake/fuse.py', py.fuse], ['wake/weave.py', py.weave], ['wake/room.py', py.room], ['wake/people.py', py.people], ['wake/coach.py', py.coach], ['web.py', py.web]]) { const r = await fetch(from); if (!r.ok) throw Error(from); p.FS.writeFile('/app/' + to, await r.text()) }
    p.runPython('import sys; sys.path.insert(0, "/app")'); return p
  })()
  const first = weights(model + 'small/', progress); first.catch(() => {}); const p = await python; let net = null, now = '', early = first
  self.wakeLoad = async key => {
    const [dir, grid] = MODELS[key]; self.wakeGrid = grid; if (now === dir) return
    const [spec, raw] = await (dir === 'small' && early || weights(`${model}${dir}/`, progress)); early = null; net?.dev.destroy(); const dev = await openGPU(); if (!dev) throw Error('no graphics device')
    dev.lost.then(i => i.reason !== 'destroyed' && tell('fail', { why: 'lost' })); net = self.wakeNet = new Net(dev, spec.index, raw); now = dir
  }
  let finder = null                                              // finds people, only fetched when someone asks for it
  self.wakePeople = async (rgb, h, w) => {
    finder ||= (async () => { const o = await import(ORT + 'ort.wasm.min.mjs'); o.env.wasm.wasmPaths = ORT; o.env.wasm.numThreads = 1; return [o, await o.InferenceSession.create(new Uint8Array(await (await fetch(model + 'people.onnx')).arrayBuffer()))] })(); finder.catch(() => { finder = null })
    const [o, s] = await finder; return (await s.run({ picture: new o.Tensor('float32', rgb, [h, w, 3]) })).person.data
  }
  self.wakeEmit = m => typeof m === 'string' ? postMessage(m) : postMessage(m.buffer, [m.buffer])
  app = p.pyimport('web'); await app.load.callPromising(); tell('ready'); setInterval(() => tell('stats', { json: app.stats() }), 500)
  loop()
}

async function loop() {
  for (;;) { let did = false; try { did = await app.step.callPromising() } catch (e) { console.error(e) } await new Promise(r => setTimeout(r, did ? 0 : 15)) }
}

onmessage = ({ data: d }) => {
  if (d.type === 'start') start(d).catch(e => { console.error(e); tell('fail', { why: String(e.message || e) }) })
  else if (!app) return d.type === 'frame' && tell('seen')
  else if (d.type === 'frame') { let c = ''; try { c = app.frame(new Uint8Array(d.jpg), d.meta) } catch (e) { console.error(e) } tell('seen', { coach: c ? JSON.parse(c) : null }) }
  else if (d.type === 'command') app.command(d.do, d.on ?? d.key)
  else if (d.type === 'debug') tell('debug', { path: JSON.parse(app.debug()) })
}
