import * as T from 'three'
const $ = i => document.getElementById(i), clamp = (v, a, b) => Math.min(b, Math.max(a, v)), tabs = [0, 1, 2].map(i => $('t' + i)), panes = [0, 1, 2].map(i => $('p' + i))
let now = null, job = null, scale = 1, turn = 0

// ---- the stage ----
const gl = new T.WebGLRenderer({ canvas: $('view'), antialias: true, alpha: true }), scene = new T.Scene(), cam = new T.PerspectiveCamera(35, 1, .1, 1e5), look = { yaw: -.6, pitch: .45, dist: 300, c: new T.Vector3() }
const sun = new T.DirectionalLight('#fff', 2.1), fill = new T.DirectionalLight('#dfe8ff', .7); cam.add(sun, fill); sun.position.set(-.6, 1, .7); fill.position.set(1, .1, .3); scene.add(cam, new T.HemisphereLight('#fff', '#8d949c', 1.5))
const mesh = new T.Mesh(new T.BufferGeometry(), new T.MeshStandardMaterial({ vertexColors: true, roughness: .62, side: T.DoubleSide })), old = new T.Mesh(new T.BufferGeometry(), new T.MeshStandardMaterial({ color: '#e8883a', roughness: .8, flatShading: true, side: T.FrontSide })), inside = new T.Mesh(old.geometry, new T.MeshBasicMaterial({ color: '#d2293c', side: T.BackSide })); old.visible = inside.visible = false; let floor = null
const all = new T.Group(); all.rotation.x = -Math.PI / 2; all.add(mesh, old, inside); scene.add(all); let due = false
const draw = () => { if (!due) { due = true; requestAnimationFrame(() => { due = false; paint() }) } }
function paint() {
  const b = $('view').getBoundingClientRect(), k = Math.min(devicePixelRatio, 2); if (!b.width) return; gl.setPixelRatio(k); gl.setSize(b.width, b.height, false); cam.aspect = b.width / b.height
  const c = Math.cos(look.pitch); cam.position.set(Math.sin(look.yaw) * c, Math.sin(look.pitch), Math.cos(look.yaw) * c).multiplyScalar(look.dist / Math.min(1, cam.aspect * 1.1)).add(look.c); cam.near = look.dist * .01; cam.far = look.dist * 20; cam.lookAt(look.c); cam.updateProjectionMatrix(); gl.render(scene, cam)
}
new ResizeObserver(draw).observe($('stage'))
const pts = new Map(), v = $('view')
v.onpointerdown = e => { v.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]) }
v.onpointermove = e => {
  const p = pts.get(e.pointerId); if (!p) return; const dx = e.clientX - p[0], dy = e.clientY - p[1]
  if (pts.size === 2) { const o = [...pts].find(([k]) => k !== e.pointerId)[1]; look.dist *= clamp(Math.hypot(p[0] - o[0], p[1] - o[1]) / Math.max(1, Math.hypot(e.clientX - o[0], e.clientY - o[1])), .8, 1.25) } else { look.yaw -= dx * .008; look.pitch = clamp(look.pitch + dy * .008, -1.5, 1.5) }
  p[0] = e.clientX; p[1] = e.clientY; draw()
}
v.onpointerup = v.onpointercancel = e => pts.delete(e.pointerId)
v.addEventListener('wheel', e => { e.preventDefault(); look.dist *= Math.exp(clamp(e.deltaY, -80, 80) * .002); draw() }, { passive: false })
v.onkeydown = e => { const s = { ArrowLeft: [-.15, 0], ArrowRight: [.15, 0], ArrowUp: [0, .12], ArrowDown: [0, -.12] }[e.key]; if (s) { look.yaw += s[0]; look.pitch = clamp(look.pitch + s[1], -1.5, 1.5) } else if ('+='.includes(e.key)) look.dist *= .88; else if (e.key === '-') look.dist *= 1.14; else return; e.preventDefault(); draw() }

/** Read what the Mac sends: a header, then corners, the original's corners, normals, colours and the cut-out photo. */
function open(buf, stay) {
  const n = new DataView(buf).getUint32(0, true), h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))); let at = 4 + n; const cut = (K, k) => { const a = new K(buf, at, k); at += a.byteLength; return a }
  const P = cut(Float32Array, h.n * 3), B = cut(Float32Array, h.before * 3), N = cut(Int8Array, h.n * 3), C = cut(Uint8Array, h.n * 3), pic = cut(Uint8Array, h.photo)
  const g = new T.BufferGeometry(); g.setAttribute('position', new T.BufferAttribute(P, 3)); g.setAttribute('normal', new T.BufferAttribute(N, 3, true)); const lin = new Float32Array(C.length); for (let i = 0; i < C.length; i++) lin[i] = ((C[i] / 255 + .055) / 1.055) ** 2.4; g.setAttribute('color', new T.BufferAttribute(lin, 3)); mesh.geometry.dispose(); mesh.geometry = g; g.computeBoundingBox()
  old.geometry.dispose(); old.geometry = inside.geometry = new T.BufferGeometry(); if (h.before) { old.geometry.setAttribute('position', new T.BufferAttribute(B, 3)) } before(false)
  const b = g.boundingBox, c = b.getCenter(new T.Vector3()), r = b.getSize(new T.Vector3()).length(); if (!stay) { Object.assign(look, { yaw: h.kind === 'picture' ? -.35 : -.6, pitch: h.kind === 'picture' ? .2 : .45, dist: r * 1.75 }) } look.c.set(c.x, c.z, -c.y)
  if (floor) { scene.remove(floor); floor.geometry.dispose() } const step = 10 ** Math.floor(Math.log10(Math.max(r, 1e-6) / 2)), k = Math.ceil(r / step / 2) * 2; floor = new T.GridHelper(k * step, k, '#8b929a', '#8b929a'); floor.material.transparent = true; floor.material.opacity = .28; floor.position.set(c.x, b.min.z, -c.y); scene.add(floor)
  now = h; scale = 1; $('empty').hidden = true; $('photo').hidden = !h.photo; if (h.photo) { URL.revokeObjectURL($('photo').src); $('photo').src = URL.createObjectURL(new Blob([pic], { type: 'image/jpeg' })) } if (!stay) knobs(); facts(); draw()
}
function before(on) { old.visible = inside.visible = on; mesh.visible = !on; $('swap').setAttribute('aria-pressed', on); $('swap').textContent = on ? 'Show after' : 'Show before'; draw() }
$('swap').onclick = () => before(mesh.visible)

const mm = v => v >= 100 ? Math.round(v) : +v.toFixed(1)
function facts() {
  const h = now, t = h.n / 3; $('result').hidden = false; $('size').textContent = h.size.map(v => mm(v * scale)).join(' × ') + ' mm'; $('facts').textContent = `${t.toLocaleString()} triangles. ` + (h.solid ? `A closed solid, ${(h.volume * scale ** 3 / 1000).toLocaleString(undefined, { maximumSignificantDigits: 3 })} cm³, ready to print.` : 'Not a closed solid, so it can’t be printed as it is.')
  $('did').hidden = h.kind !== 'cad'; $('did').replaceChildren(...(h.note?.said || []).map(s => Object.assign(document.createElement('li'), { textContent: s }))); $('stl').disabled = !h.solid; $('swap').hidden = !h.before; $('fit').hidden = h.kind === 'words'; $('more').hidden = $('how').hidden = h.kind !== 'words'; if (h.recipe) $('recipe').value = h.recipe; $('long').value = mm(Math.max(...h.size) * scale)
}
function knobs() {
  $('knobs').replaceChildren(...(now.knobs || []).map(([name, value], i) => {
    const d = document.createElement('div'); d.className = 'knob'; const whole = Number.isInteger(value), step = whole ? 1 : .1, top = value > 0 ? Math.max(value * 2.5, whole ? 4 : 1) : 100, low = value < 0 ? value * 2.5 : 0; d.innerHTML = `<label for="k${i}"></label><input type="number" id="k${i}" step="${step}"><input type="range" min="${low}" max="${top}" step="${step}">`
    const [l, n, r] = d.children; l.textContent = name.replaceAll('_', ' '); r.setAttribute('aria-label', l.textContent); n.value = r.value = value; d.dataset.name = name; r.oninput = () => { n.value = r.value; tweak() }; n.onchange = () => { r.value = n.value; tweak() }; return d
  }))
}
let busy = false, again = false
async function tweak() {                                                  // rebuild while a slider moves, one at a time
  if (busy) { again = true; return } busy = true; const change = Object.fromEntries([...$('knobs').children].map(d => [d.dataset.name, +d.children[1].value]))
  await build({ recipe: now.recipe, change }, true); busy = false; if (again) { again = false; tweak() }
}
async function build(q, stay) {
  const r = await fetch('insomnia/build', { method: 'POST', body: JSON.stringify(q) }).catch(() => null); if (!r) return fail('Wake isn’t answering. Is it still running on this Mac?')
  if (r.ok) { fail(''); const k = now?.knobs; open(await r.arrayBuffer(), stay); if (stay) now.knobs = k } else fail(r.status === 422 ? 'That doesn’t work: ' + (await r.json()).error + '.' : 'That didn’t work. Try again.')
}
$('redo').onclick = () => build({ recipe: $('recipe').value }, false)
$('long').onchange = e => { const m = Math.max(...now.size); scale = clamp((+e.target.value || m) / m, 1e-3, 1e3); facts() }
for (const k of ['stl', 'obj']) $(k).onclick = () => { const a = document.createElement('a'); a.href = `insomnia/save/${now.id}.${k}?scale=${scale}`; a.download = ''; a.click() }

// ---- making ----
function fail(s) { $('err').textContent = s; $('err').hidden = !s }
function working(on) { $('work').hidden = !on; for (const e of document.querySelectorAll('form button, .chips button, .file input, #redo')) e.disabled = on; if (on) { $('say').textContent = 'Starting'; $('bar').firstChild.style.width = 0 } }
async function make(what, body, q = '') {
  if (job) return; fail(''); working(true); job = 'new'
  try {
    let r = await fetch(`insomnia/${what}${q}`, { method: 'POST', body }); if (!r.ok) throw Error(r.status === 409 ? await r.text() : r.status === 413 ? 'That file is too big. The limit is 100 MB.' : 'That didn’t start. Try again.'); job = (await r.json()).job
    for (;;) {
      await new Promise(f => setTimeout(f, 350)); r = await fetch('insomnia/job/' + job); if (!r.ok) throw Error('Wake was restarted. Try again.'); const j = await r.json()
      if ($('say').textContent !== j.text) $('say').textContent = j.text; $('bar').firstChild.style.width = Math.round(j.part * 100) + '%'
      if (j.error) throw Error(j.error); if (j.out) { open(await (await fetch('insomnia/model/' + j.out)).arrayBuffer(), false); break }
    }
  } catch (e) { fail(e instanceof TypeError ? 'Wake isn’t answering. Is it still running on this Mac?' : e.message === 'Stopped.' ? '' : e.message) }
  job = null; working(false)
}
$('halt').onclick = () => { if (job) fetch('insomnia/job/' + job, { method: 'DELETE' }); $('say').textContent = 'Stopping' }
const say = (ask, recipe) => ask.trim() ? make('words', JSON.stringify({ ask, recipe })) : fail('Say what you want to make.')
panes[0].onsubmit = e => { e.preventDefault(); say($('ask').value) }; $('more').onsubmit = e => { e.preventDefault(); say($('change').value, $('recipe').value) }
for (const f of [panes[0], $('more')]) f.onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.target.tagName === 'TEXTAREA') { e.preventDefault(); f.requestSubmit() } }
const chips = (to, list) => to.replaceChildren(...list.map(t => { const b = document.createElement('button'); b.type = 'button'; b.textContent = t; b.onclick = () => { $('ask').value = t; say(t) }; return b }))
chips($('ideas'), ['A phone stand', 'A toy car', 'A bookshelf with six shelves', 'A castle with tall towers'])
fetch('insomnia/designs').then(r => r.json()).then(l => chips($('designs'), l)).catch(() => { $('ready').hidden = true })
const load = [null, f => make('picture', f), f => make('cad', f, '?name=' + encodeURIComponent(f.name.slice(-120)))]
$('pic').onchange = $('cad').onchange = e => { const f = e.target.files[0]; if (f) load[e.target.id === 'pic' ? 1 : 2](f); e.target.value = '' }
function show(i, focus) { tabs.forEach((t, k) => { t.setAttribute('aria-selected', k === i); t.tabIndex = k === i ? 0 : -1; panes[k].hidden = k !== i }); turn = i; if (focus) tabs[i].focus() }
tabs.forEach((t, i) => { t.onclick = () => show(i); t.onkeydown = e => { const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); show((i + d + 3) % 3, true) } } })
addEventListener('dragover', e => { e.preventDefault(); document.querySelectorAll('.file').forEach(f => f.classList.add('over')) }); addEventListener('dragleave', () => document.querySelectorAll('.file').forEach(f => f.classList.remove('over')))
addEventListener('drop', e => { e.preventDefault(); document.querySelectorAll('.file').forEach(f => f.classList.remove('over')); const f = e.dataTransfer.files[0]; if (!f) return; const i = /\.(stl|obj)$/i.test(f.name) ? 2 : f.type.startsWith('image/') ? 1 : 0; if (!i) return fail('Drop a picture, or an STL or OBJ file.'); show(i); load[i](f) })
window.insomnia = { get now() { return now }, look, draw, make, show }
