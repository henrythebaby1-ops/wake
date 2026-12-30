// The map window and the 3D arrows that lead to a place.
import * as T from 'three'
import { survey, paint, route } from './map.js'
const $ = id => document.getElementById(id), near = a => Math.atan2(Math.sin(a), Math.cos(a))

function arrow(depth) {                                          // points along -z, lies flat
  const s = new T.Shape(); s.moveTo(0, .5); s.lineTo(.46, .02); s.lineTo(.17, .02); s.lineTo(.17, -.5); s.lineTo(-.17, -.5); s.lineTo(-.17, .02); s.lineTo(-.46, .02); s.closePath()
  const g = new T.ExtrudeGeometry(s, { depth, bevelEnabled: true, bevelSize: .025, bevelThickness: .025, bevelSegments: 3 }); g.translate(0, 0, -depth / 2); g.rotateX(-Math.PI / 2); return g
}
function chevron() {
  const s = new T.Shape(); s.moveTo(0, .3); s.lineTo(.42, -.12); s.lineTo(.42, -.36); s.lineTo(0, .06); s.lineTo(-.42, -.36); s.lineTo(-.42, -.12); s.closePath()
  const g = new T.ExtrudeGeometry(s, { depth: .12, bevelEnabled: true, bevelSize: .02, bevelThickness: .02, bevelSegments: 2 }); g.rotateX(-Math.PI / 2); return g
}

/** w: live getters from the viewer: chunks, path, floors, floor, unit, me() -> { p, q }, inside(), over, cam, toast(text), tell(guide), dark() */
export function guide(w) {
  const MANY = 40, blue = new T.Color('#2f62e6'), mat = new T.MeshLambertMaterial({ color: blue, transparent: true })
  const floor = new T.InstancedMesh(chevron(), mat, MANY), big = new T.Mesh(arrow(.16), new T.MeshLambertMaterial({ color: '#4c7bff' })), pin = new T.Group()
  const head = new T.Mesh(new T.SphereGeometry(.16, 28, 18), new T.MeshLambertMaterial({ color: '#d9452b' })), tip = new T.Mesh(new T.ConeGeometry(.115, .36, 28).rotateX(Math.PI), head.material); head.position.y = .5; tip.position.y = .22; pin.add(head, tip)
  const sun = new T.DirectionalLight('#fff', 2.2); sun.position.set(.4, 1, .3); w.over.add(floor, big, pin, sun, new T.HemisphereLight('#fff', '#667', 1.6)); floor.frustumCulled = false
  for (const o of [floor, big, pin]) o.visible = false; floor.renderOrder = 5; pin.traverse(o => o.renderOrder = 6); big.renderOrder = 7
  let goal = null, way = null, places = [], pick = null, plan = null, view = null, thought = 0, told = 0, words = ''
  const start = () => w.path.length ? { name: 'Start', x: w.path[0].x, y: w.path[0].y, z: w.path[0].z } : null
  const M = new T.Matrix4(), Q = new T.Quaternion(), A = new T.Vector3(), B = new T.Vector3(), F = new T.Vector3(), U = new T.Vector3(0, 1, 0), aim = new T.Vector3(0, 0, -1)

  // ---- map window
  const all = () => [start(), ...places].filter(Boolean)
  function draw() {
    if (!$('map').open) return; const box = $('plan').parentElement.getBoundingClientRect(), me = w.me(); F.set(0, 0, -1).applyQuaternion(me.q)
    view = paint($('plan'), plan, { width: box.width, height: box.height, dark: w.dark(), path: w.path, me: w.path.length && { x: me.p.x, z: me.p.z, dir: [F.x, F.z] }, places: all(), pick, goal, route: way })
  }
  function list() {
    $('places').replaceChildren(...all().map(p => { const li = document.createElement('li'), b = document.createElement('button'), s = document.createElement('span'); s.textContent = p.name; b.textContent = 'Go'; b.setAttribute('aria-label', 'Go to ' + p.name); b.onclick = () => go(p); li.append(s, b); return li }))
    $('spot').hidden = !pick; $('tapHint').hidden = !!pick
  }
  function open() {
    if (!w.path.length) return w.toast('Map a place first, then its floor plan appears here.')
    pick = null; plan = survey(w); $('map').showModal(); list(); draw(); $('closeMap').focus({ focusVisible: false })
  }
  $('plan').onclick = e => { const p = view.world(e.offsetX, e.offsetY); let near = w.path[0], d = 1e9; for (const q of w.path) { const k = Math.hypot(q.x - p.x, q.z - p.z); if (k < d) { d = k; near = q } }
    pick = { ...(d > 1.6 * w.unit ? { x: near.x, z: near.z } : p), y: near.y, name: 'the pin' }       // far from any walked path: use the closest spot on it
   ; $('placeName').value = ''; list(); draw(); $('placeName').focus() }
  $('spot').onsubmit = e => { e.preventDefault(); const name = $('placeName').value.trim(); if (!name) { $('placeName').focus(); return } places.push({ ...pick, name }); pick = null; list(); draw() }
  $('goPin').onclick = () => { const name = $('placeName').value.trim(); if (name) { pick.name = name; places.push(pick) } go(pick) }
  $('closeMap').onclick = () => $('map').close()
  $('savePlan').onclick = () => {
    const c = document.createElement('canvas'), k = plan.H / plan.W, wide = 1600; paint(c, plan, { width: wide, height: Math.max(500, Math.round(wide * Math.min(k, 1.5)) + 60), scale: 1, dark: false, path: w.path, places: all(), title: 'Made with Wake' })
    c.toBlob(b => save(b, `wake-map-${new Date().toISOString().slice(0, 10)}.png`))
  }
  addEventListener('resize', draw); $('map').addEventListener('click', e => { if (e.target === $('map')) $('map').close() })

  // ---- the way there
  function go(p) { goal = p; way = null; thought = 0; words = ''; if ($('map').open) $('map').close(); $('gps').setAttribute('aria-pressed', true); $('gps').textContent = 'Stop GPS'; $('way').hidden = false; aim.set(0, 0, -1).applyQuaternion(w.me().q) }
  function stop() { goal = way = null; for (const o of [floor, big, pin]) o.visible = false; $('way').hidden = true; $('gps').setAttribute('aria-pressed', false); $('gps').textContent = 'GPS'; w.tell(null) }
  $('gps').onclick = () => goal ? stop() : open(); $('mapButton').onclick = open

  const at = (s, out) => { let k = 0, d = s; for (; k < way.length - 2; k++) { const l = Math.hypot(way[k + 1].x - way[k].x, way[k + 1].z - way[k].z); if (d <= l) break; d -= l } const a = way[k], b = way[k + 1], l = Math.hypot(b.x - a.x, b.z - a.z) || 1; return out.set(a.x + (b.x - a.x) * Math.min(1, d / l), a.y + (b.y - a.y) * Math.min(1, d / l), a.z + (b.z - a.z) * Math.min(1, d / l)) }
  function frame(now, dt, still) {
    if (!goal || !w.path.length) return
    const u = w.unit, me = w.me(), low = w.floor
    if (now - thought > 300 || !way) { thought = now; way = route(w.path, { x: me.p.x, y: me.p.y, z: me.p.z }, goal, u); way.long = way.slice(1).reduce((s, p, i) => s + Math.hypot(p.x - way[i].x, p.z - way[i].z), 0) }
    const left = way.long; at(Math.min(1.3 * u, left), A); B.set(A.x - me.p.x, 0, A.z - me.p.z); if (B.lengthSq() > 1e-6) aim.lerp(B.normalize(), 1 - Math.exp(-dt * 6)).normalize()
    F.set(0, 0, -1).applyQuaternion(me.q); const off = near(Math.atan2(F.x, -F.z) - Math.atan2(aim.x, -aim.z)) * 180 / Math.PI, metres = left / u, here = metres < .7
    const say = here ? `You’re at ${goal.name}` : `${Math.abs(off) < 25 ? 'Straight ahead' : Math.abs(off) < 65 ? 'Bear ' + (off > 0 ? 'left' : 'right') : Math.abs(off) < 140 ? 'Turn ' + (off > 0 ? 'left' : 'right') : 'Turn around'}, about ${metres < 10 ? Math.round(metres * 2) / 2 : Math.round(metres)} m to ${goal.name}`
    if (say !== words) { words = say; $('way').textContent = say }
    // arrows on the floor, flowing towards the goal
    const gap = .55 * u, shift = still ? 0 : (now / 1000 * .7 * u) % gap; let n = 0
    for (let s = .45 * u + shift; s < left - .3 * u && n < MANY; s += gap) {
      at(s, A); at(s + .12 * u, B); const fade = Math.min(1, (s - .4 * u) / (.3 * u), (left - .3 * u - s) / (.3 * u) + .2, (MANY * gap - s) / u); if (fade <= .02) continue
      Q.setFromAxisAngle(U, Math.atan2(-(B.x - A.x), -(B.z - A.z))); A.y += low + .05 * u; floor.setMatrixAt(n++, M.compose(A, Q, B.setScalar(.42 * u * Math.max(.05, fade))))
    }
    floor.count = n; floor.instanceMatrix.needsUpdate = true; floor.visible = n > 0
    pin.visible = true; pin.position.set(goal.x, goal.y + low + (still ? 0 : Math.abs(Math.sin(now / 420)) * .1 * u), goal.z); pin.scale.setScalar(1.25 * u)
    // the big arrow: over the phone from outside, just ahead when looking through its eyes
    big.visible = !here; Q.setFromAxisAngle(U, Math.atan2(-aim.x, -aim.z))
    if (w.inside()) { F.set(0, 0, -1).applyQuaternion(w.cam.quaternion); B.set(0, 1, 0).applyQuaternion(w.cam.quaternion); big.position.copy(w.cam.position).addScaledVector(F, 1.5 * u).addScaledVector(B, -.42 * u); big.scale.setScalar(.42 * u) }
    else { big.position.copy(me.p); big.position.y += .52 * u; big.scale.setScalar(.6 * u) }
    big.quaternion.copy(Q)
    if (now - told > 120) { told = now; Q.copy(me.q).invert(); A.copy(aim).applyQuaternion(Q); B.copy(U).applyQuaternion(Q); const r = v => v.toArray().map(x => +x.toFixed(3)); w.tell({ dir: r(A), up: r(B), text: say, here }) }
  }
  return { frame, open, stop, go, clear() { if (goal) stop(); places = []; pick = null; if ($('map').open) $('map').close() }, get goal() { return goal } }
}

export function save(blob, name) { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 20000) }
