// Turns one scanned object into a clean model made of squares, and lets you change it point by point.
import * as T from 'three'
import { FORMATS, write } from './formats.js'
const $ = id => document.getElementById(id), V = (...a) => new T.Vector3(...a), clamp = (x, a, b) => Math.min(b, Math.max(a, x))

/** All surface points within R of a spot: position, normal and colour, nine numbers each. */
export function gather(chunks, at, R, most = 90000) {
  const hits = []; let total = 0
  chunks.forEach(c => { if (c.ball.center.distanceTo(at) < c.ball.radius + R) { hits.push(c); total += c.n } })
  const out = [], step = Math.max(1, Math.floor(total / 900000))
  for (const c of hits) {
    const g = c.mesh.geometry.attributes, p = g.position.array, q = g.color.array, m = g.normal.array, e = c.mesh.matrix.elements, u = c.mesh.material.uniforms, lo = u.lo.value, ex = u.ext.value, k = 1 / (c.ms * 127)
    for (let i = 0; i < c.n; i += step) {
      const j = i * 4; if (!p[j + 3]) continue
      const a = lo.x + p[j] / 65535 * ex.x, b = lo.y + p[j + 1] / 65535 * ex.y, d = lo.z + p[j + 2] / 65535 * ex.z
      const x = e[0] * a + e[4] * b + e[8] * d + e[12], y = e[1] * a + e[5] * b + e[9] * d + e[13], z = e[2] * a + e[6] * b + e[10] * d + e[14]
      if ((x - at.x) ** 2 + (y - at.y) ** 2 + (z - at.z) ** 2 > R * R) continue
      const s = m[j], t = m[j + 1], w = m[j + 2]; out.push(x, y, z, (e[0] * s + e[4] * t + e[8] * w) * k, (e[1] * s + e[5] * t + e[9] * w) * k, (e[2] * s + e[6] * t + e[10] * w) * k, q[j], q[j + 1], q[j + 2])
    }
  }
  const n = out.length / 9; if (n <= most) return new Float32Array(out)
  const thin = new Float32Array(most * 9), f = n / most; for (let i = 0; i < most; i++) { const j = Math.floor(i * f) * 9; for (let k = 0; k < 9; k++) thin[i * 9 + k] = out[j + k] } return thin
}

function within(P, at, R) { const out = []; for (let o = 0; o < P.length; o += 9) if ((P[o] - at.x) ** 2 + (P[o + 1] - at.y) ** 2 + (P[o + 2] - at.z) ** 2 < R * R) for (let k = 0; k < 9; k++) out.push(P[o + k]); return new Float32Array(out) }

const FOLD = 2, HUE = 2.5, STEP = .6
/** Keep the thing that was clicked: drop floor and walls around it, then everything that isn't connected to it. */
export function isolate(P, at, R, clean = false) {
  const n = P.length / 9, gone = new Uint8Array(n), tol = R * .028, planes = []; let seed = 7; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647
  for (let round = clean ? 5 : 0; round < 5; round++) {                              // the largest flat surfaces, one after the other
    let best = null, most = n * .035
    for (let t = 0; t < 90; t++) {
      const i = Math.floor(rnd() * n) * 9; if (gone[i / 9]) continue; const a = P[i + 3], b = P[i + 4], c = P[i + 5], d = a * P[i] + b * P[i + 1] + c * P[i + 2]; let k = 0
      for (let j = 0; j < n; j += 7) { const o = j * 9; if (!gone[j] && Math.abs(a * P[o] + b * P[o + 1] + c * P[o + 2] - d) < tol && a * P[o + 3] + b * P[o + 4] + c * P[o + 5] > .8) k += 7 }
      if (k > most) { most = k; best = [a, b, c, d] }
    }
    if (!best) break
    const [a, b, c, d] = best, mine = []; let rim = 0
    for (let j = 0; j < n; j++) { const o = j * 9; if (!gone[j] && Math.abs(a * P[o] + b * P[o + 1] + c * P[o + 2] - d) < tol * 1.3 && a * P[o + 3] + b * P[o + 4] + c * P[o + 5] > .6) { mine.push(j); if ((P[o] - at.x) ** 2 + (P[o + 1] - at.y) ** 2 + (P[o + 2] - at.z) ** 2 > (R * .86) ** 2) rim++ } }
    const ahead = a * at.x + b * at.y + c * at.z - d > R * .07
    if (rim > mine.length * .06 && ahead) { planes.push(best); for (let j = 0; j < n; j++) { const o = j * 9, e = a * P[o] + b * P[o + 1] + c * P[o + 2] - d; if (e < tol * 1.6 && (e > -tol * 2 || b > .8)) gone[j] = 1 } }       // in front of it stands what was clicked, and it runs on past the edge: background
    else for (const j of mine) gone[j] = 2                                // part of the object: set aside, so the next surface can be found
  }
  const key = (x, y, z) => ((x + 512) * 1024 + y + 512) * 1024 + z + 512; let h = R / 20, cells
  for (let t = 0; t < 5; t++, h *= 1.3) {                                 // cells just big enough that neighbouring points of one surface touch
    cells = new Map(); let sum = 0
    for (let j = 0; j < n; j++) { if (gone[j] === 1) continue; const o = j * 9, k = key(Math.floor((P[o] - at.x) / h), Math.floor((P[o + 1] - at.y) / h), Math.floor((P[o + 2] - at.z) / h)); cells.has(k) ? cells.get(k).push(j) : cells.set(k, [j]); sum++ }
    if (sum / cells.size > 5) break
  }
  // walk outwards from the click; stepping across an inward crease or onto another colour costs, so a sofa ends at the floor
  const C = new Map(); let first = null, near = 1e9
  for (const [k, v] of cells) {
    const c = new Float64Array(9); for (const j of v) for (let i = 0; i < 9; i++) c[i] += P[j * 9 + i]; const l = Math.hypot(c[3], c[4], c[5]) || 1; for (let i = 0; i < 9; i++) c[i] /= i > 2 && i < 6 ? l : v.length; C.set(k, c)
    const d = (c[0] - at.x) ** 2 + (c[1] - at.y) ** 2 + (c[2] - at.z) ** 2; if (d < near) { near = d; first = k }
  }
  if (first === null) return { points: new Float32Array(0), planes, far: 0 }
  const cost = new Map([[first, 0]]), lanes = [[first]], keep = []                             // cheapest first, in lanes of rising cost
  for (let lane = 0; lane < lanes.length && lane <= 40; lane++) for (let i = 0; i < (lanes[lane]?.length || 0); i++) {
    const k = lanes[lane][i], c = C.get(k), have = cost.get(k); if (Math.floor(have * 40) !== lane || c.done) continue; c.done = true; keep.push(...cells.get(k))
    for (let x = -1; x < 2; x++) for (let y = -1; y < 2; y++) for (let z = -1; z < 2; z++) {
      const q = k + (x * 1024 + y) * 1024 + z, e = C.get(q); if (!e || e.done || q === k) continue
      const dx = e[0] - c[0], dy = e[1] - c[1], dz = e[2] - c[2], l = Math.hypot(dx, dy, dz) || 1, fold = -(dx * (e[3] - c[3]) + dy * (e[4] - c[4]) + dz * (e[5] - c[5])) / l, hue = Math.hypot(e[6] - c[6], e[7] - c[7], e[8] - c[8]) / 255
      const to = have + Math.max(0, fold - .25) * FOLD + Math.max(0, hue - .1) * HUE + STEP * l / R; if (to >= 1 || to >= (cost.get(q) ?? 9)) continue; cost.set(q, to); (lanes[Math.floor(to * 40)] ||= []).push(q)
    }
  }
  const far = keep.filter(j => (P[j * 9] - at.x) ** 2 + (P[j * 9 + 1] - at.y) ** 2 + (P[j * 9 + 2] - at.z) ** 2 > (R * .9) ** 2).length / keep.length, out = new Float32Array(keep.length * 9); keep.forEach((j, i) => out.set(P.subarray(j * 9, j * 9 + 9), i * 9)); return { points: out, planes, far }
}

/** The heading that lines the grid up with the object's own sides. */
function heading(P) {
  const bins = new Float32Array(90); for (let i = 0; i < P.length; i += 9) { const w = Math.hypot(P[i + 3], P[i + 5]); if (w > .6) bins[Math.floor((((Math.atan2(P[i + 5], P[i + 3]) * 180 / Math.PI) % 90) + 90) % 90)] += w }
  let best = 0, top = -1; for (let i = 0; i < 90; i++) { let s = 0; for (let d = -4; d <= 4; d++) s += bins[(i + d + 90) % 90] * (5 - Math.abs(d)); if (s > top) { top = s; best = i } } return (best + .5) * Math.PI / 180
}

/** Points -> closed mesh of squares. grid: how many squares along the longest side. box: straight sides only. */
export function squares(P, grid, box, planes = [], air = null) {
  const a = heading(P), cs = Math.cos(a), sn = Math.sin(a), n = P.length / 9, Q = new Float32Array(P.length), ax = [[], [], []]
  for (let i = 0; i < n; i++) { const o = i * 9; Q.set([P[o] * cs + P[o + 2] * sn, P[o + 1], -P[o] * sn + P[o + 2] * cs, P[o + 3] * cs + P[o + 5] * sn, P[o + 4], -P[o + 3] * sn + P[o + 5] * cs, P[o + 6], P[o + 7], P[o + 8]], o); for (let k = 0; k < 3; k++) ax[k].push(Q[o + k]) }
  const lo = [], hi = []; for (const v of ax) { v.sort((x, y) => x - y); lo.push(v[Math.floor(n * .006)]); hi.push(v[Math.min(n - 1, Math.floor(n * .994))]) }
  const under = planes.filter(p => p[1] > .85).map(p => (p[3] - p[0] * P[0] - p[2] * P[2]) / p[1]).filter(y => y < lo[1] && lo[1] - y < (hi[1] - lo[1]) * .35 + .1); if (under.length) lo[1] = Math.max(...under)      // it stands on something
  const size = hi.map((v, k) => Math.max(v - lo[k], 1e-3)), h = Math.max(...size) / grid, back = (x, y, z) => [x * cs - z * sn, y, x * sn + z * cs]
  if (box) return boxed(Q, lo, size, h, back)
  const pad = 2, N = size.map(v => Math.max(2, Math.ceil(v / h - 1e-6)) + 1 + pad * 2), o0 = lo.map((v, k) => v + (size[k] - (N[k] - 1 - pad * 2) * h) / 2 - pad * h), id = (x, y, z) => (x * N[1] + y) * N[2] + z, all = N[0] * N[1] * N[2], d = new Float32Array(all), w = new Float32Array(all), col = new Float32Array(all * 3), r = 1.6
  for (let i = 0; i < n; i++) {
    const o = i * 9, gx = (Q[o] - o0[0]) / h, gy = (Q[o + 1] - o0[1]) / h, gz = (Q[o + 2] - o0[2]) / h
    for (let x = Math.max(0, Math.ceil(gx - r)); x <= Math.min(N[0] - 1, gx + r); x++) for (let y = Math.max(0, Math.ceil(gy - r)); y <= Math.min(N[1] - 1, gy + r); y++) for (let z = Math.max(0, Math.ceil(gz - r)); z <= Math.min(N[2] - 1, gz + r); z++) {
      const X = x - gx, Y = y - gy, Z = z - gz, s = 1 - (X * X + Y * Y + Z * Z) / (r * r); if (s <= 0) continue
      const k = id(x, y, z), g = s * s; d[k] += g * (X * Q[o + 3] + Y * Q[o + 4] + Z * Q[o + 5]); w[k] += g; col[k * 3] += g * Q[o + 6]; col[k * 3 + 1] += g * Q[o + 7]; col[k * 3 + 2] += g * Q[o + 8]
    }
  }
  const mean = w.reduce((s, v) => s + v, 0) / Math.max(1, w.reduce((s, v) => s + (v > 0), 0)), known = new Uint8Array(all), f = new Float32Array(all).fill(1)
  for (let x = 0; x < N[0]; x++) for (let y = 0; y < N[1]; y++) for (let z = 0; z < N[2]; z++) {
    const k = id(x, y, z), out = x < pad || y < pad || z < pad || x >= N[0] - pad || y >= N[1] - pad || z >= N[2] - pad
    if (w[k] > mean * .06) { f[k] = clamp(d[k] / w[k], -1, 1); known[k] = 1; if (out && f[k] < 0) f[k] = .05 } else if (out) known[k] = 2; else f[k] = 0
  }
  if (air) for (let i = 0; i < air.length; i += 3) {                      // the camera looked straight through here, so it is empty
    const gx = Math.floor((air[i] * cs + air[i + 2] * sn - o0[0]) / h), gy = Math.floor((air[i + 1] - o0[1]) / h), gz = Math.floor((-air[i] * sn + air[i + 2] * cs - o0[2]) / h)
    for (let c = 0; c < 8; c++) { const x = gx + (c & 1), y = gy + (c >> 1 & 1), z = gz + (c >> 2); if (x < 0 || y < 0 || z < 0 || x >= N[0] || y >= N[1] || z >= N[2]) continue; const k = id(x, y, z); if (!known[k]) { known[k] = 2; f[k] = 1 } }
  }
  // Sides the camera never saw: the inside spreads until it meets seen surface or the object's own straight bounds
  for (let t = 0; t < grid * 5; t++) for (let x = pad; x < N[0] - pad; x++) for (let y = pad; y < N[1] - pad; y++) for (let z = pad; z < N[2] - pad; z++) { const k = id(x, y, z); if (!known[k]) f[k] = Math.max(-1, (f[k - 1] + f[k + 1] + f[k - N[2]] + f[k + N[2]] + f[k - N[1] * N[2]] + f[k + N[1] * N[2]]) / 6 - .09) }
  // surface nets: one corner per crossed cell, one square per crossed edge
  const at = new Int32Array(all).fill(-1), pos = [], tint = [], guess = [], quads = [], C = []; for (let i = 0; i < 8; i++) C.push([i & 1, i >> 1 & 1, i >> 2 & 1])
  for (let x = 0; x < N[0] - 1; x++) for (let y = 0; y < N[1] - 1; y++) for (let z = 0; z < N[2] - 1; z++) {
    const v = C.map(c => id(x + c[0], y + c[1], z + c[2])), s = v.map(k => f[k] < 0); if (s.every(b => b === s[0])) continue
    let m = 0, px = 0, py = 0, pz = 0, seen = 0, R = 0, G = 0, B = 0, W = 0
    for (let i = 0; i < 8; i++) { if (known[v[i]] === 1) seen++; R += col[v[i] * 3]; G += col[v[i] * 3 + 1]; B += col[v[i] * 3 + 2]; W += w[v[i]]; for (const b of [1, 2, 4]) { const j = i | b; if (i & b || s[i] === s[j]) continue; const t = clamp(f[v[i]] / (f[v[i]] - f[v[j]]), .02, .98); px += C[i][0] + (b === 1 ? t : 0); py += C[i][1] + (b === 2 ? t : 0); pz += C[i][2] + (b === 4 ? t : 0); m++ } }
    at[id(x, y, z)] = guess.length; pos.push(...back(o0[0] + (x + px / m) * h, o0[1] + (y + py / m) * h, o0[2] + (z + pz / m) * h)); guess.push(seen < 3 ? 1 : 0); tint.push(...(W > 0 ? [R / W, G / W, B / W] : [150, 150, 150]))
  }
  const S = [N[1] * N[2], N[2], 1]
  for (let x = 1; x < N[0] - 1; x++) for (let y = 1; y < N[1] - 1; y++) for (let z = 1; z < N[2] - 1; z++) { const k = id(x, y, z); for (let e = 0; e < 3; e++) { const q = k + S[e], a0 = f[k] < 0, b0 = f[q] < 0; if (a0 === b0) continue; const u = S[(e + 1) % 3], t = S[(e + 2) % 3], g = [at[k], at[k - u], at[k - u - t], at[k - t]]; if (g.includes(-1)) continue; quads.push(a0 ? g : g.reverse()) } }
  return whole({ pos, tint, guess, quads })
}

function boxed(Q, lo, size, h, back) {
  const N = size.map(v => clamp(Math.round(v / h), 1, 60)), pos = [], tint = [], guess = [], quads = [], ids = new Map()
  const buckets = new Map(), cell = Math.max(...size) / 12, K = (x, y, z) => [x, y, z].map(v => Math.floor(v / cell)).join(); for (let o = 0; o < Q.length; o += 9 * Math.max(1, Math.floor(Q.length / 9 / 20000))) { const k = K(Q[o], Q[o + 1], Q[o + 2]); buckets.has(k) ? buckets.get(k).push(o) : buckets.set(k, [o]) }
  const point = (i, j, k) => {
    const s = [i, j, k].join(); if (ids.has(s)) return ids.get(s); const p = [lo[0] + size[0] * i / N[0], lo[1] + size[1] * j / N[1], lo[2] + size[2] * k / N[2]]; let R = 0, G = 0, B = 0, W = 0
    for (let x = -1; x < 2; x++) for (let y = -1; y < 2; y++) for (let z = -1; z < 2; z++) for (const o of buckets.get(K(p[0] + x * cell, p[1] + y * cell, p[2] + z * cell)) || []) { const d = Math.hypot(Q[o] - p[0], Q[o + 1] - p[1], Q[o + 2] - p[2]); if (d < cell) { const w = (1 - d / cell) ** 4; R += w * Q[o + 6]; G += w * Q[o + 7]; B += w * Q[o + 8]; W += w } }
    ids.set(s, guess.length); pos.push(...back(...p)); guess.push(W > .02 ? 0 : 1); tint.push(...(W > .02 ? [R / W, G / W, B / W] : [150, 150, 150])); return guess.length - 1
  }
  for (let e = 0; e < 3; e++) { const u = (e + 1) % 3, v = (e + 2) % 3; for (const side of [0, 1]) for (let i = 0; i < N[u]; i++) for (let j = 0; j < N[v]; j++) { const q = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([s, t]) => { const c = []; c[e] = side * N[e]; c[u] = i + s; c[v] = j + t; return point(...c) }); quads.push(side ? q : q.reverse()) } }
  return whole({ pos, tint, guess, quads })
}

/** Drop loose crumbs, spread colours onto sides that were never seen, and list each point's neighbours. */
function whole({ pos, tint, guess, quads }) {
  const n = guess.length, up = Array.from({ length: n }, (_, i) => i), root = i => { while (up[i] !== i) i = up[i] = up[up[i]]; return i }; for (const q of quads) for (let i = 1; i < 4; i++) up[root(q[i])] = root(q[0])
  const count = new Map(); for (const q of quads) count.set(root(q[0]), (count.get(root(q[0])) || 0) + 1); const main = [...count].sort((a, b) => b[1] - a[1])[0]?.[0], map = new Int32Array(n).fill(-1), P = [], C = [], G = []
  for (const q of quads) if (root(q[0]) === main) for (const i of q) if (map[i] < 0) { map[i] = G.length; P.push(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]); C.push(tint[i * 3], tint[i * 3 + 1], tint[i * 3 + 2]); G.push(guess[i]) }
  const F = quads.filter(q => root(q[0]) === main).map(q => q.map(i => map[i])), near = G.map(() => new Set()); for (const q of F) q.forEach((a, i) => { near[a].add(q[(i + 1) % 4]); near[q[(i + 1) % 4]].add(a) })
  for (let t = 0; t < 12; t++) { const old = C.slice(); near.forEach((s, i) => { if (G[i]) for (let k = 0; k < 3; k++) { let v = 0; for (const j of s) v += old[j * 3 + k]; C[i * 3 + k] = v / s.size } }) }
  return { pos: new Float32Array(P), tint: new Float32Array(C), guess: Uint8Array.from(G), quads: F, near: near.map(s => [...s]) }
}

/** w: { chunks, unit, toast(text), save(blob, name) } */
export function modeler(w) {
  let own = null, air = null, ruler = null, metre = null, gl = null, scene, cam, mesh, wires, dots, ring, m = null, raw = null, cut = null, at = null, chosen = -1, hover = -1, undo = [], drag = null, live = false, dirty = true
  const view = { yaw: .6, pitch: .4, dist: 1, c: V() }, pane = $('modelView'), ptr = new Map(), P = V(), Q = V(); let spread = 0, edge = 1
  const unit = () => metre || w.unit                                     // world units in a metre, estimated from how high the phone is held
  function setup() {
    gl = new T.WebGLRenderer({ canvas: pane, antialias: true, alpha: true }); gl.outputColorSpace = T.LinearSRGBColorSpace; scene = new T.Scene(); cam = new T.PerspectiveCamera(40, 1, .01, 100)
    const sun = new T.DirectionalLight('#fff', 1.7); sun.position.set(.5, 1, .8); cam.add(sun); sun.target.position.set(0, 0, -1); cam.add(sun.target); scene.add(cam, new T.HemisphereLight('#fff', '#8a93a0', 1.9))
    const disc = document.createElement('canvas'); disc.width = disc.height = 64; const c = disc.getContext('2d'); c.beginPath(); c.arc(32, 32, 28, 0, 7); c.fillStyle = '#fff'; c.fill(); const round = new T.CanvasTexture(disc)
    mesh = new T.Mesh(new T.BufferGeometry(), new T.MeshLambertMaterial({ vertexColors: true, polygonOffset: true, polygonOffsetFactor: 1.5, polygonOffsetUnits: 2 })); wires = new T.LineSegments(new T.BufferGeometry(), new T.LineBasicMaterial({ color: '#4c7bff' }))
    dots = new T.Points(new T.BufferGeometry(), new T.PointsMaterial({ size: 8, sizeAttenuation: false, vertexColors: true, map: round, alphaTest: .5 })); ring = new T.Points(new T.BufferGeometry().setAttribute('position', new T.Float32BufferAttribute([0, 0, 0], 3)), new T.PointsMaterial({ size: 17, sizeAttenuation: false, color: '#ff6047', map: round, alphaTest: .5, depthTest: false })); ring.renderOrder = 3
    for (const o of [wires, dots]) o.material.onBeforeCompile = p => { p.vertexShader = p.vertexShader.replace('#include <project_vertex>', '#include <project_vertex>\ngl_Position.z-=.0035*gl_Position.w;') }          // drawn just in front of the surface they lie on
    for (const o of [mesh, wires, dots, ring]) { o.frustumCulled = false; scene.add(o) }
    listen()
  }
  function draw() {
    live = $('modeler').open; if (!live) return; requestAnimationFrame(draw); if (!dirty) return; dirty = false
    const b = pane.getBoundingClientRect(), k = Math.min(devicePixelRatio, 2); if (pane.width !== Math.round(b.width * k) || pane.height !== Math.round(b.height * k)) { gl.setPixelRatio(k); gl.setSize(b.width, b.height, false); cam.aspect = b.width / b.height }
    const c = Math.cos(view.pitch); cam.position.set(Math.sin(view.yaw) * c, Math.sin(view.pitch), Math.cos(view.yaw) * c).multiplyScalar(view.dist).add(view.c); cam.lookAt(view.c); cam.near = view.dist * .02; cam.far = view.dist * 20; cam.updateProjectionMatrix(); cam.updateMatrixWorld()
    const gap = edge / view.dist * b.height / (2 * Math.tan(cam.fov * Math.PI / 360)); const edit = $('modelEdit').checked; dots.visible = edit && m.guess.length < 1600; wires.visible = edit; wires.material.transparent = true; wires.material.opacity = dots.visible ? 1 : .35; dots.material.size = clamp(gap * .3, 3, 9) * k; ring.material.size = 15 * k; ring.visible = edit && (chosen >= 0 || hover >= 0); const i = chosen >= 0 ? chosen : hover; if (i >= 0) ring.position.fromArray(m.pos, i * 3); gl.render(scene, cam)
  }
  /** Hand the changed model to the screen. */
  function show(fresh) {
    if (fresh) {
      const ix = [], ln = [], seen = new Set(); for (const [a, b, c, d] of m.quads) ix.push(a, b, c, a, c, d); m.near.forEach((s, i) => { for (const j of s) if (i < j) ln.push(i, j) })
      const p = new T.BufferAttribute(m.pos, 3), plain = $('modelColour').checked ? null : 1, col = new Float32Array(m.tint.length); for (let i = 0; i < col.length; i++) col[i] = plain ? .86 : m.tint[i] / 255
      const dc = new Float32Array(col.length); m.guess.forEach((g, i) => dc.set(g ? [1, .55, .05] : [.36, .56, 1], i * 3))
      for (const o of [mesh, wires, dots]) { o.geometry.dispose(); o.geometry = new T.BufferGeometry(); o.geometry.setAttribute('position', p) } mesh.geometry.setIndex(ix); wires.geometry.setIndex(ln); mesh.geometry.setAttribute('color', new T.BufferAttribute(col, 3)); dots.geometry.setAttribute('color', new T.BufferAttribute(dc, 3))
      let sum = 0; for (let i = 0; i < ln.length; i += 2) sum += P.fromArray(m.pos, ln[i] * 3).distanceTo(Q.fromArray(m.pos, ln[i + 1] * 3)); edge = sum / (ln.length / 2)
      const g = m.guess.reduce((s, v) => s + v, 0), share = Math.round(100 * g / m.guess.length); $('modelGuess').textContent = share > 2 ? `${share}% is guessed, because the camera never saw that side. Edit points shows it in orange.` : 'The camera saw every side.'
    }
    mesh.geometry.attributes.position.needsUpdate = true; mesh.geometry.computeVertexNormals(); const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < m.pos.length; i++) { const k = i % 3; lo[k] = Math.min(lo[k], m.pos[i]); hi[k] = Math.max(hi[k], m.pos[i]) }
    const s = hi.map((v, k) => Math.round((v - lo[k]) / (ruler || unit()) * 100)); $('modelSize').textContent = `${m.guess.length} points, ${m.quads.length} squares. About ${s[0]} × ${s[2]} cm and ${s[1]} cm tall.`; if (document.activeElement !== $('modelHeight')) $('modelHeight').value = s[1]; $('modelUndo').disabled = !undo.length; dirty = true; return [lo, hi]
  }
  function make(again) {
    if (again) for (let R = +$('modelReach').value; ; R *= 1.4) {          // look further out while the object still runs past the edge
      raw = own ? within(own, at, R * unit()) : gather(w.chunks, at, R * unit()); const c = isolate(raw, at, R * unit(), !!own); cut = c; if (again === 'auto') $('modelReach').value = R
      if (again !== 'auto' || c.far < .12 || R > 1.6) break
    }
    if (cut.points.length < 9 * 200) return false
    m = squares(cut.points, +$('modelGrid').value, $('modelBox').checked, cut.planes, air); undo = []; chosen = hover = -1; if (m.quads.length < 6) return false
    const [lo, hi] = show(true); if (again) { view.c.set(...lo.map((v, k) => (v + hi[k]) / 2)); view.dist = Math.hypot(...hi.map((v, k) => v - lo[k])) * 1.75 } return true
  }
  const screen = i => { const b = pane.getBoundingClientRect(); P.fromArray(m.pos, i * 3).project(cam); return [(P.x + 1) / 2 * b.width, (1 - P.y) / 2 * b.height, P.z] }
  function pick(x, y) { if (!$('modelEdit').checked) return -1                                                   // the nearest point in front, within a finger's width
    let best = -1, d = 18; const n = V(), ray = new T.Raycaster(), b = pane.getBoundingClientRect(); ray.setFromCamera(new T.Vector2(x / b.width * 2 - 1, 1 - y / b.height * 2), cam); const hit = ray.intersectObject(mesh)[0], deep = hit ? hit.distance + view.dist * .05 : 1e9
    for (let i = 0; i < m.guess.length; i++) { const [a, c] = screen(i), e = Math.hypot(a - x, c - y); if (e < d && n.fromArray(m.pos, i * 3).distanceTo(cam.position) < deep) { d = e; best = i } } return best
  }
  /** How strongly each point follows the one being moved: along the net, fading out. */
  function follow(i) {
    const out = [[i, 1]], reach = spread; if (!reach) return out; const seen = new Map([[i, 0]]), todo = [i]; while (todo.length) { const a = todo.shift(), d = seen.get(a); if (d >= reach) continue; for (const b of m.near[a]) if (!seen.has(b)) { seen.set(b, d + 1); todo.push(b); const t = 1 - (d + 1) / (reach + 1); out.push([b, t * t * (3 - 2 * t)]) } } return out
  }
  const keep = () => { undo.push(m.pos.slice()); if (undo.length > 60) undo.shift() }
  function move(set, from, d) { for (const [i, k] of set) for (let a = 0; a < 3; a++) m.pos[i * 3 + a] = from[i * 3 + a] + d.getComponent(a) * k; show() }
  function listen() {
    const spot = e => { const b = pane.getBoundingClientRect(); return [e.clientX - b.left, e.clientY - b.top] }
    pane.addEventListener('contextmenu', e => e.preventDefault())
    pane.addEventListener('pointerdown', e => {
      pane.setPointerCapture(e.pointerId); ptr.set(e.pointerId, [e.clientX, e.clientY]); pane.focus({ preventScroll: true }); const [x, y] = spot(e), i = !e.button && !e.shiftKey && ptr.size === 1 ? pick(x, y) : -1; chosen = i; dirty = true
      if (i >= 0) { drag = { i, x: e.clientX, y: e.clientY, set: follow(i), from: m.pos.slice(), saved: false, scale: P.fromArray(m.pos, i * 3).sub(cam.position).dot(cam.getWorldDirection(Q)) * 2 * Math.tan(cam.fov * Math.PI / 360) / pane.getBoundingClientRect().height } } else drag = null
    })
    pane.addEventListener('pointermove', e => {
      const p = ptr.get(e.pointerId); if (!p) { const h = pick(...spot(e)); if (h !== hover) { hover = h; pane.style.cursor = h >= 0 ? 'move' : ''; dirty = true } return }
      const dx = e.clientX - p[0], dy = e.clientY - p[1]
      if (drag) { if (!drag.saved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 3) return; if (!drag.saved) { keep(); drag.saved = true } const r = V().setFromMatrixColumn(cam.matrixWorld, 0), u = V().setFromMatrixColumn(cam.matrixWorld, 1); move(drag.set, drag.from, r.multiplyScalar((e.clientX - drag.x) * drag.scale).addScaledVector(u, -(e.clientY - drag.y) * drag.scale)); return }
      if (ptr.size === 2) { const o = [...ptr.entries()].find(([k]) => k !== e.pointerId)[1], a = Math.hypot(p[0] - o[0], p[1] - o[1]), b = Math.hypot(e.clientX - o[0], e.clientY - o[1]); view.dist *= clamp(a / b, .8, 1.25) }
      else if (e.buttons & 2 || e.shiftKey) { const s = view.dist * .0012, r = V().setFromMatrixColumn(cam.matrixWorld, 0), u = V().setFromMatrixColumn(cam.matrixWorld, 1); view.c.addScaledVector(r, -dx * s).addScaledVector(u, dy * s) } else { view.yaw -= dx * .008; view.pitch = clamp(view.pitch + dy * .008, -1.5, 1.5) }
      p[0] = e.clientX; p[1] = e.clientY; dirty = true
    })
    for (const n of ['pointerup', 'pointercancel']) pane.addEventListener(n, e => { ptr.delete(e.pointerId); drag = null })
    pane.addEventListener('wheel', e => { e.preventDefault(); view.dist *= Math.exp(clamp(e.deltaY, -80, 80) * .002); dirty = true }, { passive: false })
    pane.addEventListener('keydown', e => {
      const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key]
      if ((e.key === '.' || e.key === ',') && $('modelEdit').checked) { chosen = (chosen + (e.key === '.' ? 1 : -1) + m.guess.length) % m.guess.length; dirty = true }
      else if (step) { e.preventDefault(); if (chosen < 0) { view.yaw += step[0] * .12; view.pitch = clamp(view.pitch + step[1] * .12, -1.5, 1.5); dirty = true } else { if (!e.repeat) keep(); const r = V().setFromMatrixColumn(cam.matrixWorld, 0), u = V().setFromMatrixColumn(cam.matrixWorld, 1), s = view.dist * .006; move(follow(chosen), m.pos.slice(), r.multiplyScalar(step[0] * s).addScaledVector(u, step[1] * s)) } }
    })
    $('modeler').addEventListener('keydown', e => { if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); $('modelUndo').click() } }); addEventListener('resize', () => { dirty = true })
    $('modelUndo').onclick = () => { if (undo.length) { m.pos.set(undo.pop()); show() } }
    const redo = again => () => { if (undo.length && !confirm('This rebuilds the model from the scan and drops the points you moved.')) return; if (!make(again)) w.toast('There is too little of it in the scan for that setting.') }
    $('modelReach').onchange = redo(true); $('modelGrid').onchange = redo(false); $('modelBox').onchange = redo(false); $('modelColour').onchange = () => show(true); $('modelEdit').onchange = () => { chosen = hover = -1; $('modelSpread').closest('label').hidden = !$('modelEdit').checked; dirty = true }; $('modelSpread').oninput = e => { spread = +e.target.value }
    $('modelType').replaceChildren(...Object.entries(FORMATS).map(([k, [name, use]]) => new Option(`${name}: ${use}`, k)))
    $('modelSave').onclick = () => { const k = $('modelType').value; w.save(write(k, m, ruler || unit(), view.c.toArray()), `wake-model.${k}`) }; $('modelHeight').onchange = e => { const cm = +e.target.value; let lo = 1e9, hi = -1e9; for (let i = 1; i < m.pos.length; i += 3) { lo = Math.min(lo, m.pos[i]); hi = Math.max(hi, m.pos[i]) } ruler = cm > 0 ? (hi - lo) / cm * 100 : null; show() }
    $('modelDone').onclick = () => $('modeler').close()
  }
  return {
    /** Build a model of whatever is at this spot in the world. */
    open(where, reach = .7, points = null, scale = null, empty = null) {
      own = points; air = empty; metre = scale; ruler = null; at = where.clone(); if (points) $('modelGrid').value = 22; if (!gl) setup(); spread = +$('modelSpread').value; $('modelReach').value = reach; $('modelBox').checked = false
      if (!make('auto')) return w.toast('There isn’t enough of that in the scan yet. Film it from closer, then try again.'), false
      if (!$('modeler').open) $('modeler').showModal(); dirty = true; pane.focus({ preventScroll: true }); if (!live) { live = true; requestAnimationFrame(draw) } return true
    },
    get m() { return m }, get cut() { return cut }, get raw() { return raw }, view, screen, get undo() { return undo.length }
  }
}
