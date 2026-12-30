// Draws a floor plan of the 3D world, and finds the way through it.

/**
 * s: { chunks, path, floors, floor, unit }. Returns the plan as grids seen from above, turned so that walls run straight.
 * Heights are measured from the floor under each keyframe's camera.
 */
export function survey(s) {
  const pts = [], turn = new Float64Array(45), n = new Int8Array(3)
  s.chunks.forEach((c, id) => {
    const g = c.mesh.geometry.attributes, p = g.position.array, q = g.color.array, m = g.normal.array, e = c.mesh.matrix.elements, u = c.mesh.material.uniforms, lo = u.lo.value, ex = u.ext.value, k = 1 / c.ms
    const ground = e[13] + (s.floors[id] ?? s.floor), max = Math.min(c.n, 24000)
    for (let i = 0; i < max; i++) {
      const j = i * 4; if (!p[j + 3]) continue
      const x = lo.x + p[j] / 65535 * ex.x, y = lo.y + p[j + 1] / 65535 * ex.y, z = lo.z + p[j + 2] / 65535 * ex.z
      n[0] = m[j]; n[1] = m[j + 1]; n[2] = m[j + 2]
      const nx = (e[0] * n[0] + e[4] * n[1] + e[8] * n[2]) * k / 127, ny = (e[1] * n[0] + e[5] * n[1] + e[9] * n[2]) * k / 127, nz = (e[2] * n[0] + e[6] * n[1] + e[10] * n[2]) * k / 127
      const h = (e[1] * x + e[5] * y + e[9] * z + e[13] - ground) / s.unit; if (h < -.6 || h > 2.6) continue
      pts.push(e[0] * x + e[4] * y + e[8] * z + e[12], e[2] * x + e[6] * y + e[10] * z + e[14], h, ny, q[j], q[j + 1], q[j + 2])
      if (Math.abs(ny) < .3) { const a = Math.atan2(nz, nx) * 180 / Math.PI; turn[Math.floor(((a % 90) + 90) % 90 / 2)]++ }
    }
  })
  let best = 0; for (let i = 0; i < 45; i++) if (turn[i] + turn[(i + 1) % 45] + turn[(i + 44) % 45] > turn[best] + turn[(best + 1) % 45] + turn[(best + 44) % 45]) best = i
  let a = (best * 2 + 1) * Math.PI / 180; if (a > Math.PI / 4) a -= Math.PI / 2
  const cs = Math.cos(a), sn = Math.sin(a), to = (x, z) => [x * cs + z * sn, -x * sn + z * cs], from = (x, z) => [x * cs - z * sn, x * sn + z * cs]
  // frame: everything but the furthest stray points, and always the whole path
  const N = pts.length / 7, X = [], Z = []; for (let i = 0; i < N; i += Math.ceil(N / 20000)) { const [x, z] = to(pts[i * 7], pts[i * 7 + 1]); X.push(x); Z.push(z) }
  X.sort((p, q) => p - q); Z.sort((p, q) => p - q); const cut = (v, f) => v[Math.min(v.length - 1, Math.max(0, Math.floor(v.length * f)))] ?? 0, P = s.path.map(p => to(p.x, p.z)), pad = .5 * s.unit
  const x0 = Math.min(cut(X, .004), ...P.map(p => p[0])) - pad, x1 = Math.max(cut(X, .996), ...P.map(p => p[0])) + pad, z0 = Math.min(cut(Z, .004), ...P.map(p => p[1])) - pad, z1 = Math.max(cut(Z, .996), ...P.map(p => p[1])) + pad
  const cell = Math.max(.05 * s.unit, Math.max(x1 - x0, z1 - z0) / 900), W = Math.max(1, Math.ceil((x1 - x0) / cell)), H = Math.max(1, Math.ceil((z1 - z0) / cell))
  const levels = new Uint16Array(W * H), hits = new Uint16Array(W * H), ground = new Float32Array(W * H * 4), things = new Float32Array(W * H * 4)
  for (let i = 0; i < N; i++) {
    const o = i * 7, [x, z] = to(pts[o], pts[o + 1]), gx = Math.floor((x - x0) / cell), gz = Math.floor((z - z0) / cell); if (gx < 0 || gz < 0 || gx >= W || gz >= H) continue
    const at = gz * W + gx, h = pts[o + 2], ny = pts[o + 3]
    if (Math.abs(ny) < .45 && h > .25) { levels[at] |= 1 << Math.floor(h / .25); hits[at]++ }
    const t = ny > .55 ? h < .22 ? ground : h < 1.5 ? things : null : null
    if (t) { t[at * 4] += pts[o + 4]; t[at * 4 + 1] += pts[o + 5]; t[at * 4 + 2] += pts[o + 6]; t[at * 4 + 3]++ }
  }
  // a wall is a cell with surface at many heights, counting its neighbours
  const wall = new Uint8Array(W * H), bits = v => { let c = 0; for (; v; v &= v - 1) c++; return c }
  for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const i = y * W + x; if (hits[i] && bits(levels[i] | levels[i - 1] | levels[i + 1] | levels[i - W] | levels[i + W]) >= 5) wall[i] = 1 }
  return { W, H, cell, x0, z0, to, from, wall, ground: fill(ground, W, H, 6), things: fill(things, W, H, 1), unit: s.unit }
}

/** Spread colours into small gaps. */
function fill(a, W, H, times) {
  for (let t = 0; t < times; t++) {
    const b = a.slice()
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) {
      const i = (y * W + x) * 4; if (a[i + 3]) continue; let r = 0, g = 0, c = 0, n = 0, k = 0
      for (const d of [-1, 1, -W, W, -W - 1, -W + 1, W - 1, W + 1]) { const j = i + d * 4; if (a[j + 3]) { r += a[j]; g += a[j + 1]; c += a[j + 2]; n += a[j + 3]; k++ } }
      if (k > 1) { b[i] = r; b[i + 1] = g; b[i + 2] = c; b[i + 3] = n }
    }
    a = b
  }
  return a
}

/** Paint a plan. opt: { path, me: {x, z, dir}, places, pick, route, dark, width, height, scale, title } in world coordinates. */
export function paint(canvas, m, opt) {
  const dpr = opt.scale || Math.min(devicePixelRatio, 2), w = opt.width, h = opt.height, c = canvas.getContext('2d'); canvas.width = w * dpr; canvas.height = h * dpr
  const ink = opt.dark ? '#f1f2f3' : '#17191c', paper = opt.dark ? '#17191b' : '#f3f4f4', blue = '#2f62e6', k = Math.min((w - 48) / m.W, (h - 72) / m.H), ox = (w - m.W * k) / 2, oy = (h - 24 - m.H * k) / 2
  c.scale(dpr, dpr); c.fillStyle = paper; c.fillRect(0, 0, w, h)
  const im = new ImageData(m.W, m.H), d = im.data, base = opt.dark ? [58, 62, 66] : [255, 255, 255], strong = opt.dark ? [232, 234, 236] : [38, 42, 47]
  for (let i = 0; i < m.W * m.H; i++) {
    const g = m.ground, t = m.things, j = i * 4; let col = null, mix = .35, src = null
    if (t[j + 3] > 1) { src = t; mix = .8 } else if (g[j + 3]) src = g
    if (src) col = base.map((b, q) => b + (src[j + q] / src[j + 3] - b) * mix)
    if (m.wall[i]) col = strong
    if (col) { d[j] = col[0]; d[j + 1] = col[1]; d[j + 2] = col[2]; d[j + 3] = 255 }
  }
  const tmp = document.createElement('canvas'); tmp.width = m.W; tmp.height = m.H; tmp.getContext('2d').putImageData(im, 0, 0); c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high'; c.drawImage(tmp, ox, oy, m.W * k, m.H * k)
  const px = (x, z) => { const [a, b] = m.to(x, z); return [ox + (a - m.x0) / m.cell * k, oy + (b - m.z0) / m.cell * k] }
  const line = (pts, col, wide, dash = []) => { if (pts.length < 2) return; c.beginPath(); pts.forEach((p, i) => { const q = px(p.x, p.z); i ? c.lineTo(...q) : c.moveTo(...q) }); c.strokeStyle = col; c.lineWidth = wide; c.lineCap = c.lineJoin = 'round'; c.setLineDash(dash); c.stroke(); c.setLineDash([]) }
  line(opt.path, blue + '66', 3); if (opt.route) line(opt.route, blue, 6)
  c.font = '600 13px -apple-system,BlinkMacSystemFont,Segoe UI,sans-serif'; c.textBaseline = 'middle'
  const pin = (p, name, on) => {
    const [x, y] = px(p.x, p.z); c.beginPath(); c.moveTo(x, y); c.bezierCurveTo(x - 4, y - 9, x - 10, y - 12, x - 10, y - 20); c.arc(x, y - 20, 10, Math.PI, 0); c.bezierCurveTo(x + 10, y - 12, x + 4, y - 9, x, y); c.fillStyle = on ? '#d9452b' : blue; c.fill(); c.beginPath(); c.arc(x, y - 20, 4, 0, 7); c.fillStyle = '#fff'; c.fill()
    if (!name) return; const tw = c.measureText(name).width, right = x + 16 + tw + 12 < w, tx = right ? x + 14 : x - 26 - tw; c.fillStyle = opt.dark ? '#23262a' : '#fff'; c.beginPath(); c.roundRect(tx, y - 32, tw + 12, 24, 8); c.fill(); c.fillStyle = ink; c.fillText(name, tx + 6, y - 19.5)
  }
  for (const p of opt.places) pin(p, p.name, p === opt.goal); if (opt.pick) pin(opt.pick, '', true)
  if (opt.me) { const [x, y] = px(opt.me.x, opt.me.z), [fx, fz] = m.to(...opt.me.dir), a = Math.atan2(fz, fx); c.save(); c.translate(x, y); c.rotate(a); c.beginPath(); c.moveTo(0, 0); c.arc(0, 0, 34, -.5, .5); c.closePath(); c.fillStyle = blue + '40'; c.fill(); c.restore(); c.beginPath(); c.arc(x, y, 9, 0, 7); c.fillStyle = '#fff'; c.fill(); c.beginPath(); c.arc(x, y, 6.5, 0, 7); c.fillStyle = blue; c.fill() }
  // scale bar: a round number of metres, as far as one camera can tell
  const metre = m.unit / m.cell * k, len = [.5, 1, 2, 5, 10, 20, 50].find(v => v * metre > 60) || 100; c.fillStyle = ink; c.fillRect(24, h - 24, len * metre, 3); c.fillRect(24, h - 30, 2, 9); c.fillRect(22 + len * metre, h - 30, 2, 9); c.fillText(`about ${len} m`, 34 + len * metre, h - 23)
  if (opt.title) { c.textAlign = 'right'; c.fillText(opt.title, w - 24, h - 23); c.textAlign = 'left' }
  return { world: (x, y) => { const [a, b] = m.from((x - ox) / k * m.cell + m.x0, (y - oy) / k * m.cell + m.z0); return { x: a, z: b } } }
}

/** Shortest way along where the camera has walked, then straight to the goal. All points are { x, y, z }. */
export function route(path, from, to, unit) {
  const flat = (a, b) => Math.hypot(a.x - b.x, a.z - b.z), n = path.length; if (n < 2) return [from, to]
  const near = p => { let b = 0; for (let i = 1; i < n; i++) if (flat(path[i], p) < flat(path[b], p)) b = i; return b }, a = near(from), z = near(to)
  const cost = new Float64Array(n).fill(Infinity), back = new Int32Array(n).fill(-1), done = new Uint8Array(n); cost[a] = 0
  for (;;) {
    let i = -1; for (let j = 0; j < n; j++) if (!done[j] && cost[j] < Infinity && (i < 0 || cost[j] < cost[i])) i = j
    if (i < 0 || i === z) break; done[i] = 1
    for (let j = 0; j < n; j++) { if (done[j]) continue; const d = flat(path[i], path[j]); if (Math.abs(i - j) === 1 || d < .7 * unit) { const c = cost[i] + d; if (c < cost[j]) { cost[j] = c; back[j] = i } } }
  }
  const way = []; for (let i = z; i >= 0; i = back[i]) way.unshift(path[i])
  // drop the first corner when it is already behind, and the last when the goal comes before it
  while (way.length > 1 && flat(from, way[1]) < flat(way[0], way[1])) way.shift()
  while (way.length > 1 && flat(to, way.at(-2)) < flat(way.at(-1), way.at(-2))) way.pop()
  return [from, ...way.filter(p => flat(p, from) > .15 * unit && flat(p, to) > .15 * unit), to]
}
