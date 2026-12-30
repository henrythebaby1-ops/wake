// Panoramas: a viewer that zooms from a detail out to a tiny planet, and a stitcher for turning with a phone.
// World axes: x right of the view's centre, y up, -z towards the centre. Pictures are equirectangular.
const VS = '#version 300 es\nin vec2 p;out vec2 q;void main(){q=p;gl_Position=vec4(p,0,1);}'
function program(gl, fs) {
  const g = gl.createProgram(); for (const [t, s] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, fs]]) { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(o)); gl.attachShader(g, o) }
  gl.bindAttribLocation(g, 0, 'p'); gl.linkProgram(g); const u = {}; for (let i = gl.getProgramParameter(g, gl.ACTIVE_UNIFORMS); i--;) { const n = gl.getActiveUniform(g, i).name; u[n] = gl.getUniformLocation(g, n) } return { g, u }
}
function quad(gl) { gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0) }
function texture(gl, repeat, mip) { const t = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, t); for (const [k, v] of [[gl.TEXTURE_WRAP_S, repeat ? gl.REPEAT : gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_MIN_FILTER, mip ? gl.LINEAR_MIPMAP_LINEAR : gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR]]) gl.texParameteri(gl.TEXTURE_2D, k, v); return t }

export class Viewer {
  constructor(canvas) {
    const gl = this.gl = canvas.getContext('webgl2', { alpha: false, antialias: false }); this.canvas = canvas; if (!gl) return
    // one projection family: d=0 is an ordinary lens, d=1 is stereographic, which turns into a small planet when zoomed far out
    this.p = program(gl, `#version 300 es
precision highp float;in vec2 q;out vec4 o;uniform sampler2D a,b;uniform mat3 R;uniform vec2 s;uniform float d,mixed,fa,fb;
vec3 look(sampler2D t,vec3 v,float f){
  if(f>0.){vec2 k=v.z<-.05?v.xy/-v.z:vec2(9);vec2 z=vec2(textureSize(t,0));vec2 uv=vec2(.5+k.x*f,.5-k.y*f*z.x/z.y);vec2 e=smoothstep(vec2(0),vec2(.004),uv)*smoothstep(vec2(0),vec2(.004),1.-uv);return mix(vec3(.09,.098,.106),texture(t,uv).rgb,e.x*e.y);}
  vec2 uv=vec2(atan(v.x,-v.z)/6.2831853+.5,.5-asin(clamp(v.y,-1.,1.))/3.1415927);float w=fract(uv.x+.5)-.5;vec2 dx=dFdx(uv),dy=dFdy(uv);dx.x=abs(dFdx(w))<abs(dx.x)?dFdx(w):dx.x;dy.x=abs(dFdy(w))<abs(dy.x)?dFdy(w):dy.x;
  return textureGrad(t,uv,dx*.8,dy*.8).rgb;}
void main(){vec2 k=q*s;float r2=dot(k,k),c=d+1.;float t=(c*d+sqrt(max(0.,c*c+r2*(1.-d*d))))/(c*c+r2);  // point on the unit sphere seen from d behind its centre
  vec3 v=normalize(vec3(k*t,-(c*t-d)));v=R*v;vec3 x=look(a,v,fa);if(mixed<1.)x=mix(look(b,v,fb),x,mixed);o=vec4(x,1);}`)
    quad(gl); this.tex = [texture(gl, true, true), texture(gl, true, true)]; this.kind = [0, 0]; for (const t of this.tex) { gl.bindTexture(gl.TEXTURE_2D, t); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([23, 25, 27, 255])); gl.generateMipmap(gl.TEXTURE_2D) }
    this.yaw = this.yawTo = 0; this.pitch = this.pitchTo = 0; this.fov = this.fovTo = 80; this.mixed = 1; this.onframe = null; this.attitude = null
    const calm = matchMedia('(prefers-reduced-motion:reduce)').matches; let last = 0
    const draw = n => { requestAnimationFrame(draw); const dt = Math.min((n - last) / 1000, .1); last = n; this.keys(dt); const k = calm ? 1 : 1 - Math.exp(-dt * 14); this.yaw += (this.yawTo - this.yaw) * k; this.pitch += (this.pitchTo - this.pitch) * k; this.fov += (this.fovTo - this.fov) * (calm ? 1 : 1 - Math.exp(-dt * 7)); this.mixed = Math.min(1, this.mixed + (calm ? 1 : dt * 2.4)); this.draw(); this.onframe?.() }
    this.controls(); requestAnimationFrame(draw)
  }
  /** source: image or canvas; flat: horizontal angle in degrees for an ordinary photo, 0 for a full panorama */
  show(source, { yaw = 0, flat = 0, keep = false } = {}) {
    const gl = this.gl; this.tex.reverse(); this.kind.reverse(); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex[0]); const most = gl.getParameter(gl.MAX_TEXTURE_SIZE)
    if (source.width > most) { const c = document.createElement('canvas'); c.width = most; c.height = source.height * most / source.width; c.getContext('2d').drawImage(source, 0, 0, c.width, c.height); source = c }
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source); gl.generateMipmap(gl.TEXTURE_2D); this.kind[0] = flat ? .5 / Math.tan(flat * Math.PI / 360) : 0; this.mixed = 0
    if (!keep) { this.yaw = this.yawTo = yaw; this.pitch = this.pitchTo = 0; this.fovTo = flat ? Math.min(flat * 1.05, 80) : 80; this.fov = this.fovTo + 12 }
  }
  lens() { const d = Math.min(1, Math.max(0, (this.fov - 80) / 60)), h = this.fov * Math.PI / 360; return [d, (d + 1) * Math.sin(h) / (d + Math.cos(h))] }
  turn() {                                                             // columns: right, up, back
    if (this.attitude) { const [r, u, f] = this.attitude, y = this.yaw, c = Math.cos(y), s = Math.sin(y), w = v => [v[0] * c - v[2] * s, v[1], v[0] * s + v[2] * c]; return [...w(r), ...w(u), ...w(f.map(x => -x))] }
    const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch); return [cy, 0, sy, -sy * sp, cp, cy * sp, -sy * cp, -sp, cy * cp]
  }
  draw() {
    const { gl, canvas: c, p } = this, k = Math.min(devicePixelRatio, 2), w = Math.round(innerWidth * k), h = Math.round(innerHeight * k); if (c.width !== w || c.height !== h) { c.width = w; c.height = h }
    const [d, s] = this.lens(), m = Math.max(w, h); gl.viewport(0, 0, w, h); gl.useProgram(p.g); gl.uniform1i(p.u.a, 0); gl.uniform1i(p.u.b, 1); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.tex[1]); gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex[0])
    gl.uniform2f(p.u.s, s * w / m, s * h / m); gl.uniform1f(p.u.d, d); gl.uniform1f(p.u.mixed, this.mixed); gl.uniform1f(p.u.fa, this.kind[0]); gl.uniform1f(p.u.fb, this.kind[1]); gl.uniformMatrix3fv(p.u.R, false, this.turn()); gl.drawArrays(gl.TRIANGLES, 0, 3)
  }
  /** where a direction appears on screen, or null */
  at(yaw, pitch) {
    const R = this.turn(), v = [Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), -Math.cos(yaw) * Math.cos(pitch)], x = [0, 1, 2].map(i => R[i * 3] * v[0] + R[i * 3 + 1] * v[1] + R[i * 3 + 2] * v[2]), [d, s] = this.lens(), z = d - x[2]; if (z < .15) return null
    const k = (d + 1) / z / s * Math.max(innerWidth, innerHeight) / 2; return [innerWidth / 2 + x[0] * k, innerHeight / 2 - x[1] * k]
  }
  zoom(f) { this.fovTo = Math.min(290, Math.max(18, this.fovTo * f)); if (this.fovTo > 200 && !this.attitude) this.pitchTo = -Math.PI / 2; else if (this.pitchTo < -1.4) this.pitchTo = -.3 }
  controls() {
    const c = this.canvas, ptr = new Map(), held = this.held = new Set(); let pinch = 0
    c.addEventListener('pointerdown', e => { c.setPointerCapture(e.pointerId); ptr.set(e.pointerId, [e.clientX, e.clientY]); pinch = 0 })
    c.addEventListener('pointermove', e => {
      const p = ptr.get(e.pointerId); if (!p) return; const dx = e.clientX - p[0], dy = e.clientY - p[1]; p[0] = e.clientX; p[1] = e.clientY
      if (ptr.size === 2) { const [a, b] = [...ptr.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) this.zoom(pinch / d); pinch = d; return }
      const s = Math.min(this.fov, 120) * Math.PI / 180 / Math.max(innerWidth, innerHeight); this.yawTo -= dx * s; if (!this.attitude) this.pitchTo = Math.max(-1.57, Math.min(1.57, this.pitchTo + dy * s))
    })
    for (const n of ['pointerup', 'pointercancel']) c.addEventListener(n, e => { ptr.delete(e.pointerId); pinch = 0 })
    c.addEventListener('wheel', e => { e.preventDefault(); this.zoom(Math.exp(Math.max(-80, Math.min(80, e.deltaY)) * (e.ctrlKey ? .012 : .0022))) }, { passive: false })
    c.addEventListener('keydown', e => { if (/^(Arrow|[-+=_])/.test(e.key)) { e.preventDefault(); held.add(e.key) } }); addEventListener('keyup', e => held.delete(e.key)); addEventListener('blur', () => held.clear())
  }
  keys(dt) { const h = this.held; if (!h?.size) return; const g = k => h.has(k) ? 1 : 0, s = dt * Math.min(this.fov, 120) / 60; this.yawTo += (g('ArrowRight') - g('ArrowLeft')) * s; this.pitchTo = Math.max(-1.57, Math.min(1.57, this.pitchTo + (g('ArrowUp') - g('ArrowDown')) * s)); const z = g('-') + g('_') - g('+') - g('='); if (z) this.zoom(Math.exp(z * dt * 1.4)) }
}

/** Camera directions [right, up, forward] in world axes from the browser's orientation angles. */
export function attitude(e) {
  const [a, b, g] = [e.alpha || 0, e.beta, e.gamma].map(x => x * Math.PI / 180), ca = Math.cos(a), sa = Math.sin(a), cb = Math.cos(b), sb = Math.sin(b), cg = Math.cos(g), sg = Math.sin(g)
  const R = [[ca * cg - sa * sb * sg, -sa * cb, ca * sg + sa * sb * cg], [sa * cg + ca * sb * sg, ca * cb, sa * sg - ca * sb * cg], [-cb * sg, sb, cb * cg]]
  const t = (screen.orientation?.angle ?? window.orientation ?? 0) * Math.PI / 180, c = Math.cos(t), s = Math.sin(t), w = v => { const q = R.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]); return [q[0], q[2], -q[1]] }
  return [w([c, -s, 0]), w([s, c, 0]), w([0, 0, -1])]
}

const W = 720, H = 360                                                  // small grey copy used to line pictures up
/** Joins pictures taken while turning on the spot. */
export class Stitcher {
  constructor(size = 4096) { this.size = size; this.shots = []; this.map = new Float32Array(W * H).fill(-1); this.dy = this.dp = 0 }
  /** The picture's directions, turned by dy around the vertical and dp around its own right axis. */
  static bend([r, u, f], dy, dp) { const c = Math.cos(dp), s = Math.sin(dp), u2 = u.map((x, i) => x * c - f[i] * s), f2 = f.map((x, i) => x * c + u[i] * s), C = Math.cos(dy), S = Math.sin(dy), w = v => [v[0] * C - v[2] * S, v[1], v[0] * S + v[2] * C]; return [w(r), w(u2), w(f2)] }
  samples(img) { const w = 96, h = Math.round(96 * img.height / img.width), c = this.c ||= document.createElement('canvas'); c.width = w; c.height = h; const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(img, 0, 0, w, h); const d = x.getImageData(0, 0, w, h).data, g = new Float32Array(w * h); for (let i = 0; i < g.length; i++) g[i] = d[i * 4] * .3 + d[i * 4 + 1] * .59 + d[i * 4 + 2] * .11; return { g, w, h } }
  static each(s, A, f, step, fn) { const [r, u, z] = A; for (let y = 2; y < s.h - 2; y += step) for (let x = 2; x < s.w - 2; x += step) { const a = (x + .5 - s.w / 2) / f / s.w, b = -(y + .5 - s.h / 2) / f / s.w, vx = r[0] * a + u[0] * b + z[0], vy = r[1] * a + u[1] * b + z[1], vz = r[2] * a + u[2] * b + z[2], i = ((Math.atan2(vx, -vz) / 6.2831853 + .5) * W) | 0, j = ((.5 - Math.asin(vy / Math.hypot(vx, vy, vz)) / Math.PI) * H) | 0; fn(Math.min(j, H - 1) * W + i % W, s.g[y * s.w + x]) } }
  /** 1 - correlation of shot s, held at B, with the shots it overlaps; null when too little does */
  miss(s, B, f, step, refs) {
    const [r, u, z] = B; let n = 0, a = 0, b = 0, aa = 0, bb = 0, ab = 0, all = 0
    for (let y = 1; y < s.h - 1; y += step) for (let x = 1; x < s.w - 1; x += step) {
      const p = (x + .5 - s.w / 2) / f / s.w, q = -(y + .5 - s.h / 2) / f / s.w, vx = r[0] * p + u[0] * q + z[0], vy = r[1] * p + u[1] * q + z[1], vz = r[2] * p + u[2] * q + z[2], g = s.g[y * s.w + x]; all++
      for (const { s: t, B: [R, U, Z] } of refs) {
        const c = vx * Z[0] + vy * Z[1] + vz * Z[2]; if (c < .1) continue
        const i = (vx * R[0] + vy * R[1] + vz * R[2]) / c * f * t.w + t.w / 2 - .5, j = -(vx * U[0] + vy * U[1] + vz * U[2]) / c * f * t.w + t.h / 2 - .5, k = Math.floor(i), l = Math.floor(j); if (k < 0 || l < 0 || k > t.w - 2 || l > t.h - 2) continue
        const e = i - k, h = j - l, o = l * t.w + k, m = (t.g[o] * (1 - e) + t.g[o + 1] * e) * (1 - h) + (t.g[o + t.w] * (1 - e) + t.g[o + t.w + 1] * e) * h; n++; a += g; b += m; aa += g * g; bb += m * m; ab += g * m
      }
    }
    if (n < all * .22) return null; const va = aa - a * a / n, vb = bb - b * b / n; return va < n * 12 || vb < n * 12 ? null : 1 - (ab - a * b / n) / Math.sqrt(va * vb)
  }
  align(s, A, f, refs, from = [this.dy, this.dp]) {
    const D = Math.PI / 180, at = (y, p, step) => this.miss(s, Stitcher.bend(A, y, p), f, step, refs); let best = from, e = at(...best, 2); if (e === null) return { best, e: null }
    for (const [span, inc, step] of [[4, 1, 4], [1, .33, 3], [.3, .1, 2]]) { const [cy, cp] = best; e = at(cy, cp, step) ?? 9; for (let y = -span; y <= span + .001; y += inc) for (let p = -span * .75; p <= span * .75 + .001; p += inc) { const m = at(cy + y * D, cp + p * D, step); if (m !== null && m + (span > 1 ? (Math.abs(y) + Math.abs(p)) * .002 : 0) < e) { e = m; best = [cy + y * D, cp + p * D] } } }
    return e < .5 ? { best, e } : { best: from, e }
  }
  lay(s, A, f) { Stitcher.each(s, A, f, 1, (i, g) => { for (const k of [i, i + 1, i + W, i + W + 1]) if (k < this.map.length) this.map[k] = this.map[k] < 0 ? g : this.map[k] * .7 + g * .3 }) }
  /** img: ImageBitmap or canvas; A: attitude; fov: angle across the picture's width */
  add(img, A, fov) { this.fov = fov; this.shots.push({ img, A, s: this.samples(img), dy: 0, dp: 0 }) }
  /** Line every shot up with the two before it, for several lens angles; phones never say which one they use. */
  solve() {
    const run = fov => { const f = .5 / Math.tan(fov * Math.PI / 360), out = []; this.dy = this.dp = 0; let e = 0, n = 0; for (const q of this.shots) { if (out.length) { const r = this.align(q.s, q.A, f, out.slice(-2)); [this.dy, this.dp] = r.best; if (r.e !== null) { e += Math.min(r.e, .5); n++ } } out.push({ ...q, dy: this.dy, dp: this.dp, B: Stitcher.bend(q.A, this.dy, this.dp) }) } return { fov, e: n ? e / n : 9, out } }
    let best = run(this.fov); for (const k of [.88, .94, 1.06, 1.12]) { const r = run(this.fov * k); if (r.e < best.e - .001) best = r } const c = best.fov; for (const k of [.97, .985, 1.015, 1.03]) { const r = run(c * k); if (r.e < best.e - .0003) best = r }
    // a full turn must end where it began: share what is left over between the shots
    const o = best.out, f = .5 / Math.tan(best.fov * Math.PI / 360), yaw = q => Math.atan2(q.A[2][0], -q.A[2][2]), wrap = x => Math.atan2(Math.sin(x), Math.cos(x)); let turned = 0, end = -1, near = .6
    for (let i = 1; i < o.length; i++) { turned += wrap(yaw(o[i]) - yaw(o[i - 1])); const d = Math.acos(Math.min(1, o[i].B[2].reduce((t, x, j) => t + x * o[0].B[2][j], 0))); if (Math.abs(turned) > 5 && d < near) { near = d; end = i } }
    if (end > 0) { const z = o[end], g = this.align(z.s, z.A, f, [o[0]], [z.dy, z.dp]); if (g.e !== null && g.e < .5) o.forEach((q, i) => { const k = Math.min(1, i / end); q.dy += (g.best[0] - z.dy) * k; q.dp += (g.best[1] - z.dp) * k }) }
    this.shots = o; this.fov = best.fov; return best
  }
  /** Final picture on a canvas, uncovered parts filled softly. */
  render() {
    const w = this.size, h = w / 2, c = document.createElement('canvas'); c.width = w; c.height = h; const gl = c.getContext('webgl2', { alpha: true, premultipliedAlpha: false, preserveDrawingBuffer: true })
    const p = program(gl, `#version 300 es
precision highp float;in vec2 q;out vec4 o;uniform sampler2D img,old;uniform mat3 R;uniform vec2 f;uniform vec3 gain;uniform float last;
void main(){vec4 w=texture(old,q*.5+.5);if(last>.5){o=vec4(w.rgb,w.a>0.?1.:0.);return;}
  float y=q.x*3.1415927,t=q.y*1.5707963;vec3 v=vec3(sin(y)*cos(t),sin(t),-cos(y)*cos(t))*R;o=w;if(v.z<.05)return;
  vec2 uv=vec2(.5)+vec2(v.x,-v.y)/v.z*f,e=min(uv,1.-uv);float d=min(e.x,e.y);if(d<=0.)return;float k=smoothstep(0.,.5,d)+.001;k=pow(k,7.)+1e-6;   // the nearest picture centre wins, with a narrow blend
  vec3 x=texture(img,uv).rgb*gain;o=vec4((w.rgb*w.a+x*k)/(w.a+k),w.a+k);}`)
    if (!gl.getExtension('EXT_color_buffer_float') && !gl.getExtension('EXT_color_buffer_half_float')) throw Error('float')
    quad(gl); gl.useProgram(p.g); const img = texture(gl), T = [0, 1].map(() => { const t = texture(gl), b = gl.createFramebuffer(); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null); gl.bindFramebuffer(gl.FRAMEBUFFER, b); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); return { t, b } })
    gl.viewport(0, 0, w, h); gl.uniform1i(p.u.img, 0); gl.uniform1i(p.u.old, 1); const f = .5 / Math.tan(this.fov * Math.PI / 360), gains = this.gains(f)
    this.shots.forEach((q, i) => {
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, img); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, q.img); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, T[0].t); gl.bindFramebuffer(gl.FRAMEBUFFER, T[1].b)
      gl.uniformMatrix3fv(p.u.R, false, Stitcher.bend(q.A, q.dy, q.dp).flat()); gl.uniform2f(p.u.f, f, f * q.img.width / q.img.height); gl.uniform3f(p.u.gain, gains[i], gains[i], gains[i]); gl.uniform1f(p.u.last, 0); gl.drawArrays(gl.TRIANGLES, 0, 3); T.reverse()
    })
    gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, T[0].t); gl.uniform1f(p.u.last, 1); gl.drawArrays(gl.TRIANGLES, 0, 3)
    const out = document.createElement('canvas'), x = out.getContext('2d'); out.width = w; out.height = h; let s = c; const small = []
    for (let n = 512; n >= 4; n /= 4) { const m = document.createElement('canvas'); m.width = n; m.height = n / 2; const y = m.getContext('2d'); y.imageSmoothingQuality = 'high'; y.drawImage(s, 0, 0, n, n / 2); small.push(m); s = m }
    x.fillStyle = '#33383d'; x.fillRect(0, 0, w, h); x.imageSmoothingQuality = 'high'; for (const m of small.reverse()) for (let i = 0; i < 5; i++) x.drawImage(m, 0, 0, w, h); x.drawImage(c, 0, 0); gl.getExtension('WEBGL_lose_context')?.loseContext(); return out
  }
  /** Even out brightness between neighbouring shots. */
  gains(f) { const g = []; this.map.fill(-1); this.shots.forEach((q, i) => { const B = Stitcher.bend(q.A, q.dy, q.dp), r = []; Stitcher.each(q.s, B, f, 2, (k, v) => { if (this.map[k] > 8 && v > 8 && v < 246) r.push(this.map[k] / v) }); r.sort((a, b) => a - b); const k = r.length > 60 ? Math.min(1.5, Math.max(.67, r[r.length >> 1])) ** .85 : 1; g.push(k); this.lay({ ...q.s, g: q.s.g.map(v => v * k) }, B, f) }); return g }
}
