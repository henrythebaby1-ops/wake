// Guess missing: looks around the world for holes, has the Mac paint them, and hangs the result in place, always marked as a guess
import * as T from 'three'
const N = 512, TAN = Math.tan(75 * Math.PI / 360), $ = id => document.getElementById(id), flip = new T.Matrix4().makeScale(1, -1, -1)
const VS = `precision highp float;in vec3 position;in vec2 uv;uniform mat4 modelViewMatrix,projectionMatrix;out vec2 k;out vec3 g;void main(){k=uv;g=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}`
const FS = `precision highp float;uniform sampler2D shot;uniform float cut,soft,open,mark;in vec2 k;in vec3 g;out vec4 o;void main(){if(open>0.&&!gl_FrontFacing)discard;if(g.y>cut)discard;
  vec3 c=texture(shot,k).rgb;float s=step(.8,fract((k.x+k.y)*64.));o=vec4(mix(c,vec3(.5,.36,.95),mark*(.16+.3*s)),1.);}`

export function guesser(app) {
  const { gl, world, U, chunks, skins } = app, button = $('guess'), group = new T.Group(), mark = { value: 1 }; world.add(group)
  const eye = new T.PerspectiveCamera(75, 1, .02, 400), see = new T.WebGLRenderTarget(N, N, { minFilter: T.NearestFilter, magFilter: T.NearestFilter }); see.depthTexture = new T.DepthTexture(N, N, T.UnsignedIntType)
  const out = new T.WebGLRenderTarget(N, N, { type: T.FloatType, minFilter: T.NearestFilter, magFilter: T.NearestFilter, depthBuffer: false }), nf = { value: new T.Vector2() }
  const read = new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({ depthTest: false, depthWrite: false, uniforms: { tc: { value: see.texture }, td: { value: see.depthTexture }, nf }, vertexShader: 'varying vec2 u;void main(){u=uv;gl_Position=vec4(position.xy,0.,1.);}', fragmentShader: 'varying vec2 u;uniform sampler2D tc,td;uniform vec2 nf;void main(){float d=texture2D(td,u).x;gl_FragColor=vec4(texture2D(tc,u).rgb,d>=1.?0.:nf.x*nf.y/(nf.y-d*(nf.y-nf.x)));}' })); read.frustumCulled = false
  const flat = new T.Scene().add(read), none = new T.Camera(), px = new Float32Array(N * N * 4); let run = 0, size = 0

  // the world from any spot, without the see-through walls the viewer uses
  function look(m) {
    m.decompose(eye.position, eye.quaternion, eye.scale); eye.scale.setScalar(1); eye.near = .02 * app.unit; eye.far = 120 * app.unit; eye.updateProjectionMatrix(); eye.updateMatrixWorld(); nf.value.set(eye.near, eye.far)
    const was = ['cut', 'tube', 'px', 'net'].map(k => U[k].value), at = U.eye.value.clone(), all = [...[...chunks.values()].map(c => c.mesh), ...skins.values()], vis = all.map(o => o.visible), show = group.visible
    U.cut.value = 1e6; U.tube.value = U.net.value = 0; U.px.value = N / 2 / TAN; U.eye.value.copy(eye.position); mark.value = 0; group.visible = true
    chunks.forEach(c => { c.mesh.visible = c.n > 0; c.mesh.geometry.setDrawRange(0, c.n); c.mesh.material.uniforms.grow.value = 1.25 }); skins.forEach(o => { o.visible = U.done.value > 0 })
    const buffer = gl.getRenderTarget(); gl.setRenderTarget(see); gl.setClearColor(0, 0); gl.clear(); gl.render(world, eye); gl.setRenderTarget(out); gl.clear(); gl.render(flat, none); gl.readRenderTargetPixels(out, 0, 0, N, N, px); gl.setRenderTarget(buffer)
    ;['cut', 'tube', 'px', 'net'].forEach((k, i) => U[k].value = was[i]); U.eye.value.copy(at); mark.value = 1; group.visible = show; all.forEach((o, i) => o.visible = vis[i])
    let hole = 0, near = 0; for (let i = 3; i < px.length; i += 4) { if (!px[i]) hole++; else if (px[i] < .35 * app.unit) near++ } return { hole: hole / N / N, near: near / N / N }
  }
  // stand where the phone stood, and look all around
  function spots() {
    const list = [], c = [...chunks.values()].filter(c => c.n), step = Math.max(1, Math.ceil(c.length / 10)), e = new T.Euler(0, 0, 0, 'YXZ'), q = new T.Quaternion(), p = new T.Vector3(), s = new T.Vector3()
    if (app.eyes() > .5) list.push(app.cam.matrixWorld.clone())
    for (let i = step >> 1; i < c.length; i += step) { new T.Matrix4().multiplyMatrices(c[i].mesh.matrix, flip).decompose(p, q, s); const yaw = e.setFromQuaternion(q).y; for (let k = 0; k < 4; k++) list.push(new T.Matrix4().compose(p, q.setFromEuler(new T.Euler(k ? -.12 : -.2, yaw + k * Math.PI / 2, 0, 'YXZ')), new T.Vector3(1, 1, 1))) }
    return list
  }
  function hang(m, z, tex) {
    const S = 3, n = Math.floor((N - 1) / S) + 1, at = new Int32Array(n * n).fill(-1), pos = [], uv = [], ix = [], p = new T.Vector3(), safe = .3 * app.unit, way = app.path.filter((_, i) => i % 3 === 0)
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const x = i * S, y = j * S, d = z[y * N + x] * 1.004; if (!d) continue
      p.set(((x + .5) / N * 2 - 1) * TAN * d, (1 - (y + .5) / N * 2) * TAN * d, -d).applyMatrix4(m); if (way.some(w => Math.hypot(p.x - w.x, p.z - w.z) < safe && p.y > w.y - safe && p.y < w.y + safe)) continue       // the phone went through here, so nothing is in the way
      at[j * n + i] = pos.length / 3; pos.push(p.x, p.y, p.z); uv.push((x + .5) / N, 1 - (y + .5) / N)
    }
    const Z = (i, j) => z[j * S * N + i * S], tri = (a, b, c, A, B, C) => { if (at[a] < 0 || at[b] < 0 || at[c] < 0) return; if (Math.max(A, B, C) > Math.min(A, B, C) * 1.18) return; ix.push(at[a], at[b], at[c]) }
    for (let j = 0; j < n - 1; j++) for (let i = 0; i < n - 1; i++) { const a = j * n + i, A = Z(i, j), B = Z(i + 1, j), C = Z(i, j + 1), D = Z(i + 1, j + 1); tri(a, a + n, a + 1, A, C, B); tri(a + 1, a + n, a + n + 1, B, C, D) }
    if (!ix.length) return 0; const g = new T.BufferGeometry(); g.setAttribute('position', new T.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new T.Float32BufferAttribute(uv, 2)); g.setIndex(ix)
    const o = new T.Mesh(g, new T.RawShaderMaterial({ glslVersion: T.GLSL3, vertexShader: VS, fragmentShader: FS, side: T.DoubleSide, uniforms: { shot: { value: tex }, cut: U.cut, soft: U.soft, open: U.open, mark } })); o.frustumCulled = false; group.add(o); return ix.length / 3
  }
  const tilt = m => { const e = m.elements; return { x: e[1], y: e[5], z: e[9], h: Math.max(0, -app.floor) } }       // which way is up, and how high the phone is held
  const wait = ms => new Promise(f => setTimeout(f, ms)), name = t => { button.textContent = t }
  async function brush(me) {        // the painting model downloads once
    let r = await fetch('insomnia/brush', { method: 'POST' }); if (!r.ok) throw Error(r.status === 409 ? 'Insomnia is busy making a model. Try again when it’s done.' : 'Guessing needs Wake for Mac.'); const { job } = await r.json()
    for (;;) { const j = await (await fetch('insomnia/job/' + job)).json(); if (j.error) throw Error(j.error); if (j.out) return; if (run !== me) { fetch('insomnia/job/' + job, { method: 'DELETE' }); return } if (j.part) name(`Getting the painter ${Math.round(j.part * 100)}%`); await wait(400) }
  }
  async function start(most = 8) {
    const me = ++run; clear(false); run = me; size = chunks.size; button.setAttribute('aria-pressed', true); name('Looking for holes'); let made = 0
    try {
      await brush(me); const left = spots()
      for (let go = 0; go < most && run === me; go++) {
        let best = -1, top = .025
        for (let i = 0; i < left.length; i++) { const s = look(left[i]), v = s.hole > .6 || s.near > .25 ? 0 : s.hole; if (v > top) { top = v; best = i } if (i % 4 === 3) await wait(0); if (run !== me) return }
        if (best < 0) break; const m = left.splice(best, 1)[0]; look(m); m.compose(eye.position, eye.quaternion, eye.scale); const up = new Float32Array(px.length); for (let y = 0; y < N; y++) up.set(px.subarray((N - 1 - y) * N * 4, (N - y) * N * 4), y * N * 4)
        name(`Guessing ${go + 1} of ${Math.min(most, go + 1 + left.length)}`); const r = await fetch('guess?' + new URLSearchParams(tilt(m)), { method: 'POST', body: up }); if (!r.ok) throw Error('The guess didn’t work. Try again.'); const b = await r.arrayBuffer(); if (run !== me) return; if (!b.byteLength) continue
        const im = await createImageBitmap(new Blob([b.slice(N * N * 4)], { type: 'image/jpeg' }), { imageOrientation: 'flipY' }), tex = new T.Texture(im); tex.flipY = false; tex.generateMipmaps = true; tex.minFilter = T.LinearMipmapLinearFilter; tex.anisotropy = 4; tex.needsUpdate = true; made += hang(m, new Float32Array(b, 0, N * N), tex) ? 1 : 0
      }
      app.toast(made ? 'Purple stripes mark what the AI guessed. Those parts are made up.' : 'No holes worth guessing from where the phone stood.'); if (!made) button.setAttribute('aria-pressed', false)
    } catch (e) { app.toast(e.message.length < 120 ? e.message : 'The guess didn’t work.'); button.setAttribute('aria-pressed', group.children.length > 0) }
    if (run === me) { run = 0; name('Guess missing') }
  }
  function clear(all = true) { if (all) { run++; run = 0; name('Guess missing'); button.hidden = true; button.setAttribute('aria-pressed', false) } for (const o of [...group.children]) { group.remove(o); o.geometry.dispose(); o.material.uniforms.shot.value.image.close?.(); o.material.uniforms.shot.value.dispose(); o.material.dispose() } group.visible = true }
  button.onclick = () => {
    if (run) { run = 0; name('Guess missing'); button.setAttribute('aria-pressed', group.children.length > 0); return app.toast('Stopped guessing.') }
    if (app.playing()) return app.toast('Stop the replay first.'); if (!group.children.length || chunks.size > size * 1.15) return start()
    group.visible = !group.visible; button.setAttribute('aria-pressed', group.visible)
  }
  return { start, clear, look, spots, group, tell: () => { button.hidden = !!app.replay || chunks.size < 4 }, get busy() { return !!run }, get has() { return !!run || (group.visible && group.children.length > 0) } }
}
