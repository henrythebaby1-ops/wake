// Polish: when the view rests, the Mac cleans up the picture with NVIDIA's Difix and lays it over the 3D view until you move again
const $ = id => document.getElementById(id), wait = ms => new Promise(f => setTimeout(f, ms))
export function polisher(app) {
  const b = $('polish'), im = $('polished'), was = new Float64Array(17); let on = false, ready = false, rest = 0, busy = false, turn = 0
  const name = t => { b.textContent = t || 'Polish' }, hide = () => { im.classList.remove('on') }
  function off() { on = false; turn++; hide(); name(); b.setAttribute('aria-pressed', false) }
  async function get() {
    let r = await fetch('insomnia/polisher', { method: 'POST' }); if (!r.ok) throw Error(r.status === 409 ? 'Insomnia is busy making a model. Try again when it’s done.' : 'Polish needs Wake for Mac.'); const { job } = await r.json()
    for (;;) { const j = await (await fetch('insomnia/job/' + job)).json(); if (j.error) throw Error(j.error); if (j.out) return; if (!on) { fetch('insomnia/job/' + job, { method: 'DELETE' }); return } name(j.part ? `Getting Difix ${Math.round(j.part * 100)}%` : 'Getting ready'); await wait(400) }
  }
  b.onclick = async () => {
    if (on) return off(); if (app.playing()) return app.toast('Stop the replay first.')
    if (!ready) {
      const have = await fetch('polish').then(r => r.ok && r.json()).catch(() => null); if (!have) return app.toast('Polish needs Wake for Mac.')
      if (!have.ready && !confirm('Polish uses Difix, a model by NVIDIA.\n\nIts license allows research and evaluation only, not commercial use. It downloads 3.8 GB from NVIDIA’s page once and needs about 6 GB of free memory.\n\nDownload it?')) return
    }
    on = true; rest = 0; b.setAttribute('aria-pressed', true)
    try { if (!ready) { await get(); if (!on) return; ready = true } name(); app.toast('Hold the view still and it sharpens in about 5 seconds. Small details, like writing, can be made up.') } catch (e) { off(); app.toast(e.message.length < 140 ? e.message : 'Polish didn’t work.') }
  }
  async function shoot(shot) {
    const me = ++turn; busy = true; name('Polishing')
    try {
      const r = await fetch('polish', { method: 'POST', body: await shot }); if (!r.ok) throw Error(await r.text()); const u = URL.createObjectURL(await r.blob()); if (me !== turn || !on) return URL.revokeObjectURL(u)
      if (im.src) URL.revokeObjectURL(im.src); im.src = u; await im.decode(); if (me === turn && on) im.classList.add('on')
    } catch (e) { if (on) { off(); app.toast(e.message && e.message.length < 140 ? e.message : 'Polish didn’t work.') } } finally { busy = false; if (on) name() }
  }
  // called at the end of every frame, while the picture is still on the canvas
  function frame(now, clean) {
    if (!on || !ready) return; const m = app.cam.matrixWorld.elements; let far = Math.abs(was[16] - app.cam.fov) + (was[15] === 1 ? 0 : 1)
    for (let i = 0; i < 16; i++) { far += Math.abs(m[i] - was[i]) / (i > 11 ? app.unit : 1); }
    if (far > .004 || app.playing()) { was.set(m); was[16] = app.cam.fov; rest = now; if (im.classList.contains('on') || busy) { turn++; hide() } return }
    if (rest && now - rest > 700 && !busy) {
      rest = 0; const c = app.gl.domElement, k = 1024 / Math.max(c.width, c.height), o = new OffscreenCanvas(Math.max(512, Math.round(c.width * k / 64) * 64), Math.max(512, Math.round(c.height * k / 64) * 64)), g = o.getContext('2d')
      clean(); g.imageSmoothingQuality = 'high'; g.drawImage(c, 0, 0, o.width, o.height); shoot(o.convertToBlob({ type: 'image/jpeg', quality: .95 }))
    }
  }
  return { frame, off, show: yes => { b.hidden = !yes || !!app.replay || !!document.documentElement.dataset.replay; if (!yes) off() }, get on() { return on } }
}
