// Live sound, and the tape: everything needed to walk through a world again, with its sound.
// Sound is mono, 24 kHz, 8-bit mu-law everywhere (24 kB a second).
export const RATE = 24000
const LUT = Float32Array.from({ length: 256 }, (_, i) => { const u = ~i & 255, v = (((u & 15) << 3) + 132 << (u >> 4 & 7)) - 132; return (u & 128 ? -v : v) / 32768 })
export function mulaw(x) {
  const out = new Uint8Array(x.length)
  for (let i = 0; i < x.length; i++) { const s = x[i] * 32767, m = Math.min(Math.abs(s), 32635) + 132 | 0, e = 24 - Math.clz32(m); out[i] = ~((s < 0 ? 128 : 0) | e << 4 | m >> e + 3 & 15) }
  return out
}
/** The sound of a video file, or null when it has none or this browser can't read it. */
export async function soundOf(file) {
  if (file.size > 4e8) return null
  try {
    const a = await new OfflineAudioContext(1, 1, RATE).decodeAudioData(await file.arrayBuffer()), mix = new Float32Array(a.length)
    for (let c = 0; c < a.numberOfChannels; c++) { const d = a.getChannelData(c); for (let i = 0; i < d.length; i++) mix[i] += d[i] / a.numberOfChannels }
    return mulaw(mix)
  } catch { return null }
}
const clock = s => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`
const last = (list, t) => { let a = 0, b = list.length; while (a < b) { const m = a + b >> 1; if (list[m].t <= t) a = m + 1; else b = m } return a - 1 }       // newest entry at or before t

const blankTape = () => ({ t: 0, seen: 0, poses: [], video: [], bytes: 0, path: [], track: new Uint8Array(0), end: 0, heard: false })

/** show(bitmap) draws a camera picture; changed() is called when playback starts, stops or jumps. */
export function player({ $, toast, show, changed, busy, solo }) {
  let tape = blankTape(), ctx = null, out, pan, on = false, next = 0, told = false
  const now = () => performance.now()
  // ---- the tape's own time: it stands still while nothing arrives, and follows the film when a video is being read
  let film = null
  function tick() {
    const n = now()
    if (film && !film.ended) tape.t = Math.max(tape.t, film.currentTime * 1000)
    else { tape.t += tape.seen ? Math.min(n - tape.seen, 1000) : 0 }
    tape.seen = n; return tape.t
  }
  function put(u8, at) {
    if (at + u8.length > tape.track.length) { const big = new Uint8Array(Math.max(tape.track.length * 2, at + u8.length, RATE * 30)).fill(255); big.set(tape.track); tape.track = big }
    tape.track.set(u8, at); tape.end = Math.max(tape.end, at + u8.length); tape.heard = true
  }
  // ---- speaker
  function wake() {
    if (!ctx) { ctx = new AudioContext({ sampleRate: RATE, latencyHint: 'interactive' }); out = ctx.createGain(); pan = ctx.createStereoPanner(); out.connect(pan).connect(ctx.destination) }
    if (ctx.state !== 'running') ctx.resume()
  }
  function emit(u8, when, rate) {
    const b = ctx.createBuffer(1, u8.length, RATE), d = b.getChannelData(0); for (let i = 0; i < d.length; i++) d[i] = LUT[u8[i]]
    const s = ctx.createBufferSource(); s.buffer = b; s.playbackRate.value = rate; s.connect(out); s.start(when); playing.add(s); s.onended = () => playing.delete(s)
  }
  const playing = new Set(), hush = () => { for (const s of playing) { try { s.stop() } catch {} } playing.clear(); next = 0 }
  const button = $('sound')
  function setOn(v) {
    on = v; button.setAttribute('aria-pressed', v); if (v) wake(); else hush(); re.cue = null
    if (v) toast(solo() ? 'Sound on.' : tape.heard || film ? 'Sound on. Use headphones if your phone is in the same room, or it will echo.' : 'Sound on. You’ll hear it when your phone sends sound.')
  }
  button.onclick = () => setOn(!on)
  let level = 0
  function meter(u8) { let m = 0; for (let i = 0; i < u8.length; i += 8) m = Math.max(m, Math.abs(LUT[u8[i]])); level = Math.max(m, level * .8); button.style.setProperty('--level', Math.min(1, Math.sqrt(level) * 1.2).toFixed(2)) }

  // ---- playing the tape
  const re = { on: false, going: false, T: 0, from: 0, since: 0, speed: 1, cue: null, frame: -1, busy: false }
  const length = () => Math.max(tape.t, 1), bar = $('seek'), wave = $('wave')
  const anchor = () => { re.from = re.T; re.since = now(); re.cue = null; hush() }
  function seek(t) { re.T = Math.min(Math.max(t, 0), length()); anchor(); changed(true); paint() }
  function go(v) { if (v && re.T >= length() - 50) re.T = 0; re.going = v; anchor(); $('playpause').setAttribute('aria-label', v ? 'Pause' : 'Play'); $('playpause').classList.toggle('going', v); if (v && ctx) wake(); changed(true) }
  function open() {
    if (tape.t < 1500 || !tape.poses.length) return toast('There is nothing to replay yet. Walk a little first.')
    if (busy()) return toast('Let the video finish first, then replay it.')
    re.on = true; re.T = 0; re.frame = -1; $('transport').hidden = false; $('replay').setAttribute('aria-pressed', true); document.body.classList.add('replaying'); drawWave(); go(true); $('playpause').focus({ focusVisible: false })
    if (tape.heard && !on) toast('Press Sound to hear this walk.')
  }
  function close() { if (!re.on) return; re.on = re.going = false; hush(); $('transport').hidden = true; $('replay').setAttribute('aria-pressed', false); document.body.classList.remove('replaying'); changed(false) }
  $('replay').onclick = () => re.on ? close() : open()
  $('playpause').onclick = () => go(!re.going)
  $('leave').onclick = () => { close(); $('replay').focus() }
  bar.oninput = () => seek(bar.value / 1000 * length())
  bar.onkeydown = e => { const s = { ArrowLeft: -5000, ArrowDown: -5000, ArrowRight: 5000, ArrowUp: 5000 }[e.key]; if (s) { e.preventDefault(); seek(re.T + s) } }
  const SPEEDS = [1, 2, 4, .5]; $('speed').onclick = () => { re.speed = SPEEDS[(SPEEDS.indexOf(re.speed) + 1) % SPEEDS.length]; $('speed').textContent = re.speed + '×'; $('speed').setAttribute('aria-label', `Speed ${re.speed} times`); anchor() }
  let label = ''
  function paint() {
    const n = length(), s = `${clock(re.T / 1000)} / ${clock(n / 1000)}`; bar.style.setProperty('--at', re.T / n * 100 + '%'); bar.value = re.T / n * 1000
    if (s !== label) { label = $('time').textContent = s; bar.setAttribute('aria-valuetext', `${clock(re.T / 1000)} of ${clock(n / 1000)}`) }
  }
  function drawWave() {
    const w = wave.width = Math.round(wave.clientWidth * devicePixelRatio) || 600, h = wave.height = Math.round(28 * devicePixelRatio), x = wave.getContext('2d'), step = 3 * devicePixelRatio, per = length() / 1000 * RATE / (w / step); wave.hidden = !tape.heard
    x.fillStyle = getComputedStyle(wave).color
    for (let i = 0; i * step < w; i++) { let m = 0; const a = i * per | 0, b = Math.min(tape.end, a + per | 0); for (let j = a; j < b; j += Math.max(1, per / 300 | 0)) m = Math.max(m, Math.abs(LUT[tape.track[j]])); const y = Math.max(devicePixelRatio, Math.sqrt(m) * h); x.fillRect(i * step, (h - y) / 2, step * .6, y) }
  }
  function frame() {
    if (!re.on) return
    if (re.going) { re.T = re.from + (now() - re.since) * re.speed; if (re.T >= length()) { re.T = length(); go(false) } paint() }
    if (re.going && on && ctx?.state === 'running') {
      if (re.cue === null || re.cue < re.T - 80) re.cue = re.T
      while (re.cue < re.T + 500 * re.speed && re.cue < length()) {
        const a = Math.round(re.cue * RATE / 1000), n = Math.round(RATE * .2 * re.speed), u = tape.track.subarray(a, Math.min(a + n, tape.end)); if (u.length) emit(u, ctx.currentTime + Math.max(0, (re.cue - re.T) / 1000 / re.speed) + .03, re.speed)
        re.cue += n * 1000 / RATE
      }
    }
    const i = last(tape.video, re.T); if (i >= 0 && i !== re.frame && !re.busy) { re.busy = true; re.frame = i; createImageBitmap(tape.video[i].b).then(b => re.on ? show(b) : b.close()).catch(() => {}).finally(() => re.busy = false) }
  }

  // ---- recording
  const small = document.createElement('canvas'), sx = small.getContext('2d', { alpha: false }); let shot = -1e9
  return {
    re, tick, frame, open, close, go, setOn,
    get tape() { return tape }, get sounding() { return on && !re.on },
    clear() { close(); tape = blankTape(); shot = -1e9; if (film?.track) { put(film.track, 0) } },
    film(v) { film = v }, filmSound(v, u8) { v.track = u8; if (film === v && u8) put(u8, 0) },
    pose(id, m) { tape.poses.push({ t: tick(), id, m: new Float32Array(m) }) },
    step() { tape.path.push(tick()) },
    picture(b, raw) {
      const t = tick(); if (t - shot < 120) return; shot = t; const mine = tape, add = x => { if (x && mine === tape) { tape.video.push({ t, b: x }); if (tape.video.length > 1 && tape.video.at(-2).t > t) tape.video.sort((p, q) => p.t - q.t); if ((tape.bytes += x.size) > 3e8) { tape.video = tape.video.filter((_, i) => i % 2); tape.bytes = tape.video.reduce((s, v) => s + v.b.size, 0) } } }
      if (raw.length < 26000) return add(new Blob([raw.slice()], { type: 'image/jpeg' }))
      const k = 420 / Math.max(b.width, b.height); small.width = Math.round(b.width * k); small.height = Math.round(b.height * k); sx.drawImage(b, 0, 0, small.width, small.height); small.toBlob(add, 'image/jpeg', .6)
    },
    /** A packet from the phone: into the tape, and out of the speaker a moment later. */
    sound(u8) {
      const t = tick(), want = Math.max(0, Math.round(t * RATE / 1000) - u8.length); put(u8.slice(), tape.end && Math.abs(want - tape.end) < RATE * .35 ? tape.end : want); meter(u8)
      if (!told && !on && !re.on) { told = true; toast('This walk has sound. Press Sound to hear it.') }
      if (!on || re.on || !ctx || ctx.state !== 'running') return
      const c = ctx.currentTime; if (next > c + .6) return                 // too far behind real time: let this one go
      if (next < c + .01) next = c + .1; emit(u8, next, 1); next += u8.length / RATE
    },
    /** The sound comes from where the phone is in the view. */
    aim(side, far) { if (!pan) return; const t = ctx.currentTime; pan.pan.setTargetAtTime(side, t, .08); out.gain.setTargetAtTime(1 / (1 + far / 14), t, .1) },
    poseAt(t) { const i = Math.max(0, last(tape.poses, t)), a = tape.poses[i], b = tape.poses[i + 1] || a; return [a, b, b === a ? 0 : Math.min(1, Math.max(0, (t - a.t) / (b.t - a.t)))] },
    steps(t) { let n = 0; while (n < tape.path.length && tape.path[n] <= t) n++; return n },
    /** Header and payload for a saved world. */
    save(ats) {
      const p = new Float32Array(tape.poses.length * 16); tape.poses.forEach((q, i) => p.set(q.m, i * 16))
      return [{ type: 'tape', t: Math.round(tape.t), at: ats, path: tape.path.map(Math.round), poses: tape.poses.map(q => [Math.round(q.t), q.id]), sound: tape.heard ? tape.end : 0, video: tape.video.map(v => [Math.round(v.t), v.b.size]) }, p, tape.track.slice(0, tape.heard ? tape.end : 0), ...tape.video.map(v => v.b)]
    },
    load(d, buf, at) {
      tape = blankTape(); tape.t = d.t; tape.path = d.path; const p = new Float32Array(buf.slice(at, at += d.poses.length * 64)); tape.poses = d.poses.map(([t, id], i) => ({ t, id, m: p.slice(i * 16, i * 16 + 16) }))
      if (d.sound) put(new Uint8Array(buf.slice(at, at + d.sound)), 0); at += d.sound
      tape.video = d.video.map(([t, n]) => ({ t, b: new Blob([buf.slice(at, at += n)], { type: 'image/jpeg' }) })); tape.bytes = d.video.reduce((s, v) => s + v[1], 0)
    }
  }
}
