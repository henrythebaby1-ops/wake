// Full screen. The installed app goes there with the first click (browsers insist on one); Esc leaves, and that choice is kept until the app is reopened.
(() => {
  const root = document.documentElement, can = root.requestFullscreen && document.fullscreenEnabled, is = () => !!document.fullscreenElement
  const app = matchMedia('(display-mode:standalone),(display-mode:fullscreen),(display-mode:minimal-ui)').matches || navigator.standalone === true
  const enter = () => root.requestFullscreen({ navigationUI: 'hide' }).catch(() => {}), store = { get left() { try { return sessionStorage.windowed } catch { return '' } }, set left(v) { try { sessionStorage.windowed = v } catch {} } }
  let leaving = false; addEventListener('pagehide', () => leaving = true); if (!can) return
  const b = document.getElementById('fullscreen'); if (b) { b.hidden = false; b.onclick = e => { e.stopPropagation(); is() ? document.exitFullscreen() : (store.left = '', enter()) } }
  document.addEventListener('fullscreenchange', () => { if (b) { b.setAttribute('aria-pressed', is()); b.setAttribute('aria-label', is() ? 'Leave full screen' : 'Full screen') } if (!is() && !leaving) store.left = '1' })
  if (app && !is() && !store.left) addEventListener('click', function first(e) { if (e.target.closest?.('a[href],input,video,#fullscreen,#full')) return; removeEventListener('click', first, true); if (!is()) enter() }, true)
  addEventListener('keydown', e => { if (e.key.toLowerCase() === 'f' && !e.repeat && !e.metaKey && !e.ctrlKey && !e.altKey && !e.target.closest?.('input')) is() ? document.exitFullscreen() : (store.left = '', enter()) })
})()
