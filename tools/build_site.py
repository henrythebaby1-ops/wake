"""Build the website: live mapping in the browser, the phone camera page and a recorded test walk.

    python -m wake.server --video walk --record walk.bin
    python tools/export_web_model.py web-small 4 small; python tools/export_web_model.py web-base 4 base
    python tools/build_site.py walk.bin site https://github.com/you/wake web-small web-base
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

NOTICE = """The files in this folder are DuneMASt3R (small and base) by NAVER LABS Europe, https://github.com/naver/dune,
converted from https://huggingface.co/Aedelon/dunemast3r-models-fp16 and NAVER's DUNE ViT-B/14 448 encoder.

Changes: the small decoder was trained further by Wake on TUM RGB-D (CC BY 4.0) and ETH3D SLAM (CC BY-NC-SA 4.0) recordings,
weights rounded to 4 and 8 bits, descriptor head left out, repacked for WebGPU.
Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/
Non-commercial use only. The same licence applies to these changed files.
"""

rec, out, repo = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ""
web = Path(__file__).parent.parent / "wake/web"
out.mkdir(parents=True, exist_ok=True)
shutil.copytree(web, out / "web", dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.html", "insomnia.js"))
shutil.copy(rec, out / "walk.bin")
html = (web / "viewer.html").read_text()
html = html.replace('<html lang="en">', f'<html lang="en" data-replay="walk.bin" data-repo="{repo}">')
html = html.replace("<title>Wake</title>", '<title>Wake: a live 3D world from your phone’s camera</title>\n<meta name="description" content="Wake turns a phone camera into a live 3D world on a Mac, and remembers what the camera has passed.">')
make = '  <div><button id="make" onclick="location.href=\'insomnia\'">Make a model</button><small>From words, a picture or a CAD file.</small></div>\n'       # Insomnia's models run on the Mac, not in a browser
assert make in html; html = html.replace(make, "")
(out / "app.html").write_text(html)
(out / "index.html").write_text((web / "home.html").read_text().replace('<html lang="en">', f'<html lang="en" data-repo="{repo}">'))
for page in ("half.html", "share.html"): shutil.copy(web / page, out / page)
phone = (web / "phone.html").read_text()
for a, b in (('<html lang="en">', '<html lang="en" data-web>'), ('"logo.svg"', '"web/logo.svg"'), ('"apple.png"', '"web/icons/apple.png"')):
    assert a in phone; phone = phone.replace(a, b)
(out / "phone.html").write_text(phone)
for f in ("engine.py", "wire.py", "fuse.py", "weave.py", "room.py", "people.py", "coach.py"): shutil.copy(web.parent / f, out / "web/py" / f)
for src, name in zip(map(Path, sys.argv[4:]), ("small", "base")):      # 230 and 300 MB; fetched only when someone maps
    to = out / "model" / name; to.mkdir(parents=True, exist_ok=True)
    for f in [*src.glob("weights.[0-9][0-9]"), src / "model.json"]: shutil.copy(f, to / f.name)
    (out / "model/NOTICE.txt").write_text(NOTICE); shutil.copy(web.parent / "people.onnx", out / "model/people.onnx")
(out / ".nojekyll").touch()
files = sorted(f for f in out.rglob("*") if f.is_file() and "model" not in f.relative_to(out).parts and f.name not in ("sw.js", ".nojekyll") and not f.name.startswith("_") and ".git" not in f.parts)
version = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:12]
(out / "sw.js").write_text("const V = 'wake-%s', FILES = %s\n" % (version, json.dumps(["./"] + [f.relative_to(out).as_posix() for f in files if f.name != "index.html"])) + """
// Keeps the demo working offline. The network comes first, so updates show at once.
addEventListener('install', e => e.waitUntil(caches.open(V).then(c => c.addAll(FILES)).then(() => skipWaiting())))
addEventListener('activate', e => e.waitUntil(caches.keys().then(k => Promise.all(k.filter(n => n.startsWith('wake-') && n !== V).map(n => caches.delete(n)))).then(() => clients.claim())))
addEventListener('fetch', e => {
  if (e.request.method !== 'GET' || !e.request.url.startsWith(registration.scope)) return
  if (/\\/model\\//.test(e.request.url)) return
  e.respondWith(fetch(e.request).catch(() => caches.open(V).then(c => c.match(e.request, { ignoreSearch: true }).then(r => r || (e.request.mode === 'navigate' ? c.match('./') : undefined))).then(r => r || Response.error())))
})
""")
print("Built", out, f"{sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.1f} MB")
