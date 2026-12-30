"""Build the static demo site: the real viewer, playing back a recorded session.

    python -m wake.server --video walk --record walk.bin
    python tools/build_site.py walk.bin site https://github.com/you/wake
"""
import shutil
import sys
from pathlib import Path

rec, out, repo = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ""
web = Path(__file__).parent.parent / "wake/web"
out.mkdir(parents=True, exist_ok=True)
shutil.copytree(web, out / "web", dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.html"))
shutil.copy(rec, out / "walk.bin")
html = (web / "viewer.html").read_text()
html = html.replace('<html lang="en">', f'<html lang="en" data-replay="walk.bin" data-repo="{repo}">')
html = html.replace("<title>Wake</title>", '<title>Wake: a live 3D world from your phone’s camera</title>\n<meta name="description" content="Wake turns a phone camera into a live 3D world on a Mac, and remembers what the camera has passed.">')
(out / "index.html").write_text(html)
(out / ".nojekyll").touch()
print("Built", out, f"{sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.1f} MB")
