"""Measure real frame rate of the viewer in a throwaway Chrome window (own temporary profile).

python tools/measure_view.py [seconds] [--shot out.png] [--js "code run first"] [--url URL]
"""
import argparse, asyncio, base64, json, subprocess, tempfile, time
import aiohttp

p = argparse.ArgumentParser(); p.add_argument("seconds", type=float, nargs="?", default=8); p.add_argument("--shot"); p.add_argument("--js", default="0"); p.add_argument("--url", default="http://localhost:8000/")
p.add_argument("--warm", type=float, default=5); p.add_argument("--size", default="1440,860"); p.add_argument("--dark", action="store_true"); p.add_argument("--after", default="0"); a = p.parse_args()
MEASURE = """new Promise(r=>{const d=[];let l=performance.now(),t0=l;const f=n=>{d.push(n-l);l=n;n-t0<%f?requestAnimationFrame(f):fin()};const fin=()=>{d.shift();d.sort((a,b)=>a-b);
 const q=x=>+d[Math.floor(d.length*x)].toFixed(1);const g=window.wake;r(JSON.stringify({fps:+(1000*d.length/d.reduce((a,b)=>a+b)).toFixed(1),p50:q(.5),p95:q(.95),p99:q(.99),worst:+d.at(-1).toFixed(1),over20ms:+(100*d.filter(x=>x>20).length/d.length).toFixed(1)+'%%',vis:document.visibilityState,quality:g&&+g.gov.q.toFixed(2),drawn:g&&g.gov.drawn,total:g&&g.total,px:g&&[g.rt.width,g.rt.height]}))};requestAnimationFrame(f)})"""


async def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
        chrome = subprocess.Popen(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", f"--user-data-dir={prof}", "--remote-debugging-port=9333", "--no-first-run", "--no-default-browser-check",
                                   "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding", "--disable-features=CalculateNativeWinOcclusion", f"--window-size={a.size}", "about:blank"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            async with aiohttp.ClientSession() as s:
                for _ in range(60):
                    try:
                        async with s.get("http://127.0.0.1:9333/json") as r: tabs = [t for t in await r.json() if t["type"] == "page"]
                        if tabs: break
                    except aiohttp.ClientError: pass
                    await asyncio.sleep(.25)
                async with s.ws_connect(tabs[0]["webSocketDebuggerUrl"], max_msg_size=0) as ws:
                    n = 0
                    async def cmd(m, **kw):
                        nonlocal n; n += 1; await ws.send_json(dict(id=n, method=m, params=kw))
                        while True:
                            d = await ws.receive_json()
                            if d.get("id") == n: return d.get("result", d)
                            if d.get("method") == "Runtime.exceptionThrown": print("PAGE ERROR", d["params"]["exceptionDetails"].get("exception", {}).get("description"))
                    async def js(code):
                        r = await cmd("Runtime.evaluate", expression=code, awaitPromise=True, returnByValue=True); return r.get("result", {}).get("value", r)
                    await cmd("Runtime.enable"); await cmd("Page.enable")
                    await cmd("Emulation.setEmulatedMedia", features=[dict(name="prefers-color-scheme", value="dark" if a.dark else "light")])
                    print("blank page", json.loads(await js(MEASURE % 1500))["fps"], "fps")
                    await cmd("Page.navigate", url=a.url); await asyncio.sleep(a.warm); r = await js(a.js)
                    if r not in (0, None): print("js:", r)
                    await asyncio.sleep(1); print(await js(MEASURE % (a.seconds * 1000))); r = await js(a.after)
                    if r not in (0, None): print("after:", r)
                    if a.shot: open(a.shot, "wb").write(base64.b64decode((await cmd("Page.captureScreenshot", format="png"))["data"]))
        finally:
            chrome.terminate(); chrome.wait(10); time.sleep(.3)

asyncio.run(main())
