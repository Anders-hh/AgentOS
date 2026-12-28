"""Browser verification for the local Studio, using an isolated headless profile."""
import argparse
import base64
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from urllib.request import ProxyHandler, build_opener

from app import Handler, ThreadingHTTPServer
from factory import ROOT, write_json

OPENER = build_opener(ProxyHandler({}))


def until(func, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        result = func()
        if result:
            return result
        time.sleep(.1)
    raise TimeoutError("浏览器验收条件超时")


class Browser:
    def __init__(self, connection):
        self.connection = connection
        self.serial = 0

    def cdp(self, method, **params):
        self.serial += 1
        expected = self.serial
        self.connection.send(json.dumps({"id": expected, "method": method, "params": params}))
        while True:
            reply = json.loads(self.connection.recv())
            if reply.get("id") == expected:
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply["result"]

    def js(self, expression):
        out = self.cdp("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in out:
            raise RuntimeError(out["exceptionDetails"])
        return out["result"].get("value")

    def wait(self, expression, timeout=30):
        return until(lambda: self.js(expression), timeout)

    def click(self, selector):
        self.wait(f"!!document.querySelector({json.dumps(selector)})")
        self.js(f"document.querySelector({json.dumps(selector)}).click()")

    def capture(self, path):
        result = self.cdp("Page.captureScreenshot", format="png", captureBeyondViewport=False)
        path.write_bytes(base64.b64decode(result["data"]))

    def viewport(self, width, height):
        self.cdp("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)


def identify_chrome(value):
    if value:
        return value
    for key in ("ProgramFiles", "ProgramFiles(x86)"):
        parent = os.environ.get(key)
        if parent:
            exe = Path(parent) / "Google" / "Chrome" / "Application" / "chrome.exe"
            if exe.is_file():
                return str(exe)
    raise FileNotFoundError("请通过 --chrome 指定本机 Chromium")


def run_browser(browser, url, output, full, codex_version):
    browser.viewport(1440, 1050)
    browser.cdp("Page.navigate", url=url + "/")
    browser.wait("document.querySelector('a[href=\"/studio\"]')?.textContent.includes('工作流')")
    browser.click('a[href="/studio"]')
    browser.wait("document.querySelector('#build-submit')?.textContent.includes('开始构建')")
    browser.wait("document.querySelector('#context h2')?.textContent === '构建摘要'")
    browser.js("document.querySelector('#scenario').value='anomaly'; "
               "document.querySelector('#scenario').dispatchEvent(new Event('change'))")
    browser.click("#build-submit")
    browser.wait("document.querySelector('#build-state').textContent === '构建完成'", 45)
    browser.capture(output / "01-offline-build.png")
    browser.click("#runtime-graph button[data-kind='python']:nth-of-type(1)")
    browser.click("#publish")
    browser.wait("document.querySelector('#build-state').textContent === '已发布'")
    version = browser.wait("document.querySelector('#context a')?.href?.match(/versions\\/([0-9a-f]{32})/)?.[1]")
    browser.click("#runtime-graph .graph-stage:nth-child(4) button")
    browser.wait("document.querySelector('#node-inspector').innerText.includes('降级')")
    if codex_version:
        browser.click('[data-version-id="' + codex_version + '"]')
        browser.wait("document.querySelector('#build-graph').innerText.includes('知识审阅 Agent')")
        browser.click("#runtime-graph .graph-stage:nth-child(4) button")
        browser.wait("document.querySelector('#node-inspector').innerText.includes('codex_triage')")
    browser.capture(output / "02-workflow.png")
    browser.click("#open-replay")
    browser.js("document.querySelector('#speed').value='normal'")
    browser.js(f"document.querySelector('#replay-version').value='{version}'")
    browser.click("#replay-submit")
    browser.wait("document.querySelector('#replay-state').textContent === '测试中'")
    browser.wait("document.querySelector('#live-events').children.length >= 3")
    browser.wait("eventDeliveryLag.length >= 3")
    browser.click("[data-action='pause']")
    browser.wait("document.querySelector('#replay-state').textContent === '已暂停'")
    lag = browser.js("eventDeliveryLag.slice().sort((a,b)=>a-b)")
    assert lag and all(value >= 0 for value in lag)
    browser.capture(output / "03-live-replay.png")
    browser.click("[data-action='resume']")
    browser.wait("document.querySelector('#replay-state').textContent === '测试中'")
    browser.click("[data-action='stop']")
    browser.wait("document.querySelector('#replay-state').textContent === '已停止'")
    browser.click("#open-board")
    if full:
        browser.wait("document.querySelectorAll('#board-panels table').length === 2")
        browser.wait("document.querySelectorAll('#board-panels [data-origin=local]').length >= 2")
        browser.wait("Array.from(document.querySelectorAll('#board-panels table:first-of-type tr[data-origin=local]'))"
                     ".every(row=>row.cells[0].textContent !== '—')")
    else:
        browser.wait("document.querySelector('#board-panels h2')?.textContent")
    browser.capture(output / "04-leaderboard.png")
    status = browser.js("document.querySelector('#board-panels h2').textContent")
    browser.click("#open-build")
    browser.wait("document.querySelector('#context a')?.href.includes('/bundle')")
    browser.click(".manifest-details summary")
    browser.js("document.querySelector('#context a').focus()")
    browser.capture(output / "05-export.png")
    browser.viewport(610, 920)
    browser.click("#open-build")
    browser.wait("document.documentElement.scrollWidth <= 610")
    browser.js("document.querySelector('#open-build').focus()")
    browser.cdp("Input.dispatchKeyEvent", type="keyDown", key="Tab", code="Tab", windowsVirtualKeyCode=9)
    browser.cdp("Input.dispatchKeyEvent", type="keyUp", key="Tab", code="Tab", windowsVirtualKeyCode=9)
    browser.wait("document.activeElement.id === 'open-replay'")
    browser.capture(output / "06-small-keyboard.png")
    with OPENER.open(url + "/api/studio/versions/" + version + "/bundle", timeout=6) as exported:
        assert exported.status == 200 and exported.read(2) == b"PK"
    if full:
        facts = json.loads((ROOT / "runs" / "reviews" / "online-codex.json").read_text(encoding="utf-8"))
        actual = next(row["id"] for row in facts if row["scenario"] == "anomaly")
        browser.viewport(1440, 1050)
        browser.cdp("Page.navigate", url="about:blank")
        browser.wait("location.href === 'about:blank'")
        browser.cdp("Page.navigate", url=url + "/studio#replay/" + actual)
        browser.wait("document.querySelector('#replay-state')?.textContent === '测试完成'")
        browser.js("document.querySelector('#event-filter').value='review'; renderFeed()")
        browser.wait("Array.from(document.querySelectorAll('#live-events summary')).some("
                     "el=>el.textContent.includes('模型用量'))")
        browser.js("""[...document.querySelectorAll('#live-events details')].find(
          el=>el.textContent.includes('"source": "codex"')).open=true""")
        browser.capture(output / "07-codex-replay.png")
    write_json(output / "browser-report.json", {
        "status": "pass", "version": version, "leaderboard": status, "full_scoreboard": full,
        "event_delivery_ms": {"samples": len(lag), "median": lag[len(lag) // 2],
                              "p95": lag[min(len(lag) - 1, int(.95 * len(lag)))]},
        "checks": ["legacy entry", "offline validation", "publish and inspect workflow",
                   "live replay pause, resume and stop", "leaderboard render", "keyboard and small viewport", "ZIP export"],
        "native_codex_replay": full,
    })


def run_retail_browser(browser, url, output):
    browser.viewport(1440, 1100)
    browser.cdp("Page.navigate", url=url + "/studio")
    browser.wait("document.querySelector('#context h2')?.textContent === '构建摘要'")
    browser.click("#build-submit")
    browser.wait("document.querySelector('#build-state').textContent === '构建完成'")
    browser.click("#runtime-graph button[data-kind='human']")
    browser.wait("document.querySelector('#node-inspector').innerText.includes('本地操作员确认')")
    browser.capture(output / "01-build-and-graph.png")
    browser.click("#publish")
    browser.wait("document.querySelector('#build-state').textContent === '已发布'")
    version = browser.wait(r"document.querySelector('#context a')?.href?.match(/versions\/([0-9a-f]{32})/)?.[1]")
    browser.cdp("Page.navigate", url=url + "/studio#replay")
    browser.wait(f"!!document.querySelector('#replay-version option[value=\"{version}\"]')")
    browser.js(f"document.querySelector('#replay-version').value='{version}'; "
               "document.querySelector('#replay-version').dispatchEvent(new Event('change')); "
               "document.querySelector('#speed').value='slow'")
    browser.click("#replay-submit")
    browser.wait("document.querySelector('#latest-result').innerText.includes('CASE-2-')")
    browser.capture(output / "02-online.png")
    browser.wait("document.querySelector('#case-list').children.length === 7")
    browser.wait("document.querySelector('#case-list').innerText.includes('缺少客户确认')")
    browser.click("#case-list article:first-child button")
    browser.wait("document.querySelector('#case-list article:first-child').innerText.includes('SIM-')")
    browser.wait("document.querySelector('#live-events').innerText.includes('写入模拟工单')")
    browser.capture(output / "03-receipt.png")
    browser.viewport(430, 900)
    browser.wait("document.documentElement.scrollWidth <= window.innerWidth")
    browser.capture(output / "04-compact.png")
    write_json(output / "acceptance.json", {"scenario": "retail", "published_version": version,
               "replay": browser.js("location.hash.split('/')[1]"), "cases": 7,
               "checks": ["offline build", "method and approval graph", "live results",
                          "customer confirmation", "simulated receipt", "compact viewport"]})


def run_retail_codex_browser(browser, url, output, version, replay):
    browser.viewport(1440, 1100)
    browser.cdp("Page.navigate", url=url + "/studio#build/" + version)
    browser.wait("document.querySelector('#build-graph')?.innerText.includes('知识审阅 Agent')")
    browser.click("#runtime-graph button[data-kind='agent']")
    browser.wait("document.querySelector('#node-inspector')?.innerText.includes('codex_retail')")
    browser.capture(output / "01-codex-workflow.png")
    browser.cdp("Page.navigate", url=url + "/studio#replay/" + replay)
    browser.wait("document.querySelector('#replay-state')?.textContent === '测试完成'")
    browser.wait("document.querySelector('#case-list')?.innerText.includes('Agent 复核建议')")
    browser.js("document.querySelector('#case-list article:last-child').scrollIntoView({block:'center'})")
    browser.capture(output / "02-codex-replay.png")
    write_json(output / "acceptance.json", {"scenario": "retail", "published_version": version, "replay": replay,
               "checks": ["native build roles", "runtime Agent contract", "recorded Agent followup"]})


def run_discovery_browser(browser, url, output, build=False):
    from expert_data import example

    browser.viewport(1440, 1050)
    browser.cdp("Page.navigate", url=url + "/studio")
    browser.click('a[href="/discover"]')
    browser.wait("!!document.querySelector('#source')")
    checks = ["studio link"]
    if not build:
        browser.wait("document.querySelectorAll('#versions button').length > 0")
        browser.js("""Array.from(document.querySelectorAll('#versions button')).find(
          button => /可申请影子运行|保留基线/.test(button.innerText))?.click()""")
        browser.wait("!document.querySelector('#download').hidden")
    if build:
        browser.js("""(async () => {
          const csv = await (await fetch('/api/studio/discovery/example')).text();
          const transfer = new DataTransfer();
          transfer.items.add(new File([csv], 'test.csv'));
          document.querySelector('#source').files = transfer.files;
          document.querySelector('#consent').click();
          document.querySelector('#build').requestSubmit(document.querySelector('.primary'));
        })()""")
        browser.wait("location.hash.length === 33")
        browser.wait("document.querySelector('#state').innerText === '构建中'")
        browser.wait("document.querySelector('#state').innerText !== '构建中'", 1150)
        if browser.js("document.querySelector('#download').hidden"):
            raise ValueError(browser.js("document.querySelector('#reason').innerText"))
        checks.append("Codex build")
    browser.wait("document.querySelector('#ideas .card')?.innerText.length > 10")
    browser.capture(output / "ideas.png")
    browser.click('[data-view="flow"]')
    browser.wait("document.querySelectorAll('#flow .card').length >= 2")
    browser.capture(output / "graph.png")
    browser.click('[data-view="evaluation"]')
    browser.wait("document.querySelector('#evaluation').innerText.includes('独立复跑')")
    browser.capture(output / "evaluation.png")
    if build:
        lines = example(0, 100).splitlines()
        sample = "\n".join([lines[0], *lines[-320:]])
        browser.js("""(() => {
          const transfer = new DataTransfer();
          transfer.items.add(new File([""" + json.dumps(sample) + """], 'future.csv'));
          document.querySelector('#sample').files = transfer.files;
          document.querySelector('#preview').requestSubmit();
        })()""")
        browser.wait("document.querySelectorAll('#ranked details').length === 5")
        browser.click("#ranked summary")
        browser.js("document.querySelector('#ranked').scrollIntoView()")
        browser.capture(output / "preview.png")
        checks.append("future preview")
    browser.click('[data-view="ops"]')
    browser.wait("document.querySelector('#route').innerText.length > 0")
    browser.viewport(430, 900)
    browser.click('[data-view="flow"]')
    browser.wait("document.documentElement.scrollWidth <= window.innerWidth")
    browser.capture(output / "compact.png")
    checks.extend(["candidates", "graph", "metrics", "shadow status", "compact viewport"])
    write_json(output / "acceptance.json", {"checks": checks, "version": browser.js("location.hash.slice(1)")})


def run_shadow_browser(browser, url, output, version):
    import discovery
    import expert_ops
    from expert_data import example
    from expert_runtime import digest

    source = discovery.folder_for(version)
    state = discovery.summary(version)
    kind = next(i for i in range(3) if digest(example(i).encode()) == state["snapshot"])
    if state["status"] != "ready":
        raise ValueError("请选择通过开发对照的合成版本")
    with tempfile.TemporaryDirectory() as temp, patch.object(discovery, "BASE", Path(temp)):
        folder = discovery.folder_for(version)
        shutil.copytree(source, folder)
        stop = threading.Event()
        worker = threading.Thread(target=expert_ops.scheduler, args=(stop,), daemon=True)
        worker.start()
        try:
            browser.viewport(1440, 1050)
            browser.cdp("Page.navigate", url=url + "/discover#" + version)
            browser.wait("document.querySelector('#name')?.textContent.length > 0")
            browser.click('[data-view="ops"]')
            browser.wait("document.querySelector('#route').textContent.includes('尚未启用')")
            browser.click("#activate")
            browser.wait("document.querySelector('#route').textContent.includes('只读运行中')")
            lines = example(kind, 108).splitlines()
            payload = "\n".join([lines[0], *lines[-480:]])
            temp_file = folder / "pending"
            temp_file.write_text(payload, encoding="utf-8")
            temp_file.rename(folder / "inbox/test.csv")
            browser.wait("document.querySelector('#route').textContent.includes('2026-04-18')", 55)
            browser.wait("document.querySelectorAll('#online details').length === 20")
            browser.click("#pause")
            browser.wait("document.querySelector('#route').textContent.includes('已暂停')")
            browser.js("document.querySelector('#ops').scrollIntoView()")
            browser.capture(output / "shadow.png")
            status = expert_ops.status(version)
            assert status["jobs"] == {"done": 24}
            assert status["feedback"] and status["route"]["paused"]
            write_json(output / "acceptance.json", {"version": version, "jobs": status["jobs"],
                       "feedback": status["feedback"], "checks": ["approval", "inbox", "scheduler", "pause"]})
        finally:
            stop.set()
            worker.join(timeout=5)


def main():
    import websocket

    parser = argparse.ArgumentParser(description="AgentOS 本地浏览器验收")
    parser.add_argument("--chrome")
    parser.add_argument("--full-scoreboard", action="store_true")
    parser.add_argument("--codex-version")
    parser.add_argument("--retail", action="store_true")
    parser.add_argument("--discovery", action="store_true")
    parser.add_argument("--discovery-build", action="store_true")
    parser.add_argument("--discovery-shadow")
    parser.add_argument("--codex-replay")
    options = parser.parse_args()
    if options.codex_replay and not (options.retail and options.codex_version):
        parser.error("--codex-replay requires --retail and --codex-version")
    if options.codex_replay:
        folder = "browser-retail-codex"
    else:
        folder = "browser-retail" if options.retail else "browser-final" if options.full_scoreboard else "browser-candidate"
    if options.discovery_shadow:
        folder = "browser-discovery-shadow"
    elif options.discovery_build:
        folder = "browser-discovery-build"
    elif options.discovery:
        folder = "browser-discovery"
    output = ROOT / "runs" / "reviews" / folder
    output.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory(dir=output) as profile:
            proc = subprocess.Popen([
                identify_chrome(options.chrome), "--headless=new", "--no-first-run", "--disable-background-networking",
                "--disable-extensions", "--remote-debugging-port=0", f"--user-data-dir={profile}", "about:blank",
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                reply = Path(profile) / "DevToolsActivePort"
                port = until(lambda: reply.read_text().splitlines()[0] if reply.exists() else None)
                with OPENER.open(f"http://127.0.0.1:{port}/json/list", timeout=5) as resp:
                    page = next(item for item in json.load(resp) if item["type"] == "page")
                with closing(websocket.create_connection(page["webSocketDebuggerUrl"], timeout=15,
                                                         suppress_origin=True)) as connection:
                    browser, url = Browser(connection), f"http://127.0.0.1:{server.server_port}"
                    if options.discovery_shadow:
                        run_shadow_browser(browser, url, output, options.discovery_shadow)
                    elif options.discovery or options.discovery_build:
                        run_discovery_browser(browser, url, output, options.discovery_build)
                    elif options.codex_replay:
                        run_retail_codex_browser(browser, url, output, options.codex_version, options.codex_replay)
                    elif options.retail:
                        run_retail_browser(browser, url, output)
                    else:
                        run_browser(browser, url, output, options.full_scoreboard, options.codex_version)
            finally:
                proc.terminate()
                proc.wait(timeout=15)
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()

