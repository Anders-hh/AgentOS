"""Fetch and hash the upstream benchmark inputs without reading evaluation labels."""
import json
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

from workflow import digest

CACHE = Path(__file__).resolve().parent / "runs" / "benchmark-cache"


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": "AgentOS benchmark reproduction"}), timeout=90) as response:
        return response.read()


def save(name, url):
    path = CACHE / name
    if not path.exists():
        content = fetch(url)
        temporary = path.with_suffix(".part")
        temporary.write_bytes(content)
        temporary.replace(path)
    return {"path": name, "url": url, "sha256": digest(path.read_bytes()), "bytes": path.stat().st_size}


def repository(key, slug, branch):
    ref = CACHE / (key + ".commit")
    if not ref.exists():
        try:
            sha = json.loads(fetch(f"https://api.github.com/repos/{slug}/commits/{branch}"))["sha"]
        except HTTPError as exc:
            if exc.code not in {403, 429}:
                raise
            branch_url = f"https://codeload.github.com/{slug}/zip/refs/heads/{branch}"
            snapshot = save(key + "-branch.zip", branch_url)
            with zipfile.ZipFile(CACHE / snapshot["path"]) as archive:
                sha = archive.comment.decode("ascii", errors="replace").strip()
            if not re.fullmatch(r"[0-9a-f]{40}", sha):
                return snapshot
        ref.write_text(sha, encoding="ascii")
    sha = ref.read_text(encoding="ascii").strip()
    return {"commit": sha, **save(key + "-code.zip", f"https://codeload.github.com/{slug}/zip/{sha}")}


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor() as pool:
        jobs = {
            "TSB-AD code": pool.submit(repository, "tsb", "TheDatumOrg/TSB-AD", "main"),
            "NAB code and data": pool.submit(repository, "nab", "numenta/NAB", "master"),
            "TSB-AD-U data": pool.submit(save, "TSB-AD-U.zip", "https://www.thedatum.org/datasets/TSB-AD-U.zip"),
            "TSB-AD site": pool.submit(save, "tsb-site.html", "https://thedatumorg.github.io/TSB-AD/"),
        }
        inputs = {key: job.result() for key, job in jobs.items()}
    site_url = inputs["TSB-AD site"]["url"]
    site = (CACHE / "tsb-site.html").read_text(encoding="utf-8")
    for index, iframe in enumerate(re.findall(r'<iframe[^>]*\bsrc=["\']([^"\']+)', site, re.I), start=1):
        url = urljoin(site_url, iframe)
        if urlparse(url).hostname in {"thedatumorg.github.io", "docs.google.com"}:
            inputs[f"TSB-AD leaderboard frame {index}"] = save(f"tsb-frame-{index}.html", url)
    (CACHE / "sources.json").write_text(json.dumps(inputs, indent=2), encoding="utf-8")
    print(json.dumps(inputs, indent=2))


if __name__ == "__main__":
    main()

