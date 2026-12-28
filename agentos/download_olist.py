"""Download the complete 9-table Olist Brazilian E-Commerce public dataset to data/olist/."""
from __future__ import annotations

import json
from pathlib import Path
import urllib.request

TARGET_DIR = Path(__file__).resolve().parent / "data" / "olist"
REQUIRED_FILES = [
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "product_category_name_translation.csv",
]

# Public GitHub mirrors of the Brazilian E-Commerce Public Dataset by Olist
MIRRORS = [
    "https://raw.githubusercontent.com/labzinho/dataset-olist/main/data/{name}",
    "https://raw.githubusercontent.com/labzinho/dataset-olist/main/{name}",
    "https://raw.githubusercontent.com/labzinho/dataset-olist/master/{name}",
    "https://raw.githubusercontent.com/olist/work-at-olist-data/master/datasets/{name}",
    "https://raw.githubusercontent.com/rohanparis/Olist-E-Commerce-Analysis/main/data/{name}",
]


def discover_mirror() -> str:
    """Probe GitHub API / raw URLs to find a working mirror containing all 9 CSVs."""
    # First check GitHub API for labzinho/dataset-olist tree
    for repo in ("labzinho/dataset-olist", "olist/work-at-olist-data"):
        for branch in ("main", "master"):
            api_url = f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1"
            try:
                req = urllib.request.Request(api_url, headers={"User-Agent": "AgentOS-Downloader/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    tree = json.loads(resp.read().decode("utf-8")).get("tree", [])
                paths = {Path(item["path"]).name: item["path"] for item in tree if item.get("type") == "blob"}
                if all(name in paths for name in REQUIRED_FILES):
                    print(f"Found complete 9 tables in {repo}@{branch}")
                    return f"tree:{repo}:{branch}:" + json.dumps({n: paths[n] for n in REQUIRED_FILES})
            except Exception:
                continue

    # Fallback: probe known raw mirror templates
    for template in MIRRORS:
        url = template.format(name="product_category_name_translation.csv")
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AgentOS-Downloader/1.0"})
            with urllib.request.urlopen(req, timeout=12) as resp:
                if resp.status == 200:
                    return template
        except Exception:
            continue
    raise RuntimeError("未能连接到公开 GitHub 镜像，请检查网络或手动从 Kaggle 下载。")


def download_all():
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    source = discover_mirror()
    mapping = None
    if source.startswith("tree:"):
        _, repo, branch, raw_map = source.split(":", 3)
        mapping = json.loads(raw_map)

    for name in REQUIRED_FILES:
        dest = TARGET_DIR / name
        if dest.is_file() and dest.stat().st_size > 1000:
            print(f"[skip] {name} ({dest.stat().st_size / 1024:.1f} KB)")
            continue
        if mapping:
            url = f"https://raw.githubusercontent.com/{repo}/{branch}/{mapping[name]}"
        else:
            url = source.format(name=name)
        print(f"[downloading] {name} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "AgentOS-Downloader/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        dest.write_bytes(data)
        print(f"[ok] {name} ({len(data) / 1024:.1f} KB)", flush=True)

    print("ALL 9 OLIST TABLES READY:", TARGET_DIR)


if __name__ == "__main__":
    download_all()
