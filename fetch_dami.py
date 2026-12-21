#!/usr/bin/env python3
"""Download the evaluation tables of Campos et al. (2016), DAMI 30:891-927, for the MARS case study.

    python fetch_dami.py                 # writes ./dami_evaluation/ and dami_evaluation.zip

Crawls https://www.dbs.ifi.lmu.de/research/outlier-evaluation/DAMI/ (dataset pages and their variant pages) and downloads
every '*withoutdupl_norm*.evaluation.csv.gz' (normalized data without duplicates, all downsampling rates and versions).
Only the Python standard library is used. Expect roughly 1,000 small files (about 40 MB).
"""
import os
import re
import sys
import time
import zipfile
import urllib.request
from urllib.parse import urljoin

BASE = "https://www.dbs.ifi.lmu.de/research/outlier-evaluation/DAMI/"
OUT = "dami_evaluation"
PATTERN = re.compile(r"withoutdupl_norm[^/\"']*\.evaluation\.csv\.gz$")


def get(url, binary=False, tries=3):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "MARS-fetch"}), timeout=60) as r:
                data = r.read()
            return data if binary else data.decode("utf-8", "replace")
        except Exception as e:                      # retry transient errors
            if t == tries - 1:
                print(f"  failed: {url} ({e})", file=sys.stderr)
                return None
            time.sleep(2)


def links(page_url):
    html = get(page_url)
    if html is None:
        return []
    return [urljoin(page_url, h) for h in re.findall(r'href=["\']([^"\']+)["\']', html)]


def main():
    os.makedirs(OUT, exist_ok=True)
    dataset_pages = sorted({u for u in links(BASE)
                            if re.search(r"/DAMI/(literature|semantic)/[^/]+/$", u)})
    print(f"{len(dataset_pages)} dataset pages")
    files = set()
    for dp in dataset_pages:
        sub = links(dp)
        pages = [dp] + sorted({u for u in sub if u.endswith(".html") and u.startswith(dp)})
        for p in pages:
            for u in (sub if p == dp else links(p)):
                if PATTERN.search(u):
                    files.add(u)
        print(f"  {dp.rstrip('/').split('/')[-1]}: {len(pages) - 1} variant pages, {len(files)} files so far")
    with open(os.path.join(OUT, "manifest.txt"), "w") as m:
        for u in sorted(files):
            group, dataset = u.split("/DAMI/")[1].split("/")[:2]
            dst = os.path.join(OUT, group, dataset, u.split("/")[-1])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst):
                data = get(u, binary=True)
                if data is None:
                    continue
                with open(dst, "wb") as f:
                    f.write(data)
            m.write(f"{u}\n")
    with zipfile.ZipFile(f"{OUT}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, names in os.walk(OUT):
            for n in names:
                z.write(os.path.join(root, n))
    print(f"done: {len(files)} files in {OUT}/ and {OUT}.zip")


if __name__ == "__main__":
    main()
