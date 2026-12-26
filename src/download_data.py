"""Download and extract the UCI Online Retail II dataset.

The raw Excel workbook lands in ``data/raw/`` (gitignored) so the repo itself
never carries the public source file. Re-running is a no-op if the file is
already present.
"""
from __future__ import annotations

import urllib.request
import zipfile

from . import config


def download(url: str, dest_path) -> None:
    """Stream ``url`` to ``dest_path`` with a progress print."""
    print(f"[download] fetching {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "forecasting-decision-lab/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest_path, "wb") as fh:
        total = int(resp.headers.get("Content-Length", 0) or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total:
                pct = 100.0 * done / total
                print(f"\r[download] {done // 1024} KiB / {total // 1024} KiB ({pct:.0f}%)", end="")
    print(f"\n[download] saved -> {dest_path}")


def extract(zip_path, out_dir) -> None:
    """Extract the archive into ``out_dir``."""
    print(f"[download] extracting {zip_path} -> {out_dir}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    for f in sorted(out_dir.iterdir()):
        print(f"[download]   {f.name}")


def main() -> None:
    config.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    if config.RAW_XLSX.exists():
        print(f"[download] {config.RAW_XLSX.name} already present; skipping download")
        return
    if not config.RAW_ZIP.exists():
        download(config.DATASET_URL, config.RAW_ZIP)
    extract(config.RAW_ZIP, config.DATA_RAW_DIR)


if __name__ == "__main__":
    main()
