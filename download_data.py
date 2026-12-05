#!/usr/bin/env python3
"""Download and extract the SpamAssassin public corpus subsets used in this project.

The project uses two balanced subsets:

    easy_ham_2  -> legitimate emails (label: ham)
    spam_2      -> unwanted emails    (label: spam)

Files are stored under ``data/raw/<subset>/``. Re-running the script is safe:
files that already exist are skipped.

Usage:
    python download_data.py
"""

from __future__ import annotations

import sys
import tarfile
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://spamassassin.apache.org/old/publiccorpus"
SUBSETS = [
    ("easy_ham_2", "20030228_easy_ham_2.tar.bz2"),
    ("spam_2", "20030228_spam_2.tar.bz2"),
]

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
ARCHIVE_DIR = ROOT / "data" / "archives"


def human_size(num_bytes: int) -> str:
    """Return a readable file size (e.g. '1.4 MB')."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def download(url: str, destination: Path) -> None:
    """Download ``url`` to ``destination`` with a simple progress indicator."""
    if destination.exists() and destination.stat().st_size > 0:
        print(f"[skip] {destination.name} already downloaded")
        return

    print(f"[get ] {url}")
    tmp = destination.with_suffix(destination.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=180) as response, tmp.open("wb") as handle:
            total = int(response.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = response.read(1 << 16)
                if not chunk:
                    break
                handle.write(chunk)
                done += len(chunk)
                if total:
                    print(
                        f"\r       {done * 100 / total:5.1f}%  ({human_size(done)} / {human_size(total)})",
                        end="",
                        flush=True,
                    )
        print()
    except (urllib.error.URLError, TimeoutError) as exc:
        tmp.unlink(missing_ok=True)
        sys.exit(f"ERROR: could not download {url}\n       {exc}")

    tmp.replace(destination)


def extract(archive: Path, target: Path, expected_dir: str) -> None:
    """Extract ``archive`` into ``target`` (contains ``expected_dir``)."""
    extracted = target / expected_dir
    if extracted.is_dir() and any(extracted.iterdir()):
        print(f"[skip] {expected_dir} already extracted")
        return

    print(f"[ext ] {archive.name}")
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:bz2") as tar:
        try:
            # 'data' filter avoids absolute paths / device files (Python 3.12+).
            tar.extractall(target, filter="data")
        except TypeError:  # older Python versions
            tar.extractall(target)


def main() -> int:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for folder_name, archive_name in SUBSETS:
        url = f"{BASE_URL}/{archive_name}"
        archive_path = ARCHIVE_DIR / archive_name
        download(url, archive_path)
        extract(archive_path, RAW_DIR, folder_name)

    print("\nDataset folders ready:")
    total = 0
    for folder_name, _ in SUBSETS:
        folder = RAW_DIR / folder_name
        count = sum(1 for p in folder.iterdir() if p.is_file()) if folder.is_dir() else 0
        total += count
        print(f"  {folder_name:<12} {count:>5} email files")
    print(f"  {'TOTAL':<12} {total:>5} email files")

    print("\nNext step: python prepare_data.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
