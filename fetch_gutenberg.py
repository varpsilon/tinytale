"""Download pinned Project Gutenberg books listed in data/expansion/books.json.

The candidate list is pinned by Gutenberg ebook id, title, and author so the
corpus can be rebuilt deterministically. Existing local files are kept and
re-verified; new downloads go to data/raw/pg<id>.txt. A fetch manifest records
the URL, byte size, and sha256 for every available book.

Usage:
    python3 fetch_gutenberg.py            # download missing candidates
    python3 fetch_gutenberg.py --verify   # only verify/checksum existing files
"""

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BOOKS_FILE = ROOT / "data/expansion/books.json"
RAW_DIR = ROOT / "data/raw"
MANIFEST_FILE = ROOT / "data/expansion/fetch_manifest.json"
USER_AGENT = "TinyTale-corpus-builder/1.0 (public-domain Gutenberg data)"
URL_TEMPLATE = "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt"
WORKERS = 8
RETRIES = 4


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def looks_like_gutenberg(path):
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            head = f.read(20000)
    except OSError:
        return False
    return "PROJECT GUTENBERG" in head.upper()


def download_one(book):
    gid = int(book["id"])
    path = RAW_DIR / book["file"]
    if path.exists() and path.stat().st_size > 0 and looks_like_gutenberg(path):
        return book, path, False, None
    url = URL_TEMPLATE.format(id=gid)
    last_err = None
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) < 5000 or b"PROJECT GUTENBERG" not in data[:20000].upper():
                raise ValueError(f"unexpected payload ({len(data)} bytes)")
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, path)
            return book, path, True, None
        except Exception as exc:  # noqa: BLE001 - retry any fetch error
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    return book, path, False, repr(last_err)


def main():
    verify_only = "--verify" in sys.argv[1:]
    if not BOOKS_FILE.exists():
        raise SystemExit(f"Missing {BOOKS_FILE}")
    books = json.loads(BOOKS_FILE.read_text(encoding="utf-8"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    todo = []
    existing = []
    for book in books:
        path = RAW_DIR / book["file"]
        if path.exists() and looks_like_gutenberg(path):
            existing.append(book)
        else:
            if verify_only:
                continue
            todo.append(book)

    print(
        f"{len(books)} candidates | {len(existing)} local | "
        f"{len(todo)} to download | verify_only={verify_only}"
    )

    failures = []
    downloaded = 0
    if todo:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = [pool.submit(download_one, b) for b in todo]
            for i, fut in enumerate(as_completed(futures), 1):
                book, path, was_new, err = fut.result()
                if err:
                    failures.append(
                        {"id": book["id"], "title": book["title"], "error": err}
                    )
                    print(f"  [FAIL] {book['id']:>6} {book['title'][:55]}: {err}")
                else:
                    downloaded += int(was_new)
                    if i % 25 == 0 or i == len(todo):
                        print(f"  progress {i}/{len(todo)} (downloaded {downloaded})")

    manifest = []
    missing = []
    for book in books:
        path = RAW_DIR / book["file"]
        if path.exists() and looks_like_gutenberg(path):
            manifest.append(
                {
                    "id": int(book["id"]),
                    "file": book["file"],
                    "title": book["title"],
                    "author": book["author"],
                    "group": book["group"],
                    "kind": book["kind"],
                    "priority": book.get("priority", 1),
                    "source": book.get("source", "gutenberg"),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
        else:
            missing.append(book["id"])
    MANIFEST_FILE.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(
        f"Downloaded {downloaded} | available {len(manifest)} | "
        f"failures {len(failures)} | missing {len(missing)}"
    )
    if failures:
        print("Failures:", json.dumps(failures, indent=1)[:2000])
    if missing:
        print("Missing ids:", missing[:100])


if __name__ == "__main__":
    main()
