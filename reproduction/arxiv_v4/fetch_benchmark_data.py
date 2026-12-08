"""Download or verify the public files used in the arXiv v4 benchmarks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_or_fetch(item, root, offline):
    path = root / item["path"]
    if path.exists():
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}; preserve or relocate it before retrying")
        return
    if offline:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(item["url"], headers={"User-Agent": "itbound-benchmark-reproduction"})
    with NamedTemporaryFile(dir=path.parent, delete=False) as staged:
        temp = Path(staged.name)
        try:
            digest = hashlib.sha256()
            with urlopen(request, timeout=60) as response:
                while block := response.read(1024 * 1024):
                    staged.write(block)
                    digest.update(block)
            if digest.hexdigest() != item["sha256"]:
                raise ValueError(f"Release checksum mismatch for {item['url']}")
            staged.close()
            os.link(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def main():
    files = json.loads(Path(__file__).with_name("data-sources.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--dataset", choices=sorted({m["dataset"] for m in files}), nargs="+")
    p.add_argument("--check", action="store_true", help="Verify local files without downloading")
    args = p.parse_args()
    for item in files:
        if args.dataset and item["dataset"] not in args.dataset:
            continue
        verify_or_fetch(item, args.data_dir, args.check)
        print(item["path"])


if __name__ == "__main__":
    main()
