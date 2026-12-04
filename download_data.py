"""Download only selected 100x100 classes from Kaggle's public ZIP using byte ranges."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import hashlib
from pathlib import Path
import struct
import time
import zlib
from urllib.parse import urlparse

import pandas as pd
import requests
from remotezip import RemoteZip

from config import ARTIFACTS, N_CLASSES, choose_classes

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/moltean/fruits"
PREFIX = "fruits-360_100x100/fruits-360/"


def download(destination: Path, artifacts: Path = ARTIFACTS, workers: int = 4):
    """Read the ZIP directory, report inventory first, then fetch complete class ranges."""
    destination.mkdir(parents=True, exist_ok=True); artifacts.mkdir(parents=True, exist_ok=True)
    response = requests.get(KAGGLE, stream=True, timeout=60)
    response.raise_for_status(); url = response.url; archive_size = response.headers.get("Content-Length")
    response.close()
    with RemoteZip(url) as remote:
        infos = remote.infolist()
    groups = defaultdict(list); inventory = Counter()
    by_offset = sorted(infos, key=lambda f: f.header_offset)
    next_offset = {a.header_offset: b.header_offset for a, b in zip(by_offset, by_offset[1:])}
    for f in infos:
        if not f.filename.startswith(PREFIX):
            continue
        parts = f.filename[len(PREFIX):].split("/")
        if len(parts) == 3 and parts[0] in ("Training", "Test"):
            groups[(parts[0], parts[1])].append(f); inventory[(parts[0], parts[1])] += 1
    counts = {label: n for (split, label), n in inventory.items() if split == "Training"}
    saved_classes = artifacts / "class_list.json"
    selected = json.loads(saved_classes.read_text()) if saved_classes.exists() else choose_classes(counts)
    if len(selected) != N_CLASSES or not set(selected) <= set(counts):
        raise ValueError("Saved class list conflicts with N_CLASSES or this source. Use a fresh --artifacts folder for a new experiment.")
    frame = pd.DataFrame([{"split": s, "class": c, "images": n} for (s, c), n in sorted(inventory.items())])
    frame.to_csv(artifacts / "source_inventory.csv", index=False)
    summary = {"source": "Kaggle moltean/fruits", "download_url": KAGGLE,
               "archive_bytes": int(archive_size) if archive_size else None,
               "archive_storage_path": urlparse(url).path,
               "source_index_sha256": hashlib.sha256("\n".join(f"{f.filename}:{f.compress_size}:{f.CRC}"
                    for f in infos if f.filename.startswith(PREFIX)).encode()).hexdigest(),
               "source_class_count": len(counts), "source_training_images": sum(counts.values()),
               "source_test_images": sum(n for (s, _), n in inventory.items() if s == "Test"),
               "selected_classes": len(selected), "classes": selected,
               "structure": "fruits-360_100x100/fruits-360/{Training,Test}/<class>/*.jpg",
               "test_pixels_read": False}
    (artifacts / "source_inspection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (artifacts / "class_list.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    def get_group(key):
        split, label = key
        files = sorted(groups[key], key=lambda f: f.header_offset)
        folder = destination / split / label; folder.mkdir(parents=True, exist_ok=True)
        if all((folder / Path(f.filename).name).is_file() and
               (folder / Path(f.filename).name).stat().st_size == f.file_size for f in files):
            return key, len(files), "already present"
        begin = files[0].header_offset
        end = next_offset[files[-1].header_offset] - 1
        blob = None
        for attempt in range(4):
            try:
                r = requests.get(url, headers={"Range": f"bytes={begin}-{end}"}, timeout=(30, 180))
                r.raise_for_status()
                if r.status_code != 206 or len(r.content) != end - begin + 1:
                    raise RuntimeError("Server did not honor ZIP byte range; use Kaggle CLI download instead.")
                blob = r.content; break
            except (requests.RequestException, RuntimeError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        for f in files:
            offset = f.header_offset - begin
            header = struct.unpack_from("<4s5H3I2H", blob, offset)
            if header[0] != b"PK\x03\x04":
                raise RuntimeError("Invalid local ZIP header.")
            start = offset + 30 + header[-2] + header[-1]
            compressed = blob[start:start + f.compress_size]
            data = zlib.decompress(compressed, -15) if f.compress_type == 8 else compressed
            if len(data) != f.file_size or zlib.crc32(data) != f.CRC:
                raise RuntimeError(f"ZIP CRC failed for {f.filename}")
            (folder / Path(f.filename).name).write_bytes(data)
        return key, len(files), "downloaded and CRC checked"

    keys = [(split, label) for split in ("Training", "Test") for label in selected]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(get_group, key) for key in keys]
        for i, future in enumerate(as_completed(futures), 1):
            key, count, status = future.result()
            print(f"[{i}/{len(keys)}] {key[0]}/{key[1]}: {count} images ({status})", flush=True)
    print(f"Dataset ready at {destination.resolve()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/fruits-360"))
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    download(args.dest, args.artifacts, args.workers)
