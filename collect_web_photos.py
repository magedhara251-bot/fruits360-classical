"""Collect open-license Commons candidates; freeze a visually reviewed test cohort."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
import re
from time import sleep

import pandas as pd
from PIL import Image, ImageDraw, ImageOps
import requests

API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "FruitLabCourse/1.0 (classical image recognition educational test collection)"
QUERIES = {
    "Kiwi": 'intitle:kiwi filetype:bitmap -cut -sliced -kiwiberries -arguta -flower -bird -tree -logo',
    "Pineapple": 'pineapple fruit filetype:bitmap -juice -cake -canned -flower',
    "Strawberry": 'strawberry fruit filetype:bitmap -jam -cream -cake -flower -drink',
    "Pomegranate": 'pomegranate fruit filetype:bitmap -juice -seeds -flower -cut',
    "Fig": 'fig fruit filetype:bitmap -wasp -diagram -leaf -sliced -cake',
    "Avocado": 'avocado fruit filetype:bitmap -cut -seed -flower -sliced -oil',
    "Orange": 'orange fruit filetype:bitmap -juice -flower -cut -tree -drink',
    "Plum": 'plum fruit filetype:bitmap -flower -blossom -wine -cake -jam',
}


def clean(value):
    """Keep plain-text attribution from Commons HTML metadata."""
    return html.unescape(re.sub(r"<[^>]+>", " ", value or "")).strip()


def get(url, params=None):
    """Use a descriptive user agent and a small bounded retry budget."""
    for attempt in range(3):
        try:
            response = requests.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=(10, 40))
            if response.status_code == 429:
                delay = max(5, int(response.headers.get("Retry-After", 30)))
                while delay:
                    interval = min(30, delay); sleep(interval); delay -= interval
                raise RuntimeError("Wikimedia rate-limited this candidate; skipped without using model predictions")
            response.raise_for_status(); return response
        except requests.RequestException:
            if attempt == 2:
                raise
            sleep(1 + attempt)


def collect(destination: Path, limit: int = 12):
    """Collect by metadata/license criteria only; do not load any classifier."""
    destination.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for fruit_type, query in QUERIES.items():
        response = get(API, {"action": "query", "generator": "search", "gsrsearch": query,
            "gsrnamespace": 6, "gsrlimit": 24 if fruit_type == "Kiwi" else limit, "prop": "imageinfo", "iiprop": "url|extmetadata|sha1",
            "iiurlwidth": 640, "format": "json"}).json()
        (destination / f"{fruit_type}_api.json").write_text(json.dumps(response, indent=2), encoding="utf-8")
        pages = sorted(response.get("query", {}).get("pages", {}).values(), key=lambda row: row.get("index", 999))
        eligible = []
        for page in pages:
            info = page.get("imageinfo", [{}])[0]; meta = info.get("extmetadata", {})
            value = lambda key: clean(meta.get(key, {}).get("value", ""))
            license_name = value("LicenseShortName")
            if not any(token in license_name.lower() for token in ("cc by", "cc0", "public domain")):
                continue
            if any(token in (page["title"] + " " + value("ImageDescription")).lower() for token in ("fruits-360", "fruits360", "illustration", "drawing", "painting")):
                continue
            identifier = f"{fruit_type}_{page['pageid']}"
            eligible.append({"id": identifier, "type": fruit_type, "page_id": page["pageid"],
                "title": page["title"], "search_rank": page.get("index"),
                "source_url": info["descriptionurl"], "original_url": info["url"],
                "download_url": info.get("thumburl", info["url"]), "license": license_name,
                "license_url": value("LicenseUrl") or "https://commons.wikimedia.org/wiki/Commons:Public_domain",
                "author": value("Artist"), "credit": value("Credit"), "description": value("ImageDescription"),
                "original_sha1": info.get("sha1", ""), "role": "test_only"})

        def download(row):
            file = destination / fruit_type / f"{row['id']}.jpg"; file.parent.mkdir(exist_ok=True)
            if not file.exists():
                content = get(row["download_url"]).content
                # Preserve downloaded bytes for reproducible hashing and licensing.
                file.write_bytes(content)
            with Image.open(file) as image:
                image.load(); width, height = image.size
            return {**row, "candidate_path": str(file.resolve()), "download_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                    "width": width, "height": height, "modifications": "Commons-provided thumbnail, no manual crop"}

        rows = []
        for row in eligible:
            try:
                rows.append(download(row))
            except (requests.RequestException, RuntimeError, OSError) as exc:
                print(f"Skipped {row['id']}: {str(exc)[:100]}", flush=True)
            sleep(.6)
        all_rows.extend(rows)
        pd.DataFrame(all_rows).to_csv(destination / "CANDIDATES.csv", index=False)
        print(f"{fruit_type}: {len(rows)} open-license candidates downloaded", flush=True)
    frame = pd.DataFrame(all_rows)
    frame.to_csv(destination / "CANDIDATES.csv", index=False)
    for fruit_type, rows in frame.groupby("type", sort=False):
        sheet = Image.new("RGB", (4 * 210, ((len(rows) + 3) // 4) * 180), "white")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(rows.itertuples(index=False)):
            with Image.open(row.candidate_path) as image:
                tile = ImageOps.contain(image.convert("RGB"), (200, 145))
            x, y = (i % 4) * 210, (i // 4) * 180
            sheet.paste(tile, (x, y)); draw.text((x + 2, y + 148), row.id, fill="black")
        sheet.save(destination / f"contact_{fruit_type}.jpg", quality=90)
    print(f"Candidates: {destination / 'CANDIDATES.csv'}; visually review before freezing, without model predictions.", flush=True)


def freeze(candidates: Path, selection: Path, destination: Path):
    """Save five selected, reviewed images per type and a frozen provenance CSV."""
    import shutil
    chosen = json.loads(selection.read_text())
    frame = pd.read_csv(candidates / "CANDIDATES.csv", keep_default_na=False)
    selected = frame[frame.id.isin([identifier for ids in chosen.values() for identifier in ids])].copy()
    if set(chosen) != set(QUERIES) or any(len(ids) != 5 for ids in chosen.values()) or len(selected) != 40:
        raise ValueError("Freeze exactly five unique candidates for each of the eight target types")
    if selected.original_sha1.duplicated().any():
        raise ValueError("Duplicate original Commons image in selected cohort")
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    for row in selected.itertuples(index=False):
        folder = destination / row.type; folder.mkdir(exist_ok=True)
        file = folder / f"{row.id}.jpg"; shutil.copy2(row.candidate_path, file)
        paths.append(file.relative_to(destination).as_posix())
    selected["relative_path"] = paths
    selected["review_criteria"] = "Visual fruit identity, open license, different image, whole/mostly whole fruit; no prediction-based selection"
    full = selected.drop(columns=["candidate_path"])
    (destination / "FULL_PROVENANCE.json").write_text(json.dumps(full.to_dict("records"), indent=2), encoding="utf-8")
    columns = ["id", "type", "title", "relative_path", "source_url", "download_url", "license", "license_url", "author", "credit",
               "download_sha256", "original_sha1", "modifications", "role", "review_criteria"]
    full[columns].to_csv(destination / "SOURCES.csv", index=False)
    digest = hashlib.sha256((destination / "SOURCES.csv").read_bytes()).hexdigest()
    (destination / "DATASET.json").write_text(json.dumps({"role": "test_only", "images": 40, "types": list(chosen),
        "five_per_type": True, "sources_sha256": digest, "frozen_before_evaluation": True,
        "label_granularity": "fruit type, not Fruits-360 numbered variety",
        "exclusions": "Never use these files as training data, augmentation backgrounds, or tuning data"}, indent=2))
    (destination / "README.txt").write_text("Independent openly licensed WEB PHOTO test set. Not phone photos.\nSources, authors and licenses are in SOURCES.csv.\nDo not train, tune or create backgrounds using these images.\nThe cohort was frozen before any model prediction. Labels are fruit types, not numbered dataset varieties.\n", encoding="utf-8")
    print(f"Frozen test cohort: {len(selected)} photos; source-manifest SHA256 {digest}")


def restore(destination: Path):
    """Download exactly the frozen source list without reselecting any examples."""
    frame = pd.read_csv(destination / "SOURCES.csv", keep_default_na=False)
    metadata = json.loads((destination / "DATASET.json").read_text())
    if hashlib.sha256((destination / "SOURCES.csv").read_bytes()).hexdigest() != metadata["sources_sha256"]:
        raise ValueError("Frozen source list changed")
    for row in frame.itertuples(index=False):
        file = destination / row.relative_path
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            content = get(row.download_url).content
            if hashlib.sha256(content).hexdigest() != row.download_sha256:
                raise ValueError(f"Remote image revision changed for {row.id}; do not silently replace a frozen test photo")
            file.write_bytes(content)
            sleep(.8)
        print("Restored", row.id, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=Path(".cache/web_candidates"))
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--dest", type=Path, default=Path("data/web_holdout"))
    parser.add_argument("--restore", action="store_true", help="Restore only the frozen SOURCES.csv cohort")
    args = parser.parse_args()
    if args.restore:
        restore(args.dest)
    elif args.selection:
        freeze(args.candidates, args.selection, args.dest)
    else:
        collect(args.candidates, args.limit)
