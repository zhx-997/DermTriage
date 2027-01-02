import csv
import hashlib
import io
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util import Retry


ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
THREAD = threading.local()
DEV_SHA = "dcdaa83c1d8c31fb47ea4a08671f4086158a7ccceecde0b4b7a898f64337dccc"
FILES_SHA = "e2d08db94a3ccb2b712506dcf86425c5feb34fb6ea14812004a88f4b316396ea"
STRESS_SHA = "aab258cc5dedfdf1d6e0277279ed9032413c1f9a8d9d6e2e56275ff180bf28d3"
HASHES_SHA = "9d00396cad63a2d6f4d4f04c7dc3cfc908d8537354e44008a58fb6e7d286f77b"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(name):
    path, = ROOT.rglob(name)
    return path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(name, expected):
    path = unique(name)
    require(digest(path) == expected, f"Changed manifest: {name}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len({r["image_id"] for r in rows}) == len(rows), "Duplicate image")
    return sorted(rows, key=lambda row: row["image_id"])


def resize(rgb):
    return np.asarray(rgb.resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)


def fetch(row):
    if not hasattr(THREAD, "http"):
        THREAD.http = requests.Session()
        retry = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
        THREAD.http.mount("https://", HTTPAdapter(max_retries=retry))
    url = f"https://isic-archive.s3.amazonaws.com/images/{row['image_id']}.jpg"
    require(url == row["url"], "Unexpected E51 URL")
    with THREAD.http.get(url, timeout=(15, 90), allow_redirects=False) as response:
        response.raise_for_status()
        data = response.content
        require(response.status_code == 200 and hashlib.sha256(data).hexdigest() == row["sha256"],
                "E51 image checksum mismatch")
    with Image.open(io.BytesIO(data)) as image:
        return resize(image.convert("RGB"))


def mirror(item):
    path, expected = item
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        w, h = rgb.size
        pixels = w.to_bytes(4, "little") + h.to_bytes(4, "little") + rgb.tobytes()
        require(hashlib.sha256(pixels).hexdigest() == expected["pixel_sha256"], "ISIC 2019 pixel mismatch")
        return resize(rgb)


def export(name, rows, items, reader, workers):
    require(len(rows) == len(items), "Incomplete input")
    path = OUT / f"{name}.npy"
    array = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(len(rows), 224, 224, 3))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(rows), 128):
            for i, data in enumerate(pool.map(reader, items[start:start + 128]), start):
                array[i] = data
            if start % 512 == 0:
                print(name, min(start + 128, len(rows)), "/", len(rows), flush=True)
    array.flush()
    del array
    order = hashlib.sha256("\n".join(r["image_id"] for r in rows).encode()).hexdigest()
    return dict(n=len(rows), mel=sum(int(r["label"]) for r in rows), order=order, sha256=digest(path))


def main():
    require(OUT.is_dir() and ROOT.is_dir(), "Only run on Kaggle")
    dev = table("e51_dev_splits.csv", DEV_SHA)
    files = table("e51_dev_image_download_manifest.csv", FILES_SHA)
    require(len(dev) == len(files) == 6641 and all(a["image_id"] == b["image_id"]
            for a, b in zip(dev, files, strict=True)), "E51 alignment")
    patients = set()
    for split, count, mel in [("calibrate", 3550, 69), ("select", 3091, 53)]:
        rows = [r for r in dev if r["split"] == split]
        ids = {r["patient_id"] for r in rows}
        require((len(rows), sum(int(r["label"]) for r in rows), len(ids)) == (count, mel, 206)
                and not patients & ids and "" not in ids, "E51 patient partition")
        patients.update(ids)
    guard = json.loads(unique("e68_overlap_guard_private.json").read_text())
    keep = set(guard["remaining_candidate_ids_private"])
    require(guard["status"] == "completed" and guard["dev_manifest_sha256"] == DEV_SHA
            and len(keep) == 2741 and guard["dhash_le2_candidate_pairs_vs_dev"] == 8, "E68 filter")
    stress = [r for r in table("e79_isic2019_residual_manifest.csv", STRESS_SHA) if r["image_id"] in keep]
    require(len(stress) == 2741 and sum(int(r["label"]) for r in stress) == 534, "ISIC 2019 subset")
    require(keep.isdisjoint(r["image_id"] for r in dev), "Cross-year overlap")
    labels = {r["image_id"]: r for r in table("isic2019_image_hashes.csv", HASHES_SHA)}
    images = {}
    for p in unique("isic-2019").rglob("*.jpg"):
        iid = p.stem.upper()
        if iid in keep:
            require(iid not in images, "Duplicate mirror entry")
            images[iid] = p
    require(images.keys() == keep, "Incomplete ISIC 2019 mirror")
    require(all(int(labels[r["image_id"]]["mel"]) == int(r["label"]) for r in stress), "ISIC 2019 labels")
    items = [(images[r["image_id"]], labels[r["image_id"]]) for r in stress]
    report = {"stress": export("stress", stress, items, mirror, 3),
              "dev": export("dev", dev, files, fetch, 10)}
    np.save(OUT / "stress_labels.npy", np.asarray([int(r["label"]) for r in stress], dtype=np.uint8))
    report["stress"]["labels_sha256"] = digest(OUT / "stress_labels.npy")
    (OUT / "images.json").write_text(json.dumps(report, indent=2))
    print("EVALUATION_IMAGES_READY", report, flush=True)


if __name__ == "__main__":
    main()
