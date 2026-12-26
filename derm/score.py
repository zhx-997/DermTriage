"""Write private, per-image predictions for a local calibration or evaluation partition."""

import argparse
import csv
from pathlib import Path

import torch

from .data import read_image, transform
from .models import student


@torch.inference_mode()
def score(checkpoint, manifest, output, batch, device):
    if batch <= 0:
        raise ValueError("Expected a positive batch size")
    model = student(checkpoint).eval().to(device)
    preprocess = transform(False)
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = ["image_id", "label"]
        if "patient_id" in reader.fieldnames:
            fields.append("patient_id")
        rows = list(reader)
    if not rows or len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("Expected a non-empty partition with unique image IDs")
    for start in range(0, len(rows), batch):
        subset = rows[start:start + batch]
        x = torch.stack([read_image(manifest.parent / row["path"], preprocess) for row in subset])
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(x.to(device))
        scores = logits.float().softmax(dim=1)[:, 1].tolist()
        for row, value in zip(subset, scores, strict=True):
            if not 0 <= value <= 1 or row["label"] not in {"0", "1"}:
                raise ValueError("Invalid score or label")
            row["score"] = value
    with output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + ["score"])
        writer.writeheader()
        writer.writerows({name: row[name] for name in writer.fieldnames} for row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    score(args.checkpoint, args.manifest, args.output, args.batch, args.device)
