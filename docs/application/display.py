import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image


HERE = Path(__file__).resolve().parent


def prepare(folder, source):
    report = json.loads((source / "phantom.json").read_text(encoding="utf-8"))
    image = source / "phantom.png"
    with image.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != report["image_sha256"]:
            raise ValueError("Score and input image come from different runs")
    with Image.open(image) as sample:
        if sample.size != (1024, 1024) or sample.mode != "RGB":
            raise ValueError("Expected a 1024 × 1024 RGB capture")
    features, score = report["features"], report["mel_score"]
    if report["images"] != 1 or not 0 <= score <= 1:
        raise ValueError("One input and its softmax score are required")
    sizes = [(f["index"], f["channels"], f["width"]) for f in features]
    if sizes != [(1, 16, 112), (3, 24, 56), (6, 40, 28), (12, 112, 14), (16, 960, 7)]:
        raise ValueError("Unexpected feature shapes")
    folder.mkdir(parents=True, exist_ok=True)
    if folder == source or folder == HERE:
        raise ValueError("Use a dedicated build directory")
    shutil.copyfile(image, folder / "phantom.png")
    with (folder / "screen.csv").open("w", encoding="ascii", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["score", "width", "col", "row", "rms"])
        for layer in features:
            grid = layer["response"]
            if len(grid) != 7 or any(len(row) != 7 for row in grid):
                raise ValueError("Expected five 7 × 7 response grids")
            values = [cell for row in grid for cell in row]
            if min(values) < 0 or max(values) != 100:
                raise ValueError("The maximum of each response grid must be 100")
            for y, row in enumerate(grid):
                for x, value in enumerate(row):
                    writer.writerow([f"{score:.4f}", layer["width"], x, y, value])


def render(folder):
    subprocess.run([
        "xelatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
        "-file-line-error", str(HERE / "screen.tex"),
    ], cwd=folder, check=True)
    log = (folder / "screen.log").read_text(encoding="utf-8")
    if "Missing character:" in log or "Overfull " in log:
        raise ValueError("Check glyph coverage and layout in screen.log")
    subprocess.run([
        "pdftoppm", "-scale-to-x", "2880", "-scale-to-y", "1620", "-png", "screen.pdf", "panel",
    ], cwd=folder, check=True)
    for index in range(1, 8):
        with Image.open(folder / f"panel-{index}.png") as panel:
            if panel.size != (2880, 1620):
                raise ValueError("Unexpected monitor resolution")
            panel.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the monitor textures from a rendered input and its measured response")
    parser.add_argument("build", type=Path)
    parser.add_argument("--source", type=Path, default=HERE, help="Folder containing phantom.png and phantom.json")
    args = parser.parse_args()
    prepare(args.build.resolve(), args.source.resolve())
    render(args.build.resolve())
