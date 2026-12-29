import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import pymupdf

from workstation_motion import CONTACT_START, END, FIELD_VIEW, FPS, LIFT_START, chapter_position, state_at


HERE = Path(__file__).resolve().parent
LAYOUTS = (("", 960, 154), ("-mobile", 672, 196))


def readings(t, result):
    state = state_at(t)
    score = f"{result['mel_score']:.4f}"
    width, channels = 0, 0
    step, _ = chapter_position(t)
    if step == 1:
        kind = 0
    elif t < CONTACT_START:
        kind = 1
    elif t < FIELD_VIEW:
        kind = 2
    elif step == 2:
        kind = 3 if t < FIELD_VIEW + 1 else 4
    elif step == 3:
        kind = 5
        feature = result["features"][state.panel - 1]
        width, channels = feature["width"], feature["channels"]
    else:
        kind = 6 if t < LIFT_START else 7
    gap = f"{state.gap_mm:.1f}" if kind in (0, 1) else ""
    if kind == 1 and state.gap_mm < .1:
        gap = "< 0.1"
    return step, kind, gap, width, channels, score


def prepare(build):
    result = json.loads((HERE / "phantom.json").read_text(encoding="utf-8"))
    with (HERE / "phantom.png").open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != result["image_sha256"]:
            raise ValueError("The phantom and the inference report do not match")
    if len(result["features"]) != 5 or not 0 <= result["mel_score"] <= 1:
        raise ValueError("Expected five feature maps and one MEL score")
    build.mkdir(exist_ok=True, parents=True)
    # Reuse a typeset plate whenever two frames have the same content.
    pages, order = {}, []
    for i in range(END):
        record = readings(i / FPS, result)
        order.append(pages.setdefault(record, len(pages)))
    with (build / "readouts.csv").open("w", newline="", encoding="ascii") as file:
        writer = csv.writer(file)
        writer.writerow(["step", "kind", "gap", "width", "channels", "score"])
        writer.writerows(pages)
    subprocess.run(["xelatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
                    "-file-line-error", str(HERE / "captions.tex")], check=True, cwd=build)
    log = (build / "captions.log").read_text(encoding="utf-8")
    if "Missing character:" in log or "Overfull " in log:
        raise ValueError("Check caption fonts or overflowing text in captions.log")
    return order


def make_strips(build, order):
    with pymupdf.open(build / "captions.pdf") as pdf:
        if len(pdf) != 2 * len(set(order)):
            raise ValueError("Missing caption layout")
        for variant, (suffix, width, height) in enumerate(LAYOUTS):
            directory = build / ("strip" + suffix)
            directory.mkdir(exist_ok=True)
            for frame, index in enumerate(order, 1):
                sheet = pdf[2 * index + variant]
                if abs(sheet.rect.width - width) > .1 or abs(sheet.rect.height - height) > .1:
                    raise ValueError("Incorrect readout size")
                # Render the progress line independently of the measured readouts.
                canvas = pymupdf.open()
                page = canvas.new_page(width=width, height=height)
                page.show_pdf_page(page.rect, pdf, sheet.number)
                _, progress = chapter_position((frame - 1) / FPS)
                page.draw_rect((0, height - 6, width * progress, height),
                               color=None, fill=(.08, .49, .81))
                page.get_pixmap(matrix=pymupdf.Matrix(2, 2), alpha=False).save(directory / f"{frame:04d}.png")
                canvas.close()


def render(build, ffmpeg):
    output = build / "export"
    output.mkdir(exist_ok=True)
    for suffix, width, height in LAYOUTS:
        filters = (
            f"[0:v]scale={width}:{width*9//16}:flags=lanczos:out_color_matrix=bt709,"
            "format=yuv420p10le,setsar=1[image];"
            f"[1:v]scale={width}:{height}:flags=lanczos:out_color_matrix=bt709,"
            "format=yuv420p10le,setsar=1[legend];"
            "[image][legend]vstack=inputs=2:shortest=1[program]"
        )
        subprocess.run([
            ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-n",
            "-threads", "3", "-i", str(HERE / "workstation.mp4"),
            "-framerate", str(FPS), "-start_number", "1", "-threads", "2",
            "-i", str(build / ("strip" + suffix) / "%04d.png"),
            "-filter_complex", filters, "-map", "[program]", "-map_metadata", "-1", "-an",
            "-frames:v", str(END), "-colorspace", "bt709", "-color_primaries", "bt709",
            "-color_trc", "bt709", "-c:v", "libaom-av1", "-usage", "good", "-cpu-used", "5",
            "-row-mt", "1", "-threads", "6", "-crf", "15" if suffix else "18", "-b:v", "0", "-g", "144",
            "-tune", "ssim", "-loop", "0", str(output / f"workstation{suffix}.avif"),
        ], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild the two captioned views from the 1080p film")
    parser.add_argument("build", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    work = args.build.resolve() / "captions"
    make_strips(work, prepare(work))
    render(work, args.ffmpeg)
