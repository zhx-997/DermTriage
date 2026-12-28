import argparse
import subprocess
from pathlib import Path

from PIL import Image


FPS = 24
FRAMES = 18 * FPS
PLATES = {"workstation": 397, "contact": 150, "field": 192, "output": 332}


def stills(build, output):
    for title, index in PLATES.items():
        with Image.open(build / "still" / f"{index:04d}.png") as frame:
            if frame.mode != "RGB" or frame.size != (2880, 1620):
                raise ValueError(f"Invalid still {index}")
            # Start with a clean image record so scene paths and render stamps stay local.
            picture = Image.frombytes("RGB", frame.size, frame.tobytes())
            picture.save(output / f"{title}.jpg", quality=94, subsampling=0, optimize=True)


def movie(build, output, ffmpeg):
    folder = build / "movie"
    files = sorted(folder.glob("*.png"))
    if files != [folder / f"{i:04d}.png" for i in range(1, FRAMES + 1)]:
        raise ValueError("Expected the complete 18-second sequence, 0001.png to 0432.png")
    for file in files:
        with Image.open(file) as frame:
            if frame.size != (1920, 1080) or frame.mode != "RGB":
                raise ValueError(file.name)
            frame.verify()
    common = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-xerror", "-n",
        "-framerate", str(FPS), "-start_number", "1", "-threads", "3", "-i", str(folder / "%04d.png"),
        "-map", "0:v:0", "-map_metadata", "-1", "-an",
    ]
    subprocess.run(common + [
        "-vf", "scale=out_color_matrix=bt709,format=yuv420p", "-colorspace", "bt709",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-c:v", "libx264",
        "-crf", "16", "-preset", "slow", "-threads", "5", "-movflags", "+faststart",
        str(output / "workstation.mp4"),
    ], check=True)
    for suffix, width, quality in [("", 960, 73), ("-mobile", 672, 75)]:
        subprocess.run(common + [
            "-vf", f"scale={width}:{width*9//16}:flags=lanczos,format=yuv420p",
            "-c:v", "libwebp_anim", "-lossless", "0", "-quality", str(quality),
            "-compression_level", "5", "-loop", "0", str(output / f"workstation{suffix}.webp"),
        ], check=True)


def main():
    parser = argparse.ArgumentParser(description="Export anonymous JPEG stills, the full movie and the README loop")
    parser.add_argument("build", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--only", choices=["stills", "movie"])
    args = parser.parse_args()
    build = args.build.resolve(strict=True)
    output = build / "export"
    output.mkdir(exist_ok=True)
    if args.only in (None, "stills"):
        stills(build, output)
    if args.only in (None, "movie"):
        movie(build, output, args.ffmpeg)


if __name__ == "__main__":
    main()
