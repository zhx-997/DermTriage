import csv
import subprocess

import pymupdf
import torch
from lxml import etree as xml

from .example import EXAMPLE, calculate, read
from .render import Artwork, BUILD, HERE, tag


def prepare():
    z, means, targets = calculate(read(EXAMPLE))
    if tuple(z.shape) != (3, 6) or tuple(means.shape) != (2, 6):
        raise ValueError("This plate compares two groups over six anchors")
    gaps = means - targets[0]
    if gaps.abs().max() > .6 or (gaps[0] * gaps[1] >= 0).any():
        raise ValueError("The plot expects opposite deviations within ±0.6")
    torch.testing.assert_close(targets[1:], gaps.relu())
    torch.testing.assert_close(gaps[1], -1.5 * gaps[0], atol=1e-6, rtol=1e-6)
    cos2 = [torch.cosine_similarity(a, b, dim=0).square().item() for a, b in (gaps, targets[1:])]
    if abs(cos2[0] - 1) > 1e-6 or cos2[1] > 1e-10:
        raise ValueError("The annotation does not match the two target angles")
    BUILD.mkdir(exist_ok=True, parents=True)
    with (BUILD / "example.csv").open("w", encoding="ascii", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["shared", "mOne", "mTwo", "dOne", "dTwo", "pOne", "pTwo", "barOne", "barTwo"])
        for row in torch.cat([targets[:1], means, gaps, targets[1:]]).T:
            values = [f"{value:.4f}" for value in row]
            writer.writerow([*values, f"{row[3]:.7f}", f"{row[4]:.7f}"])
    subprocess.run(["xelatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
                    "-file-line-error", str(HERE / "example.tex")], cwd=BUILD, check=True)
    log = (BUILD / "example.log").read_text(encoding="utf-8")
    if "Missing character:" in log or "Overfull " in log:
        raise ValueError("Check example.log for missing glyphs or overflow")


def assemble():
    with pymupdf.open(BUILD / "example.pdf") as pdf:
        if len(pdf) != 14:
            raise ValueError("Expected the base chart and six readings for each layout")
        for start, suffix, w, h in [(0, "", 1120, 590), (7, "-mobile", 600, 730)]:
            art = Artwork("仿体单图的分组监督目标",
                          "两组偏差方向相反。保留各自的正偏差后，每列只有一组为正，两个目标的内积为零。",
                          w, h)
            style = xml.SubElement(art.svg, tag("style"))
            style.text = (HERE / "example.css").read_text(encoding="utf-8")
            for i in range(7):
                sheet = pdf[start+i]
                if abs(sheet.rect.width-w) > .1 or abs(sheet.rect.height-h) > .1:
                    raise ValueError(f"Unexpected plate dimensions on page {sheet.number + 1}")
                if i == 0:
                    art.layer(sheet, "base", art.svg)
                else:
                    box = xml.SubElement(art.svg, tag("g"), {"id": f"anchor-{i}", "class": "reading",
                                                             "opacity": "1" if i == 1 else "0"})
                    art.layer(sheet, f"detail-{i}", box)
            art.save(HERE.parent / "stages" / f"05-targets{suffix}.svg")


if __name__ == "__main__":
    prepare()
    assemble()
