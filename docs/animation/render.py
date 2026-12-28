import csv
import json
import subprocess
from pathlib import Path

import pymupdf
from lxml import etree as xml


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / ".work" / "animation"
SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
SCENES = ("group", "align", "fit", "infer")
TITLES = {"group": "教师分组", "align": "参照图对齐", "fit": "分支蒸馏", "infer": "学生推理"}


def result(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def prepare():
    BUILD.mkdir(parents=True, exist_ok=True)
    summary = result("grouped_profile_means.json")
    training = result("grouped_training.json")
    specs = training["grouping"]["teachers"]
    if (summary["images"], summary["anchors"]) != (training["images"], training["grouping"]["anchors"]):
        raise ValueError("The run and the profile summary must use the same images and anchors")
    if [t["kind"] for t in specs] != summary["teacher_order"]:
        raise ValueError("Teacher order differs from the summary")
    if [t["groups"] for t in specs] != [[.9, .1], [.8, .2], [.1, .9]] or any(t["reliability"] != 1 for t in specs):
        raise ValueError("Update the routing diagram for this new set of weights")
    if summary["target_order"] != ["shared", "group_1", "group_2"] or summary["anchors"] != 6:
        raise ValueError("The animation shows three branches and six reference images")
    with (BUILD / "profiles.csv").open("w", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream)
        writer.writerow(["small", "tiny", "vit", "shared", "first", "second"])
        for row in zip(*summary["teacher_mean"], *summary["target_mean"], strict=True):
            writer.writerow([f"{value:.6f}" for value in row])
    development = result("ablation.json")["e56"]["development"]
    intervals = development["patient_bootstrap"]["paired_delta_auroc_95"]
    with (BUILD / "effects.csv").open("w", newline="", encoding="ascii") as stream:
        writer = csv.writer(stream)
        writer.writerow(["low", "high", "delta", "tp", "fp"])
        for earlier, later in [("M0", "M1"), ("M1", "M2"), ("M2", "M3")]:
            a, b = (development["models"][name] for name in (earlier, later))
            low, high = intervals[f"{later}-{earlier}"]
            if not -.04 <= low <= high <= .05:
                raise ValueError("Update the horizontal scale for the new confidence interval")
            delta = b["auroc"] - a["auroc"]
            tp = b["detected"] - a["detected"]
            fp = b["flagged"] - a["flagged"] - tp
            writer.writerow([f"{low:.7f}", f"{high:.7f}", f"{delta:.7f}", tp, fp])


def compile_artwork():
    subprocess.run(["xelatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode",
                    "-file-line-error", str(HERE / "story.tex")], cwd=BUILD, check=True)
    log = (BUILD / "story.log").read_text(encoding="utf-8")
    if "Missing character:" in log or "Overfull " in log:
        raise ValueError("Check glyph coverage and text extents in story.log")


def tag(name):
    return f"{{{SVG}}}{name}"


class Artwork:
    def __init__(self, title, description, width, height):
        self.svg = xml.Element(tag("svg"), nsmap={None: SVG, "xlink": XLINK}, width=str(width),
                               height=str(height), viewBox=f"0 0 {width} {height}", role="img")
        self.svg.set("aria-labelledby", "title description")
        xml.SubElement(self.svg, tag("title"), id="title").text = title
        xml.SubElement(self.svg, tag("desc"), id="description").text = description
        self.defs = xml.SubElement(self.svg, tag("defs"))
        self.glyphs = {}

    def layer(self, page, name, parent, *, still=False):
        # XeLaTeX has already laid out the labels. Keep glyphs as local vector paths.
        sheet = xml.fromstring(page.get_svg_image(text_as_path=True).encode())
        group = xml.SubElement(parent, tag("g"), id=name)
        refs = {}
        for node in sheet.findall(f"{tag('defs')}/{tag('path')}"):
            key = node.attrib["d"]
            if key not in self.glyphs:
                self.glyphs[key] = f"g{len(self.glyphs)}"
                xml.SubElement(self.defs, tag("path"), id=self.glyphs[key], d=key)
            refs["#" + node.attrib["id"]] = "#" + self.glyphs[key]
        for node in list(sheet):
            if node.tag == tag("defs"):
                continue
            if still and name == "group" and node.get("stroke-linecap") == "round":
                continue
            if node.tag == tag("use"):
                href = f"{{{XLINK}}}href"
                node.attrib[href] = refs[node.attrib[href]]
                node.attrib.pop("data-text", None)
            elif node.tag != tag("path"):
                raise ValueError(f"Unexpected drawing primitive {node.tag}")
            group.append(node)

    def save(self, filename):
        xml.cleanup_namespaces(self.svg)
        xml.ElementTree(self.svg).write(str(HERE / filename), encoding="utf-8", pretty_print=True)


def animation(sheets, layout, width, height, filename):
    flow = Artwork("DermTriage 分组蒸馏过程",
                   "三个教师分别计算输入与六张参照图的相似度。学生拟合一个共享目标和两个分组目标，导出后独立推理。",
                   width, height)
    flow.svg.set("class", layout)
    css = (HERE / "timeline.css").read_text(encoding="utf-8")
    xml.SubElement(flow.svg, tag("style")).text = css
    chapters = {}
    for (variant, name), page in sheets.items():
        if variant != layout:
            continue
        if abs(page.rect.width-width) > .1 or abs(page.rect.height-height) > .1:
            raise ValueError(f"Unexpected size of {name}")
        if name == "base":
            flow.layer(page, name, flow.svg)
            continue
        key = name.partition("-")[0]
        if key not in SCENES:
            raise ValueError(f"Unknown scene {key}")
        if key not in chapters:
            chapters[key] = xml.SubElement(flow.svg, tag("g"), id="scene-" + key,
                                            opacity="1" if key == SCENES[0] else "0")
        flow.layer(page, name, chapters[key])
    if tuple(chapters) != SCENES:
        raise ValueError("Incomplete animation")
    flow.save(filename)
    # Separate stills avoid sharing playback state with the animated SVG in an image cache.
    (HERE / "frames").mkdir(exist_ok=True)
    suffix = "-mobile" if layout == "compact" else ""
    for scene in SCENES:
        frame = Artwork(TITLES[scene], "DermTriage 三教师分组蒸馏，" + TITLES[scene], width, height)
        frame.layer(sheets[layout, "base"], "base", frame.svg)
        for (variant, name), page in sheets.items():
            if variant != layout or name.partition("-")[0] != scene:
                continue
            if name not in {"align-focus", "fit-supervise", "infer-stream"}:
                frame.layer(page, name, frame.svg, still=True)
        frame.save(f"frames/{scene}{suffix}.svg")


def assemble():
    with (BUILD / "layers.csv").open(encoding="ascii", newline="") as file:
        names = [(layout, name) for layout, name in csv.reader(file)]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate layer name")
    with pymupdf.open(BUILD / "story.pdf") as pdf:
        sheets = dict(zip(names, pdf, strict=True))
        animation(sheets, "wide", 1080, 550, "distillation.svg")
        animation(sheets, "compact", 540, 600, "distillation-mobile.svg")
        for name, width, height in [("effects", 1080, 353), ("effects-mobile", 540, 414)]:
            page = sheets["plot", name]
            if abs(page.rect.width-width) > .1 or abs(page.rect.height-height) > .1:
                raise ValueError(f"Unexpected size of {name}")
            plot = Artwork("双教师消融实验",
                           "相邻模型的 AUROC 差和 95% 置信区间，以及检出与误报张数的变化。三组区间均包含零。",
                           width, height)
            plot.layer(page, name, plot.svg)
            plot.save(name + ".svg")


if __name__ == "__main__":
    prepare()
    compile_artwork()
    assemble()
