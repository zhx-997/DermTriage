import math
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import svgwrite
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from lxml import etree


HERE = Path(__file__).resolve().parent
FONT_DIR = Path(os.environ.get("DERM_FONT_DIR", "C:/Windows/Fonts"))
INK, SUB, FAINT = "#102d55", "#405c77", "#cbddee"
BLUE, TEAL, RUST = "#065cb1", "#007e78", "#b64b17"
PURPLE, RED, WHITE = "#6748b6", "#b72951", "#ffffff"
ICE, PALE = "#edf5ff", "#f5f9fd"
COLORS = [BLUE, TEAL, RUST]
MODELS = ["ConvNeXt-Small", "ConvNeXt-Tiny", "PanDerm Base"]


@lru_cache(maxsize=4)
def font(kind):
    file = {"C": "msyh.ttc", "B": "msyhbd.ttc", "L": "segoeui.ttf", "N": "seguisb.ttf"}[kind]
    face = TTFont(FONT_DIR / file, fontNumber=0)
    return face.getBestCmap(), face.getGlyphSet(), face["head"].unitsPerEm


@lru_cache(maxsize=4096)
def glyph(char, bold):
    kind = "N" if bold else "L"
    if ord(char) > 0x2fff or ord(char) not in font(kind)[0]:
        kind = "B" if bold else "C"
    cmap, shapes, upem = font(kind)
    name = cmap[ord(char)]
    shape = shapes[name]
    pen = SVGPathPen(shapes)
    shape.draw(pen)
    return f"g{kind}{ord(char)}", pen.getCommands(), shape.width / upem, upem


def decimal(x, digits=3):
    return f"{x:z.{digits}f}".replace("-", "−")


def blend(a, b, ratio):
    if not 0 <= ratio <= 1:
        raise ValueError("A color value is outside its scale")
    return "#" + "".join(f"{round((1-ratio)*int(a[i:i+2],16)+ratio*int(b[i:i+2],16)):02x}" for i in (1, 3, 5))


def heat(value):
    stops = [(0, "#284d86"), (50, "#65c8e6"), (80, "#ffdf78"), (100, "#e84732")]
    for (x, a), (y, b) in zip(stops, stops[1:]):
        if x <= value <= y:
            return blend(a, b, (value-x)/(y-x))
    raise ValueError("Invalid relative RMS")


class Plate:
    # All body drawings are in two 514 × 338 coordinate systems. A narrow view
    # places the second panel below the first, with the same data and timing.
    def __init__(self, number, title, context, note, details, count, seconds, poster, compact=False):
        self.compact = compact
        self.w, self.h = (568, 872) if compact else (1120, 528)
        self.d = svgwrite.Drawing(size=(self.w, self.h), profile="full", debug=False)
        self.d.viewbox(0, 0, self.w, self.h)
        self.d.set_desc(title=title, desc=details)
        self.d.attribs["role"] = "img"
        self.count, self.seconds, self.poster = count, seconds, poster
        self.used = set()
        self.gradients = {}
        self.current = self.d
        self.offset = (0, 0)
        self.text_boxes = []
        self.rect(0, 0, self.w, self.h, WHITE)
        self.path("M0 0 H76 V46 L62 60 H0 Z", self.gradient(BLUE))
        self.path("M62 46 H76 L62 60 Z", "#0b376e")
        self.text(34, 29, f"{number:02d}", 29, WHITE, bold=True)
        self.text(93, 30, title, 27 if compact else 30, INK, "left", True, 452 if compact else 697)
        if not compact:
            self.text(self.w-28, 32, context, 20, SUB, "right", True, 278)
        self.rule(24, 75, self.w-24, 75)
        if compact:
            self.rule(24, 430, 544, 430)
        else:
            self.rule(560, 93, 560, self.h-94)
        footer = 782 if compact else 449
        self.rect(0, footer, self.w, self.h-footer, ICE)
        self.rect(25, footer+17, 5, self.h-footer-38, BLUE)
        if compact:
            self.text(44, footer+24, note[0], 21, INK, "left", True, 500)
            self.text(44, footer+59, note[1], 20, SUB, "left", False, 500)
        else:
            self.text(50, footer+36, note[0], 23, BLUE, "left", True, 481)
            self.text(590, footer+36, note[1], 21, INK, "left", False, 501)
        self.rect(0, self.h-5, self.w, 5, BLUE, cls="progress")
        self.origins = [(27, 83), (27, 437)] if compact else [(24, 90), (582, 90)]
        self.styles = []
        self.base_state = None
        self.phase_offset = 0

    def section(self, start, length):
        if not 0 <= start < start+length <= self.count:
            raise ValueError("Invalid section interval")
        self.phase_offset = start
        key = f"part{start}"
        self.base_state = (key, int(start <= self.poster < start+length))
        delay = -(self.count-start)*self.seconds/self.count if start else 0
        cutoff = math.floor(100*length/self.count*100000)/100000
        self.styles.append(f".{key}{{animation:{key} {self.seconds}s steps(1,end) {delay:.7f}s infinite}}")
        self.styles.append(f"@keyframes {key}{{0%,100%{{opacity:1}}{cutoff}%{{opacity:0}}}}")

    def gradient(self, color):
        if color not in self.gradients:
            key = "paint" + color[1:]
            grad = self.d.linearGradient(start=(0, 0), end=(1, 0), id=key)
            grad.add_stop_color(0, color)
            grad.add_stop_color(1, {BLUE: "#2699d5", TEAL: "#28b9b6", RUST: "#f49b40",
                                    PURPLE: "#9b83df", RED: "#e05986"}[color])
            self.d.defs.add(grad)
            self.gradients[color] = f"url(#{key})"
        return self.gradients[color]

    def panel(self, which, phase=None):
        self.offset = self.origins[which]
        self.current = self.d.g(transform=f"translate({self.offset[0]} {self.offset[1]})")
        if phase is not None:
            phase += self.phase_offset
            if not 0 <= phase < self.count:
                raise ValueError("Unexpected animation state")
            self.current.attribs.update({"class": f"state f{phase}", "opacity": int(phase == self.poster)})
        elif self.base_state is not None:
            self.current.attribs.update({"class": self.base_state[0], "opacity": self.base_state[1]})
        self.d.add(self.current)
        return self

    def put(self, element, cls=None):
        if cls:
            element.attribs["class"] = cls
        self.current.add(element)
        return element

    @contextmanager
    def sweep(self):
        """Reveal an existing plot left to right without rescaling its data."""
        container = self.current
        self.current = self.put(self.d.g(), "sweep")
        yield
        self.current = container

    def text(self, x, y, content, size=22, color=INK, align="center", bold=False, limit=None):
        content = str(content)
        data = [glyph(c, bold) for c in content]
        width = size*sum(v[2] for v in data)
        if limit is not None and width > limit:
            size *= limit/width
            width = limit
        if size < 15.6:
            raise ValueError(f"Text is too small: {content}, {size}")
        start = x - {"center": .5, "left": 0, "right": 1}[align]*width
        ox, oy = self.offset
        if start + ox < -.1 or start+width+ox > self.w+.1 or y-size*.55+oy<0 or y+size*.55+oy > self.h:
            raise ValueError(f"Clipped text: {content} at {x}, {y}")
        self.text_boxes.append((self.current.attribs.get("class",""), content, start+ox, y+oy, width, size))
        block = self.d.g(fill=color, transform=f"translate({start:.3f} {y+size*.355:.3f})")
        advance = 0.
        for key, path, width_em, upem in data:
            if path:
                if key not in self.used:
                    self.d.defs.add(self.d.path(d=path, id=key))
                    self.used.add(key)
                scale = size/upem
                block.add(self.d.use("#"+key, transform=f"translate({advance:.3f} 0) scale({scale:.8f} {-scale:.8f})"))
            advance += width_em*size
        return self.put(block)

    def rect(self, x, y, w, h, fill, radius=0, line="none", sw=1, cls=None):
        if w < 0 or h < 0:
            raise ValueError((x,y,w,h))
        return self.put(self.d.rect(insert=(x, y), size=(w, h), rx=radius, fill=fill, stroke=line, stroke_width=sw), cls)

    def dot(self, x, y, r, color=BLUE, line="none", width=1, cls=None):
        return self.put(self.d.circle(center=(x,y), r=r, fill=color, stroke=line, stroke_width=width), cls)

    def rule(self, x1, y1, x2, y2, color=FAINT, width=1.4, cls=None):
        return self.put(self.d.line((x1,y1),(x2,y2),stroke=color,stroke_width=width), cls)

    def path(self, d, fill="none", color="none", width=1, cls=None):
        return self.put(self.d.path(d=d, fill=fill, stroke=color, stroke_width=width, stroke_linejoin="round"), cls)

    def arrow(self, x1, y1, x2, y2, color=BLUE, size=7, moving=False):
        a = math.atan2(y2-y1, x2-x1)
        u, v = math.cos(a)*size, math.sin(a)*size
        self.rule(x1,y1,x2-u,y2-v,color,2.3)
        if moving:
            self.rule(x1,y1,x2-u,y2-v,WHITE,2.5,cls="travel")
        self.path(f"M{x2} {y2} L{x2-u-v*.55} {y2-v+u*.55} L{x2-u+v*.55} {y2-v-u*.55} Z",color)

    def heading(self, text, unit=""):
        self.text(6, 23, text, 24, BLUE, "left", True, 330 if unit else 496)
        if unit:
            self.text(505, 24, unit, 18, SUB, "right", False, 161)
        self.rule(5, 49, 507, 49)

    def chip(self, x, y, w, content, color=BLUE, filled=False, height=38):
        self.rect(x,y,w,height,self.gradient(color) if filled else blend(WHITE,color,.068),5,
                  "none" if filled else blend(WHITE,color,.35),1)
        self.text(x+w/2,y+height/2-1,content,20,WHITE if filled else color,"center",True,w-12)

    def finish(self, stem):
        timing = self.seconds / self.count
        step_end = math.floor(100/self.count*100000)/100000
        css = [
            ".travel{opacity:0}",
            '@media (prefers-reduced-motion:reduce){.travel,g[opacity="0"]{display:none}}',
            "@media (prefers-reduced-motion:no-preference){",
            f".state{{animation:step {self.seconds}s steps(1,end) infinite}}",
            f".progress{{transform-origin:0 0;animation:clock {self.seconds}s linear infinite}}",
            ".travel{opacity:1;stroke-dasharray:6 21;animation:stream .85s linear infinite}",
            f".accent{{animation:mark {timing}s ease-in-out infinite}}",
            f".sweep{{transform-box:fill-box;animation:open {timing}s ease-out infinite}}",
        ]
        for i in range(1,self.count):
            css.append(f".f{i}{{animation-delay:-{(self.seconds-i*timing):.7f}s}}")
        css.extend(self.styles)
        css.extend([
            "}", f"@keyframes step{{0%,100%{{opacity:1}}{step_end}%{{opacity:0}}}}",
            "@keyframes clock{from{transform:scaleX(0)}to{transform:scaleX(1)}}",
            "@keyframes stream{to{stroke-dashoffset:-27}}",
            "@keyframes mark{0%{opacity:.45}25%,80%{opacity:1}100%{opacity:.45}}",
            "@keyframes open{0%{clip-path:inset(0 100% 0 0)}38%,100%{clip-path:inset(0)}}",
        ])
        self.d.defs.add(self.d.style("\n".join(css)))
        source = etree.fromstring(self.d.tostring().encode())
        name = stem + ("-mobile" if self.compact else "")
        (HERE / f"{name}.svg").write_bytes(etree.tostring(source,encoding="utf-8"))
        if not self.compact:
            poster(source, HERE / "stills" / f"{stem}.svg")


def poster(root, path):
    for node in root.xpath("//*[local-name()='style']|//*[@opacity='0']|//*[@class='travel']"):
        node.getparent().remove(node)
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(etree.tostring(root,encoding="utf-8"))
